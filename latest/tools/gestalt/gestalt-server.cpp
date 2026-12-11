// Gestalt (GeWu-Lab, arXiv 2610.00576) support, implemented from the published config, weights and the documented sampler behaviour
//
// gestalt-server: a long-lived HTTP front for the Gestalt samplers (one model, one context, one request at a time)
//
//   llama-gestalt-server -m model.gguf [--host 127.0.0.1] [--port 8080] [-ngl N] [-t N] [--no-fa]
//                        [--ibq ibq.gguf] [--ibq-python "CMD"] [--queue-timeout SEC] [--max-prompt-tokens N]
//
//   GET  /health                  503 {"status":"loading"} until the model and context are ready, then 200 {"status":"ok"}
//   POST /v1/images/generations   {prompt, n:1, size:"512x512", seed?, steps?, cfg?, temperature?}
//                                 -> {"created", "data":[{"b64_json": PNG}], "timings":{steps, ms_per_step, ms_total, ms_decode}}
//                                 defaults: steps 64, cfg 4, temperature 1.0; "_lat":[h,w] (testing only) overrides the 32x32 grid
//   POST /v1/chat/completions     image understanding: request parsing only, answers 501 for now
//
// Image codes -> PNG (decode_png): the ggml IBQ decoder (--ibq GGUF from convert_ibq_to_gguf.py; loaded at startup on the
// -ngl backend, see gestalt-ibq.h), or the internal Python decoder child (--ibq-python). --ibq wins when both are given.
// Without either, image requests answer 501.
//
// The port is bound exclusively (SO_REUSEADDR only, never SO_REUSEPORT): a second server on the same port fails.
// SIGINT/SIGTERM: stop serving, stop and reap the decoder child, free the context and model, exit 0.

#include "gestalt-ibq.h"
#include "gestalt-sampler.h"
#include "llama.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using json = nlohmann::ordered_json;

// ---------------------------------------------------------------------------------------------------------------
// base64

static std::string base64_encode(const std::string & in) {
    static const char * tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const uint32_t v = ((uint8_t) in[i] << 16) | ((uint8_t) in[i + 1] << 8) | (uint8_t) in[i + 2];
        out += tbl[(v >> 18) & 63]; out += tbl[(v >> 12) & 63]; out += tbl[(v >> 6) & 63]; out += tbl[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = (uint8_t) in[i] << 16;
        out += tbl[(v >> 18) & 63]; out += tbl[(v >> 12) & 63]; out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = ((uint8_t) in[i] << 16) | ((uint8_t) in[i + 1] << 8);
        out += tbl[(v >> 18) & 63]; out += tbl[(v >> 12) & 63]; out += tbl[(v >> 6) & 63]; out += '=';
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// the internal decoder child (--ibq-python): stdin/stdout pipes, little-endian
//   request "IBQ1" + int32 h + int32 w + h*w int32 codes; reply "PNG1"/"ERR1" + int32 n + n bytes
// It prints "READY ..." on stderr once loaded; its stderr is then forwarded to ours.

struct decoder_child {
    pid_t pid    = -1;
    int   fd_in  = -1;  // its stdin
    int   fd_out = -1;  // its stdout
    int   fd_err = -1;  // its stderr
    std::thread err_pump;

    bool start(const std::string & cmd, int ready_timeout_s, std::string & err) {
        int pin[2], pout[2], perr[2];
        if (pipe(pin) || pipe(pout) || pipe(perr)) { err = std::string("pipe: ") + strerror(errno); return false; }
        pid = fork();
        if (pid < 0) { err = std::string("fork: ") + strerror(errno); return false; }
        if (pid == 0) {
            dup2(pin[0], 0); dup2(pout[1], 1); dup2(perr[1], 2);
            // nothing else of the server (listening socket, model files) may leak into the child
            const long max_fd = sysconf(_SC_OPEN_MAX);
            for (int fd = 3; fd < (max_fd > 0 && max_fd < 65536 ? max_fd : 4096); ++fd) close(fd);
            sigset_t none;
            sigemptyset(&none);
            pthread_sigmask(SIG_SETMASK, &none, nullptr);
            const std::string sh = "exec " + cmd;
            execl("/bin/sh", "sh", "-c", sh.c_str(), (char *) nullptr);
            _exit(127);
        }
        close(pin[0]); close(pout[1]); close(perr[1]);
        fd_in = pin[1]; fd_out = pout[0]; fd_err = perr[0];
        fcntl(fd_in, F_SETFD, FD_CLOEXEC); fcntl(fd_out, F_SETFD, FD_CLOEXEC); fcntl(fd_err, F_SETFD, FD_CLOEXEC);

        // wait for READY on its stderr
        std::string line;
        const auto t0 = std::chrono::steady_clock::now();
        while (true) {
            const int left_ms = ready_timeout_s * 1000 - (int) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (left_ms <= 0) { err = "decoder child: no READY within " + std::to_string(ready_timeout_s) + " s"; return false; }
            pollfd p = { fd_err, POLLIN, 0 };
            const int r = poll(&p, 1, std::min(left_ms, 1000));
            if (r < 0 && errno != EINTR) { err = std::string("poll: ") + strerror(errno); return false; }
            if (r <= 0) continue;
            char c;
            const ssize_t n = read(fd_err, &c, 1);
            if (n <= 0) { err = "decoder child exited before READY"; return false; }
            if (c != '\n') { line += c; continue; }
            fprintf(stderr, "[ibq] %s\n", line.c_str());
            if (line.rfind("READY", 0) == 0) break;
            line.clear();
        }
        const int efd = fd_err;
        err_pump = std::thread([efd]() {
            char buf[4096];
            ssize_t n;
            while ((n = read(efd, buf, sizeof(buf))) > 0) fwrite(buf, 1, (size_t) n, stderr);
        });
        return true;
    }

    static bool write_all(int fd, const void * p, size_t n) {
        const char * c = (const char *) p;
        while (n) {
            const ssize_t w = write(fd, c, n);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            c += w; n -= (size_t) w;
        }
        return true;
    }

    static bool read_all(int fd, void * p, size_t n) {
        char * c = (char *) p;
        while (n) {
            const ssize_t r = read(fd, c, n);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            c += r; n -= (size_t) r;
        }
        return true;
    }

    bool decode(const std::vector<int32_t> & codes, int h, int w, std::string & png, std::string & err) {
        if (pid <= 0) { err = "decoder child not running"; return false; }
        std::string req = "IBQ1";
        const int32_t hw[2] = { h, w };
        req.append((const char *) hw, 8);
        req.append((const char *) codes.data(), codes.size() * 4);
        if (!write_all(fd_in, req.data(), req.size())) { err = "decoder child: write failed (exited?)"; return false; }
        char hdr[8];
        if (!read_all(fd_out, hdr, 8)) { err = "decoder child: no reply (exited?)"; return false; }
        int32_t n;
        memcpy(&n, hdr + 4, 4);
        if (n < 0 || n > (256 << 20)) { err = "decoder child: bad reply length"; return false; }
        std::string body((size_t) n, '\0');
        if (!read_all(fd_out, body.data(), (size_t) n)) { err = "decoder child: short reply"; return false; }
        if (memcmp(hdr, "PNG1", 4) == 0) { png = std::move(body); return true; }
        if (memcmp(hdr, "ERR1", 4) == 0) { err = "decoder: " + body; return false; }
        err = "decoder child: bad reply magic";
        return false;
    }

    void stop() {
        if (pid <= 0) return;
        if (fd_in >= 0) { close(fd_in); fd_in = -1; }      // EOF on its stdin: it exits by itself
        int status = 0;
        bool reaped = false;
        for (int i = 0; i < 50 && !reaped; ++i) {          // up to 5 s
            reaped = waitpid(pid, &status, WNOHANG) == pid;
            if (!reaped) usleep(100000);
        }
        if (!reaped) { kill(pid, SIGTERM); for (int i = 0; i < 30 && !reaped; ++i) { reaped = waitpid(pid, &status, WNOHANG) == pid; if (!reaped) usleep(100000); } }
        if (!reaped) { kill(pid, SIGKILL); waitpid(pid, &status, 0); }
        fprintf(stderr, "gestalt-server: decoder child %d reaped\n", (int) pid);
        pid = -1;
        if (fd_out >= 0) { close(fd_out); fd_out = -1; }
        if (err_pump.joinable()) err_pump.join();             // ends at EOF of its stderr
        if (fd_err >= 0) { close(fd_err); fd_err = -1; }
    }
};

// ---------------------------------------------------------------------------------------------------------------

struct server_state {
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;
    std::atomic<bool> ready{ false };
    std::timed_mutex  busy;            // one sampler run at a time (one context)
    int  queue_timeout_s   = 600;
    int  max_prompt_tokens = 512;
    decoder_child ibq;
    bool have_ibq = false;       // --ibq-python child
    bool have_ggml_ibq = false;  // --ibq GGUF (ggml decoder)
};

// codes (row-major h*w, 0..16383) -> PNG bytes. Returns 0 on success, else an HTTP status with `err` set.
static int decode_png(server_state & st, const std::vector<int32_t> & codes, int h, int w, std::string & png, std::string & err) {
    if (st.have_ggml_ibq) {
        return ::decode_png(codes, h, w, png, err) ? 0 : 500;   // gestalt-ibq.h
    }
    if (st.have_ibq) {
        return st.ibq.decode(codes, h, w, png, err) ? 0 : 500;
    }
    err = "no image decoder loaded (start with --ibq ibq.gguf)";
    return 501;
}

static bool decoder_available(const server_state & st) {
    return st.have_ggml_ibq || st.have_ibq;
}

// OpenAI-style error body, the same shape alphallama-serve and its front send
static void reply_error(httplib::Response & res, int status, const std::string & msg) {
    res.status = status;
    const char * type = status == 501 ? "not_supported" : status == 503 ? "unavailable" : status >= 500 ? "server_error" : "invalid_request_error";
    res.set_content(json{ { "error", { { "message", msg }, { "type", type } } } }.dump(), "application/json");
}

static void handle_images(server_state & st, const httplib::Request & req, httplib::Response & res) {
    if (!st.ready) { reply_error(res, 503, "loading"); return; }
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception & e) {
        reply_error(res, 400, std::string("invalid JSON: ") + e.what());
        return;
    }
    gestalt_t2i_params p;
    try {
        if (!body.is_object()) throw std::runtime_error("the body must be a JSON object");
        if (!body.contains("prompt") || !body["prompt"].is_string() || body["prompt"].get<std::string>().empty()) {
            throw std::runtime_error("\"prompt\" (non-empty string) is required");
        }
        p.prompt = body["prompt"].get<std::string>();
        if (body.contains("n") && (!body["n"].is_number_integer() || body["n"].get<int>() != 1)) {
            throw std::runtime_error("only \"n\": 1 is supported");
        }
        if (body.contains("size") && (!body["size"].is_string() || body["size"].get<std::string>() != "512x512")) {
            throw std::runtime_error("only \"size\": \"512x512\" is supported");
        }
        if (body.contains("response_format") && body["response_format"] != "b64_json") {
            throw std::runtime_error("only \"response_format\": \"b64_json\" is supported");
        }
        p.lat_h = p.lat_w = 32;
        p.steps = 64;
        p.cfg = 4.0f;
        p.temperature = 1.0f;
        if (body.contains("steps")) {
            if (!body["steps"].is_number_integer() || body["steps"].get<int>() < 1 || body["steps"].get<int>() > 1000) throw std::runtime_error("\"steps\" must be an integer in 1..1000");
            p.steps = body["steps"].get<int>();
        }
        if (body.contains("cfg")) {
            if (!body["cfg"].is_number() || body["cfg"].get<double>() < 0 || body["cfg"].get<double>() > 100) throw std::runtime_error("\"cfg\" must be a number in 0..100");
            p.cfg = body["cfg"].get<float>();
        }
        if (body.contains("temperature")) {
            if (!body["temperature"].is_number() || body["temperature"].get<double>() < 0 || body["temperature"].get<double>() > 100) throw std::runtime_error("\"temperature\" must be a number in 0..100");
            p.temperature = body["temperature"].get<float>();
        }
        if (body.contains("seed") && !body["seed"].is_null()) {
            if (!body["seed"].is_number_integer()) throw std::runtime_error("\"seed\" must be an integer");
            p.seed = (uint64_t) body["seed"].get<int64_t>();
        } else {
            p.seed = std::random_device{}();
        }
        if (body.contains("_lat")) { // testing only: a smaller grid for CPU tests
            const auto & l = body["_lat"];
            if (!l.is_array() || l.size() != 2 || !l[0].is_number_integer() || !l[1].is_number_integer()) throw std::runtime_error("\"_lat\" must be [h, w]");
            const int h = l[0].get<int>(), w = l[1].get<int>();
            if (h < 1 || w < 1 || h > 32 || w > 32) throw std::runtime_error("\"_lat\" sides must be in 1..32");
            p.lat_h = h;
            p.lat_w = w;
        }
        const int n_prompt = -llama_tokenize(llama_model_get_vocab(st.model), p.prompt.c_str(), (int32_t) p.prompt.size(), nullptr, 0, false, false);
        if (n_prompt > st.max_prompt_tokens) throw std::runtime_error("prompt too long (" + std::to_string(n_prompt) + " tokens, max " + std::to_string(st.max_prompt_tokens) + ")");
    } catch (const std::exception & e) {
        reply_error(res, 400, e.what());
        return;
    }
    if (!decoder_available(st)) {
        reply_error(res, 501, "no image decoder loaded (start with --ibq ibq.gguf)");
        return;
    }

    std::unique_lock<std::timed_mutex> lock(st.busy, std::defer_lock);
    if (!lock.try_lock_for(std::chrono::seconds(st.queue_timeout_s))) {
        reply_error(res, 503, "busy: another request is running");
        return;
    }
    std::vector<int32_t> codes;
    gestalt_timings tm;
    std::string err;
    if (!gestalt_t2i(st.ctx, st.model, p, codes, &tm, &err)) {
        reply_error(res, 500, "generation failed: " + err);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string png;
    const int status = decode_png(st, codes, p.lat_h, p.lat_w, png, err);
    const double ms_decode = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (st.have_ggml_ibq) {
        fprintf(stderr, "gestalt-server: ibq decode %dx%d %.1f ms, activation buffer %.1f MiB (freed)\n", p.lat_h, p.lat_w,
                ms_decode, gestalt_ibq_last_compute_bytes() / 1048576.0);
    }
    lock.unlock();
    if (status != 0) {
        reply_error(res, status, err);
        return;
    }
    json out = {
        { "created", (int64_t) time(nullptr) },
        { "data", json::array({ json{ { "b64_json", base64_encode(png) } } }) },
        { "timings", { { "steps", tm.steps }, { "ms_per_step", tm.ms_per_step }, { "ms_total", tm.ms_total }, { "ms_decode", ms_decode } } },
    };
    res.set_content(out.dump(), "application/json");
}

// image understanding: the request is parsed (last user message: text and image_url parts) and answered 501 for now
static void handle_chat(server_state & st, const httplib::Request & req, httplib::Response & res) {
    if (!st.ready) { reply_error(res, 503, "loading"); return; }
    std::string question, image_url;
    try {
        const json body = json::parse(req.body);
        if (!body.is_object() || !body.contains("messages") || !body["messages"].is_array()) throw std::runtime_error("\"messages\" (array) is required");
        for (const auto & m : body["messages"]) {
            if (!m.is_object() || m.value("role", "") != "user" || !m.contains("content")) continue;
            question.clear();
            image_url.clear();
            const auto & c = m["content"];
            if (c.is_string()) {
                question = c.get<std::string>();
            } else if (c.is_array()) {
                for (const auto & part : c) {
                    const std::string type = part.value("type", "");
                    if (type == "text") {
                        question += part.value("text", "");
                    } else if (type == "image_url" && part.contains("image_url")) {
                        const auto & iu = part["image_url"];
                        image_url = iu.is_string() ? iu.get<std::string>() : iu.value("url", "");
                    }
                }
            }
        }
        if (question.empty() && image_url.empty()) throw std::runtime_error("no user message with text or an image_url part");
    } catch (const std::exception & e) {
        reply_error(res, 400, std::string("invalid request: ") + e.what());
        return;
    }
    // to finish: decode image_url (data: URL) to an image, encode it to IBQ codes, then gestalt_mmu(...)
    (void) question;
    (void) image_url;
    reply_error(res, 501, "this engine only generates images (POST /v1/images/generations); send chat and image questions to a language or vision model");
}

// ---------------------------------------------------------------------------------------------------------------

static void usage(const char * a0) {
    fprintf(stderr, "usage: %s -m model.gguf [--host 127.0.0.1] [--port 8080] [-ngl N] [-t N] [--no-fa] [--ibq ibq.gguf] [--ibq-python \"CMD\"]\n"
                    "          [--queue-timeout SEC (600)] [--max-prompt-tokens N (512)] [--ibq-ready-timeout SEC (600)]\n", a0);
}

int main(int argc, char ** argv) {
    std::string model_path, host = "127.0.0.1", ibq_cmd, ibq_gguf;
    int port = 8080, ngl = 0, threads = 4, ibq_ready_timeout = 600;
    bool fa = true;
    server_state st;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(argv[0]); exit(1); } return argv[++i]; };
        if      (s == "-m") model_path = next();
        else if (s == "--host") host = next();
        else if (s == "--port") port = std::stoi(next());
        else if (s == "-ngl" || s == "--n-gpu-layers") ngl = std::stoi(next());
        else if (s == "-t") threads = std::stoi(next());
        else if (s == "--no-fa") fa = false;
        else if (s == "--ibq") ibq_gguf = next();
        else if (s == "--ibq-python") ibq_cmd = next();
        else if (s == "--queue-timeout") st.queue_timeout_s = std::stoi(next());
        else if (s == "--max-prompt-tokens") st.max_prompt_tokens = std::stoi(next());
        else if (s == "--ibq-ready-timeout") ibq_ready_timeout = std::stoi(next());
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty()) { usage(argv[0]); return 1; }

    // signals are handled by one thread with sigwait; every other thread (httplib's included) has them blocked
    sigset_t sigs;
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGINT);
    sigaddset(&sigs, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &sigs, nullptr);
    signal(SIGPIPE, SIG_IGN);

    httplib::Server svr;
    svr.set_socket_options([](socket_t sock) {
        int one = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)); // exclusive bind: no SO_REUSEPORT
    });
    svr.set_read_timeout(600);
    svr.set_write_timeout(600);
    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        if (st.ready) {
            res.set_content(R"({"status":"ok"})", "application/json");
        } else {
            res.status = 503;
            res.set_content(R"({"status":"loading"})", "application/json");
        }
    });
    svr.Post("/v1/images/generations", [&](const httplib::Request & req, httplib::Response & res) { handle_images(st, req, res); });
    svr.Post("/v1/chat/completions",   [&](const httplib::Request & req, httplib::Response & res) { handle_chat(st, req, res); });

    if (!svr.bind_to_port(host, port)) {
        fprintf(stderr, "gestalt-server: error: cannot bind %s:%d (port in use or not permitted)\n", host.c_str(), port);
        return 1;
    }
    fprintf(stderr, "gestalt-server: listening on %s:%d (loading)\n", host.c_str(), port);

    std::atomic<bool> stop_requested{ false };
    std::thread listener([&]() { svr.listen_after_bind(); });
    svr.wait_until_ready(); // so that stop() always reaches a running listener
    std::thread sig_thread([&]() {
        int sig = 0;
        sigwait(&sigs, &sig);
        fprintf(stderr, "gestalt-server: signal %d, stopping\n", sig);
        stop_requested = true;
        svr.stop();
    });

    int ret = 0;
    {
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = ngl;
        st.model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!st.model) {
            fprintf(stderr, "gestalt-server: error: failed to load %s\n", model_path.c_str());
            ret = 1;
        }
    }
    if (ret == 0 && !stop_requested) {
        // sized for the default grid with guidance and the longest accepted prompt
        const int64_t n_tok = 2 * (int64_t) (32 * 32 + 64) + st.max_prompt_tokens;
        const uint32_t n_ctx = (uint32_t) ((n_tok + 255) / 256 * 256);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = n_ctx;
        cp.n_seq_max = 2;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        st.ctx = llama_init_from_model(st.model, cp);
        if (!st.ctx) {
            fprintf(stderr, "gestalt-server: error: failed to create the context\n");
            ret = 1;
        } else {
            llama_set_causal_attn(st.ctx, false);
        }
    }
    if (ret == 0 && !stop_requested && !ibq_gguf.empty()) {
        std::string err;
        if (!gestalt_ibq_init(ibq_gguf, ngl, threads, err)) {
            fprintf(stderr, "gestalt-server: error: %s\n", err.c_str());
            ret = 1;
        } else {
            st.have_ggml_ibq = true;
            if (!ibq_cmd.empty()) fprintf(stderr, "gestalt-server: --ibq given, --ibq-python not started\n");
        }
    }
    if (ret == 0 && !stop_requested && !ibq_cmd.empty() && !st.have_ggml_ibq) {
        std::string err;
        if (!st.ibq.start(ibq_cmd, ibq_ready_timeout, err)) {
            fprintf(stderr, "gestalt-server: error: %s\n", err.c_str());
            ret = 1;
        } else {
            st.have_ibq = true;
        }
    }
    if (ret == 0 && !stop_requested) {
        st.ready = true;
        fprintf(stderr, "gestalt-server: ready (image decoder: %s)\n", st.have_ggml_ibq ? "ggml IBQ" : st.have_ibq ? "ibq-python child" : "none, image requests answer 501");
    }
    if (ret != 0 || stop_requested) {
        svr.stop();
    }

    listener.join();
    if (!stop_requested) {
        // the listener ended on its own (error) or after a failed start: release the signal thread
        pthread_kill(sig_thread.native_handle(), SIGTERM);
    }
    sig_thread.join();

    st.ready = false;
    st.ibq.stop();
    {
        std::lock_guard<std::timed_mutex> lock(st.busy); // a running generation finishes before the context goes
        if (st.ctx) llama_free(st.ctx);
        if (st.model) llama_model_free(st.model);
        st.ctx = nullptr;
        st.model = nullptr;
    }
    gestalt_ibq_free();
    llama_backend_free();
    fprintf(stderr, "gestalt-server: exit %d\n", ret);
    return ret;
}
