// SPDX-License-Identifier: Apache-2.0
// Two (or more) models behind one port: `alphallama-serve --models inkling=<gguf>,gestalt=<gguf | cmd:...>`.
//
// The process that owns the public port is a front. It starts every model as its own engine process (an ordinary
// alphallama-serve on <gguf>, or a custom engine command "cmd:<command line with {port}>") on a loopback port bound
// exclusively, one at a time, each required to fit wholly in what the earlier ones left (ALPHA_FIT_WHOLE_OR_FAIL), and
// then dispatches every request to one of them:
//   - "model": "<name>" of a loaded model     -> that model ("asked for by name"); an unknown name -> 404
//   - /v1/images/generations                  -> the image model (--route-image-gen, default "gestalt")
//   - chat with an image                      -> the router (--router-url, 200 ms) or --route-image-default
//   - anything else (text only)               -> the text model (--route-text, default the first model)
// One "[route]" line per request and an X-Alpha-Route response header say who answered and why. A crash of one engine
// leaves the others serving; requests for it get a 503. Single-model serving does not come here.
#include "serve-front.h"
#include "gguf.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  include <process.h>
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

using json = nlohmann::ordered_json;

namespace {

struct engine {
    std::string name, spec;     // spec: a model path, or "cmd:<command line>"
    int         port   = 0;
    long long   pid    = -1;    // process id (POSIX pid / Windows process id)
#if defined(_WIN32)
    HANDLE      handle = nullptr;
#endif
    std::atomic<bool> up{false};
    std::atomic<int>  exit_status{-1};
    std::atomic<int>  busy{0};      // requests in flight to this engine (the router's "busy")
    double      vram_mib = -1;
};

std::vector<std::unique_ptr<engine>> g_engines;
std::atomic<bool>                    g_stopping{false};
std::atomic<long long>               g_req_id{0};

std::vector<std::string> split(const std::string & s, char d) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream is(s);
    while (std::getline(is, cur, d)) if (!cur.empty()) out.push_back(cur);
    return out;
}

// a free loopback port: bind 0, read it back, close (the engine then binds it exclusively; a lost race fails loudly)
int free_port() {
#if defined(_WIN32)
    WSADATA wd; WSAStartup(MAKEWORD(2, 2), &wd);
#endif
    auto s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    int port = 0;
    if (bind(s, (sockaddr *) &a, sizeof(a)) == 0) {
        socklen_t len = sizeof(a);
        if (getsockname(s, (sockaddr *) &a, &len) == 0) port = ntohs(a.sin_port);
    }
#if defined(_WIN32)
    closesocket(s);
#else
    close(s);
#endif
    return port;
}

std::string run_capture(const std::string & cmd) {
#if defined(_WIN32)
    FILE * p = _popen(cmd.c_str(), "r");
#else
    FILE * p = popen(cmd.c_str(), "r");
#endif
    if (!p) return "";
    std::string out;
    char buf[512];
    while (fgets(buf, sizeof buf, p)) out += buf;
#if defined(_WIN32)
    _pclose(p);
#else
    pclose(p);
#endif
    return out;
}

// per-process GPU memory (MiB) of `pid` from nvidia-smi, -1 when not reported (WDDM on Windows reports none)
double vram_of(long long pid) {
    double total = -1;
    for (const std::string & line : split(run_capture("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits"), '\n')) {
        long long p = 0; double m = 0;
        if (sscanf(line.c_str(), "%lld, %lf", &p, &m) == 2 && p == pid) total = (total < 0 ? 0 : total) + m;
    }
    return total;
}

// the card with the most free memory and how many cards there are (nvidia-smi; -1 / 0 without it)
std::pair<int, int> best_card() {
    int best = -1, n = 0; double best_free = -1;
    for (const std::string & line : split(run_capture("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits"), '\n')) {
        int idx = 0; double fr = 0;
        if (sscanf(line.c_str(), "%d, %lf", &idx, &fr) == 2) { n++; if (fr > best_free) { best_free = fr; best = idx; } }
    }
    return { best, n };
}

bool spawn(engine & e, const std::string & self, const std::vector<std::string> & pass, int card) {
    std::vector<std::string> args;
    std::map<std::string, std::string> env = { { "ALPHA_FIT_WHOLE_OR_FAIL", "1" } };
    if (card >= 0) env["ALPHA_GPUS"] = std::to_string(card);
    const bool custom = e.spec.rfind("cmd:", 0) == 0;
    if (!custom) {
        // per-model options after "?": <model>?mmproj=<file>&ctx=<n>&spec=<type>&ibq=<file> (image projector, context, drafting, image decoder; this model only)
        std::string model = e.spec, opts;
        if (const size_t q = model.find('?'); q != std::string::npos) { opts = model.substr(q + 1); model = model.substr(0, q); }
        args.push_back(self);
        for (const auto & a : pass) args.push_back(a);
        for (const std::string & kv : split(opts, '&')) {
            const size_t eq = kv.find('=');
            const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
            if (k == "mmproj") { args.push_back("--mmproj"); args.push_back(v); }
            else if (k == "ctx") { args.push_back("-c"); args.push_back(v); }
            else if (k == "spec") { args.push_back("--spec-type"); args.push_back(v); }   // e.g. spec=none: plain greedy, repeats exactly
            else if (k == "ibq") { args.push_back("--ibq"); args.push_back(v); }          // Gestalt's image decoder GGUF
            else fprintf(stderr, "[route] %s: option '%s' not understood, ignored\n", e.name.c_str(), k.c_str());
        }
        for (const char * a : { "-m", model.c_str(), "--host", "127.0.0.1", "--port" }) args.push_back(a);
        args.push_back(std::to_string(e.port));
    }
    std::string cmdline = custom ? e.spec.substr(4) : "";
    for (size_t p; custom && (p = cmdline.find("{port}")) != std::string::npos;) cmdline.replace(p, 6, std::to_string(e.port));
#if defined(_WIN32)
    for (auto & kv : env) _putenv_s(kv.first.c_str(), kv.second.c_str());
    std::string line;
    if (custom) line = "cmd /c " + cmdline;
    else for (const auto & a : args) line += (line.empty() ? "" : " ") + ("\"" + a + "\"");
    STARTUPINFOA si = { sizeof(si) };
    PROCESS_INFORMATION pi = {};
    std::vector<char> buf(line.begin(), line.end()); buf.push_back(0);
    if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) return false;
    static HANDLE job = [] {
        HANDLE j = CreateJobObjectA(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li = {};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (j) SetInformationJobObject(j, JobObjectExtendedLimitInformation, &li, sizeof(li));
        return j;
    }();
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    CloseHandle(pi.hThread);
    e.handle = pi.hProcess;
    e.pid = (long long) pi.dwProcessId;
    for (auto & kv : env) _putenv_s(kv.first.c_str(), "");
#else
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        for (auto & kv : env) setenv(kv.first.c_str(), kv.second.c_str(), 1);
        if (custom) { execl("/bin/sh", "sh", "-c", cmdline.c_str(), (char *) nullptr); _exit(127); }
        std::vector<char *> av;
        for (auto & a : args) av.push_back(a.data());
        av.push_back(nullptr);
        execv(self.c_str(), av.data());
        _exit(127);
    }
    e.pid = pid;
#endif
    return true;
}

bool alive(engine & e) {
#if defined(_WIN32)
    DWORD code = 0;
    if (!e.handle || !GetExitCodeProcess(e.handle, &code)) return false;
    if (code != STILL_ACTIVE) { e.exit_status = (int) code; return false; }
    return true;
#else
    int st = 0;
    const pid_t r = waitpid((pid_t) e.pid, &st, WNOHANG);
    if (r == 0) return true;
    if (r == (pid_t) e.pid) e.exit_status = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    return false;
#endif
}

void stop_engine(engine & e) {
    if (e.pid < 0 || !alive(e)) return;
#if defined(_WIN32)
    TerminateProcess(e.handle, 1);
#else
    kill((pid_t) e.pid, SIGINT);
    for (int i = 0; i < 60 && alive(e); i++) std::this_thread::sleep_for(std::chrono::seconds(1));
    if (alive(e)) kill((pid_t) e.pid, SIGKILL);
#endif
}

// stops every engine and exits with `code` (a signal handler passes the signal number: a stop asked for, exit 0)
void stop_all(int code) {
    if (g_stopping.exchange(true)) return;
    for (auto & e : g_engines) stop_engine(*e);
    std::_Exit(code == SIGINT || code == SIGTERM ? 0 : code);
}

// free memory (MiB) of card `idx` (-1: the card with the least free), -1 without nvidia-smi
double free_mib(int idx) {
    double out = -1;
    for (const std::string & line : split(run_capture("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits"), '\n')) {
        int i = 0; double fr = 0;
        if (sscanf(line.c_str(), "%d, %lf", &i, &fr) == 2 && (idx < 0 || i == idx)) out = out < 0 ? fr : std::min(out, fr);
    }
    return out;
}

// one short greedy request, so an engine allocates its request-time buffers before the next engine sizes itself; the image
// model also makes one 1-step image, so its decoder's per-image buffer has been allocated once (it is freed after each
// image, so the margin below must exceed it: Gestalt's IBQ decoder takes ~713 MiB per image, the 1024 MiB default covers it)
void warm_up(const engine & e, bool image) {
    httplib::Client cli("127.0.0.1", e.port);
    cli.set_read_timeout(600, 0);
    const json body = { { "messages", json::array({ json{ { "role", "user" }, { "content", "Write two sentences about the sea." } } }) },
                        { "max_tokens", 32 }, { "temperature", 0 }, { "chat_template_kwargs", { { "enable_thinking", false } } } };
    cli.Post("/v1/chat/completions", body.dump(), "application/json");
    if (image) {
        const json img = { { "prompt", "a red ball" }, { "n", 1 }, { "size", "512x512" }, { "steps", 1 }, { "seed", 1 } };
        cli.Post("/v1/images/generations", img.dump(), "application/json");
    }
}

engine * find(const std::string & name) {
    for (auto & e : g_engines) if (e->name == name) return e.get();
    return nullptr;
}

bool has_image(const json & body) {
    if (!body.contains("messages") || !body["messages"].is_array()) return false;
    for (const auto & m : body["messages"]) {
        if (!m.contains("content") || !m["content"].is_array()) continue;
        for (const auto & c : m["content"]) {
            const std::string t = c.value("type", "");
            if (t == "image_url" || t == "input_image" || t == "image") return true;
        }
    }
    return false;
}

std::string user_text(const json & body) {
    std::string out;
    if (!body.contains("messages") || !body["messages"].is_array()) return out;
    for (const auto & m : body["messages"]) {
        if (m.value("role", "") != "user" || !m.contains("content")) continue;
        if (m["content"].is_string()) { out += m["content"].get<std::string>() + "\n"; continue; }
        if (m["content"].is_array()) for (const auto & c : m["content"]) if (c.value("type", "") == "text") out += c.value("text", "") + "\n";
    }
    return out;
}

std::string system_text(const json & body) {
    std::string out;
    if (!body.contains("messages") || !body["messages"].is_array()) return out;
    for (const auto & m : body["messages"]) {
        if (m.value("role", "") != "system" || !m.contains("content")) continue;
        if (m["content"].is_string()) out += m["content"].get<std::string>() + "\n";
        else if (m["content"].is_array()) for (const auto & c : m["content"]) if (c.value("type", "") == "text") out += c.value("text", "") + "\n";
    }
    return out;
}

// the first bytes of a base64 data URL, decoded (enough for a PNG / JPEG / GIF / WebP header)
std::string b64_head(const std::string & b64, size_t want) {
    static const std::string tab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int val = 0, bits = -8;
    for (char ch : b64) {
        const size_t p = tab.find(ch);
        if (p == std::string::npos) break;
        val = (val << 6) + (int) p; bits += 6;
        if (bits >= 0) { out.push_back((char) ((val >> bits) & 0xff)); bits -= 8; if (out.size() >= want) break; }
    }
    return out;
}

// {w, h, bytes, mime} of each image in the request; w / h are 0 when the header does not say (or the image is a URL)
json image_info(const json & body) {
    json out = json::array();
    if (!body.contains("messages") || !body["messages"].is_array()) return out;
    for (const auto & m : body["messages"]) {
        if (!m.contains("content") || !m["content"].is_array()) continue;
        for (const auto & c : m["content"]) {
            if (c.value("type", "") != "image_url" && c.value("type", "") != "image") continue;
            std::string url;
            if (c.contains("image_url") && c["image_url"].is_object()) url = c["image_url"].value("url", "");
            else if (c.contains("image_url") && c["image_url"].is_string()) url = c["image_url"].get<std::string>();
            json info = { { "w", 0 }, { "h", 0 }, { "bytes", 0 }, { "mime", "" } };
            const size_t comma = url.find(',');
            if (url.rfind("data:", 0) == 0 && comma != std::string::npos) {
                const std::string b64 = url.substr(comma + 1);
                info["mime"]  = url.substr(5, url.find(';') - 5);
                info["bytes"] = (long long) (b64.size() / 4 * 3);
                const std::string h = b64_head(b64, 64 * 1024);
                auto u8 = [&](size_t i) { return i < h.size() ? (unsigned char) h[i] : 0u; };
                if (h.size() > 24 && h.compare(1, 3, "PNG") == 0) {
                    info["w"] = (u8(16) << 24) | (u8(17) << 16) | (u8(18) << 8) | u8(19);
                    info["h"] = (u8(20) << 24) | (u8(21) << 16) | (u8(22) << 8) | u8(23);
                } else if (h.size() > 4 && u8(0) == 0xFF && u8(1) == 0xD8) {   // JPEG: walk to the first SOF marker
                    for (size_t i = 2; i + 9 < h.size();) {
                        if (u8(i) != 0xFF) { i++; continue; }
                        const unsigned mk = u8(i + 1);
                        if (mk >= 0xC0 && mk <= 0xCF && mk != 0xC4 && mk != 0xC8 && mk != 0xCC) {
                            info["h"] = (u8(i + 5) << 8) | u8(i + 6);
                            info["w"] = (u8(i + 7) << 8) | u8(i + 8);
                            break;
                        }
                        i += 2 + ((u8(i + 2) << 8) | u8(i + 3));
                    }
                } else if (h.size() > 10 && h.compare(0, 3, "GIF") == 0) {
                    info["w"] = u8(6) | (u8(7) << 8);
                    info["h"] = u8(8) | (u8(9) << 8);
                }
            }
            out.push_back(info);
        }
    }
    return out;
}

std::mutex g_log_mu;
FILE *     g_log = nullptr;   // --route-log FILE: one JSON line per request (the router study's labelling record)
void route_log(const json & rec) {
    if (!g_log) return;
    std::lock_guard<std::mutex> lk(g_log_mu);
    fprintf(g_log, "%s\n", rec.dump().c_str());
    fflush(g_log);
}

void send_error(httplib::Response & res, int status, const std::string & msg, const std::string & type) {
    res.status = status;
    res.set_content(json{ { "error", { { "message", msg }, { "type", type } } } }.dump(), "application/json");
}

}  // namespace

int alpha_front_main(int argc, char ** argv, const std::string & self_exe) {
    std::string models, host = "127.0.0.1", router_url, route_text, route_image_gen = "gestalt", route_image_default;
    int port = 8080;
    double reserve_mib = 1024;   // --route-reserve-mb: GPU memory that must stay free with every engine loaded and warmed up
    std::vector<std::string> pass;   // every other argument goes to each engine unchanged
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--models") models = val();
        else if (a == "--host") host = val();
        else if (a == "--port") port = atoi(val().c_str());
        else if (a == "--router-url") router_url = val();
        else if (a == "--route-text") route_text = val();
        else if (a == "--route-image-gen") route_image_gen = val();
        else if (a == "--route-image-default") route_image_default = val();
        else if (a == "--route-reserve-mb") reserve_mib = atof(val().c_str());
        else if (a == "--route-log") { const std::string f = val(); g_log = fopen(f.c_str(), "a");
                                       if (!g_log) { fprintf(stderr, "[route] --route-log: cannot open %s\n", f.c_str()); return 1; } }
        else if (a == "-m" || a == "--gpus") { val(); fprintf(stderr, "[route] %s does not apply with --models, ignored\n", a.c_str()); }
        else pass.push_back(a);
    }
    for (const std::string & item : split(models, ',')) {
        const size_t eq = item.find('=');
        if (eq == std::string::npos || eq == 0) { fprintf(stderr, "[route] --models: '%s' is not name=model\n", item.c_str()); return 1; }
        auto e = std::make_unique<engine>();
        e->name = item.substr(0, eq);
        e->spec = item.substr(eq + 1);
        if (find(e->name)) { fprintf(stderr, "[route] --models: '%s' given twice\n", e->name.c_str()); return 1; }
        g_engines.push_back(std::move(e));
    }
    if (g_engines.empty()) { fprintf(stderr, "[route] --models needs at least one name=model\n"); return 1; }
    // a Gestalt model needs alphallama-gestalt next to this binary (Linux packages only, for now): refuse the whole
    // command before anything loads, rather than start the other models and fail later
    {
        const std::string dir = self_exe.substr(0, self_exe.find_last_of("/\\") + 1);
#if defined(_WIN32)
        const std::string gexe = dir + "alphallama-gestalt.exe";
#else
        const std::string gexe = dir + "alphallama-gestalt";
#endif
        for (auto & e : g_engines) {
            if (e->spec.rfind("cmd:", 0) == 0) continue;
            const std::string path = e->spec.substr(0, e->spec.find('?'));
            gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ nullptr };
            gguf_context * gc = gguf_init_from_file(path.c_str(), gp);
            if (!gc) continue;   // the engine reports an unreadable file itself
            const int64_t ak = gguf_find_key(gc, "general.architecture");
            const bool gestalt = ak >= 0 && strcmp(gguf_get_val_str(gc, ak), "gestalt") == 0;
            gguf_free(gc);
            FILE * f = gestalt ? fopen(gexe.c_str(), "rb") : nullptr;
            if (gestalt && !f) {
                fprintf(stderr, "[route] %s: '%s' is a Gestalt model, which needs alphallama-gestalt; this package does not "
                                "include it (image generation is in the Linux packages only for now). Nothing was started\n",
                        e->name.c_str(), path.c_str());
                return 1;
            }
            if (f) fclose(f);
        }
    }
    if (route_text.empty()) route_text = g_engines[0]->name;
    if (route_image_default.empty()) route_image_default = route_text;

    signal(SIGINT, stop_all);
    signal(SIGTERM, stop_all);

    // start the engines one at a time; each must fit wholly in what the earlier ones left
    const auto cards = best_card();
    std::string load_line;
    for (auto & ep : g_engines) {
        engine & e = *ep;
        e.port = free_port();
        const auto bc = best_card();
        const int card = cards.second > 1 ? bc.first : -1;
        fprintf(stderr, "[route] starting %s (%s) on 127.0.0.1:%d%s\n", e.name.c_str(), e.spec.c_str(), e.port,
                card >= 0 ? (", card " + std::to_string(card) + " (the most free memory)").c_str() : "");
        if (&e != g_engines[0].get()) {
            const double fr = free_mib(card);
            if (fr >= 0 && fr < reserve_mib) {
                fprintf(stderr, "[route] %s not started: only %.0f MiB of GPU memory is free with the models before it loaded "
                                "(%s), below the %.0f MiB that must stay free for their requests (--route-reserve-mb). Load fewer "
                                "models on this card, use smaller files, or a second card\n", e.name.c_str(), fr, load_line.c_str(), reserve_mib);
                stop_all(1);
            }
        }
        if (e.port <= 0 || !spawn(e, self_exe, pass, card)) { fprintf(stderr, "[route] %s: could not start\n", e.name.c_str()); stop_all(1); }
        httplib::Client cli("127.0.0.1", e.port);
        cli.set_connection_timeout(1, 0);
        bool ok = false;
        for (int i = 0; i < 1800 && alive(e); i++) {   // up to 30 min: a first start reads the model and calibrates
            auto r = cli.Get("/health");
            if (r && r->status == 200 && r->body.find("\"ok\"") != std::string::npos) { ok = true; break; }
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        if (!ok) {
            fprintf(stderr, "[route] %s did not start (%s); stopping. If it did not fit beside the models already loaded, "
                            "load fewer models on this card, use smaller files, or a second card\n", e.name.c_str(),
                    alive(e) ? "no /health ok in 30 min" : ("exited with status " + std::to_string(e.exit_status.load())).c_str());
            stop_all(1);
        }
        warm_up(e, e.name == route_image_gen);   // request-time buffers now, before the next engine sizes itself
        e.up = true;
        e.vram_mib = vram_of(e.pid);
        const double fr = free_mib(card);
        if (fr >= 0 && fr < reserve_mib) {
            fprintf(stderr, "[route] %s loaded but left only %.0f MiB of GPU memory free (%s%s%s: %s), below the %.0f MiB the "
                            "loaded models need for their requests (--route-reserve-mb); stopping. Load fewer models on this card, "
                            "use smaller files, or a second card\n", e.name.c_str(), fr, load_line.c_str(), load_line.empty() ? "" : " | ",
                    e.name.c_str(), e.vram_mib >= 0 ? (std::to_string((int) e.vram_mib) + " MiB").c_str() : "memory not reported", reserve_mib);
            stop_all(1);
        }
        char buf[256];
        snprintf(buf, sizeof buf, "%s%s: %s, card %d, %s", load_line.empty() ? "" : " | ", e.name.c_str(), e.spec.c_str(),
                 card >= 0 ? card : 0, e.vram_mib >= 0 ? (std::to_string((int) e.vram_mib) + " MiB").c_str() : "GPU memory not reported");
        load_line += buf;
    }
    const double spare = free_mib(-1);
    fprintf(stderr, "[route] loaded %s%s\n", load_line.c_str(),
            spare >= 0 ? (" | " + std::to_string((int) spare) + " MiB free with all loaded (at least " + std::to_string((int) reserve_mib) +
                          " kept free, --route-reserve-mb)").c_str() : "");

    // watch the engines: one that exits is marked down and its requests get a 503
    std::thread([] {
        while (!g_stopping) {
            for (auto & e : g_engines) if (e->up && !alive(*e)) {
                e->up = false;
                fprintf(stderr, "[route] %s exited (status %d); its requests get 503 from now on\n", e->name.c_str(), e->exit_status.load());
            }
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }).detach();

    httplib::Server http;
    http.set_socket_options([](socket_t sock) {
#if defined(_WIN32)
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
    });

    http.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        json ms = json::array();
        bool all = true;
        for (auto & e : g_engines) {
            ms.push_back({ { "name", e->name }, { "status", e->up ? "ok" : "down" }, { "vram_mib", e->vram_mib } });
            all = all && e->up;
        }
        res.status = all ? 200 : 503;
        res.set_content(json{ { "status", all ? "ok" : "degraded" }, { "models", ms } }.dump(), "application/json");
    });
    http.Get("/v1/models", [](const httplib::Request &, httplib::Response & res) {
        json data = json::array();
        for (auto & e : g_engines) data.push_back({ { "id", e->name }, { "object", "model" }, { "owned_by", "alphallama" } });
        res.set_content(json{ { "object", "list" }, { "data", data } }.dump(), "application/json");
    });

    auto dispatch = [&](const httplib::Request & req, httplib::Response & res) {
        const long long id = ++g_req_id;
        const auto t0 = std::chrono::steady_clock::now();
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) body = json::object();
        std::string target, reason, plan_read;
        double router_score = -1;
        bool fallback = false;
        const std::string tag = req.get_header_value("X-Alpha-Tag");
        const std::string asked = body.is_object() && body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>() : "";
        const std::string forced = req.get_header_value("X-Alpha-Route-Force");
        if (!forced.empty()) { target = forced; reason = "forced by X-Alpha-Route-Force"; }
        else if (!asked.empty() && find(asked)) { target = asked; reason = "asked for by name"; }
        else if (!asked.empty() && asked != "m" && asked.find('/') == std::string::npos && asked.find(".gguf") == std::string::npos &&
                 !g_engines.empty() && g_engines.size() > 1) {
            std::string names;
            for (auto & e : g_engines) names += (names.empty() ? "" : ", ") + e->name;
            send_error(res, 404, "model '" + asked + "' is not loaded here; loaded: " + names, "model_not_found");
            fprintf(stderr, "[route] #%lld -> none: model '%s' is not loaded (404)\n", id, asked.c_str());
            return;
        }
        else if (req.path == "/v1/images/generations") { target = route_image_gen; reason = "image generation"; }
        else if (has_image(body)) {
            target = route_image_default; reason = "image question: default " + route_image_default;
            if (!router_url.empty()) {
                // the router (api 1): POST <router-url>
                //   {api, kind, id, loaded, busy, messages, system, text, images[{w,h,bytes,mime}], n_images}
                //   -> {"route": <loaded name> | "cascade", "score", "reason", "plan": {"read": "describe" | "ocr" | "chart"}}
                const size_t sl = router_url.find('/', router_url.find("://") + 3);
                httplib::Client rc(router_url.substr(0, sl));
                rc.set_connection_timeout(0, 200000);
                rc.set_read_timeout(0, 200000);
                json loaded = json::array(), busy = json::object();
                for (auto & en : g_engines) if (en->up) { loaded.push_back(en->name); busy[en->name] = en->busy.load(); }
                const json imgs = image_info(body);
                const json q = { { "api", 1 }, { "kind", "image_question" }, { "id", id }, { "loaded", loaded }, { "busy", busy },
                                 { "messages", body["messages"] }, { "system", system_text(body) }, { "text", user_text(body) },
                                 { "images", imgs }, { "n_images", imgs.size() } };
                auto r = rc.Post(sl == std::string::npos ? "/" : router_url.substr(sl), q.dump(), "application/json");
                json a = r && r->status == 200 ? json::parse(r->body, nullptr, false) : json();
                const std::string rt = a.is_object() && a.contains("route") && a["route"].is_string() ? a["route"].get<std::string>() : "";
                if (!r) {
                    fallback = true;
                    reason = "image question: router unavailable, default " + route_image_default;
                } else if (rt == "cascade" || (find(rt) && find(rt)->up)) {
                    target = rt;
                    if (a.contains("score") && a["score"].is_number()) router_score = a["score"].get<double>();
                    if (a.contains("plan") && a["plan"].is_object()) plan_read = a["plan"].value("read", "");
                    reason = "image question: router chose " + target + (a.contains("reason") ? " (" + a["reason"].dump() + ")" : "");
                } else {
                    fallback = true;
                    reason = "image question: router bad answer ('" + rt + "'), default " + route_image_default;
                }
            }
        }
        else { target = route_text; reason = "text only"; }

        if (target == "cascade") {
            send_error(res, 501, "the cascade route is not available yet", "not_implemented");
            fprintf(stderr, "[route] #%lld -> cascade (%s): not available yet (501)\n", id, reason.c_str());
            return;
        }
        engine * e = find(target);
        if (!e && req.path == "/v1/images/generations") {
            send_error(res, 404, "image generation is not available in this server: no image model is loaded (loaded: " +
                                 [] { std::string n; for (auto & x : g_engines) n += (n.empty() ? "" : ", ") + x->name; return n; }() + ")",
                       "model_not_found");
            fprintf(stderr, "[route] #%lld -> none: image generation, no image model loaded (404)\n", id);
            return;
        }
        if (!e) { send_error(res, 404, "route '" + target + "' is not a loaded model", "model_not_found"); return; }
        if (!e->up) {
            send_error(res, 503, "model '" + target + "' is not running (exited with status " + std::to_string(e->exit_status.load()) + ")", "model_unavailable");
            fprintf(stderr, "[route] #%lld -> %s (%s): down (503)\n", id, target.c_str(), reason.c_str());
            return;
        }
        res.set_header("X-Alpha-Route", target + "; reason=\"" + reason + "\"");
        if (!tag.empty()) res.set_header("X-Alpha-Tag", tag);
        // the labelling record (--route-log): one JSON line per request, written when the answer is complete
        json rec = { { "id", id }, { "tag", tag }, { "path", req.path }, { "arm", target }, { "reason", reason },
                     { "forced", !forced.empty() }, { "router_score", router_score }, { "fallback", fallback }, { "plan_read", plan_read } };
        httplib::Headers fwd;
        for (const char * h : { "Authorization", "Accept" }) if (req.has_header(h)) fwd.emplace(h, req.get_header_value(h));
        const bool stream = body.is_object() && body.value("stream", false);
        const std::string path = req.path;
        const int ep = e->port;
        engine * ep_e = e;
        if (stream) {
            const std::string b = req.body;
            ep_e->busy++;
            res.set_chunked_content_provider("text/event-stream", [ep, path, b, fwd, id, target, reason, t0, rec, ep_e](size_t, httplib::DataSink & sink) mutable {
                httplib::Client cli("127.0.0.1", ep);
                cli.set_read_timeout(3600, 0);
                size_t got = 0;
                auto r = cli.Post(path, fwd, b, "application/json", [&](const char * d, size_t n) { got += n; return sink.write(d, n); });
                const bool failed = !r || got == 0;
                if (failed) {   // the engine died or answered nothing: say so in the stream instead of an empty 200
                    const std::string ev = "data: " + json{ { "error", { { "message", "model '" + target + "' did not answer" },
                                                                         { "type", "upstream_error" } } } }.dump() + "\n\n";
                    sink.write(ev.data(), ev.size());
                }
                sink.done();
                ep_e->busy--;
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stderr, "[route] #%lld -> %s (%s) | stream%s | %.1f s\n", id, target.c_str(), reason.c_str(),
                        failed ? " | the engine did not answer" : "", s);
                rec["total_ms"] = s * 1000.0; rec["stream"] = true; rec["status"] = failed ? 502 : 200; rec["vram_mib"] = vram_of(ep_e->pid);
                route_log(rec);
                return true;
            });
            return;
        }
        httplib::Client cli("127.0.0.1", ep);
        cli.set_read_timeout(3600, 0);
        e->busy++;
        auto r = cli.Post(path, fwd, req.body, req.get_header_value("Content-Type").empty() ? "application/json" : req.get_header_value("Content-Type"));
        e->busy--;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!r) {
            send_error(res, 502, "model '" + target + "' did not answer", "upstream_error");
            fprintf(stderr, "[route] #%lld -> %s (%s) | the engine did not answer (502) | %.1f s\n", id, target.c_str(), reason.c_str(), s);
            rec["status"] = 502; route_log(rec);
            return;
        }
        res.status = r->status;
        res.set_content(r->body, r->get_header_value("Content-Type").empty() ? "application/json" : r->get_header_value("Content-Type"));
        fprintf(stderr, "[route] #%lld -> %s (%s) | status %d | %.1f s\n", id, target.c_str(), reason.c_str(), r->status, s);
        // per-leg numbers from the engine's own reply (llama-server style "timings" / "usage"), and the answer text
        const json ans = json::parse(r->body, nullptr, false);
        rec["status"] = r->status; rec["total_ms"] = s * 1000.0; rec["vram_mib"] = vram_of(e->pid);
        if (ans.is_object()) {
            if (ans.contains("timings")) rec["timings"] = ans["timings"];
            if (ans.contains("usage")) rec["usage"] = ans["usage"];
            if (ans.contains("choices") && ans["choices"].is_array() && !ans["choices"].empty() && ans["choices"][0].contains("message"))
                rec["text"] = ans["choices"][0]["message"];
        }
        route_log(rec);
    };
    for (const char * p : { "/v1/chat/completions", "/v1/completions", "/v1/images/generations", "/v1/embeddings", "/completion" })
        http.Post(p, dispatch);

    if (!http.bind_to_port(host, port)) {
        fprintf(stderr, "[route] ERROR: cannot listen on %s:%d -- the port is in use or the address is not available\n", host.c_str(), port);
        stop_all(1);
    }
    std::string names;
    for (auto & e : g_engines) names += (names.empty() ? "" : ", ") + e->name;
    fprintf(stderr, "[route] READY http://%s:%d/v1 -- models %s | text -> %s, image generation -> %s, image questions -> %s%s\n",
            host.c_str(), port, names.c_str(), route_text.c_str(), route_image_gen.c_str(),
            router_url.empty() ? route_image_default.c_str() : "router", router_url.empty() ? "" : (" (" + router_url + ")").c_str());
    http.listen_after_bind();
    stop_all(0);
    return 0;
}
