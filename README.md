# AlphaLlama

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/AlphaChat-dotcom/alphallama)](https://github.com/AlphaChat-dotcom/alphallama/releases/latest)
[![InferArena](https://img.shields.io/badge/benchmarks-InferArena-orange)](https://alphachat.com/inferarena)

**Run large Mixture-of-Experts models on the GPU you already have.** AlphaLlama serves models several times larger
than your VRAM at interactive speed: the hot experts stay on the GPU, the rest stream from system RAM and disk or
run on the CPU in parallel.

- **One command:** `alphallama-serve -m model.gguf` measures your machine and picks the configuration measured
  best for your GPU class, behind an OpenAI-compatible API.
- **Exact when you need it:** on validated models, `--decode-mode exact` gives multi-token-prediction output
  identical to plain decoding (the default favours speed; Flash-Next: `--decode-mode plain`).

## Get it

Current release: **2.0.14** (2026-12-11), [release notes](https://github.com/AlphaChat-dotcom/alphallama/releases/tag/v2.0.14).
Download the package for your machine from the [latest release](https://github.com/AlphaChat-dotcom/alphallama/releases/latest):

| Package | For |
|---|---|
| `alphallama-v2-linux-x64-cuda12.tar.zst` | Linux x86-64, NVIDIA RTX 20 to 50 series (CUDA 12.8 runtime included; includes the AlphaInfer engine) |
| `alphallama-v2-win-x64-cuda12.zip` | Windows x64, NVIDIA RTX 20 / 30 / 40 series, driver 551+ |
| `alphallama-v2-win-x64-cuda13.zip` | Windows x64, NVIDIA including RTX 50 series, driver 580+ |
| `alphallama-v2-win-x64-vulkan.zip` | Windows x64, any Vulkan GPU |
| `alphallama-v2-win-x64-cpu.zip` | Windows x64, CPU only (AVX2) |
| `alphallama-v2-win-arm64-cpu.zip` | Windows on ARM (Snapdragon X), CPU |
| `alphallama-v2-macos-arm64.tar.gz` | macOS 12+, Apple Silicon (Metal) |
| `alphallama-v2-macos-x64.tar.gz` | macOS 12+, Intel (CPU) |

Each package has a `.sha256` file next to it. Check it, unpack, and start the server from the unpacked folder:

```sh
# Linux
sha256sum -c alphallama-v2-linux-x64-cuda12.tar.zst.sha256
tar --zstd -xf alphallama-v2-linux-x64-cuda12.tar.zst

# macOS (the packages are ad-hoc signed)
shasum -a 256 -c alphallama-v2-macos-arm64.tar.gz.sha256
tar -xzf alphallama-v2-macos-arm64.tar.gz
xattr -dr com.apple.quarantine <unpacked folder>
```

On Windows, compare `Get-FileHash <file>.zip -Algorithm SHA256` with the `.sha256` file, then unzip. The Windows
binaries are not code-signed yet; Smart App Control and some antivirus products block or quarantine them on first run.

Then, from the unpacked folder:

```sh
alphallama-serve -m model.gguf --port 8080
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

Models checked for 2.0.14, on an RTX 3090 with the Linux package: Ternary Bonsai 2.5 27B (Q2_0 and PTQ1_0),
Qwen3.6-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini and Qwen2.5-7B. Qwen4-35B-A3B is not supported yet. Known
issues are listed in the release notes.

## Speed

This README carries no speed comparison yet. We publish one only when it is measured on the same card, with the
same model file and prompts, against both llama.cpp and the leading MoE engines, with the versions named. No
2.0.14 result meets that yet. Speed depends strongly on the model, the card and the workload; to measure your own
setup, see [Tuning](#tuning).

## What's inside

AlphaLlama is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp).
It keeps the llama.cpp model format (GGUF), tools and C API, and adds:

- **Expert offload for MoE models.** VRAM, pinned system RAM and the model file on disk act as one expert store.
  Hot experts stay on the GPU and are read in place; the rest are streamed in or computed on the CPU in parallel
  with the GPU, so a model several times larger than VRAM still decodes at interactive speed.
- **Multi-token prediction (MTP) decoding** for models that ship an MTP head (for example Qwen3.5 / Qwen3.6 MTP
  GGUFs): fast by default, and on validated AlphaInfer models `--decode-mode exact` gives greedy output identical
  to plain decoding; plus prompt-lookup drafting for repetitive text.
- **`alphallama-serve`**, an OpenAI-compatible HTTP server that picks a configuration for the model and GPU
  automatically (`alphallama-serve -m model.gguf` is enough), with optional multi-user batching.
- **Retrieval over large local corpora** in the `alphallama` server: a BM25 keyword index (in memory or
  memory-mapped), optional dense rescoring, and query-time context assembly.
- Extra quantization types (including the ik_llama.cpp types) and CUDA kernels for MoE decode.
- **AlphaInfer** ([alphainfer/](alphainfer)), a second CUDA engine with hand-written forward passes and captured
  decode rounds for selected model families (Qwen3.5 / Qwen3.6 / Qwen3.8), usable on its own or as a backend of
  `alphallama-serve`.

All MoE optimizations are generic: they use the model's metadata (expert count, experts per token, tensor shapes)
and are not tied to one model family.

## Build

Requirements: CMake 3.18+, a C++17 compiler, and for GPU support the CUDA toolkit (12.x).

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Binaries are written to `build/bin/`. Set `-DCMAKE_CUDA_ARCHITECTURES=86` (or your GPU's compute capability) to
shorten the build. CPU-only builds work without `-DGGML_CUDA=ON`. See [docs/build.md](docs/build.md) for other
backends and platforms; everything that builds in llama.cpp builds here.

Optional components:

| CMake option | Default | What it adds |
|---|---|---|
| `ALPHA_FLASHINFER` | ON if `vendor/flashinfer` exists | FlashInfer batched attention and the Marlin INT4 path in `alphallama-serve`. Clone [FlashInfer](https://github.com/flashinfer-ai/flashinfer) into `vendor/flashinfer` to enable it. |
| `ALPHA_ALPHAINFER` | OFF | The AlphaInfer engine and its `alphallama-serve` backend (CUDA only). See [alphainfer/README.md](alphainfer/README.md). |
| `ALPHA_DENSE_L0` | OFF | Dense (embedding) retrieval backend for the `alphallama` server. |
| `ALPHA_DELTANET` | OFF | DeltaNet corpus pre-scan and state save/load (experimental). |

## Quick start

```sh
# OpenAI-compatible server; picks offload, batch sizes and decoding mode for the model and GPU
build/bin/alphallama-serve -m Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf --port 8080

curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'

# Several concurrent users
build/bin/alphallama-serve -m model.gguf -np 4

# Interactive chat in the terminal
build/bin/alphachat -m model.gguf
```

`alphallama-serve` with no `-m` prints its options. The standard llama.cpp tools are built too (`llama-cli`,
`llama-bench`, `llama-quantize`, `llama-perplexity`, ...); the llama.cpp server is built as `alphallama`.

On Windows, some antivirus products suspend a freshly built, unsigned server binary after a few requests: the
process stops responding with no error. If `alphallama-serve` or `alphallama` freezes this way, add `build\bin`
to the antivirus exclusions.

## Tuning

Defaults are chosen automatically and should be a good starting point. Advanced settings are exposed as
`ALPHA_*` environment variables; each one is documented where it is read in the source. `alphallama-serve`
prints the settings it chose at startup. Speed depends strongly on the workload, so when comparing settings,
measure decode speed and end-to-end time separately and use the same prompts.

## Relationship to llama.cpp

AlphaLlama tracks llama.cpp and keeps its file formats and public API. Files that come from llama.cpp remain under
the MIT License; see [NOTICE](NOTICE). Documentation in [docs/](docs) is llama.cpp's and applies here unless noted.

## License

Apache License 2.0, see [LICENSE](LICENSE). Files that come from llama.cpp / ggml keep the MIT License, including
our changes to them, so fixes there can go back upstream. Third-party code and licenses are listed in
[NOTICE](NOTICE) and [licenses/](licenses).
