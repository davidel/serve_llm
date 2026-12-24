# serve-llm

<p align="center">
  <img src="https://raw.githubusercontent.com/davidel/serve_llm/main/assets/LOGO.png" alt="serve_llm" width="600">
</p>

[![CI](https://github.com/davidel/serve_llm/actions/workflows/ci.yml/badge.svg)](https://github.com/davidel/serve_llm/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/badge/pypi-v0.1.2-blue.svg)](https://pypi.org/project/py_serve_llm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A lightweight, zero-dependency Python launcher for OpenAI-compatible LLM servers across **vLLM**, **SGLang**, and **llama.cpp** (`llama-server`). Works standalone on any Linux GPU host, and pairs seamlessly with [`xpu_shell`](https://github.com/davidel/xpu_shell) (`xpush`).

## Features

- **Unified CLI & Env Config**: Map common flags (`--model`, `--port`, `--max-model-len`, `--api-key`, etc.) across `vllm`, `sglang`, and `llamacpp`.
- **Pre-Download VRAM Check**: Queries HF metadata / local files and `nvidia-smi` to estimate weight size and abort before downloading if weights exceed available GPU VRAM.
- **Model Discovery (`--list-models`)**: Lists locally cached HF models (`vllm`/`sglang`) or available GGUF quantizations and local `.gguf` files (`llamacpp`).
- **GPU Auto-Detection**: Detects available NVIDIA GPUs via `CUDA_VISIBLE_DEVICES` and `nvidia-smi` to set tensor parallelism automatically.
- **Pass-Through Arguments**: Any unrecognized flags (or `--extra-args`) are forwarded verbatim to the underlying backend server.
- **Signal-Clean Execution**: Replaces the launcher process via `os.execvp` so `SIGTERM` (e.g., from `systemd`, `docker stop`, or [`xpu_shell`](https://github.com/davidel/xpu_shell)'s `xpush kill`) reaches the server directly.
- **Cloud-Pod & [`xpu_shell`](https://github.com/davidel/xpu_shell) Friendly**: Automatically defaults `HF_HOME` to `/workspace/.cache/huggingface` when `/workspace` is writable, and honors `HF_ENDPOINT` (e.g., for `xpush proxy`).

## Installation

From PyPI:

```bash
pip install py_serve_llm
```

From source:

```bash
pip install .
# Or editable:
pip install -e .
```

## Usage

```bash
# Launch vLLM (default backend)
serve-llm -m Qwen/Qwen2.5-Coder-7B-Instruct

# Launch SGLang with custom context length and extra engine flags
serve-llm -b sglang -m meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192 --enable-prefix-caching

# Launch llama.cpp with a Hugging Face GGUF repo[:quant] or local .gguf file
serve-llm -b llamacpp -m bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M

# Preview the resolved backend command and weight size estimate without launching
serve-llm --dry-run -b vllm -m Qwen/Qwen2.5-Coder-7B-Instruct

# List locally cached models (vllm/sglang) or available GGUF quantizations (llamacpp)
serve-llm --list-models -b vllm
serve-llm --list-models -b llamacpp -m Qwen/Qwen2.5-Coder-7B-Instruct-GGUF
```

### Using with [`xpu_shell`](https://github.com/davidel/xpu_shell) (`xpush`)

```bash
# Create an instance exposing port 8000 (RunPod) and install py_serve_llm
xpush create --ports 22/tcp,8000/http --pip-packages py_serve_llm

# Optional: keep HF tokens local via xpush auth-injecting proxy
xpush proxy start

# Launch the server in the background and stream logs
xpush run -d serve-llm -m Qwen/Qwen2.5-Coder-7B-Instruct --api-key my-secret
xpush logs -f
```

## Options & Environment Variables

Precedence: **CLI flags > Environment variables > Defaults**.

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `-b`, `--backend` | `LLM_BACKEND` | `vllm` | Backend (`vllm`, `sglang`, `llamacpp`) |
| `--upgrade-backend` | `LLM_UPGRADE_BACKEND` | `false` | Upgrade `vllm`/`sglang` via `pip` before launch |
| `--list-models` | — | `false` | List available models for the selected backend and exit |
| `--dry-run` | — | `false` | Check model size, print resolved command, and exit |
| `--skip-vram-check` | `LLM_SKIP_VRAM_CHECK` | `false` | Skip pre-download weight size vs. GPU VRAM check |
| `-m`, `--model` | `LLM_MODEL` | `Qwen/Qwen2.5-Coder-7B-Instruct` | HF model ID, local path, or HF GGUF `repo[:quant]` |
| `--served-model-name` | `LLM_SERVED_NAME` | *None* | Model name exposed in `/v1/models` |
| `--dtype` | `LLM_DTYPE` | `auto` | Weight/activation dtype (`vllm`/`sglang`) |
| `--max-model-len` | `LLM_MAX_LEN` | *None* | Maximum context length in tokens |
| `--trust-remote-code` | `LLM_TRUST_REMOTE_CODE` | `false` | Allow custom HF modeling code (`vllm`/`sglang`) |
| `--cache-dir` | `LLM_CACHE_DIR` | `/workspace/.cache/huggingface` (if writable) | Override `HF_HOME` |
| `--tp`, `--tensor-parallel-size` | `LLM_TP_SIZE` | Auto-detected | Tensor parallel GPU count (`vllm`/`sglang`) |
| `--gpu-memory-utilization` | `LLM_GPU_UTIL` | `0.90` | GPU VRAM fraction (`vllm`/`sglang`) |
| `-ngl`, `--n-gpu-layers` | `LLM_GPU_LAYERS` | `999` | GPU layers to offload (`llamacpp`) |
| `--cuda-env` | `LLM_CUDA_ENV` | `auto` | CUDA toolkit resolution (`auto`, `pip`, `off`, version like `12.4`, or path) |
| `--host` | `LLM_HOST` | `0.0.0.0` | HTTP bind interface |
| `-p`, `--port` | `LLM_PORT` | `8000` | HTTP bind port |
| `--api-key` | `LLM_API_KEY` | *None* | Bearer token for OpenAI API requests |
| `--extra-args` | `LLM_EXTRA_ARGS` | `""` | Additional quoted flags forwarded to backend |

## License

MIT License — see [LICENSE](LICENSE).
