#!/usr/bin/env python3
"""
Multi-Backend OpenAI-Compatible LLM Server Launcher for xpu_shell (xpush).

Supports vLLM, SGLang, and llama.cpp (llama-server). Auto-detects available
NVIDIA GPUs, maps common flags across backends, and forwards any extra engine-specific
CLI arguments directly to the underlying server process.
"""

import argparse
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys


def get_gpu_count() -> int:
  """Detect the number of NVIDIA GPUs available, respecting CUDA_VISIBLE_DEVICES."""
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
  if cuda_visible is not None:
    stripped = cuda_visible.strip()
    if stripped and stripped.lower() not in ("-1", "none", "nodevfiles"):
      devices = [d.strip() for d in stripped.split(",") if d.strip()]
      if devices:
        return len(devices)

  try:
    output = subprocess.check_output(
      ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
      stderr=subprocess.DEVNULL,
      text=True,
    )
    lines = [line.strip() for line in output.strip().splitlines() if line.strip()]
    return max(1, len(lines))
  except Exception:
    return 1


def ensure_backend(backend: str, upgrade: bool = False) -> None:
  """Verify or install the requested inference backend."""
  if backend == "vllm":
    if shutil.which("vllm") is not None and not upgrade:
      return
    cmd = [sys.executable, "-m", "pip", "install", "--progress-bar", "off"]
    if upgrade:
      cmd.append("--upgrade")
    cmd.append("vllm")
    print("[xpush-serve] Installing/upgrading vLLM...", flush=True)
    subprocess.check_call(cmd)

  elif backend == "sglang":
    has_sglang = importlib.util.find_spec("sglang.launch_server") is not None
    if has_sglang and not upgrade:
      return
    cmd = [sys.executable, "-m", "pip", "install", "--progress-bar", "off"]
    if upgrade:
      cmd.append("--upgrade")
    cmd.append("sglang[all]")
    print("[xpush-serve] Installing/upgrading SGLang...", flush=True)
    subprocess.check_call(cmd)

  elif backend == "llamacpp":
    if upgrade:
      print(
        "[xpush-serve] Warning: --upgrade-backend is not supported for llamacpp.",
        file=sys.stderr,
        flush=True,
      )
    if shutil.which("llama-server") is None:
      raise RuntimeError("llama-server binary not found in PATH. Use a container image with "
                         "llama.cpp pre-installed (e.g. ghcr.io/ggml-org/llama.cpp:server-cuda) "
                         "or build llama-server before launching.")


_PY_ENGINE_SPECS = {
  "vllm": {
    "base": lambda model: ["vllm", "serve", model],
    "tp_flag": "--tensor-parallel-size",
    "mem_flag": "--gpu-memory-utilization",
    "ctx_flag": "--max-model-len",
  },
  "sglang": {
    "base": lambda model: [sys.executable, "-m", "sglang.launch_server", "--model-path", model],
    "tp_flag": "--tp-size",
    "mem_flag": "--mem-fraction-static",
    "ctx_flag": "--context-length",
  },
}


def build_py_engine_cmd(
  backend: str,
  args: argparse.Namespace,
  extra: list[str],
) -> list[str]:
  """Build CLI command for Python-based backends (vLLM, SGLang)."""
  spec = _PY_ENGINE_SPECS[backend]
  cmd = spec["base"](args.model)
  cmd.extend([
    "--host",
    args.host,
    "--port",
    str(args.port),
    spec["tp_flag"],
    str(args.tensor_parallel_size),
    spec["mem_flag"],
    str(args.gpu_memory_utilization),
    "--dtype",
    args.dtype,
  ])
  if args.served_model_name:
    cmd.extend(["--served-model-name", args.served_model_name])
  if args.max_model_len is not None:
    cmd.extend([spec["ctx_flag"], str(args.max_model_len)])
  if args.trust_remote_code:
    cmd.append("--trust-remote-code")
  if args.api_key:
    cmd.extend(["--api-key", args.api_key])
  cmd.extend(extra)
  return cmd


def build_llamacpp_cmd(args: argparse.Namespace, extra: list[str]) -> list[str]:
  """Build CLI command for llama.cpp (llama-server)."""
  cmd = [
    "llama-server",
    "--host",
    args.host,
    "--port",
    str(args.port),
    "--n-gpu-layers",
    str(args.n_gpu_layers),
  ]

  expanded_model = os.path.expanduser(args.model)
  looks_like_path = (args.model.endswith(".gguf") or args.model.startswith(("/", "./", "../", "~")))
  if os.path.exists(expanded_model):
    if os.path.isdir(expanded_model):
      raise ValueError(f"Expected a .gguf model file for llamacpp, got directory: {expanded_model}")
    cmd.extend(["--model", expanded_model])
  elif looks_like_path:
    raise FileNotFoundError(f"Local GGUF model file not found: {expanded_model}")
  else:
    cmd.extend(["--hf-repo", args.model])

  if args.served_model_name:
    cmd.extend(["--alias", args.served_model_name])
  if args.max_model_len is not None:
    cmd.extend(["--ctx-size", str(args.max_model_len)])
  if args.api_key:
    cmd.extend(["--api-key", args.api_key])
  cmd.extend(extra)
  return cmd


def _env_int(parser: argparse.ArgumentParser, name: str, default: int | None) -> int | None:
  raw = os.environ.get(name, "").strip()
  if not raw:
    return default
  try:
    return int(raw)
  except ValueError:
    parser.error(f"Environment variable {name} must be an integer, got {raw!r}")


def _env_float(parser: argparse.ArgumentParser, name: str, default: float) -> float:
  raw = os.environ.get(name, "").strip()
  if not raw:
    return default
  try:
    return float(raw)
  except ValueError:
    parser.error(f"Environment variable {name} must be a float, got {raw!r}")


def _warn_ignored_flags(args: argparse.Namespace, explicit_tp: bool, explicit_util: bool,
                        explicit_ngl: bool) -> None:
  ignored: list[str] = []
  if args.backend == "llamacpp":
    if args.dtype != "auto":
      ignored.append("--dtype")
    if args.trust_remote_code:
      ignored.append("--trust-remote-code")
    if explicit_tp:
      ignored.append("--tensor-parallel-size")
    if explicit_util:
      ignored.append("--gpu-memory-utilization")
  elif explicit_ngl:
    ignored.append("--n-gpu-layers")

  if ignored:
    print(
      f"[xpush-serve] Warning: {', '.join(ignored)} ignored for backend={args.backend}.",
      file=sys.stderr,
      flush=True,
    )


def parse_args() -> tuple[argparse.Namespace, list[str]]:
  """Parse CLI arguments with environment variable fallbacks."""
  detected_gpus = get_gpu_count()

  parser = argparse.ArgumentParser(
    prog="serve-llm",
    description="Launch an OpenAI-compatible LLM server (vLLM, SGLang, or llama.cpp).",
    epilog=("Precedence: CLI flags > Environment variables > Defaults.\n"
            "Any unrecognized flags are forwarded verbatim to the selected backend CLI."),
    formatter_class=argparse.RawDescriptionHelpFormatter,
    allow_abbrev=False,
  )

  default_backend = (os.environ.get("LLM_BACKEND") or "vllm").strip().lower()
  default_tp = _env_int(parser, "LLM_TP_SIZE", detected_gpus)
  default_max_len = _env_int(parser, "LLM_MAX_LEN", None)
  default_gpu_util = _env_float(parser, "LLM_GPU_UTIL", 0.90)
  default_ngl = _env_int(parser, "LLM_GPU_LAYERS", 999)
  default_port = _env_int(parser, "LLM_PORT", 8000)

  backend_group = parser.add_argument_group("Backend Selection")
  backend_group.add_argument(
    "-b",
    "--backend",
    default=default_backend,
    choices=["vllm", "sglang", "llamacpp"],
    help="Inference engine backend to run (env: LLM_BACKEND, default: %(default)s)",
  )
  backend_group.add_argument(
    "--upgrade-backend",
    action="store_true",
    default=os.environ.get("LLM_UPGRADE_BACKEND", "").lower() in ("1", "true", "yes"),
    help=("Upgrade Python backend package (vllm/sglang) via pip before launch "
          "(env: LLM_UPGRADE_BACKEND)"),
  )
  backend_group.add_argument(
    "--dry-run",
    action="store_true",
    help="Print the resolved backend command and exit without installing or launching",
  )

  model_group = parser.add_argument_group("Model & Engine Configuration")
  model_group.add_argument(
    "-m",
    "--model",
    default=os.environ.get("LLM_MODEL") or "Qwen/Qwen2.5-Coder-7B-Instruct",
    help=("HF model ID, local path, or HF GGUF repo[:quant] for llamacpp "
          "(env: LLM_MODEL, default: %(default)s)"),
  )
  model_group.add_argument(
    "--served-model-name",
    default=os.environ.get("LLM_SERVED_NAME") or None,
    help="Model name exposed in /v1/models (env: LLM_SERVED_NAME)",
  )
  model_group.add_argument(
    "--dtype",
    default=os.environ.get("LLM_DTYPE") or "auto",
    choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
    help="Weight/activation dtype for vllm/sglang (env: LLM_DTYPE, default: %(default)s)",
  )
  model_group.add_argument(
    "--max-model-len",
    type=int,
    default=default_max_len,
    help="Maximum context length in tokens (env: LLM_MAX_LEN)",
  )
  model_group.add_argument(
    "--trust-remote-code",
    action="store_true",
    default=os.environ.get("LLM_TRUST_REMOTE_CODE", "").lower() in ("1", "true", "yes"),
    help="Allow custom modeling code from HF Hub for vllm/sglang (env: LLM_TRUST_REMOTE_CODE)",
  )
  model_group.add_argument(
    "--cache-dir",
    default=os.environ.get("LLM_CACHE_DIR") or None,
    help=
    "Override HF_HOME cache directory (env: LLM_CACHE_DIR, default: /workspace/.cache/huggingface if writable)",
  )

  hw_group = parser.add_argument_group("Hardware & Memory")
  hw_group.add_argument(
    "--tp",
    "--tensor-parallel-size",
    dest="tensor_parallel_size",
    type=int,
    default=None,
    help=(f"Tensor parallel GPU count for vllm/sglang "
          f"(env: LLM_TP_SIZE, auto-detected: {detected_gpus})"),
  )
  hw_group.add_argument(
    "--gpu-memory-utilization",
    type=float,
    default=None,
    help=("Fraction of GPU VRAM for weights + KV cache in vllm/sglang "
          f"(env: LLM_GPU_UTIL, default: {default_gpu_util})"),
  )
  hw_group.add_argument(
    "-ngl",
    "--n-gpu-layers",
    type=int,
    default=None,
    help=("Number of layers to offload to GPU in llamacpp "
          f"(env: LLM_GPU_LAYERS, default: {default_ngl})"),
  )

  net_group = parser.add_argument_group("Network & Authentication")
  net_group.add_argument(
    "--host",
    default=os.environ.get("LLM_HOST") or "0.0.0.0",
    help="Interface to bind the HTTP server (env: LLM_HOST, default: %(default)s)",
  )
  net_group.add_argument(
    "-p",
    "--port",
    type=int,
    default=default_port,
    help="Port to bind the HTTP server (env: LLM_PORT, default: %(default)s)",
  )
  net_group.add_argument(
    "--api-key",
    default=os.environ.get("LLM_API_KEY") or None,
    help="Bearer token required for incoming OpenAI API requests (env: LLM_API_KEY)",
  )
  net_group.add_argument(
    "--extra-args",
    default=os.environ.get("LLM_EXTRA_ARGS", ""),
    help="Additional quoted string of flags passed to the backend (env: LLM_EXTRA_ARGS)",
  )

  args, unknown_args = parser.parse_known_args()

  explicit_tp = args.tensor_parallel_size is not None
  explicit_util = args.gpu_memory_utilization is not None
  explicit_ngl = args.n_gpu_layers is not None

  if not explicit_tp:
    args.tensor_parallel_size = default_tp
  if not explicit_util:
    args.gpu_memory_utilization = default_gpu_util
  if not explicit_ngl:
    args.n_gpu_layers = default_ngl

  _warn_ignored_flags(args, explicit_tp, explicit_util, explicit_ngl)

  extra = shlex.split(args.extra_args) + unknown_args
  return args, extra


def mask_cmd(cmd: list[str]) -> list[str]:
  """Mask sensitive --api-key values before logging a command."""
  masked: list[str] = []
  hide_next = False
  for token in cmd:
    if hide_next:
      masked.append("***")
      hide_next = False
    elif token == "--api-key":
      masked.append(token)
      hide_next = True
    elif token.startswith("--api-key="):
      masked.append("--api-key=***")
    else:
      masked.append(token)
  return masked


def configure_cache_dir(cache_dir: str | None) -> str | None:
  """Resolve HF_HOME so model downloads prefer persistent /workspace storage."""
  if cache_dir:
    return os.path.expanduser(cache_dir)
  if os.environ.get("HF_HOME"):
    return None
  if os.path.isdir("/workspace") and os.access("/workspace", os.W_OK):
    return "/workspace/.cache/huggingface"
  return None


def main() -> None:
  args, extra_args = parse_args()

  if args.backend in _PY_ENGINE_SPECS:
    cmd = build_py_engine_cmd(args.backend, args, extra_args)
  else:
    cmd = build_llamacpp_cmd(args, extra_args)

  resolved_hf_home = configure_cache_dir(args.cache_dir)
  safe_cmd = mask_cmd(cmd)
  if resolved_hf_home:
    print(f"[xpush-serve] HF_HOME={resolved_hf_home}", flush=True)
  print(
    f"[xpush-serve] Backend={args.backend} | Executing: {' '.join(shlex.quote(t) for t in safe_cmd)}",
    flush=True,
  )

  if args.dry_run:
    return

  ensure_backend(args.backend, upgrade=args.upgrade_backend)
  if resolved_hf_home:
    os.makedirs(resolved_hf_home, exist_ok=True)
    os.environ["HF_HOME"] = resolved_hf_home

  os.execvp(cmd[0], cmd)


if __name__ == "__main__":
  main()
