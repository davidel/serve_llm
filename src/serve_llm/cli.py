#!/usr/bin/env python3
"""
Multi-Backend OpenAI-Compatible LLM Server Launcher for xpu_shell (xpush).

Supports vLLM, SGLang, and llama.cpp (llama-server). Auto-detects available
NVIDIA GPUs, checks model weight size against GPU VRAM before downloading,
maps common flags across backends, and forwards any extra engine-specific CLI
arguments directly to the underlying server process.
"""

import argparse
import os
import shlex
import subprocess
import sys

from serve_llm.agents import AGENTS, ModelInfo, ModelSizeEstimate, ServingAgent, get_agent

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


def get_gpu_vram_bytes() -> list[int]:
  """Return total VRAM in bytes for each visible NVIDIA GPU via nvidia-smi."""
  try:
    output = subprocess.check_output(
      ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
      stderr=subprocess.DEVNULL,
      text=True,
    )
    all_vram = [int(line.strip()) * _MIB for line in output.strip().splitlines() if line.strip()]
  except Exception:
    return []

  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
  if cuda_visible is not None:
    stripped = cuda_visible.strip()
    if stripped.lower() in ("-1", "none", "nodevfiles"):
      return []
    if stripped:
      selected: list[int] = []
      for token in stripped.split(","):
        tok = token.strip()
        if tok.isdigit() and int(tok) < len(all_vram):
          selected.append(all_vram[int(tok)])
      if selected:
        return selected
  return all_vram


def get_gpu_count(gpu_vram: list[int]) -> int:
  """Detect the number of visible NVIDIA GPUs."""
  if gpu_vram:
    return len(gpu_vram)
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
  if cuda_visible is not None:
    stripped = cuda_visible.strip()
    if stripped and stripped.lower() not in ("-1", "none", "nodevfiles"):
      devices = [d.strip() for d in stripped.split(",") if d.strip()]
      if devices:
        return len(devices)
  return 1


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


def parse_args(detected_gpus: int) -> tuple[argparse.Namespace, list[str], ServingAgent]:
  """Parse CLI arguments with environment variable fallbacks."""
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
    choices=list(AGENTS.keys()),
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
    "--list-models",
    action="store_true",
    help="List available models for the selected backend and exit",
  )
  backend_group.add_argument(
    "--dry-run",
    action="store_true",
    help="Check model size, print the resolved backend command, and exit without launching",
  )
  backend_group.add_argument(
    "--skip-vram-check",
    action="store_true",
    default=os.environ.get("LLM_SKIP_VRAM_CHECK", "").lower() in ("1", "true", "yes"),
    help="Skip pre-download model weight size vs. GPU VRAM check (env: LLM_SKIP_VRAM_CHECK)",
  )

  default_model = os.environ.get("LLM_MODEL") or "Qwen/Qwen2.5-Coder-7B-Instruct"
  model_group = parser.add_argument_group("Model & Engine Configuration")
  model_group.add_argument(
    "-m",
    "--model",
    default=None,
    help=("HF model ID, local path, or HF GGUF repo[:quant] for llamacpp "
          f"(env: LLM_MODEL, default: {default_model})"),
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
    help=("Override HF_HOME cache directory "
          "(env: LLM_CACHE_DIR, default: /workspace/.cache/huggingface if writable)"),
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

  args.explicit_model = args.model
  if args.model is None:
    args.model = default_model

  explicit_tp = args.tensor_parallel_size is not None
  explicit_util = args.gpu_memory_utilization is not None
  explicit_ngl = args.n_gpu_layers is not None

  if not explicit_tp:
    args.tensor_parallel_size = default_tp
  if not explicit_util:
    args.gpu_memory_utilization = default_gpu_util
  if not explicit_ngl:
    args.n_gpu_layers = default_ngl

  agent = get_agent(args.backend)
  ignored = agent.ignored_flags(args, explicit_tp, explicit_util, explicit_ngl)
  if ignored:
    print(
      f"[xpush-serve] Warning: {', '.join(ignored)} ignored for backend={args.backend}.",
      file=sys.stderr,
      flush=True,
    )

  extra = shlex.split(args.extra_args) + unknown_args
  return args, extra, agent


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


def check_vram_fit(
  agent: ServingAgent,
  args: argparse.Namespace,
  gpu_vram: list[int],
) -> ModelSizeEstimate | None:
  """Check estimated model weight size against available GPU VRAM."""
  estimate = agent.estimate_model_size(args.model, args)
  if estimate is None:
    return None

  weight_gib = estimate.weight_bytes / _GIB
  if not gpu_vram:
    print(
      f"[xpush-serve] Estimated weights: {weight_gib:.2f} GiB "
      f"({estimate.source}: {estimate.details})",
      flush=True,
    )
    return estimate

  if agent.name == "llamacpp":
    available_bytes = sum(gpu_vram)
  else:
    tp = min(args.tensor_parallel_size, len(gpu_vram))
    available_bytes = sum(gpu_vram[:tp])

  available_gib = available_bytes / _GIB
  print(
    f"[xpush-serve] Estimated weights: {weight_gib:.2f} GiB ({estimate.source}: {estimate.details}) "
    f"| Available GPU VRAM: {available_gib:.2f} GiB",
    flush=True,
  )

  # Weights alone must leave headroom for CUDA context and minimal KV cache.
  if not args.skip_vram_check and estimate.weight_bytes > available_bytes * 0.95:
    raise RuntimeError(f"Model weights (~{weight_gib:.2f} GiB) exceed available GPU VRAM "
                       f"({available_gib:.2f} GiB). Aborting before download "
                       f"(pass --skip-vram-check to override).")
  return estimate


def print_models(agent: ServingAgent, models: list[ModelInfo]) -> None:
  """Print available models in a readable table."""
  if not models:
    print(f"[xpush-serve] No models found for backend={agent.name}.")
    return

  print(f"[xpush-serve] Available models for backend={agent.name}:")
  for info in models:
    size_str = f"{info.size_bytes / _GIB:6.2f} GiB" if info.size_bytes is not None else "    ? GiB"
    print(f"  {size_str}  {info.name}  ({info.location})")


def print_endpoint_info(args: argparse.Namespace) -> None:
  """Print OpenAI-compatible endpoint connection details for the server."""
  model_id = args.served_model_name or args.model
  auth_mode = "bearer token (--api-key)" if args.api_key else "none"
  is_wildcard = args.host in ("0.0.0.0", "::", "")
  connect_host = "127.0.0.1" if is_wildcard else args.host
  base_url = f"http://{connect_host}:{args.port}/v1"

  print(
    f"[xpush-serve] OpenAI API: {base_url} (bind: {args.host}:{args.port}) "
    f"| model: {model_id} | auth: {auth_mode}",
    flush=True,
  )

  if is_wildcard:
    public_ip = os.environ.get("RUNPOD_PUBLIC_IP")
    mapped_port = os.environ.get(f"RUNPOD_TCP_PORT_{args.port}")
    pod_id = os.environ.get("RUNPOD_POD_ID")
    if public_ip and mapped_port:
      print(f"[xpush-serve] Public URL: http://{public_ip}:{mapped_port}/v1", flush=True)
    elif pod_id:
      print(
        f"[xpush-serve] RunPod HTTP proxy (if --ports {args.port}/http): "
        f"https://{pod_id}-{args.port}.proxy.runpod.net/v1",
        flush=True,
      )
    print(
      f"[xpush-serve] SSH tunnel: ssh -L {args.port}:127.0.0.1:{args.port} "
      "<user>@<vm-host> -p <ssh-port>",
      flush=True,
    )


def main() -> None:
  gpu_vram = get_gpu_vram_bytes()
  detected_gpus = get_gpu_count(gpu_vram)
  args, extra_args, agent = parse_args(detected_gpus)

  if args.list_models:
    print_models(agent, agent.list_models(model=args.explicit_model))
    return

  cmd = agent.build_command(args, extra_args)

  try:
    check_vram_fit(agent, args, gpu_vram)
  except RuntimeError as exc:
    print(f"[xpush-serve] Error: {exc}", file=sys.stderr, flush=True)
    sys.exit(1)

  resolved_hf_home = configure_cache_dir(args.cache_dir)
  safe_cmd = mask_cmd(cmd)
  if resolved_hf_home:
    print(f"[xpush-serve] HF_HOME={resolved_hf_home}", flush=True)
  print_endpoint_info(args)
  print(
    f"[xpush-serve] Backend={args.backend} | Executing: {' '.join(shlex.quote(t) for t in safe_cmd)}",
    flush=True,
  )

  if args.dry_run:
    return

  agent.ensure(upgrade=args.upgrade_backend)
  if resolved_hf_home:
    os.makedirs(resolved_hf_home, exist_ok=True)
    os.environ["HF_HOME"] = resolved_hf_home

  os.execvp(cmd[0], cmd)


if __name__ == "__main__":
  main()
