"""Serving agent abstraction and model size estimation for LLM backends."""

import argparse
import contextlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass

from serve_llm.cuda_env import ensure_cxx_compiler, prepend_env_path, resolve_cuda_env
from serve_llm.py_env import (
  ensure_managed_venv,
  is_isolated_python_env,
  managed_venv_dir,
  venv_bin_dir,
  venv_python,
)


@dataclass(frozen=True)
class ModelSizeEstimate:
  """Estimated weight size for a model before downloading."""

  weight_bytes: int
  source: str
  details: str


@dataclass(frozen=True)
class ModelInfo:
  """Metadata for an available local or remote model."""

  name: str
  size_bytes: int | None
  location: str


def _hf_endpoint() -> str:
  return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def _hf_headers() -> dict[str, str]:
  headers = {"Accept": "application/json", "User-Agent": "serve-llm/0.1"}
  token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
  if token:
    headers["Authorization"] = f"Bearer {token.strip()}"
  return headers


def fetch_hf_repo_files(repo_id: str, timeout: float = 10.0) -> list[tuple[str, int]] | None:
  """Query Hugging Face model API for (filename, size_bytes) pairs without downloading weights."""
  encoded_repo = urllib.parse.quote(repo_id, safe="/")
  url = f"{_hf_endpoint()}/api/models/{encoded_repo}?blobs=true"
  req = urllib.request.Request(url, headers=_hf_headers())
  try:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
      data = json.loads(resp.read().decode("utf-8"))
  except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
    return None

  files: list[tuple[str, int]] = []
  for sibling in data.get("siblings", []):
    name = sibling.get("rfilename")
    size = sibling.get("size")
    if name and isinstance(size, int) and size > 0:
      files.append((name, size))
  return files


def _sum_local_dir_weights(directory: str) -> ModelSizeEstimate | None:
  """Sum weight files inside a local model directory."""
  safetensors: list[int] = []
  bins: list[int] = []
  for root, _, filenames in os.walk(directory):
    for fname in filenames:
      fpath = os.path.join(root, fname)
      if fname.endswith(".safetensors"):
        safetensors.append(os.path.getsize(fpath))
      elif fname.endswith(".bin") and "training_args" not in fname:
        bins.append(os.path.getsize(fpath))

  if safetensors:
    return ModelSizeEstimate(
      weight_bytes=sum(safetensors),
      source="local-dir",
      details=f"{len(safetensors)} safetensors file(s)",
    )
  if bins:
    return ModelSizeEstimate(
      weight_bytes=sum(bins),
      source="local-dir",
      details=f"{len(bins)} bin file(s)",
    )
  return None


def estimate_hf_weights(model: str) -> ModelSizeEstimate | None:
  """Estimate weight size for a local directory or Hugging Face transformers repo."""
  expanded = os.path.expanduser(model)
  if os.path.isdir(expanded):
    return _sum_local_dir_weights(expanded)

  files = fetch_hf_repo_files(model)
  if not files:
    return None

  safetensors = [(n, s) for n, s in files if n.endswith(".safetensors")]
  if safetensors:
    return ModelSizeEstimate(
      weight_bytes=sum(s for _, s in safetensors),
      source="hf-api",
      details=f"{len(safetensors)} safetensors file(s)",
    )

  bins = [(n, s) for n, s in files if n.endswith(".bin") and "training_args" not in n]
  if bins:
    return ModelSizeEstimate(
      weight_bytes=sum(s for _, s in bins),
      source="hf-api",
      details=f"{len(bins)} bin file(s)",
    )
  return None


def resolve_llamacpp_model_path(model: str) -> tuple[str, bool]:
  """Return (resolved_model_or_repo, is_local_file) or raise on invalid local path."""
  expanded = os.path.expanduser(model)
  looks_like_path = model.endswith(".gguf") or model.startswith(("/", "./", "../", "~"))
  if os.path.exists(expanded):
    if os.path.isdir(expanded):
      raise ValueError(f"Expected a .gguf model file for llamacpp, got directory: {expanded}")
    return expanded, True
  if looks_like_path:
    raise FileNotFoundError(f"Local GGUF model file not found: {expanded}")
  return model, False


def estimate_gguf_weights(model: str) -> ModelSizeEstimate | None:
  """Estimate weight size for a local .gguf file or HF GGUF repo[:quant] spec."""
  resolved, is_local = resolve_llamacpp_model_path(model)
  if is_local:
    return ModelSizeEstimate(
      weight_bytes=os.path.getsize(resolved),
      source="local-file",
      details=os.path.basename(resolved),
    )

  if ":" in resolved:
    repo_id, quant = resolved.rsplit(":", 1)
  else:
    repo_id, quant = resolved, ""

  files = fetch_hf_repo_files(repo_id)
  if not files:
    return None

  ggufs = [(n, s) for n, s in files if n.lower().endswith(".gguf")]
  if not ggufs:
    return None

  if quant:
    q_lower = quant.lower()
    matched = [(n, s) for n, s in ggufs if q_lower in n.lower()]
    if matched:
      return ModelSizeEstimate(
        weight_bytes=sum(s for _, s in matched),
        source="hf-api",
        details=f"{len(matched)} gguf file(s) matching '{quant}'",
      )
    return None

  if len(ggufs) == 1:
    return ModelSizeEstimate(
      weight_bytes=ggufs[0][1],
      source="hf-api",
      details=ggufs[0][0],
    )

  # Without a :quant selector, pick the smallest gguf or report multi-quant uncertainty
  smallest_name, smallest_size = min(ggufs, key=lambda item: item[1])
  return ModelSizeEstimate(
    weight_bytes=smallest_size,
    source="hf-api",
    details=f"smallest of {len(ggufs)} ggufs ({smallest_name})",
  )


def _hf_hub_cache_dirs() -> list[str]:
  """Return candidate Hugging Face Hub cache directories in priority order."""
  candidates: list[str] = []
  if os.environ.get("HF_HUB_CACHE"):
    candidates.append(os.path.expanduser(os.environ["HF_HUB_CACHE"]))
  if os.environ.get("HF_HOME"):
    candidates.append(os.path.join(os.path.expanduser(os.environ["HF_HOME"]), "hub"))
  if os.path.isdir("/workspace/.cache/huggingface/hub"):
    candidates.append("/workspace/.cache/huggingface/hub")
  candidates.append(os.path.expanduser("~/.cache/huggingface/hub"))

  seen: set[str] = set()
  unique: list[str] = []
  for path in candidates:
    real = os.path.realpath(path)
    if real not in seen and os.path.isdir(path):
      seen.add(real)
      unique.append(path)
  return unique


def _dir_size_bytes(directory: str) -> int:
  """Sum regular file sizes in a directory tree."""
  total = 0
  for root, _, filenames in os.walk(directory):
    for fname in filenames:
      fpath = os.path.join(root, fname)
      if not os.path.islink(fpath):
        with contextlib.suppress(OSError):
          total += os.path.getsize(fpath)
  return total


def list_hf_cached_models(filter_query: str | None = None) -> list[ModelInfo]:
  """Scan Hugging Face Hub cache directories for locally cached models."""
  models: dict[str, ModelInfo] = {}
  query_lower = filter_query.lower() if filter_query else None

  for hub_dir in _hf_hub_cache_dirs():
    try:
      entries = sorted(os.listdir(hub_dir))
    except OSError:
      continue
    for entry in entries:
      if not entry.startswith("models--"):
        continue
      repo_id = entry[len("models--"):].replace("--", "/")
      if query_lower and query_lower not in repo_id.lower():
        continue
      if repo_id in models:
        continue
      model_dir = os.path.join(hub_dir, entry)
      blobs_dir = os.path.join(model_dir, "blobs")
      size_target = blobs_dir if os.path.isdir(blobs_dir) else model_dir
      models[repo_id] = ModelInfo(
        name=repo_id,
        size_bytes=_dir_size_bytes(size_target),
        location=model_dir,
      )
  return list(models.values())


def list_llamacpp_models(model: str | None = None) -> list[ModelInfo]:
  """List available GGUF models from HF repo (if given) and local caches."""
  results: list[ModelInfo] = []

  if model and not model.startswith(("/", "./", "../", "~")):
    repo_id = model.rsplit(":", 1)[0] if ":" in model else model
    files = fetch_hf_repo_files(repo_id)
    if files:
      ggufs = [(n, s) for n, s in files if n.lower().endswith(".gguf")]
      for fname, size in sorted(ggufs):
        results.append(ModelInfo(name=f"{repo_id}:{fname}", size_bytes=size, location="hf-api"))

  search_dirs: list[str] = []
  if os.environ.get("LLAMA_CACHE"):
    search_dirs.append(os.path.expanduser(os.environ["LLAMA_CACHE"]))
  search_dirs.append(os.path.expanduser("~/.cache/llama.cpp"))
  search_dirs.extend(_hf_hub_cache_dirs())

  seen_paths: set[str] = set()
  query_lower = model.lower() if model else None
  for base_dir in search_dirs:
    if not os.path.isdir(base_dir):
      continue
    for root, _, filenames in os.walk(base_dir):
      for fname in sorted(filenames):
        if not fname.lower().endswith(".gguf"):
          continue
        fpath = os.path.join(root, fname)
        real = os.path.realpath(fpath)
        if real in seen_paths:
          continue
        seen_paths.add(real)
        if query_lower and query_lower not in fname.lower() and query_lower not in real.lower():
          continue
        try:
          size = os.path.getsize(real)
        except OSError:
          size = None
        results.append(ModelInfo(name=fname, size_bytes=size, location=fpath))
  return results


class ServingAgent(ABC):
  """Abstract interface for an LLM inference server backend."""

  name: str

  @abstractmethod
  def ensure(self, upgrade: bool = False) -> None:
    """Verify or install the backend."""

  def prepare_env(self, args: argparse.Namespace) -> dict[str, str]:
    """Return environment variable updates required before launching the backend."""
    return {}

  @abstractmethod
  def build_command(self, args: argparse.Namespace, extra: list[str]) -> list[str]:
    """Build the CLI command list to launch the server."""

  @abstractmethod
  def estimate_model_size(
    self,
    model: str,
    args: argparse.Namespace,
  ) -> ModelSizeEstimate | None:
    """Query or estimate model weight size in bytes before downloading."""

  @abstractmethod
  def list_models(self, model: str | None = None) -> list[ModelInfo]:
    """List available models for this backend (cached locally or remote)."""

  def ignored_flags(
    self,
    args: argparse.Namespace,
    explicit_tp: bool,
    explicit_util: bool,
    explicit_ngl: bool,
  ) -> list[str]:
    """Return CLI flag names ignored by this backend."""
    return []


class PyEngineAgent(ServingAgent):
  """Shared base for Python-based OpenAI-compatible engines (vLLM, SGLang)."""

  pip_package: str
  tp_flag: str
  mem_flag: str
  ctx_flag: str

  def __init__(self) -> None:
    self._active_venv_dir: str | None = None

  @abstractmethod
  def _base_cmd(self, model: str) -> list[str]:
    """Return the base command tokens for this engine."""

  @abstractmethod
  def _is_installed(self) -> bool:
    """Return True if the engine is already available in the active Python env."""

  def _is_installed_in_venv(self, venv_dir: str) -> bool:
    """Return True if the engine is already available in the given managed venv."""
    return False

  def _target_venv_dir(self, upgrade: bool = False) -> str | None:
    """Return the managed venv path to use, or None when using the active env."""
    if is_isolated_python_env():
      return None
    if self._is_installed() and not upgrade:
      return None
    return managed_venv_dir()

  def ensure(self, upgrade: bool = False) -> None:
    venv_dir = self._target_venv_dir(upgrade=upgrade)
    self._active_venv_dir = venv_dir

    if venv_dir is None:
      if self._is_installed() and not upgrade:
        return
      target_py = sys.executable
    else:
      if self._is_installed_in_venv(venv_dir) and not upgrade:
        return
      ensure_managed_venv(venv_dir)
      target_py = venv_python(venv_dir)

    cmd = [target_py, "-m", "pip", "install", "--progress-bar", "off"]
    if upgrade:
      cmd.append("--upgrade")
    cmd.append(self.pip_package)
    logging.info("Installing/upgrading %s...", self.name)
    subprocess.check_call(cmd)

  def prepare_env(self, args: argparse.Namespace) -> dict[str, str]:
    target_py = venv_python(self._active_venv_dir) if self._active_venv_dir else None
    cuda_spec = getattr(args, "cuda_env", "auto")
    result = resolve_cuda_env(cuda_spec, python_exe=target_py)
    if result.source == "unavailable" and not shutil.which("nvcc"):
      logging.warning(
        "No valid CUDA toolkit (nvcc + headers + libcudart) found; "
        "if JIT compilation fails, install nvidia-cuda-nvcc or pass --cuda-env <PATH>."
      )
    elif result.cuda_home and result.env_updates:
      logging.info(
        "CUDA_HOME=%s (source=%s%s)",
        result.cuda_home,
        result.source,
        f", version={result.version}" if result.version else "",
      )

    updates = dict(result.env_updates)
    if self._active_venv_dir:
      base_path = updates.get("PATH") or os.environ.get("PATH")
      updates["PATH"] = prepend_env_path(base_path, venv_bin_dir(self._active_venv_dir))
    updates.update(ensure_cxx_compiler(auto_install=True))
    return updates

  def build_command(self, args: argparse.Namespace, extra: list[str]) -> list[str]:
    if self._active_venv_dir is None:
      self._active_venv_dir = self._target_venv_dir(
        upgrade=bool(getattr(args, "upgrade_backend", False))
      )
    cmd = self._base_cmd(args.model)
    cmd.extend([
      "--host",
      args.host,
      "--port",
      str(args.port),
      self.tp_flag,
      str(args.tensor_parallel_size),
      self.mem_flag,
      str(args.gpu_memory_utilization),
      "--dtype",
      args.dtype,
    ])
    if args.served_model_name:
      cmd.extend(["--served-model-name", args.served_model_name])
    if args.max_model_len is not None:
      cmd.extend([self.ctx_flag, str(args.max_model_len)])
    if args.trust_remote_code:
      cmd.append("--trust-remote-code")
    if args.api_key:
      cmd.extend(["--api-key", args.api_key])
    cmd.extend(extra)
    return cmd

  def estimate_model_size(
    self,
    model: str,
    args: argparse.Namespace,
  ) -> ModelSizeEstimate | None:
    return estimate_hf_weights(model)

  def list_models(self, model: str | None = None) -> list[ModelInfo]:
    return list_hf_cached_models(filter_query=model)

  def ignored_flags(
    self,
    args: argparse.Namespace,
    explicit_tp: bool,
    explicit_util: bool,
    explicit_ngl: bool,
  ) -> list[str]:
    return ["--n-gpu-layers"] if explicit_ngl else []


class VLLMAgent(PyEngineAgent):
  """Serving agent for vLLM."""

  name = "vllm"
  pip_package = "vllm"
  tp_flag = "--tensor-parallel-size"
  mem_flag = "--gpu-memory-utilization"
  ctx_flag = "--max-model-len"

  def _is_installed(self) -> bool:
    return shutil.which("vllm") is not None

  def _is_installed_in_venv(self, venv_dir: str) -> bool:
    return shutil.which("vllm", path=venv_bin_dir(venv_dir)) is not None

  def _base_cmd(self, model: str) -> list[str]:
    return ["vllm", "serve", model]


class SGLangAgent(PyEngineAgent):
  """Serving agent for SGLang."""

  name = "sglang"
  pip_package = "sglang[all]"
  tp_flag = "--tp-size"
  mem_flag = "--mem-fraction-static"
  ctx_flag = "--context-length"

  def _is_installed(self) -> bool:
    try:
      return importlib.util.find_spec("sglang.launch_server") is not None
    except ModuleNotFoundError:
      return False

  def _is_installed_in_venv(self, venv_dir: str) -> bool:
    py = venv_python(venv_dir)
    if not os.path.isfile(py):
      return False
    res = subprocess.run(
      [
        py,
        "-c",
        (
          "import importlib.util, sys\n"
          "try:\n"
          "  ok = importlib.util.find_spec('sglang.launch_server') is not None\n"
          "except ModuleNotFoundError:\n"
          "  ok = False\n"
          "sys.exit(0 if ok else 1)"
        ),
      ],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0

  def _base_cmd(self, model: str) -> list[str]:
    py = venv_python(self._active_venv_dir) if self._active_venv_dir else sys.executable
    return [py, "-m", "sglang.launch_server", "--model-path", model]


class LlamaCppAgent(ServingAgent):
  """Serving agent for llama.cpp (llama-server)."""

  name = "llamacpp"

  def ensure(self, upgrade: bool = False) -> None:
    if upgrade:
      logging.warning("--upgrade-backend is not supported for llamacpp.")
    if shutil.which("llama-server") is None:
      raise RuntimeError("llama-server binary not found in PATH. Use a container image with "
                         "llama.cpp pre-installed (e.g. ghcr.io/ggml-org/llama.cpp:server-cuda) "
                         "or build llama-server before launching.")

  def build_command(self, args: argparse.Namespace, extra: list[str]) -> list[str]:
    cmd = [
      "llama-server",
      "--host",
      args.host,
      "--port",
      str(args.port),
      "--n-gpu-layers",
      str(args.n_gpu_layers),
    ]
    resolved, is_local = resolve_llamacpp_model_path(args.model)
    cmd.extend(["--model" if is_local else "--hf-repo", resolved])

    if args.served_model_name:
      cmd.extend(["--alias", args.served_model_name])
    if args.max_model_len is not None:
      cmd.extend(["--ctx-size", str(args.max_model_len)])
    if args.api_key:
      cmd.extend(["--api-key", args.api_key])
    cmd.extend(extra)
    return cmd

  def estimate_model_size(
    self,
    model: str,
    args: argparse.Namespace,
  ) -> ModelSizeEstimate | None:
    return estimate_gguf_weights(model)

  def list_models(self, model: str | None = None) -> list[ModelInfo]:
    return list_llamacpp_models(model=model)

  def ignored_flags(
    self,
    args: argparse.Namespace,
    explicit_tp: bool,
    explicit_util: bool,
    explicit_ngl: bool,
  ) -> list[str]:
    ignored: list[str] = []
    if args.dtype != "auto":
      ignored.append("--dtype")
    if args.trust_remote_code:
      ignored.append("--trust-remote-code")
    if explicit_tp:
      ignored.append("--tensor-parallel-size")
    if explicit_util:
      ignored.append("--gpu-memory-utilization")
    return ignored


AGENTS: dict[str, ServingAgent] = {
  "vllm": VLLMAgent(),
  "sglang": SGLangAgent(),
  "llamacpp": LlamaCppAgent(),
}


def get_agent(name: str) -> ServingAgent:
  """Look up a registered ServingAgent by backend name."""
  if name not in AGENTS:
    raise ValueError(f"Unknown backend {name!r}. Available: {', '.join(AGENTS)}")
  return AGENTS[name]
