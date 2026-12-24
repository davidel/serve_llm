"""CUDA toolkit and C/C++ compiler environment detection and setup."""

import contextlib
import glob
import hashlib
import logging
import os
import re
import shutil
import site
import subprocess
import sys
from dataclasses import dataclass

_CUDA_VERSION_RE = re.compile(r"^(\d+)(?:\.(\d+))?")
_CUDA_H_VERSION_RE = re.compile(r"#define\s+CUDA(?:RT)?_VERSION\s+(\d+)")
_NVCC_RELEASE_RE = re.compile(r"release\s+(\d+\.\d+)")


@dataclass(frozen=True)
class CudaEnvResult:
  """Resolved CUDA environment configuration."""

  cuda_home: str | None
  source: str
  version: str | None
  env_updates: dict[str, str]


def _parse_major_minor(raw: str | None) -> str | None:
  if not raw:
    return None
  match = _CUDA_VERSION_RE.match(raw.strip())
  if not match:
    return None
  major = match.group(1)
  minor = match.group(2)
  return f"{major}.{minor}" if minor is not None else major


def _version_matches(actual: str | None, requested: str) -> bool:
  if not actual:
    return False
  req = requested.strip()
  if actual == req:
    return True
  return actual.startswith(f"{req}.")


def _read_cuda_version_from_dir(cuda_dir: str) -> str | None:
  """Read CUDA major.minor version from version.json, headers, or nvcc."""
  version_json = os.path.join(cuda_dir, "version.json")
  if os.path.isfile(version_json):
    try:
      import json

      with open(version_json, encoding="utf-8") as fh:
        data = json.load(fh)
      ver = data.get("cuda", {}).get("version")
      parsed = _parse_major_minor(ver)
      if parsed:
        return parsed
    except (OSError, ValueError, AttributeError):
      pass

  for header in (
    os.path.join(cuda_dir, "include", "cuda_runtime_api.h"),
    os.path.join(cuda_dir, "include", "cuda.h"),
  ):
    if os.path.isfile(header):
      try:
        with open(header, encoding="utf-8", errors="ignore") as fh:
          text = fh.read(32768)
        match = _CUDA_H_VERSION_RE.search(text)
        if match:
          code = int(match.group(1))
          major = code // 1000
          minor = (code % 1000) // 10
          return f"{major}.{minor}"
      except OSError:
        pass

  nvcc = os.path.join(cuda_dir, "bin", "nvcc")
  if os.path.isfile(nvcc) and os.access(nvcc, os.X_OK):
    try:
      out = subprocess.check_output([nvcc, "--version"], stderr=subprocess.STDOUT, text=True)
      match = _NVCC_RELEASE_RE.search(out)
      if match:
        return match.group(1)
    except (OSError, subprocess.SubprocessError):
      pass
  return None


def _has_shared_lib(lib_dir: str, prefix: str) -> bool:
  if not os.path.isdir(lib_dir):
    return False
  try:
    return any(name.startswith(prefix) for name in os.listdir(lib_dir))
  except OSError:
    return False


def is_valid_cuda_home(cuda_dir: str) -> bool:
  """Return True if cuda_dir has nvcc, CUDA runtime headers, and libcudart."""
  if not cuda_dir or not os.path.isdir(cuda_dir):
    return False
  nvcc = os.path.join(cuda_dir, "bin", "nvcc")
  if not (os.path.isfile(nvcc) and os.access(nvcc, os.X_OK)):
    return False
  header = os.path.join(cuda_dir, "include", "cuda_runtime.h")
  if not os.path.isfile(header):
    return False
  for sub in ("lib64", "lib"):
    if _has_shared_lib(os.path.join(cuda_dir, sub), "libcudart.so"):
      return True
  return False


def find_site_nvidia_dirs(python_exe: str | None = None) -> list[str]:
  """Locate pip-installed 'nvidia' package directories in the target Python env."""
  candidates: list[str] = []
  if python_exe and os.path.realpath(python_exe) != os.path.realpath(sys.executable):
    prefix = os.path.dirname(os.path.dirname(os.path.abspath(python_exe)))
    search_bases = glob.glob(os.path.join(prefix, "lib*", "python*", "site-packages"))
  else:
    with_site: list[str] = []
    with contextlib.suppress(AttributeError):
      with_site.extend(site.getsitepackages())
    with contextlib.suppress(AttributeError):
      user_site = site.getusersitepackages()
      if user_site:
        with_site.append(user_site)
    search_bases = [*with_site, *sys.path]

  for base in search_bases:
    if not base:
      continue
    nvidia_dir = os.path.join(base, "nvidia")
    if os.path.isdir(nvidia_dir):
      candidates.append(nvidia_dir)

  seen: set[str] = set()
  unique: list[str] = []
  for path in candidates:
    real = os.path.realpath(path)
    if real not in seen:
      seen.add(real)
      unique.append(path)
  return unique


def _detect_pip_cuda_version(nvidia_dirs: list[str]) -> str | None:
  """Infer CUDA major.minor version from site-packages/nvidia/*."""
  for nvidia_dir in nvidia_dirs:
    for comp in ("cuda_runtime", "cuda_nvcc"):
      comp_dir = os.path.join(nvidia_dir, comp)
      if os.path.isdir(comp_dir):
        ver = _read_cuda_version_from_dir(comp_dir)
        if ver:
          return ver
  return None


def _has_pip_nvcc_and_runtime(nvidia_dirs: list[str]) -> bool:
  has_nvcc = False
  has_runtime = False
  for nvidia_dir in nvidia_dirs:
    nvcc = os.path.join(nvidia_dir, "cuda_nvcc", "bin", "nvcc")
    if os.path.isfile(nvcc) and os.access(nvcc, os.X_OK):
      has_nvcc = True
    rt_lib = os.path.join(nvidia_dir, "cuda_runtime", "lib")
    rt_inc = os.path.join(nvidia_dir, "cuda_runtime", "include", "cuda_runtime.h")
    if _has_shared_lib(rt_lib, "libcudart.so") and os.path.isfile(rt_inc):
      has_runtime = True
  return has_nvcc and has_runtime


def _find_system_cuda_dirs() -> list[str]:
  """Find candidate system CUDA toolkit directories under /usr/local."""
  candidates: list[str] = []
  usr_local = "/usr/local"
  if os.path.isdir(usr_local):
    try:
      entries = sorted(os.listdir(usr_local))
    except OSError:
      entries = []
    for entry in entries:
      if entry == "cuda" or entry.startswith("cuda-"):
        full = os.path.join(usr_local, entry)
        if os.path.isdir(full):
          candidates.append(full)

  seen: set[str] = set()
  unique: list[str] = []
  for path in candidates:
    real = os.path.realpath(path)
    if real not in seen:
      seen.add(real)
      unique.append(path)
  return unique


def _symlink_entry(src: str, dst: str) -> None:
  """Create symlink dst -> src, merging directories when both are dirs."""
  if os.path.islink(dst):
    if os.path.realpath(dst) == os.path.realpath(src):
      return
    return
  if os.path.isdir(dst) and os.path.isdir(src):
    for child in os.listdir(src):
      _symlink_entry(os.path.join(src, child), os.path.join(dst, child))
    return
  if os.path.exists(dst):
    return
  os.symlink(src, dst)


def _merge_dir_into(src_dir: str, dst_dir: str) -> None:
  if not os.path.isdir(src_dir):
    return
  os.makedirs(dst_dir, exist_ok=True)
  for entry in os.listdir(src_dir):
    _symlink_entry(os.path.join(src_dir, entry), os.path.join(dst_dir, entry))


def build_unified_cuda_home(
  nvidia_dirs: list[str],
  cache_root: str | None = None,
  python_exe: str | None = None,
) -> str:
  """Build a unified CUDA_HOME symlink tree from pip-installed nvidia/* wheels."""
  fingerprint_parts = [python_exe or sys.executable]
  component_dirs: list[str] = []
  for nvidia_dir in nvidia_dirs:
    try:
      entries = sorted(os.listdir(nvidia_dir))
    except OSError:
      continue
    for entry in entries:
      comp = os.path.join(nvidia_dir, entry)
      if os.path.isdir(comp):
        component_dirs.append(comp)
        try:
          fingerprint_parts.append(f"{comp}:{os.stat(comp).st_mtime_ns}")
        except OSError:
          fingerprint_parts.append(comp)

  env_hash = hashlib.sha256("\n".join(fingerprint_parts).encode("utf-8")).hexdigest()[:16]
  base_cache = cache_root or os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
    "serve_llm",
    "cuda_home",
  )
  target = os.path.join(base_cache, env_hash)
  marker = os.path.join(target, ".ready")
  if os.path.isfile(marker):
    return target

  os.makedirs(target, exist_ok=True)
  bin_dir = os.path.join(target, "bin")
  inc_dir = os.path.join(target, "include")
  lib64_dir = os.path.join(target, "lib64")
  os.makedirs(bin_dir, exist_ok=True)
  os.makedirs(inc_dir, exist_ok=True)
  os.makedirs(lib64_dir, exist_ok=True)

  for comp in component_dirs:
    _merge_dir_into(os.path.join(comp, "bin"), bin_dir)
    _merge_dir_into(os.path.join(comp, "include"), inc_dir)
    _merge_dir_into(os.path.join(comp, "lib"), lib64_dir)
    nvvm_src = os.path.join(comp, "nvvm")
    nvvm_dst = os.path.join(target, "nvvm")
    if os.path.isdir(nvvm_src) and not os.path.exists(nvvm_dst):
      os.symlink(nvvm_src, nvvm_dst)

  lib_link = os.path.join(target, "lib")
  if not os.path.exists(lib_link):
    os.symlink("lib64", lib_link)

  with open(marker, "w", encoding="utf-8") as fh:
    fh.write("ok\n")
  return target


def prepend_env_path(existing: str | None, prefix: str) -> str:
  """Prepend a directory to a PATH-style env var without duplicating it."""
  if not existing:
    return prefix
  parts = [p for p in existing.split(os.pathsep) if p]
  if parts and os.path.realpath(parts[0]) == os.path.realpath(prefix):
    return existing
  filtered = [p for p in parts if os.path.realpath(p) != os.path.realpath(prefix)]
  return os.pathsep.join([prefix, *filtered])


def _build_env_updates(cuda_home: str, base_env: dict[str, str] | None = None) -> dict[str, str]:
  env = base_env if base_env is not None else os.environ
  updates = {
    "CUDA_HOME": cuda_home,
    "CUDA_PATH": cuda_home,
    "PATH": prepend_env_path(env.get("PATH"), os.path.join(cuda_home, "bin")),
  }
  lib_dir = os.path.join(cuda_home, "lib64")
  if not os.path.isdir(lib_dir):
    lib_dir = os.path.join(cuda_home, "lib")
  if os.path.isdir(lib_dir):
    updates["LD_LIBRARY_PATH"] = prepend_env_path(env.get("LD_LIBRARY_PATH"), lib_dir)
  return updates


def resolve_cuda_env(spec: str = "auto", python_exe: str | None = None) -> CudaEnvResult:
  """
  Resolve CUDA_HOME/PATH/LD_LIBRARY_PATH based on --cuda-env spec.

  - "off": leave environment untouched.
  - "auto": leave a valid, consistent existing CUDA setup alone; otherwise
    select a matching system CUDA dir or synthesize one from site-packages/nvidia.
  - "pip" / "site-packages" / "force": synthesize from site-packages/nvidia.
  - "<VERSION>" (e.g. "12.4"): select matching system /usr/local/cuda-<VERSION>
    or matching site-packages/nvidia.
  - "<PATH>": use the specified CUDA toolkit directory.
  """
  mode = (spec or "auto").strip()
  lower = mode.lower()

  if lower == "off":
    return CudaEnvResult(cuda_home=None, source="off", version=None, env_updates={})

  nvidia_dirs = (
    find_site_nvidia_dirs(python_exe=python_exe) if python_exe else find_site_nvidia_dirs()
  )
  pip_ver = _detect_pip_cuda_version(nvidia_dirs)
  has_pip_cuda = _has_pip_nvcc_and_runtime(nvidia_dirs)

  if lower in ("pip", "site-packages", "force"):
    if not has_pip_cuda:
      raise RuntimeError(
        "No complete CUDA toolkit found in site-packages/nvidia "
        "(missing nvidia-cuda-nvcc or nvidia-cuda-runtime)."
      )
    unified = build_unified_cuda_home(nvidia_dirs, python_exe=python_exe)
    return CudaEnvResult(
      cuda_home=unified,
      source="site-packages",
      version=pip_ver,
      env_updates=_build_env_updates(unified),
    )

  if os.path.sep in mode or os.path.isdir(mode):
    expanded = os.path.expanduser(mode)
    if not is_valid_cuda_home(expanded):
      raise RuntimeError(
        f"Specified --cuda-env path {expanded!r} is not a valid CUDA toolkit "
        "(must contain bin/nvcc, include/cuda_runtime.h, and lib*/libcudart.so*)."
      )
    ver = _read_cuda_version_from_dir(expanded)
    return CudaEnvResult(
      cuda_home=expanded,
      source="explicit-path",
      version=ver,
      env_updates=_build_env_updates(expanded),
    )

  if lower != "auto":
    for sys_dir in _find_system_cuda_dirs():
      if is_valid_cuda_home(sys_dir):
        ver = _read_cuda_version_from_dir(sys_dir)
        if _version_matches(ver, mode):
          return CudaEnvResult(
            cuda_home=sys_dir,
            source="system-version",
            version=ver,
            env_updates=_build_env_updates(sys_dir),
          )
    if has_pip_cuda and _version_matches(pip_ver, mode):
      unified = build_unified_cuda_home(nvidia_dirs, python_exe=python_exe)
      return CudaEnvResult(
        cuda_home=unified,
        source="site-packages-version",
        version=pip_ver,
        env_updates=_build_env_updates(unified),
      )
    raise RuntimeError(f"No valid CUDA installation matching version {mode!r} was found.")

  # Auto mode: check if an existing CUDA setup is valid and consistent.
  explicit_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
  if explicit_home:
    if is_valid_cuda_home(explicit_home):
      ver = _read_cuda_version_from_dir(explicit_home)
      if not pip_ver or not ver or ver == pip_ver:
        return CudaEnvResult(
          cuda_home=explicit_home,
          source="existing",
          version=ver,
          env_updates={},
        )
      logging.warning(
        "Active CUDA_HOME=%s (CUDA %s) mismatches pip nvidia packages (CUDA %s).",
        explicit_home,
        ver,
        pip_ver,
      )
    else:
      logging.warning("Active CUDA_HOME=%s is incomplete or invalid.", explicit_home)
  elif is_valid_cuda_home("/usr/local/cuda"):
    sys_ver = _read_cuda_version_from_dir("/usr/local/cuda")
    if not pip_ver or not sys_ver or sys_ver == pip_ver:
      if shutil.which("nvcc"):
        return CudaEnvResult(
          cuda_home="/usr/local/cuda",
          source="existing",
          version=sys_ver,
          env_updates={},
        )
      return CudaEnvResult(
        cuda_home="/usr/local/cuda",
        source="system-default",
        version=sys_ver,
        env_updates=_build_env_updates("/usr/local/cuda"),
      )

  # Look for a matching system CUDA directory before falling back to site-packages.
  if pip_ver:
    for sys_dir in _find_system_cuda_dirs():
      if is_valid_cuda_home(sys_dir) and _read_cuda_version_from_dir(sys_dir) == pip_ver:
        return CudaEnvResult(
          cuda_home=sys_dir,
          source="system-matched",
          version=pip_ver,
          env_updates=_build_env_updates(sys_dir),
        )

  if has_pip_cuda:
    unified = build_unified_cuda_home(nvidia_dirs, python_exe=python_exe)
    return CudaEnvResult(
      cuda_home=unified,
      source="site-packages",
      version=pip_ver,
      env_updates=_build_env_updates(unified),
    )

  return CudaEnvResult(cuda_home=None, source="unavailable", version=None, env_updates={})


def _find_conda_compilers() -> tuple[str | None, str | None]:
  conda_prefix = os.environ.get("CONDA_PREFIX")
  if not conda_prefix:
    return None, None
  bin_dir = os.path.join(conda_prefix, "bin")
  if not os.path.isdir(bin_dir):
    return None, None
  cc = shutil.which("gcc", path=bin_dir)
  cxx = shutil.which("g++", path=bin_dir)
  if not cc:
    for name in sorted(os.listdir(bin_dir)):
      if name.endswith("-conda-linux-gnu-gcc"):
        cc = os.path.join(bin_dir, name)
        break
  if not cxx:
    for name in sorted(os.listdir(bin_dir)):
      if name.endswith("-conda-linux-gnu-g++"):
        cxx = os.path.join(bin_dir, name)
        break
  return cc, cxx


_SYSTEM_PKG_MANAGERS: tuple[tuple[str, list[list[str]], dict[str, str]], ...] = (
  (
    "apt-get",
    [
      ["apt-get", "update", "-qq"],
      ["apt-get", "install", "-y", "--no-install-recommends"],
    ],
    {"DEBIAN_FRONTEND": "noninteractive"},
  ),
  ("dnf", [["dnf", "install", "-y"]], {}),
  ("yum", [["yum", "install", "-y"]], {}),
)


def install_system_packages(packages_by_mgr: dict[str, list[str]], label: str) -> bool:
  """Install system packages via the available package manager when running as root."""
  if not (hasattr(os, "geteuid") and os.geteuid() == 0):
    return False
  for pkg_mgr, base_commands, extra_env in _SYSTEM_PKG_MANAGERS:
    packages = packages_by_mgr.get(pkg_mgr)
    if not packages or not shutil.which(pkg_mgr):
      continue
    logging.info("%s missing; installing via %s...", label, pkg_mgr)
    commands = [list(cmd) for cmd in base_commands]
    commands[-1].extend(packages)
    env = dict(os.environ, **extra_env) if extra_env else None
    try:
      for cmd in commands:
        subprocess.check_call(cmd, env=env)
      return True
    except subprocess.SubprocessError as exc:
      logging.warning("Failed to install %s via %s: %s", label, pkg_mgr, exc)
      return False
  return False


def _install_system_cxx_compiler() -> bool:
  """Install gcc/g++ using the available system package manager when running as root."""
  return install_system_packages(
    {
      "apt-get": ["gcc", "g++"],
      "dnf": ["gcc", "gcc-c++"],
      "yum": ["gcc", "gcc-c++"],
    },
    "gcc/g++",
  )


def ensure_cxx_compiler(auto_install: bool = True) -> dict[str, str]:
  """Ensure gcc/g++ are available for Triton/CUDA JIT compilation, installing if needed."""
  cc = os.environ.get("CC") or shutil.which("gcc")
  cxx = os.environ.get("CXX") or shutil.which("g++")
  if cc and cxx:
    return {}

  conda_cc, conda_cxx = _find_conda_compilers()
  cc = cc or conda_cc
  cxx = cxx or conda_cxx

  if (not cc or not cxx) and auto_install:
    conda_prefix = os.environ.get("CONDA_PREFIX")
    conda_bin = shutil.which("micromamba") or shutil.which("mamba") or shutil.which("conda")
    if conda_prefix and conda_bin:
      logging.info("gcc/g++ missing; installing compilers into Conda env %s...", conda_prefix)
      try:
        subprocess.check_call(
          [conda_bin, "install", "-y", "-p", conda_prefix, "-c", "conda-forge", "gcc", "gxx"]
        )
        conda_cc, conda_cxx = _find_conda_compilers()
        cc = cc or conda_cc or shutil.which("gcc")
        cxx = cxx or conda_cxx or shutil.which("g++")
      except subprocess.SubprocessError as exc:
        logging.warning("Failed to install gcc/g++ via %s: %s", conda_bin, exc)
    elif _install_system_cxx_compiler():
      cc = cc or shutil.which("gcc")
      cxx = cxx or shutil.which("g++")

  if not cc or not cxx:
    logging.warning(
      "C/C++ compiler (gcc/g++) not found in PATH; JIT CUDA/Triton kernels may fail. "
      "Install with 'apt-get install -y gcc g++' or 'conda install -c conda-forge gcc gxx'."
    )
    return {}

  updates: dict[str, str] = {}
  if not shutil.which("gcc") and cc:
    updates["CC"] = cc
  if not shutil.which("g++") and cxx:
    updates["CXX"] = cxx
  return updates
