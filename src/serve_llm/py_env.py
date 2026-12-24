"""Python environment detection and managed virtualenv helpers."""

import logging
import os
import shutil
import subprocess
import sys

from serve_llm.cuda_env import install_system_packages


def is_isolated_python_env() -> bool:
  """Return True when running inside a virtualenv, venv, or conda environment."""
  if sys.prefix != sys.base_prefix or getattr(sys, "real_prefix", None) is not None:
    return True
  if os.environ.get("CONDA_PREFIX"):
    return True
  return os.path.isdir(os.path.join(sys.prefix, "conda-meta"))


def managed_venv_dir(cache_root: str | None = None) -> str:
  """Return the path to the managed per-Python-version virtualenv."""
  base = cache_root or os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
    "serve_llm",
    "venv",
  )
  return os.path.join(base, f"py{sys.version_info.major}.{sys.version_info.minor}")


def venv_bin_dir(venv_dir: str) -> str:
  """Return the bin directory inside a virtualenv."""
  return os.path.join(venv_dir, "bin")


def venv_python(venv_dir: str) -> str:
  """Return the Python interpreter path inside a virtualenv."""
  return os.path.join(venv_bin_dir(venv_dir), "python")


def _has_pip(python_exe: str) -> bool:
  if not (os.path.isfile(python_exe) and os.access(python_exe, os.X_OK)):
    return False
  res = subprocess.run(
    [python_exe, "-m", "pip", "--version"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
  )
  return res.returncode == 0


def _try_create_venv(cmd: list[str], target: str) -> bool:
  try:
    subprocess.check_call(cmd)
  except (OSError, subprocess.SubprocessError):
    shutil.rmtree(target, ignore_errors=True)
    return False
  if _has_pip(venv_python(target)):
    return True
  shutil.rmtree(target, ignore_errors=True)
  return False


def ensure_managed_venv(venv_dir: str | None = None) -> str:
  """Create (if needed) and return a managed virtualenv with pip available."""
  target = venv_dir or managed_venv_dir()
  if _has_pip(venv_python(target)):
    return target

  os.makedirs(os.path.dirname(target), exist_ok=True)
  logging.info("Creating isolated virtualenv at %s...", target)

  if _try_create_venv([sys.executable, "-m", "venv", target], target):
    return target

  uv_bin = shutil.which("uv")
  if uv_bin and _try_create_venv(
    [uv_bin, "venv", "--seed", "--python", sys.executable, target],
    target,
  ):
    return target

  py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
  installed_sys_pkg = install_system_packages(
    {
      "apt-get": [f"python{py_ver}-venv"],
      "dnf": ["python3-pip"],
      "yum": ["python3-pip"],
    },
    "python venv support",
  )
  if installed_sys_pkg and _try_create_venv([sys.executable, "-m", "venv", target], target):
    return target

  raise RuntimeError(
    f"Failed to create managed virtualenv at {target}. "
    f"Install python{py_ver}-venv (Debian/Ubuntu) or python3-pip (RHEL/Fedora), "
    "install uv, or run serve-llm inside an existing virtualenv/conda environment."
  )
