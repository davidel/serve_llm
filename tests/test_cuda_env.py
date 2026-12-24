"""Unit tests for serve_llm.cuda_env."""

import os
import stat
import tempfile
import unittest
from unittest import mock

from serve_llm.cuda_env import (
  build_unified_cuda_home,
  ensure_cxx_compiler,
  find_site_nvidia_dirs,
  is_valid_cuda_home,
  resolve_cuda_env,
)


def _make_exec(path: str, content: str = "#!/bin/sh\nexit 0\n") -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w", encoding="utf-8") as fh:
    fh.write(content)
  os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_fake_cuda_toolkit(root: str, version_code: int = 12060) -> None:
  _make_exec(os.path.join(root, "bin", "nvcc"))
  inc_dir = os.path.join(root, "include")
  os.makedirs(inc_dir, exist_ok=True)
  with open(os.path.join(inc_dir, "cuda_runtime.h"), "w", encoding="utf-8") as fh:
    fh.write("#pragma once\n")
  with open(os.path.join(inc_dir, "cuda_runtime_api.h"), "w", encoding="utf-8") as fh:
    fh.write(f"#define CUDART_VERSION {version_code}\n")
  lib_dir = os.path.join(root, "lib64")
  os.makedirs(lib_dir, exist_ok=True)
  with open(os.path.join(lib_dir, "libcudart.so.12"), "w", encoding="utf-8") as fh:
    fh.write("")


def _create_fake_site_nvidia(nvidia_dir: str, version_code: int = 12060) -> None:
  nvcc_dir = os.path.join(nvidia_dir, "cuda_nvcc")
  _make_exec(os.path.join(nvcc_dir, "bin", "nvcc"))
  os.makedirs(os.path.join(nvcc_dir, "include"), exist_ok=True)
  with open(os.path.join(nvcc_dir, "include", "nvcc_detail.h"), "w", encoding="utf-8") as fh:
    fh.write("#pragma once\n")
  os.makedirs(os.path.join(nvcc_dir, "nvvm", "libdevice"), exist_ok=True)

  rt_dir = os.path.join(nvidia_dir, "cuda_runtime")
  os.makedirs(os.path.join(rt_dir, "include"), exist_ok=True)
  with open(os.path.join(rt_dir, "include", "cuda_runtime.h"), "w", encoding="utf-8") as fh:
    fh.write("#pragma once\n")
  with open(os.path.join(rt_dir, "include", "cuda_runtime_api.h"), "w", encoding="utf-8") as fh:
    fh.write(f"#define CUDART_VERSION {version_code}\n")
  os.makedirs(os.path.join(rt_dir, "lib"), exist_ok=True)
  with open(os.path.join(rt_dir, "lib", "libcudart.so.12"), "w", encoding="utf-8") as fh:
    fh.write("")

  cublas_dir = os.path.join(nvidia_dir, "cublas")
  os.makedirs(os.path.join(cublas_dir, "include"), exist_ok=True)
  with open(os.path.join(cublas_dir, "include", "cublas_v2.h"), "w", encoding="utf-8") as fh:
    fh.write("#pragma once\n")
  os.makedirs(os.path.join(cublas_dir, "lib"), exist_ok=True)
  with open(os.path.join(cublas_dir, "lib", "libcublas.so.12"), "w", encoding="utf-8") as fh:
    fh.write("")


class TestCudaEnv(unittest.TestCase):
  """Tests for CUDA toolkit resolution and compiler setup."""

  def test_build_unified_cuda_home_merges_site_nvidia(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      nvidia_dir = os.path.join(tmpdir, "site-packages", "nvidia")
      cache_root = os.path.join(tmpdir, "cache")
      _create_fake_site_nvidia(nvidia_dir, version_code=12060)

      unified = build_unified_cuda_home([nvidia_dir], cache_root=cache_root)
      self.assertTrue(is_valid_cuda_home(unified))
      self.assertTrue(os.path.isfile(os.path.join(unified, "include", "cublas_v2.h")))
      self.assertTrue(os.path.isfile(os.path.join(unified, "lib64", "libcublas.so.12")))
      self.assertTrue(os.path.isfile(os.path.join(unified, "lib", "libcudart.so.12")))
      self.assertTrue(os.path.isdir(os.path.join(unified, "nvvm", "libdevice")))

      # Subsequent call hits cache.
      self.assertEqual(build_unified_cuda_home([nvidia_dir], cache_root=cache_root), unified)

  def test_auto_leaves_valid_matching_cuda_home_alone(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      cuda_dir = os.path.join(tmpdir, "cuda-12.6")
      _create_fake_cuda_toolkit(cuda_dir, version_code=12060)
      nvidia_dir = os.path.join(tmpdir, "nvidia")
      _create_fake_site_nvidia(nvidia_dir, version_code=12060)

      with (
          mock.patch.dict(os.environ, {"CUDA_HOME": cuda_dir}, clear=False),
          mock.patch("serve_llm.cuda_env.find_site_nvidia_dirs", return_value=[nvidia_dir]),
      ):
        res = resolve_cuda_env("auto")
      self.assertEqual(res.source, "existing")
      self.assertEqual(res.cuda_home, cuda_dir)
      self.assertEqual(res.env_updates, {})

  def test_auto_fixes_broken_or_mismatched_cuda_home_using_site_packages(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      broken_cuda = os.path.join(tmpdir, "broken_cuda")
      _make_exec(os.path.join(broken_cuda, "bin", "nvcc"))
      nvidia_dir = os.path.join(tmpdir, "nvidia")
      _create_fake_site_nvidia(nvidia_dir, version_code=12080)

      with (
          mock.patch.dict(
            os.environ,
            {"CUDA_HOME": broken_cuda, "XDG_CACHE_HOME": tmpdir},
            clear=False,
          ),
          mock.patch("serve_llm.cuda_env.find_site_nvidia_dirs", return_value=[nvidia_dir]),
          mock.patch("serve_llm.cuda_env._find_system_cuda_dirs", return_value=[]),
      ):
        res = resolve_cuda_env("auto")
      self.assertEqual(res.source, "site-packages")
      self.assertEqual(res.version, "12.8")
      self.assertIn("CUDA_HOME", res.env_updates)
      self.assertTrue(is_valid_cuda_home(res.cuda_home or ""))

  def test_explicit_version_overrides_existing_cuda_home(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      cuda_124 = os.path.join(tmpdir, "cuda-12.4")
      cuda_126 = os.path.join(tmpdir, "cuda-12.6")
      _create_fake_cuda_toolkit(cuda_124, version_code=12040)
      _create_fake_cuda_toolkit(cuda_126, version_code=12060)

      with (
          mock.patch.dict(os.environ, {"CUDA_HOME": cuda_126}, clear=False),
          mock.patch("serve_llm.cuda_env.find_site_nvidia_dirs", return_value=[]),
          mock.patch(
            "serve_llm.cuda_env._find_system_cuda_dirs",
            return_value=[cuda_124, cuda_126],
          ),
      ):
        res = resolve_cuda_env("12.4")
      self.assertEqual(res.source, "system-version")
      self.assertEqual(res.cuda_home, cuda_124)
      self.assertEqual(res.env_updates["CUDA_HOME"], cuda_124)

  def test_off_mode_makes_no_changes(self) -> None:
    res = resolve_cuda_env("off")
    self.assertEqual(res.source, "off")
    self.assertEqual(res.env_updates, {})

  def test_ensure_cxx_compiler_detects_conda_prefixed_compilers(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      conda_bin = os.path.join(tmpdir, "bin")
      _make_exec(os.path.join(conda_bin, "x86_64-conda-linux-gnu-gcc"))
      _make_exec(os.path.join(conda_bin, "x86_64-conda-linux-gnu-g++"))

      with (
          mock.patch.dict(os.environ, {"CONDA_PREFIX": tmpdir, "PATH": "/nonexistent"}, clear=True),
          mock.patch("serve_llm.cuda_env.shutil.which", return_value=None),
      ):
        updates = ensure_cxx_compiler(auto_install=False)
      self.assertTrue(updates["CC"].endswith("x86_64-conda-linux-gnu-gcc"))
      self.assertTrue(updates["CXX"].endswith("x86_64-conda-linux-gnu-g++"))

  def test_ensure_cxx_compiler_uses_dnf_when_root(self) -> None:
    def fake_which(name: str, path: str | None = None) -> str | None:
      if name == "dnf":
        return "/usr/bin/dnf"
      return None

    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch("serve_llm.cuda_env.shutil.which", side_effect=fake_which),
        mock.patch("serve_llm.cuda_env.os.geteuid", return_value=0),
        mock.patch("serve_llm.cuda_env.subprocess.check_call") as check_call,
    ):
      ensure_cxx_compiler(auto_install=True)
    check_call.assert_called_once_with(["dnf", "install", "-y", "gcc", "gcc-c++"], env=None)

  def test_find_site_nvidia_dirs_for_external_venv_python(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      venv_py = os.path.join(tmpdir, "bin", "python")
      _make_exec(venv_py)
      nvidia_dir = os.path.join(tmpdir, "lib", "python3.12", "site-packages", "nvidia")
      os.makedirs(nvidia_dir, exist_ok=True)
      found = find_site_nvidia_dirs(python_exe=venv_py)
      self.assertEqual(found, [nvidia_dir])
