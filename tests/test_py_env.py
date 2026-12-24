"""Unit tests for serve_llm.py_env."""

import os
import sys
import tempfile
import unittest
from unittest import mock

from serve_llm.py_env import (
  ensure_managed_venv,
  is_isolated_python_env,
  managed_venv_dir,
  venv_python,
)


class TestPyEnv(unittest.TestCase):
  """Tests for Python environment detection and managed venv creation."""

  def test_is_isolated_python_env_variants(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      # System Python (prefix == base_prefix, no CONDA_PREFIX, no conda-meta).
      with (
        mock.patch.object(sys, "prefix", tmpdir),
        mock.patch.object(sys, "base_prefix", tmpdir),
        mock.patch.dict(os.environ, {}, clear=True),
      ):
        self.assertFalse(is_isolated_python_env())

      # Standard venv (prefix != base_prefix).
      with (
        mock.patch.object(sys, "prefix", os.path.join(tmpdir, "venv")),
        mock.patch.object(sys, "base_prefix", tmpdir),
        mock.patch.dict(os.environ, {}, clear=True),
      ):
        self.assertTrue(is_isolated_python_env())

      # Conda via CONDA_PREFIX.
      with (
        mock.patch.object(sys, "prefix", tmpdir),
        mock.patch.object(sys, "base_prefix", tmpdir),
        mock.patch.dict(os.environ, {"CONDA_PREFIX": "/opt/conda/envs/llm"}, clear=True),
      ):
        self.assertTrue(is_isolated_python_env())

      # Conda via conda-meta directory without CONDA_PREFIX.
      os.makedirs(os.path.join(tmpdir, "conda-meta"))
      with (
        mock.patch.object(sys, "prefix", tmpdir),
        mock.patch.object(sys, "base_prefix", tmpdir),
        mock.patch.dict(os.environ, {}, clear=True),
      ):
        self.assertTrue(is_isolated_python_env())

  def test_managed_venv_dir_honors_xdg_cache_home(self) -> None:
    with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "/tmp/xdg"}, clear=False):
      expected = os.path.join(
        "/tmp/xdg",
        "serve_llm",
        "venv",
        f"py{sys.version_info.major}.{sys.version_info.minor}",
      )
      self.assertEqual(managed_venv_dir(), expected)

  def test_ensure_managed_venv_reuses_existing_venv(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      vdir = os.path.join(tmpdir, "venv")
      with (
        mock.patch("serve_llm.py_env._has_pip", return_value=True),
        mock.patch("serve_llm.py_env._try_create_venv") as try_create,
      ):
        self.assertEqual(ensure_managed_venv(vdir), vdir)
      try_create.assert_not_called()

  def test_ensure_managed_venv_falls_back_to_uv(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      vdir = os.path.join(tmpdir, "venv")
      with (
        mock.patch("serve_llm.py_env._has_pip", return_value=False),
        mock.patch("serve_llm.py_env._try_create_venv", side_effect=[False, True]) as try_create,
        mock.patch("serve_llm.py_env.shutil.which", return_value="/usr/local/bin/uv"),
      ):
        self.assertEqual(ensure_managed_venv(vdir), vdir)
      self.assertEqual(try_create.call_count, 2)
      self.assertEqual(
        try_create.call_args_list[1].args[0],
        ["/usr/local/bin/uv", "venv", "--seed", "--python", sys.executable, vdir],
      )

  def test_ensure_managed_venv_falls_back_to_system_pkg_mgr(self) -> None:
    for pkg_mgr, expected_pkg in (
      ("apt-get", f"python{sys.version_info.major}.{sys.version_info.minor}-venv"),
      ("dnf", "python3-pip"),
      ("yum", "python3-pip"),
    ):
      with self.subTest(pkg_mgr=pkg_mgr), tempfile.TemporaryDirectory() as tmpdir:
        vdir = os.path.join(tmpdir, "venv")

        def fake_which(name: str, path: str | None = None, mgr: str = pkg_mgr) -> str | None:
          if name == mgr:
            return f"/usr/bin/{mgr}"
          return None

        with (
          mock.patch("serve_llm.py_env._has_pip", return_value=False),
          mock.patch("serve_llm.py_env._try_create_venv", side_effect=[False, True]),
          mock.patch("serve_llm.py_env.shutil.which", return_value=None),
          mock.patch("serve_llm.cuda_env.shutil.which", side_effect=fake_which),
          mock.patch("serve_llm.cuda_env.os.geteuid", return_value=0),
          mock.patch("serve_llm.cuda_env.subprocess.check_call") as check_call,
        ):
          self.assertEqual(ensure_managed_venv(vdir), vdir)
        last_cmd = check_call.call_args_list[-1].args[0]
        self.assertIn(pkg_mgr, last_cmd[0])
        self.assertIn(expected_pkg, last_cmd)

  def test_ensure_managed_venv_raises_helpful_error_when_unavailable(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      vdir = os.path.join(tmpdir, "venv")
      with (
        mock.patch("serve_llm.py_env._has_pip", return_value=False),
        mock.patch("serve_llm.py_env._try_create_venv", return_value=False),
        mock.patch("serve_llm.py_env.shutil.which", return_value=None),
        mock.patch("serve_llm.py_env.install_system_packages", return_value=False),
        self.assertRaises(RuntimeError) as cm,
      ):
        ensure_managed_venv(vdir)
      self.assertIn("Failed to create managed virtualenv", str(cm.exception))
      self.assertEqual(venv_python(vdir), os.path.join(vdir, "bin", "python"))


if __name__ == "__main__":
  unittest.main()
