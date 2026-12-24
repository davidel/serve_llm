"""Unit tests for serve_llm.agents."""

import argparse
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from serve_llm.agents import (
  LlamaCppAgent,
  ModelSizeEstimate,
  SGLangAgent,
  VLLMAgent,
  get_agent,
)


def _make_args(**overrides) -> argparse.Namespace:
  defaults = {
    "backend": "vllm",
    "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "host": "0.0.0.0",
    "port": 8000,
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.90,
    "dtype": "auto",
    "served_model_name": None,
    "max_model_len": None,
    "trust_remote_code": False,
    "api_key": None,
    "n_gpu_layers": 999,
  }
  defaults.update(overrides)
  return argparse.Namespace(**defaults)


def _fake_urlopen(payload: dict):
  raw = json.dumps(payload).encode("utf-8")
  resp = mock.MagicMock()
  resp.read.return_value = raw
  resp.__enter__.return_value = resp
  resp.__exit__.return_value = False
  return resp


class TestServingAgents(unittest.TestCase):
  """Tests for ServingAgent command building, size estimation, and model listing."""

  def test_get_agent_unknown_raises(self) -> None:
    with self.assertRaises(ValueError):
      get_agent("unknown-engine")

  def test_vllm_build_command(self) -> None:
    agent = VLLMAgent()
    args = _make_args(
      backend="vllm",
      served_model_name="coder",
      max_model_len=8192,
      trust_remote_code=True,
      api_key="tok",
    )
    cmd = agent.build_command(args, ["--enforce-eager"])
    self.assertEqual(cmd[:3], ["vllm", "serve", "Qwen/Qwen2.5-Coder-7B-Instruct"])
    self.assertIn("--tensor-parallel-size", cmd)
    self.assertIn("--max-model-len", cmd)
    self.assertIn("--trust-remote-code", cmd)
    self.assertIn("--api-key", cmd)
    self.assertEqual(cmd[-1], "--enforce-eager")

  def test_sglang_build_command(self) -> None:
    agent = SGLangAgent()
    args = _make_args(backend="sglang", max_model_len=4096, tensor_parallel_size=2)
    cmd = agent.build_command(args, [])
    self.assertEqual(cmd[1:4], ["-m", "sglang.launch_server", "--model-path"])
    self.assertIn("--tp-size", cmd)
    self.assertIn("--context-length", cmd)

  def test_llamacpp_local_and_hf_paths(self) -> None:
    agent = LlamaCppAgent()
    with tempfile.TemporaryDirectory() as tmpdir:
      gguf_path = os.path.join(tmpdir, "model.gguf")
      with open(gguf_path, "wb") as f:
        f.write(b"gguf")

      cmd_local = agent.build_command(_make_args(backend="llamacpp", model=gguf_path), [])
      self.assertIn("--model", cmd_local)
      self.assertNotIn("--hf-repo", cmd_local)

      with self.assertRaises(ValueError):
        agent.build_command(_make_args(backend="llamacpp", model=tmpdir), [])

      with self.assertRaises(FileNotFoundError):
        agent.build_command(
          _make_args(backend="llamacpp", model=os.path.join(tmpdir, "missing.gguf")),
          [],
        )

    cmd_hf = agent.build_command(
      _make_args(backend="llamacpp", model="org/repo-GGUF:Q4_K_M"),
      [],
    )
    self.assertIn("--hf-repo", cmd_hf)

  def test_ignored_flags(self) -> None:
    llama = LlamaCppAgent()
    vllm = VLLMAgent()
    args = _make_args(dtype="float16", trust_remote_code=True)
    self.assertEqual(
      llama.ignored_flags(args, explicit_tp=True, explicit_util=True, explicit_ngl=False),
      ["--dtype", "--trust-remote-code", "--tensor-parallel-size", "--gpu-memory-utilization"],
    )
    self.assertEqual(
      vllm.ignored_flags(args, explicit_tp=True, explicit_util=True, explicit_ngl=True),
      ["--n-gpu-layers"],
    )

  def test_estimate_local_dir_and_hf_api(self) -> None:
    agent = VLLMAgent()
    with tempfile.TemporaryDirectory() as tmpdir:
      shard = os.path.join(tmpdir, "model-00001.safetensors")
      with open(shard, "wb") as f:
        f.write(b"x" * 1024)
      est = agent.estimate_model_size(tmpdir, _make_args())
      self.assertEqual(est, ModelSizeEstimate(1024, "local-dir", "1 safetensors file(s)"))

    payload = {
      "siblings": [
        {
          "rfilename": "README.md",
          "size": 500
        },
        {
          "rfilename": "model-00001.safetensors",
          "size": 2000
        },
        {
          "rfilename": "model-00002.safetensors",
          "size": 3000
        },
      ]
    }
    with mock.patch("urllib.request.urlopen", return_value=_fake_urlopen(payload)):
      est = agent.estimate_model_size("org/model", _make_args())
    self.assertIsNotNone(est)
    self.assertEqual(est.weight_bytes, 5000)
    self.assertEqual(est.source, "hf-api")

  def test_estimate_gguf_quant(self) -> None:
    agent = LlamaCppAgent()
    payload = {
      "siblings": [
        {
          "rfilename": "model-q4_k_m.gguf",
          "size": 4000
        },
        {
          "rfilename": "model-q8_0.gguf",
          "size": 8000
        },
      ]
    }
    with mock.patch("urllib.request.urlopen", return_value=_fake_urlopen(payload)):
      est = agent.estimate_model_size("org/repo-GGUF:Q4_K_M", _make_args(backend="llamacpp"))
    self.assertIsNotNone(est)
    self.assertEqual(est.weight_bytes, 4000)

  def test_list_models_hf_cache(self) -> None:
    agent = VLLMAgent()
    with tempfile.TemporaryDirectory() as tmpdir:
      blobs = os.path.join(tmpdir, "models--org--test-model", "blobs")
      os.makedirs(blobs)
      with open(os.path.join(blobs, "abc"), "wb") as f:
        f.write(b"a" * 2048)

      with mock.patch("serve_llm.agents._hf_hub_cache_dirs", return_value=[tmpdir]):
        models = agent.list_models()
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0].name, "org/test-model")
        self.assertEqual(models[0].size_bytes, 2048)

        filtered = agent.list_models(model="nonexistent")
        self.assertEqual(filtered, [])

  def test_list_models_llamacpp(self) -> None:
    agent = LlamaCppAgent()
    payload = {
      "siblings": [
        {
          "rfilename": "model-q4_k_m.gguf",
          "size": 4000
        },
        {
          "rfilename": "README.md",
          "size": 100
        },
      ]
    }
    with (
      tempfile.TemporaryDirectory() as tmpdir,
      mock.patch.dict(os.environ, {"LLAMA_CACHE": tmpdir, "HF_HUB_CACHE": tmpdir}),
      mock.patch("urllib.request.urlopen", return_value=_fake_urlopen(payload)),
    ):
      models = agent.list_models(model="org/repo-GGUF")
    self.assertEqual(len(models), 1)
    self.assertEqual(models[0].name, "org/repo-GGUF:model-q4_k_m.gguf")
    self.assertEqual(models[0].size_bytes, 4000)

  def test_vllm_ensure_uses_active_env_when_isolated(self) -> None:
    agent = VLLMAgent()
    with (
      mock.patch("serve_llm.agents.is_isolated_python_env", return_value=True),
      mock.patch.object(agent, "_is_installed", return_value=False),
      mock.patch("serve_llm.agents.ensure_managed_venv") as ensure_venv,
      mock.patch("serve_llm.agents.subprocess.check_call") as check_call,
    ):
      agent.ensure(upgrade=False)
    ensure_venv.assert_not_called()
    check_call.assert_called_once_with(
      [sys.executable, "-m", "pip", "install", "--progress-bar", "off", "vllm"]
    )

  def test_vllm_ensure_skips_venv_when_globally_installed(self) -> None:
    agent = VLLMAgent()
    with (
      mock.patch("serve_llm.agents.is_isolated_python_env", return_value=False),
      mock.patch.object(agent, "_is_installed", return_value=True),
      mock.patch("serve_llm.agents.ensure_managed_venv") as ensure_venv,
      mock.patch("serve_llm.agents.subprocess.check_call") as check_call,
    ):
      agent.ensure(upgrade=False)
    ensure_venv.assert_not_called()
    check_call.assert_not_called()
    self.assertIsNone(agent._active_venv_dir)

  def test_vllm_ensure_and_prepare_env_use_managed_venv_on_system_python(self) -> None:
    agent = VLLMAgent()
    with tempfile.TemporaryDirectory() as tmpdir:
      fake_venv = os.path.join(tmpdir, "venv")
      with (
        mock.patch("serve_llm.agents.is_isolated_python_env", return_value=False),
        mock.patch.object(agent, "_is_installed", return_value=False),
        mock.patch("serve_llm.agents.managed_venv_dir", return_value=fake_venv),
        mock.patch.object(agent, "_is_installed_in_venv", return_value=False),
        mock.patch("serve_llm.agents.ensure_managed_venv", return_value=fake_venv) as ensure_venv,
        mock.patch("serve_llm.agents.subprocess.check_call") as check_call,
        mock.patch("serve_llm.agents.resolve_cuda_env") as resolve_cuda,
        mock.patch("serve_llm.agents.ensure_cxx_compiler", return_value={}),
      ):
        resolve_cuda.return_value = mock.MagicMock(
          source="existing",
          cuda_home="/usr/local/cuda",
          version="12.6",
          env_updates={},
        )
        agent.ensure(upgrade=False)
        updates = agent.prepare_env(argparse.Namespace(cuda_env="auto"))

      ensure_venv.assert_called_once_with(fake_venv)
      expected_py = os.path.join(fake_venv, "bin", "python")
      check_call.assert_called_once_with(
        [expected_py, "-m", "pip", "install", "--progress-bar", "off", "vllm"]
      )
      resolve_cuda.assert_called_once_with("auto", python_exe=expected_py)
      self.assertTrue(updates["PATH"].startswith(os.path.join(fake_venv, "bin")))

  def test_sglang_build_command_targets_managed_venv_on_system_python(self) -> None:
    agent = SGLangAgent()
    fake_venv = "/tmp/serve-llm-test-venv"
    with (
      mock.patch("serve_llm.agents.is_isolated_python_env", return_value=False),
      mock.patch.object(agent, "_is_installed", return_value=False),
      mock.patch("serve_llm.agents.managed_venv_dir", return_value=fake_venv),
    ):
      cmd = agent.build_command(_make_args(backend="sglang"), [])
    self.assertEqual(cmd[0], os.path.join(fake_venv, "bin", "python"))
    self.assertEqual(cmd[1:4], ["-m", "sglang.launch_server", "--model-path"])


if __name__ == "__main__":
  unittest.main()
