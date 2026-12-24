"""Unit tests for serve_llm.cli."""

import argparse
import os
import sys
import unittest
from unittest import mock

from serve_llm.agents import ModelSizeEstimate, VLLMAgent
from serve_llm.cli import (
  _GIB,
  check_vram_fit,
  get_gpu_count,
  get_gpu_vram_bytes,
  get_host_ip,
  mask_cmd,
  parse_args,
  print_endpoint_info,
)


class TestCLI(unittest.TestCase):
  """Tests for CLI parsing, GPU detection, masking, and VRAM checks."""

  def test_get_gpu_vram_and_count_respects_cuda_visible_devices(self) -> None:
    smi_out = "24576\n24576\n49152\n"
    with mock.patch("subprocess.check_output", return_value=smi_out):
      with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,2"}):
        vram = get_gpu_vram_bytes()
        self.assertEqual(len(vram), 2)
        self.assertEqual(vram[0], 24576 * 1024 * 1024)
        self.assertEqual(vram[1], 49152 * 1024 * 1024)
        self.assertEqual(get_gpu_count(vram), 2)

      with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}):
        self.assertEqual(get_gpu_vram_bytes(), [])

  def test_parse_args_empty_env_and_no_abbrev(self) -> None:
    env = {
      "LLM_PORT": "",
      "LLM_GPU_UTIL": "",
      "LLM_GPU_LAYERS": "",
      "LLM_MAX_LEN": "",
      "LLM_BACKEND": "",
    }
    argv = ["serve-llm", "--list-models", "--max", "123"]
    with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(sys, "argv", argv):
      args, extra, agent = parse_args(detected_gpus=1)
    self.assertEqual(args.port, 8000)
    self.assertEqual(args.backend, "vllm")
    self.assertIsNone(args.explicit_model)
    self.assertEqual(args.tensor_parallel_size, 1)
    self.assertEqual(args.log_level, "INFO")
    self.assertEqual(args.log_targets, "STDERR")
    self.assertEqual(args.cuda_env, "auto")
    self.assertTrue(args.list_models)
    self.assertEqual(extra, ["--max", "123"])
    self.assertIsInstance(agent, VLLMAgent)

  def test_parse_args_invalid_env_errors(self) -> None:
    with (
        mock.patch.dict(os.environ, {"LLM_PORT": "not-an-int"}, clear=False),
        mock.patch.object(sys, "argv", ["serve-llm"]),
        mock.patch("sys.stderr"),
        self.assertRaises(SystemExit),
    ):
      parse_args(detected_gpus=1)

  def test_mask_cmd(self) -> None:
    cmd = ["vllm", "serve", "m", "--api-key", "secret1", "--api-key=secret2"]
    self.assertEqual(
      mask_cmd(cmd),
      ["vllm", "serve", "m", "--api-key", "***", "--api-key=***"],
    )

  def test_check_vram_fit_rejects_oversized_unless_skipped(self) -> None:
    agent = mock.MagicMock(spec=VLLMAgent)
    agent.name = "vllm"
    agent.estimate_model_size.return_value = ModelSizeEstimate(
      weight_bytes=32 * _GIB,
      source="hf-api",
      details="test",
    )
    args = argparse.Namespace(
      model="org/big-model",
      tensor_parallel_size=1,
      skip_vram_check=False,
    )
    with self.assertRaises(RuntimeError):
      check_vram_fit(agent, args, [24 * _GIB])

    args.skip_vram_check = True
    est = check_vram_fit(agent, args, [24 * _GIB])
    self.assertIsNotNone(est)

    args.skip_vram_check = False
    agent.estimate_model_size.return_value = ModelSizeEstimate(
      weight_bytes=14 * _GIB,
      source="hf-api",
      details="test",
    )
    est_ok = check_vram_fit(agent, args, [24 * _GIB])
    self.assertIsNotNone(est_ok)

  def test_get_host_ip(self) -> None:
    fake_sock = mock.MagicMock()
    fake_sock.__enter__.return_value = fake_sock
    fake_sock.getsockname.return_value = ("10.20.30.40", 12345)
    with mock.patch("socket.socket", return_value=fake_sock):
      self.assertEqual(get_host_ip(), "10.20.30.40")

    with (
        mock.patch("socket.socket", side_effect=OSError("no net")),
        mock.patch("socket.gethostbyname", return_value="127.0.1.1"),
    ):
      self.assertEqual(get_host_ip(), "127.0.0.1")

  def test_print_endpoint_info(self) -> None:
    args = argparse.Namespace(
      host="0.0.0.0",
      port=8000,
      model="org/model",
      served_model_name="alias",
      api_key="tok",
    )
    with (
        mock.patch("serve_llm.cli.get_host_ip", return_value="10.20.30.40"),
        mock.patch.dict(
          os.environ,
          {
            "RUNPOD_PUBLIC_IP": "1.2.3.4",
            "RUNPOD_TCP_PORT_8000": "12345"
          },
          clear=False,
        ),
        self.assertLogs(level="INFO") as cm,
    ):
      print_endpoint_info(args)
    output = "\n".join(cm.output)
    self.assertIn("http://10.20.30.40:8000/v1", output)
    self.assertIn("model: alias", output)
    self.assertIn("auth: bearer token (--api-key)", output)
    self.assertIn("http://1.2.3.4:12345/v1", output)
    self.assertIn("ssh -L 8000:127.0.0.1:8000", output)


if __name__ == "__main__":
  unittest.main()
