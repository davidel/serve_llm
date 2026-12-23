"""Unit tests for serve_llm.logging."""

import logging
import os
import re
import tempfile
import unittest

from serve_llm.logging import GlogFormatter, fatal, parse_log_targets, setup_logging


class TestLogging(unittest.TestCase):
  """Tests for glog-style logging setup and formatting."""

  def tearDown(self) -> None:
    root = logging.getLogger()
    for h in root.handlers[:]:
      root.removeHandler(h)
      if isinstance(h.formatter, GlogFormatter):
        h.close()

  def test_glog_formatter(self) -> None:
    formatter = GlogFormatter()
    record = logging.LogRecord(
      name="test",
      level=logging.WARNING,
      pathname="/tmp/example.py",
      lineno=42,
      msg="line1\nline2",
      args=(),
      exc_info=None,
    )
    formatted = formatter.format(record)
    lines = formatted.splitlines()
    self.assertEqual(len(lines), 2)
    pattern = r"^W\d{4} \d{2}:\d{2}:\d{2}\.\d{6} \d+ example:42\] line[12]$"
    self.assertRegex(lines[0], re.compile(pattern))
    self.assertRegex(lines[1], re.compile(pattern))

  def test_parse_log_targets(self) -> None:
    self.assertEqual(parse_log_targets(""), ["STDERR"])
    self.assertEqual(parse_log_targets("STDERR, /tmp/a.log, STDERR"), ["STDERR", "/tmp/a.log"])

  def test_setup_logging_stderr_and_file(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      log_path = os.path.join(tmpdir, "sub", "serve.log")
      setup_logging(level="INFO", destinations=f"STDERR,{log_path}")
      logging.info("hello glog")
      setup_logging(level="DEBUG", destinations=f"STDERR,{log_path}")
      logging.debug("debug glog")

      with open(log_path, encoding="utf-8") as f:
        content = f.read()
      self.assertIn("hello glog", content)
      self.assertIn("debug glog", content)

  def test_fatal_logs_and_raises(self) -> None:
    setup_logging(level="INFO", destinations="STDERR")
    with self.assertLogs(level="CRITICAL") as cm:
      with self.assertRaises(RuntimeError):
        fatal("boom")
    self.assertTrue(any("boom" in line for line in cm.output))


if __name__ == "__main__":
  unittest.main()
