"""Multi-backend OpenAI-compatible LLM server launcher."""

from serve_llm.agents import (
  AGENTS,
  LlamaCppAgent,
  ModelInfo,
  ModelSizeEstimate,
  ServingAgent,
  SGLangAgent,
  VLLMAgent,
  get_agent,
)
from serve_llm.cli import main

__version__ = "0.1.2"
__all__ = [
  "AGENTS",
  "LlamaCppAgent",
  "ModelInfo",
  "ModelSizeEstimate",
  "SGLangAgent",
  "ServingAgent",
  "VLLMAgent",
  "__version__",
  "get_agent",
  "main",
]
