"""LLM wrapper that records usage and timing metrics to a RunLogger."""

from __future__ import annotations

import json
import time
from typing import Any

from src.core.run_logger import RunLogger


class LoggedLLM:
    """Wraps an LLM client and logs prompt/completion usage."""

    def __init__(self, llm: Any, run_logger: RunLogger, name: str):
        self.llm = llm
        self.run_logger = run_logger
        self.name = name
        self._is_logged_llm = True

    async def invoke(
        self, system_prompt: str, user_prompt: str, response_format: str = "json"
    ) -> Any:
        start = time.perf_counter()
        response = await self.llm.invoke(system_prompt, user_prompt, response_format=response_format)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        usage = self._extract_usage(response)
        prompt_chars = len(system_prompt) + len(user_prompt)
        completion_chars = len(self._safe_serialize(response))
        estimated = False

        if usage is None:
            usage = {
                "prompt_tokens": max(1, prompt_chars // 4),
                "completion_tokens": max(1, completion_chars // 4),
            }
            estimated = True

        self.run_logger.event(
            "llm_call",
            {
                "llm": self.name,
                "response_format": response_format,
                "elapsed_ms": elapsed_ms,
                "prompt_chars": prompt_chars,
                "completion_chars": completion_chars,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "estimated": estimated,
            },
        )
        return response

    def _extract_usage(self, response: Any) -> dict[str, int] | None:
        if isinstance(response, dict):
            usage = response.get("usage") or response.get("_usage")
            if isinstance(usage, dict):
                return {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                }
            if usage and hasattr(usage, "prompt_tokens"):
                return {
                    "prompt_tokens": getattr(usage, "prompt_tokens"),
                    "completion_tokens": getattr(usage, "completion_tokens"),
                }
        return None

    def _safe_serialize(self, response: Any) -> str:
        try:
            if isinstance(response, dict):
                return json.dumps(response, ensure_ascii=True)
            return str(response)
        except Exception:
            return ""
