"""OpenAI-compatible LLM client used when --real is passed to the demo."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from src.core.config import LLMConfig


class RealLLM:
    """Thin wrapper around an OpenAI-compatible chat completions endpoint."""

    def __init__(self, config: LLMConfig, name: str = ""):
        self.config = config
        self.name = name

    async def invoke(
        self, system_prompt: str, user_prompt: str, response_format: str = "json"
    ) -> Any:
        api_key = self.config.api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
        base_url = self.config.base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL", "https://api.openai.com/v1")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

        if response_format == "json":
            body["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=body,
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"LLM call failed ({resp.status_code}): {resp.text[:500]}"
                )

        data = resp.json()
        choice = data["choices"][0]
        text = choice["message"]["content"]

        parsed = self._parse_json(text)
        if isinstance(parsed, dict):
            parsed["usage"] = data.get("usage", {})
        return parsed

    def _parse_json(self, text: str) -> Any:
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"answer": text}
