"""Configuration via environment variables with sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.0
    max_tokens: int = 4096

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)


@dataclass
class PipelineConfig:
    router: LLMConfig = field(default_factory=lambda: LLMConfig(model="gpt-4o-mini"))
    decomposer: LLMConfig = field(default_factory=lambda: LLMConfig(model="gpt-4o"))
    synthesis: LLMConfig = field(default_factory=lambda: LLMConfig(model="gpt-4o"))
    verification: LLMConfig = field(default_factory=lambda: LLMConfig(model="claude-sonnet-4-6"))
    final_synthesis: LLMConfig = field(default_factory=lambda: LLMConfig(model="gpt-4o"))


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def load_config() -> PipelineConfig:
    provider = _env("KSYNTH_PROVIDER") or (_env("DEEPSEEK_API_KEY") and "deepseek") or "openai"
    api_key = _env("KSYNTH_API_KEY") or _env("OPENAI_API_KEY") or _env("DEEPSEEK_API_KEY")
    base_url = (
        _env("KSYNTH_BASE_URL")
        or _env("OPENAI_BASE_URL")
        or (_env("DEEPSEEK_API_KEY") and "https://api.deepseek.com/v1")
    )
    default_model = "deepseek-chat" if _env("DEEPSEEK_API_KEY") else "gpt-4o"

    def _llm(agent: str, fallback: str) -> LLMConfig:
        return LLMConfig(
            provider=provider,
            model=_env(f"KSYNTH_MODEL_{agent.upper()}", fallback),
            api_key=api_key,
            base_url=base_url,
        )

    return PipelineConfig(
        router=_llm("router", default_model),
        decomposer=_llm("decomposer", default_model),
        synthesis=_llm("synthesis", default_model),
        verification=_llm("verification", default_model),
        final_synthesis=_llm("final_synthesis", default_model),
    )
