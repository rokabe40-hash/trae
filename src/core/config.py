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
    provider = _env("KSYNTH_PROVIDER", "openai")
    api_key = _env("KSYNTH_API_KEY") or _env("OPENAI_API_KEY")
    base_url = _env("KSYNTH_BASE_URL") or _env("OPENAI_BASE_URL")

    def _llm(agent: str, default_model: str) -> LLMConfig:
        return LLMConfig(
            provider=provider,
            model=_env(f"KSYNTH_MODEL_{agent.upper()}", default_model),
            api_key=api_key,
            base_url=base_url,
        )

    return PipelineConfig(
        router=_llm("router", "gpt-4o-mini"),
        decomposer=_llm("decomposer", "gpt-4o"),
        synthesis=_llm("synthesis", "gpt-4o"),
        verification=_llm("verification", "claude-sonnet-4-6"),
        final_synthesis=_llm("final_synthesis", "gpt-4o"),
    )
