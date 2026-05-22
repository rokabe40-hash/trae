"""CLI demo entrypoint for the KnowledgeSynth pipeline.

Usage:
  # Mock mode (default)
  python -m src.demo_cli --question "How does routing work?"

  # Real LLM mode (requires KSYNTH_API_KEY or OPENAI_API_KEY env var)
  python -m src.demo_cli --question "How does routing work?" --real
"""

import argparse
import asyncio
from dataclasses import dataclass
from typing import Any

from src.agents.task_decomposer import SourceType
from src.core.agent_graph import KnowledgeSynthPipeline
from src.core.config import load_config
from src.core.real_llm import RealLLM
from src.core.run_logger import RunLogger
from src.retrieval.multi_source_fusion import BaseRetriever, MultiSourceFusion, RetrievalResult


DEMO_SNIPPETS = [
    {
        "id": "doc-001",
        "content": "Query Intent Router classifies the question and decides complexity.",
        "source_id": "demo-doc",
        "chunk_id": "doc-001",
    },
    {
        "id": "doc-002",
        "content": "Task Decomposer splits complex questions into a DAG of sub-questions.",
        "source_id": "demo-doc",
        "chunk_id": "doc-002",
    },
    {
        "id": "doc-003",
        "content": "Synthesis Agent generates answers grounded in retrieved context.",
        "source_id": "demo-doc",
        "chunk_id": "doc-003",
    },
    {
        "id": "doc-004",
        "content": "Verification Agent checks factuality and annotates citations.",
        "source_id": "demo-doc",
        "chunk_id": "doc-004",
    },
]


class DemoRetriever(BaseRetriever):
    """Simple in-memory retriever for demo purposes."""

    def __init__(self, source_type: SourceType, chunks: list[dict]):
        super().__init__(source_type)
        self._chunks = chunks

    async def retrieve(self, query: str, top_k: int = 10) -> RetrievalResult:
        keywords = [w.lower() for w in query.split() if len(w) > 2]
        ranked = []
        for chunk in self._chunks:
            text = chunk.get("content", "").lower()
            score = sum(1 for k in keywords if k in text)
            ranked.append((score, chunk))
        ranked.sort(key=lambda x: x[0], reverse=True)
        selected = [c for _, c in ranked[:top_k]] if ranked else self._chunks[:top_k]
        return RetrievalResult(source_type=self.source_type, query=query, chunks=selected)


@dataclass
class MockUsage:
    prompt_tokens: int
    completion_tokens: int


class MockLLM:
    """Deterministic mock LLM to make the demo runnable without external APIs."""

    async def invoke(
        self, system_prompt: str, user_prompt: str, response_format: str = "json"
    ) -> dict[str, Any]:
        if "Analyze the user's question" in system_prompt or "query_type" in system_prompt:
            complexity = "complex" if " and " in user_prompt.lower() else "simple"
            return {
                "query_type": "analytical",
                "domain_tags": ["knowledge-base"],
                "complexity": complexity,
                "requires_decomposition": complexity == "complex",
                "reasoning": "Mock routing based on simple heuristic.",
                "_usage": MockUsage(prompt_tokens=120, completion_tokens=40),
            }

        if "breaking down complex technical questions" in system_prompt:
            return {
                "sub_questions": [
                    {
                        "id": "Q1",
                        "question": "What is the role of the router?",
                        "source_types": ["document"],
                        "depends_on": [],
                    },
                    {
                        "id": "Q2",
                        "question": "How does verification ensure factuality?",
                        "source_types": ["document"],
                        "depends_on": [],
                    },
                ],
                "reasoning_chain": "Split into two atomic checks.",
                "_usage": MockUsage(prompt_tokens=160, completion_tokens=80),
            }

        if "precise technical answer generator" in system_prompt:
            return {
                "answer": "Based on context, the agent roles are described in the docs.",
                "confidence": 0.71,
                "used_context_ids": ["doc-001"],
                "needs_more_context": False,
                "_usage": MockUsage(prompt_tokens=220, completion_tokens=90),
            }

        if "rigorous fact-checker" in system_prompt:
            return {
                "verified_answer": "Based on context, the agent roles are described in the docs. [citation:doc-001]",
                "factuality_score": 0.9,
                "consistency_score": 0.9,
                "citations": [
                    {
                        "text": "Query Intent Router classifies the question and decides complexity.",
                        "source_id": "demo-doc",
                        "chunk_id": "doc-001",
                        "relevance_score": 0.9,
                    }
                ],
                "issues": [],
                "_usage": MockUsage(prompt_tokens=200, completion_tokens=70),
            }

        if "final synthesis agent" in system_prompt.lower():
            return {
                "answer": "Final answer: the pipeline stages are routed, decomposed, retrieved, synthesized, and verified.",
                "_usage": MockUsage(prompt_tokens=180, completion_tokens=60),
            }

        return {"answer": "Mock response", "_usage": MockUsage(0, 0)}


def _build_pipeline(
    log_dir: str, enable_log: bool, use_real: bool = False
) -> tuple[KnowledgeSynthPipeline, RunLogger]:
    run_logger = RunLogger(log_dir=log_dir, enabled=enable_log)

    if use_real:
        config = load_config()
        if not config.router.api_key:
            raise RuntimeError(
                "Real LLM mode requires KSYNTH_API_KEY or OPENAI_API_KEY env var. "
                "Or install: conda install -c conda-forge httpx python-dotenv"
            )
        router_llm = RealLLM(config.router, "router")
        decomposer_llm = RealLLM(config.decomposer, "decomposer")
        synthesis_llm = RealLLM(config.synthesis, "synthesis")
        verification_llm = RealLLM(config.verification, "verification")
        final_synthesis_llm = RealLLM(config.final_synthesis, "final_synthesis")
    else:
        llm = MockLLM()
        router_llm = decomposer_llm = synthesis_llm = verification_llm = final_synthesis_llm = llm

    retrievers = {
        SourceType.DOC: DemoRetriever(SourceType.DOC, DEMO_SNIPPETS),
    }
    fusion = MultiSourceFusion(retrievers, run_logger=run_logger)
    pipeline = KnowledgeSynthPipeline(
        router_llm=router_llm,
        decomposer_llm=decomposer_llm,
        synthesis_llm=synthesis_llm,
        verification_llm=verification_llm,
        final_synthesis_llm=final_synthesis_llm,
        fusion=fusion,
        run_logger=run_logger,
    )
    return pipeline, run_logger


async def _run(question: str, log_dir: str, enable_log: bool, use_real: bool = False) -> None:
    pipeline, run_logger = _build_pipeline(log_dir, enable_log, use_real)
    state = await pipeline.run(question)
    print("\n=== FINAL ANSWER ===\n")
    print(state.final_answer)
    if state.citations:
        print("\n=== CITATIONS ===\n")
        for c in state.citations:
            print(f"- {c.get('source')}#{c.get('chunk')}: {c.get('text')}")
    if run_logger.enabled and run_logger.path:
        print("\n=== RUN LOG ===\n")
        print(str(run_logger.path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KnowledgeSynth demo CLI")
    parser.add_argument(
        "--question",
        default="Explain how routing and verification work in the pipeline",
        help="Question to run through the demo pipeline",
    )
    parser.add_argument(
        "--log-dir",
        default="logs",
        help="Directory for JSONL run logs",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable run logging",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use real LLM (requires KSYNTH_API_KEY or OPENAI_API_KEY env var)",
    )
    args = parser.parse_args()
    asyncio.run(_run(args.question, args.log_dir, not args.no_log, args.real))


if __name__ == "__main__":
    main()
