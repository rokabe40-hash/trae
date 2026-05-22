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
    # --- Routing ---
    {
        "id": "doc-001",
        "content": (
            "Query Intent Router classifies incoming user questions by query type "
            "(factual, analytical, diagnostic, howto), complexity level (simple, moderate, complex), "
            "and domain tags (e.g. backend, infra, data-pipeline). A question is classified as complex "
            "when it spans multiple systems, time ranges, or requires correlating multiple pieces of "
            "evidence. Only complex questions trigger the full DAG decomposition pipeline; "
            "simple queries take a fast path with single retrieval and synthesis."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-001",
    },
    {
        "id": "doc-002",
        "content": (
            "Task Decomposer breaks complex diagnostic questions into a directed acyclic graph (DAG) "
            "of atomic sub-questions. Each sub-question declares its target knowledge source type "
            "(document, code_repo, database_schema, or chat_log), dependencies on prior sub-questions, "
            "and is constrained to be answerable from a single source. The decomposer enforces a maximum "
            "of 6 sub-questions and prefers parallelizable sub-questions with no dependencies when possible. "
            "After decomposition, topological_sort groups sub-questions into execution levels — all "
            "sub-questions within a level execute in parallel across their respective retrievers."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-002",
    },
    # --- Retrieval & Fusion ---
    {
        "id": "doc-003",
        "content": (
            "MultiSourceFusion orchestrates parallel retrieval across four specialized knowledge sources: "
            "document knowledge base (semantic search with vector embeddings), code repository "
            "(AST-aware semantic retrieval for source code), database schema graph (relationship-aware "
            "schema lookup), and chat logs (time-weighted retrieval prioritizing recent discussions). "
            "Retrieval results are fused using Reciprocal Rank Fusion (RRF) with k=60, which merges "
            "ranked lists from multiple retrievers without requiring score calibration. An optional "
            "Cross-Encoder Reranker then refines the top candidates for relevance."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-003",
    },
    {
        "id": "doc-004",
        "content": (
            "The retrieval pipeline employs a three-tier caching strategy to reduce latency and API costs. "
            "Level 1 caches final answers for identical queries (answer-level cache). Level 2 caches "
            "intermediate retrieval results keyed by query hash (retrieval-result cache). Level 3 caches "
            "embedding vectors to avoid re-encoding duplicate text (embedding cache). The system integrates "
            "CDC (Change Data Capture) pipelines to listen for knowledge source changes and incrementally "
            "re-index affected documents, ensuring retrieved context stays current with sub-second freshness."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-004",
    },
    # --- Synthesis ---
    {
        "id": "doc-005",
        "content": (
            "Synthesis Agent generates precise technical answers strictly grounded in retrieved context. "
            "It follows three rules: (1) every claim must be supported by at least one context snippet, "
            "(2) if the provided context is insufficient to answer fully, it sets needs_more_context=true "
            "and explains what additional information is required, triggering a supplementary retrieval "
            "with expanded top_k=15, (3) it must not use its own parametric knowledge — only the provided "
            "context snippets are admissible as evidence. Each synthesis result includes a confidence "
            "score between 0.0 and 1.0 and a list of used_context_ids for traceability."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-005",
    },
    # --- Verification ---
    {
        "id": "doc-006",
        "content": (
            "Verification Agent performs rigorous fact-checking on synthesized answers. It executes "
            "four verification steps: (1) checks each factual assertion against the source contexts, "
            "(2) flags any claim that cannot be traced to a source document, (3) checks for internal "
            "consistency across multiple claims to detect contradictions, (4) annotates each sentence "
            "with its source citation using [citation:X] markers. Output includes a factuality_score "
            "(0.0–1.0), consistency_score (0.0–1.0), a list of Citation objects each containing the "
            "quoted source text, source_id, chunk_id, and relevance_score, and a list of any issues found."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-006",
    },
    {
        "id": "doc-007",
        "content": (
            "Citation traceability is a core design principle of KnowledgeSynth. Every assertion in "
            "the final answer can be traced back to its originating document, paragraph, and ingestion "
            "timestamp. The verification agent embeds citation markers directly into the verified answer "
            "text, and the Final Synthesis Agent preserves these markers when assembling the complete "
            "response. This ensures 100% answer traceability for compliance-sensitive enterprise "
            "scenarios such as audit logging, regulatory reviews, and incident postmortems."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-007",
    },
    # --- Final Assembly ---
    {
        "id": "doc-008",
        "content": (
            "Final Synthesis Agent assembles all verified sub-answers into a single structured response "
            "following DAG topological order. It collects citations from all verification steps, "
            "deduplicates them by source:chunk key, and preserves the [citation:X] markers already "
            "embedded in sub-answers. It does not introduce new facts beyond the verified answers. "
            "The output includes a structured answer body, a full reasoning chain showing how sub-answers "
            "were combined, a consolidated citation table, and an overall confidence score."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-008",
    },
    # --- Pipeline Observability ---
    {
        "id": "doc-009",
        "content": (
            "KnowledgeSynth emits structured JSONL run logs for full pipeline observability. Each log "
            "file records per-stage events (routing, decomposing, retrieving, synthesizing, verifying, "
            "final_assembly) with timestamps, per-LLM-call metrics (prompt_tokens, completion_tokens, "
            "elapsed_ms, estimated flag), retrieval fusion breakdowns by source type, and verification "
            "scores (factuality_score, consistency_score). A built-in log summarizer aggregates token "
            "consumption, call counts, per-agent elapsed time, and estimated API cost."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-009",
    },
    # --- Multi-hop Reasoning ---
    {
        "id": "doc-010",
        "content": (
            "Complex diagnostic questions like 'Was the payment service success rate drop last week "
            "related to a K8s configuration change?' require multi-hop reasoning across heterogeneous "
            "knowledge sources. KnowledgeSynth decomposes this into sub-questions: (Q1) what was the "
            "payment service success rate trend last week? (documents), (Q2) what K8s config changes "
            "were deployed last week? (code_repo), (Q3) is there a known correlation between the "
            "specific config change and success rate degradation? (database_schema + chat_log). "
            "The DAG ensures Q3 only executes after Q1 and Q2 resolve, then the Synthesis Agent "
            "correlates the evidence and the Verification Agent confirms causal linkage before "
            "the Final Synthesis Agent produces the diagnostic report."
        ),
        "source_id": "knowledge-synth-docs",
        "chunk_id": "doc-010",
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
