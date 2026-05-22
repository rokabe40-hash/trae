"""LangGraph state graph — orchestrates the full 6-agent pipeline."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.agents.router import QueryComplexity, QueryIntentRouter, RouterResult
from src.agents.task_decomposer import (
    DecompositionResult,
    SourceType,
    SubQuestion,
    TaskDecomposer,
)
from src.agents.final_synthesis_agent import FinalSynthesisAgent, FinalSynthesisResult
from src.agents.synthesis_agent import SynthesisAgent, SynthesisResult
from src.agents.verification_agent import VerificationAgent, VerificationResult
from src.core.logging_llm import LoggedLLM
from src.core.run_logger import RunLogger
from src.retrieval.multi_source_fusion import FusedResult, MultiSourceFusion


class PipelineStage(Enum):
    ROUTING = "routing"
    DECOMPOSING = "decomposing"
    RETRIEVING = "retrieving"
    SYNTHESIZING = "synthesizing"
    VERIFYING = "verifying"
    FINAL_ASSEMBLY = "final_assembly"
    DONE = "done"


@dataclass
class PipelineState:
    question: str
    stage: PipelineStage = PipelineStage.ROUTING
    router_result: RouterResult | None = None
    decomposition: DecompositionResult | None = None
    sub_answers: dict[str, SynthesisResult] = field(default_factory=dict)
    verified_answers: dict[str, VerificationResult] = field(default_factory=dict)
    fused_contexts: dict[str, FusedResult] = field(default_factory=dict)
    final_synthesis_result: FinalSynthesisResult | None = None
    final_answer: str = ""
    citations: list[dict] = field(default_factory=list)
    error: str | None = None


class KnowledgeSynthPipeline:
    """Orchestrates the 6-agent pipeline for knowledge retrieval and reasoning."""

    def __init__(
        self,
        router_llm,
        decomposer_llm,
        synthesis_llm,
        verification_llm,
        fusion: MultiSourceFusion,
        final_synthesis_llm=None,
        run_logger: RunLogger | None = None,
    ):
        self.run_logger = run_logger
        self.router = QueryIntentRouter(self._wrap_llm(router_llm, "router"))
        self.decomposer = TaskDecomposer(self._wrap_llm(decomposer_llm, "decomposer"))
        self.synthesis = SynthesisAgent(self._wrap_llm(synthesis_llm, "synthesis"))
        self.verification = VerificationAgent(
            self._wrap_llm(verification_llm, "verification")
        )
        self.final_synthesis = FinalSynthesisAgent(
            self._wrap_llm(final_synthesis_llm, "final_synthesis")
        )
        self.fusion = fusion
        if self.run_logger and getattr(self.fusion, "run_logger", None) is None:
            self.fusion.run_logger = self.run_logger

    async def run(self, question: str) -> PipelineState:
        state = PipelineState(question=question)
        self._log_event("run_start", {"question": question})

        # Stage 1: Route
        state.stage = PipelineStage.ROUTING
        self._log_stage(state.stage, "start")
        state.router_result = await self.router.route(question)
        self._log_stage(
            state.stage,
            "end",
            {
                "complexity": state.router_result.complexity.value,
                "requires_decomposition": state.router_result.requires_decomposition,
            },
        )

        if state.router_result.complexity == QueryComplexity.SIMPLE:
            result = await self._run_simple_pipeline(state)
        else:
            result = await self._run_complex_pipeline(state)
        self._log_event(
            "run_end",
            {
                "final_answer_chars": len(result.final_answer),
                "citations": len(result.citations),
            },
        )
        return result

    async def _run_simple_pipeline(self, state: PipelineState) -> PipelineState:
        """Fast path: single retrieval -> synthesize -> verify."""
        state.stage = PipelineStage.RETRIEVING
        self._log_stage(state.stage, "start")
        fused = await self.fusion.retrieve_and_fuse(
            state.question,
            [SourceType.DOC],
            top_k=5,
        )
        state.fused_contexts["Q0"] = fused
        self._log_stage(state.stage, "end", {"chunks": len(fused.chunks)})

        state.stage = PipelineStage.SYNTHESIZING
        self._log_stage(state.stage, "start")
        synth = await self.synthesis.synthesize(state.question, fused.chunks)
        state.sub_answers["Q0"] = synth
        self._log_stage(
            state.stage,
            "end",
            {"confidence": synth.confidence, "needs_more_context": synth.needs_more_context},
        )

        state.stage = PipelineStage.VERIFYING
        self._log_stage(state.stage, "start")
        verified = await self.verification.verify(synth.answer, fused.chunks)
        state.verified_answers["Q0"] = verified
        self._log_stage(
            state.stage,
            "end",
            {
                "factuality_score": verified.factuality_score,
                "consistency_score": verified.consistency_score,
            },
        )

        state.stage = PipelineStage.FINAL_ASSEMBLY
        self._log_stage(state.stage, "start")
        final_items = self._build_final_items(state)
        final = await self.final_synthesis.synthesize(state.question, final_items)
        state.final_synthesis_result = final
        state.final_answer = final.answer
        state.citations = final.citations
        self._log_stage(state.stage, "end", {"final_answer_chars": len(final.answer)})
        state.stage = PipelineStage.DONE
        return state

    async def _run_complex_pipeline(self, state: PipelineState) -> PipelineState:
        """Full multi-hop pipeline with DAG decomposition."""
        # Stage 2: Decompose
        state.stage = PipelineStage.DECOMPOSING
        self._log_stage(state.stage, "start")
        state.decomposition = await self.decomposer.decompose(state.question)
        levels = self.decomposer.topological_order(state.decomposition)
        self._log_stage(
            state.stage,
            "end",
            {"sub_questions": len(state.decomposition.sub_questions)},
        )

        for level in levels:
            # Stage 3: Parallel retrieval per level
            state.stage = PipelineStage.RETRIEVING
            self._log_stage(state.stage, "start")
            for sq in level:
                fused = await self.fusion.retrieve_and_fuse(
                    sq.question,
                    sq.source_types,
                    top_k=10,
                )
                state.fused_contexts[sq.id] = fused
            self._log_stage(
                state.stage,
                "end",
                {"level_size": len(level)},
            )

            # Stage 4: Synthesize
            state.stage = PipelineStage.SYNTHESIZING
            self._log_stage(state.stage, "start")
            for sq in level:
                context = state.fused_contexts[sq.id].chunks
                synth = await self.synthesis.synthesize(sq.question, context)
                state.sub_answers[sq.id] = synth

                if synth.needs_more_context:
                    fused = await self.fusion.retrieve_and_fuse(
                        sq.question,
                        sq.source_types,
                        top_k=15,
                    )
                    synth = await self.synthesis.synthesize(sq.question, fused.chunks)
                    state.sub_answers[sq.id] = synth
            self._log_stage(state.stage, "end", {"level_size": len(level)})

            # Stage 5: Verify
            state.stage = PipelineStage.VERIFYING
            self._log_stage(state.stage, "start")
            for sq in level:
                context = state.fused_contexts[sq.id].chunks
                verified = await self.verification.verify(
                    state.sub_answers[sq.id].answer, context
                )
                state.verified_answers[sq.id] = verified
            self._log_stage(state.stage, "end", {"level_size": len(level)})

        # Stage 6: Final assembly
        state.stage = PipelineStage.FINAL_ASSEMBLY
        self._log_stage(state.stage, "start")
        final_items = self._build_final_items(state)
        final = await self.final_synthesis.synthesize(state.question, final_items)
        state.final_synthesis_result = final
        state.final_answer = final.answer
        state.citations = final.citations
        self._log_stage(state.stage, "end", {"final_answer_chars": len(final.answer)})
        state.stage = PipelineStage.DONE
        return state

    def _wrap_llm(self, llm: Any, name: str) -> Any:
        if llm is None or not self.run_logger:
            return llm
        if getattr(llm, "_is_logged_llm", False):
            return llm
        return LoggedLLM(llm, self.run_logger, name)

    def _log_stage(
        self, stage: PipelineStage, action: str, data: dict[str, Any] | None = None
    ) -> None:
        if not self.run_logger:
            return
        payload = {"stage": stage.value, "action": action}
        if data:
            payload.update(data)
        self.run_logger.event("stage", payload)

    def _log_event(self, name: str, data: dict[str, Any]) -> None:
        if not self.run_logger:
            return
        self.run_logger.event(name, data)

    def _build_final_items(self, state: PipelineState) -> list[dict]:
        items: list[dict] = []
        if state.decomposition:
            for sq in state.decomposition.sub_questions:
                verified = state.verified_answers.get(sq.id)
                if not verified:
                    continue
                items.append(
                    {
                        "question": sq.question,
                        "answer": verified.verified_answer,
                        "citations": [
                            {
                                "text": c.text,
                                "source": c.source_id,
                                "chunk": c.chunk_id,
                            }
                            for c in verified.citations
                        ],
                    }
                )
            return items

        verified = state.verified_answers.get("Q0")
        if verified:
            items.append(
                {
                    "question": state.question,
                    "answer": verified.verified_answer,
                    "citations": [
                        {"text": c.text, "source": c.source_id, "chunk": c.chunk_id}
                        for c in verified.citations
                    ],
                }
            )
        return items
