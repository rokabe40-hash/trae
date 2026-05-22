"""Synthesis Agent — generates precise answers grounded in retrieved context."""

from dataclasses import dataclass, field


@dataclass
class SynthesisResult:
    question: str
    answer: str
    confidence: float
    used_context_ids: list[str] = field(default_factory=list)
    needs_more_context: bool = False


SYNTHESIS_SYSTEM_PROMPT = """\
You are a precise technical answer generator. Answer the question STRICTLY based on the
provided context snippets. Rules:
1. Every claim must be supported by at least one context snippet
2. If the context is insufficient to answer fully, set needs_more_context=true and
   explain what additional information is needed
3. Do NOT use your own knowledge — only use the provided context
4. Output JSON: {"answer": "...", "confidence": 0.0-1.0, "used_context_ids": [...],
   "needs_more_context": false}
"""


class SynthesisAgent:
    """Generates grounded answers from retrieved context for a single sub-question."""

    def __init__(self, llm):
        self.llm = llm

    async def synthesize(
        self, question: str, context_snippets: list[dict]
    ) -> SynthesisResult:
        context_text = "\n\n---\n\n".join(
            f"[id:{c['id']}] {c['content']}" for c in context_snippets
        )
        response = await self.llm.invoke(
            SYNTHESIS_SYSTEM_PROMPT,
            f"Context:\n{context_text}\n\nQuestion: {question}",
            response_format="json",
        )
        return SynthesisResult(
            question=question,
            answer=response["answer"],
            confidence=response["confidence"],
            used_context_ids=response.get("used_context_ids", []),
            needs_more_context=response.get("needs_more_context", False),
        )
