"""Final Synthesis Agent — assembles verified answers into a structured response."""

from dataclasses import dataclass, field


@dataclass
class FinalSynthesisResult:
    question: str
    answer: str
    citations: list[dict] = field(default_factory=list)


FINAL_SYNTHESIS_SYSTEM_PROMPT = """\
You are the final synthesis agent. Combine the verified sub-answers into a single
structured response for the user. Rules:
1. Do not introduce new facts beyond the verified answers.
2. Preserve citation markers already present in sub-answers.
3. Keep the output concise, with clear sections when multiple sub-answers exist.

Output JSON: {"answer": "..."}
"""


class FinalSynthesisAgent:
    """Assembles verified answers into the final response."""

    def __init__(self, llm=None):
        self.llm = llm

    async def synthesize(
        self, question: str, verified_items: list[dict]
    ) -> FinalSynthesisResult:
        if not self.llm:
            return FinalSynthesisResult(
                question=question,
                answer=self._assemble_fallback(verified_items),
                citations=self._collect_citations(verified_items),
            )

        evidence_text = self._build_evidence_text(verified_items)
        response = await self.llm.invoke(
            FINAL_SYNTHESIS_SYSTEM_PROMPT,
            f"Question: {question}\n\nVerified answers:\n{evidence_text}",
            response_format="json",
        )
        answer = response.get("answer") if isinstance(response, dict) else None
        if not answer:
            answer = self._assemble_fallback(verified_items)

        return FinalSynthesisResult(
            question=question,
            answer=answer,
            citations=self._collect_citations(verified_items),
        )

    def _assemble_fallback(self, verified_items: list[dict]) -> str:
        if not verified_items:
            return ""
        if len(verified_items) == 1:
            return verified_items[0].get("answer", "")

        parts = []
        for item in verified_items:
            question = item.get("question", "")
            answer = item.get("answer", "")
            parts.append(f"## {question}\n{answer}")
        return "\n\n".join(parts)

    def _collect_citations(self, verified_items: list[dict]) -> list[dict]:
        collected = []
        seen: set[str] = set()
        for item in verified_items:
            for c in item.get("citations", []):
                key = f"{c.get('source')}:{c.get('chunk')}"
                if key in seen:
                    continue
                seen.add(key)
                collected.append(c)
        return collected

    def _build_evidence_text(self, verified_items: list[dict]) -> str:
        blocks = []
        for item in verified_items:
            q = item.get("question", "")
            a = item.get("answer", "")
            blocks.append(f"- {q}\n{a}")
        return "\n\n".join(blocks)
