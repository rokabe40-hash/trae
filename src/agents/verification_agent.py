"""Verification Agent — fact-checks answers and annotates citations."""

from dataclasses import dataclass, field


@dataclass
class Citation:
    text: str
    source_id: str
    chunk_id: str
    relevance_score: float


@dataclass
class VerificationResult:
    original_answer: str
    verified_answer: str
    factuality_score: float
    consistency_score: float
    citations: list[Citation] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


VERIFICATION_SYSTEM_PROMPT = """\
You are a rigorous fact-checker for AI-generated answers. Given an answer and its source
contexts, verify every claim:

1. Check each factual assertion against the source contexts
2. Flag any claim that cannot be traced to a source
3. Check for consistency across multiple claims (no contradictions)
4. Annotate each sentence with its source citation

Output JSON:
{
  "verified_answer": "the answer with [citation:X] markers inserted",
  "factuality_score": 0.0-1.0,
  "consistency_score": 0.0-1.0,
  "citations": [{"text": "quoted source text", "source_id": "...", "chunk_id": "..."}],
  "issues": ["list of any problems found"]
}
"""


class VerificationAgent:
    """Verifies answer factuality and annotates with source citations."""

    def __init__(self, llm):
        self.llm = llm

    async def verify(
        self, answer: str, context_snippets: list[dict]
    ) -> VerificationResult:
        context_text = "\n\n---\n\n".join(
            f"[id:{c['id']}] {c['content']}" for c in context_snippets
        )
        response = await self.llm.invoke(
            VERIFICATION_SYSTEM_PROMPT,
            f"Contexts:\n{context_text}\n\nAnswer to verify:\n{answer}",
            response_format="json",
        )
        return VerificationResult(
            original_answer=answer,
            verified_answer=response["verified_answer"],
            factuality_score=response["factuality_score"],
            consistency_score=response["consistency_score"],
            citations=[
                Citation(
                    text=c["text"],
                    source_id=c["source_id"],
                    chunk_id=c["chunk_id"],
                    relevance_score=c.get("relevance_score", 0.0),
                )
                for c in response.get("citations", [])
            ],
            issues=response.get("issues", []),
        )
