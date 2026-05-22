"""Query Intent Router — classifies user questions and decides routing strategy."""

from dataclasses import dataclass, field
from enum import Enum


class QueryComplexity(Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class QueryType(Enum):
    FACTUAL = "factual"
    ANALYTICAL = "analytical"
    DIAGNOSTIC = "diagnostic"
    HOWTO = "howto"


@dataclass
class RouterResult:
    query_type: QueryType
    domain_tags: list[str] = field(default_factory=list)
    complexity: QueryComplexity = QueryComplexity.SIMPLE
    requires_decomposition: bool = False
    reasoning: str = ""


ROUTER_SYSTEM_PROMPT = """\
Analyze the user's question and output JSON with these fields:
- query_type: "factual" | "analytical" | "diagnostic" | "howto"
- domain_tags: list of relevant domains (e.g. ["backend", "infra", "data-pipeline"])
- complexity: "simple" | "moderate" | "complex"
- requires_decomposition: true if the question needs multi-step reasoning
- reasoning: brief explanation (one sentence)

A question is "complex" when it spans multiple systems, time ranges, or requires correlating
multiple pieces of evidence. Only complex questions need decomposition.
"""


class QueryIntentRouter:
    """Routes user questions to the appropriate processing pipeline."""

    def __init__(self, llm):
        self.llm = llm

    async def route(self, question: str) -> RouterResult:
        response = await self.llm.invoke(
            ROUTER_SYSTEM_PROMPT,
            f"Question: {question}",
            response_format="json",
        )
        return RouterResult(
            query_type=QueryType(response["query_type"]),
            domain_tags=response.get("domain_tags", []),
            complexity=QueryComplexity(response["complexity"]),
            requires_decomposition=response["requires_decomposition"],
            reasoning=response.get("reasoning", ""),
        )
