"""Task Decomposer — breaks complex questions into a DAG of atomic sub-questions."""

from dataclasses import dataclass, field
from enum import Enum


class SourceType(Enum):
    DOC = "document"
    CODE = "code_repo"
    DB = "database_schema"
    CHAT = "chat_log"


@dataclass
class SubQuestion:
    id: str
    question: str
    source_types: list[SourceType] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)


@dataclass
class DecompositionResult:
    original_question: str
    sub_questions: list[SubQuestion]
    reasoning_chain: str


DECOMPOSER_SYSTEM_PROMPT = """\
You are an expert at breaking down complex technical questions into atomic sub-questions.

Given a complex question, decompose it into a DAG of sub-questions. Each sub-question should:
1. Be answerable from a single knowledge source type
2. Be as atomic as possible (one fact per question)
3. Declare dependencies on other sub-questions when its answer depends on prior results

Output JSON:
{
  "sub_questions": [
    {
      "id": "Q1",
      "question": "...",
      "source_types": ["document", "code_repo", "database_schema", "chat_log"],
      "depends_on": []
    }
  ],
  "reasoning_chain": "Step-by-step explanation of the decomposition logic"
}

Rules:
- source_types for each sub-question should be the MOST LIKELY single source type, not all of them
- Prefer parallelizable sub-questions (no dependencies) when possible
- Max 6 sub-questions
"""


class TaskDecomposer:
    """Decomposes complex questions into a DAG of atomic sub-questions."""

    def __init__(self, llm):
        self.llm = llm

    async def decompose(self, question: str) -> DecompositionResult:
        response = await self.llm.invoke(
            DECOMPOSER_SYSTEM_PROMPT,
            f"Complex question: {question}",
            response_format="json",
        )
        sub_questions = [
            SubQuestion(
                id=sq["id"],
                question=sq["question"],
                source_types=[SourceType(st) for st in sq["source_types"]],
                depends_on=sq.get("depends_on", []),
            )
            for sq in response["sub_questions"]
        ]
        return DecompositionResult(
            original_question=question,
            sub_questions=sub_questions,
            reasoning_chain=response.get("reasoning_chain", ""),
        )

    def topological_order(self, result: DecompositionResult) -> list[list[SubQuestion]]:
        """Return sub-questions grouped by execution level (parallel groups)."""
        levels: list[list[SubQuestion]] = []
        remaining = {sq.id: sq for sq in result.sub_questions}
        solved: set[str] = set()

        while remaining:
            current_level = [
                sq for sq in remaining.values()
                if set(sq.depends_on).issubset(solved)
            ]
            if not current_level:
                break
            levels.append(current_level)
            for sq in current_level:
                solved.add(sq.id)
                del remaining[sq.id]

        return levels
