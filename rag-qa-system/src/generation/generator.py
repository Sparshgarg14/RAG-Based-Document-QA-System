"""
generation/generator.py

Takes retrieved context chunks and a question,
builds a grounded answer using an LLM.

Key design: the prompt explicitly tells the LLM to
answer ONLY from context, and say "I don't know" if
the answer isn't there. This is what faithfulness measures.
"""

from dataclasses import dataclass, field
from typing import List

from langchain.schema import Document
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from loguru import logger


RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a precise question-answering assistant. "
        "Answer the user's question using ONLY the provided context. "
        "If the context does not contain enough information to answer, "
        "say: 'I don't have enough information in the provided documents to answer this.' "
        "Do not use any prior knowledge. "
        "Be concise and factual."
    )),
    ("human", (
        "Context:\n"
        "---\n"
        "{context}\n"
        "---\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )),
])


@dataclass
class RAGResponse:
    question: str
    answer: str
    source_documents: List[Document]
    rewritten_query: str = ""

    @property
    def sources(self) -> List[str]:
        """Deduplicated list of source filenames."""
        seen = set()
        out = []
        for doc in self.source_documents:
            src = doc.metadata.get("source", "unknown")
            if src not in seen:
                seen.add(src)
                out.append(src)
        return out

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "rewritten_query": self.rewritten_query,
            "num_chunks_used": len(self.source_documents),
        }


class Generator:
    """Generates grounded answers from retrieved context."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self.chain = RAG_PROMPT | self.llm

    def generate(
        self,
        question: str,
        context_docs: List[Document],
        rewritten_query: str = "",
    ) -> RAGResponse:
        context_text = self._format_context(context_docs)
        logger.debug(f"Generating answer for: '{question}' ({len(context_docs)} chunks)")

        result = self.chain.invoke({
            "context": context_text,
            "question": question,
        })

        return RAGResponse(
            question=question,
            answer=result.content.strip(),
            source_documents=context_docs,
            rewritten_query=rewritten_query,
        )

    def _format_context(self, docs: List[Document]) -> str:
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            parts.append(f"[{i}] (Source: {source})\n{doc.page_content}")
        return "\n\n".join(parts)
