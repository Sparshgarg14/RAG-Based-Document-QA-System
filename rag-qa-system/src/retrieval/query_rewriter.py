"""
retrieval/query_rewriter.py

Optional query expansion step before retrieval.
Rephrases the user query to improve vector search recall.

Why this matters in interviews: shows you understand that naive
RAG fails when users ask vague or short questions.
"""

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from loguru import logger


REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a search query optimizer. "
        "Your job is to rewrite a user's question into a clear, "
        "keyword-rich search query that will retrieve the best "
        "documents from a vector database. "
        "Output ONLY the rewritten query, nothing else."
    )),
    ("human", "Original question: {question}\n\nRewritten query:"),
])


class QueryRewriter:
    """
    Rewrites user queries to improve retrieval quality.

    Example:
        Input:  "what does it do?"
        Output: "describe the main functionality and purpose of the system"
    """

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
        self.llm = ChatOpenAI(model=model, temperature=temperature)
        self.chain = REWRITE_PROMPT | self.llm

    def rewrite(self, question: str) -> str:
        logger.debug(f"Rewriting query: '{question}'")
        result = self.chain.invoke({"question": question})
        rewritten = result.content.strip()
        logger.debug(f"Rewritten: '{rewritten}'")
        return rewritten
