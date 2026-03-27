"""LLM-based answer generation with context injection and source citations."""

import logging

from openai import OpenAI

from .config import RAGConfig
from .document_loader import Document

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.

Rules:
1. Answer ONLY based on the provided context. If the context doesn't contain the answer, say so.
2. Cite your sources by referencing the source document and chunk.
3. Be concise and accurate.
4. If multiple sources agree, synthesize them into a coherent answer."""

CONTEXT_TEMPLATE = """Context:
{context}

---

Question: {question}

Answer based on the context above. Cite sources using [Source: filename, chunk N]."""


class RAGGenerator:
    """Generate answers using retrieved context and an LLM."""

    def __init__(self, config: RAGConfig) -> None:
        self.client = OpenAI(api_key=config.api_key)
        self.model = config.chat_model
        self.config = config

    def generate(
        self,
        question: str,
        context_documents: list[Document],
        temperature: float = 0.0,
    ) -> str:
        """Generate an answer grounded in the retrieved context."""
        context = self._format_context(context_documents)
        user_message = CONTEXT_TEMPLATE.format(context=context, question=question)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,
        )

        answer = response.choices[0].message.content or ""
        logger.info("Generated answer (%d chars) for: %s", len(answer), question[:50])
        return answer

    @staticmethod
    def _format_context(documents: list[Document]) -> str:
        """Format retrieved documents into a context string."""
        parts = []
        for i, doc in enumerate(documents):
            source = doc.metadata.get("source", "unknown")
            chunk_idx = doc.metadata.get("chunk_index", "?")
            parts.append(
                f"[Source {i+1}: {source}, chunk {chunk_idx}]\n{doc.content}"
            )
        return "\n\n".join(parts)
