import logging
import re
from pathlib import Path
from typing import BinaryIO

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


# French medical section markers — used for semantic chunking
_FRENCH_SECTION_RE = re.compile(
    r"(?i)(\n\s*(?:chapitre|section|partie|article|§)\s+[\dIVXivx]+\.?[^\n]*\n)",
)


class IngestionService:
    """
    Loads PDF / DOCX files, applies chunking, returns chunks ready for the
    vector store. Supports two strategies:
      - recursive: standard RecursiveCharacterTextSplitter (fast, reliable)
      - semantic:  split on French section headers first, then recursively
    """

    def __init__(self):
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", " "],
            length_function=len,
        )

    # ── Public ─────────────────────────────────────────────────────────────────

    def ingest_file(
        self,
        file_path: str,
        filename: str,
        strategy: str = "semantic",
    ) -> list[dict]:
        """
        Returns list of {"text": str, "metadata": dict}.
        metadata includes: source, filename, chunk_index, strategy, page (if PDF).
        """
        suffix = Path(filename).suffix.lower()

        if suffix == ".pdf":
            raw_docs = self._load_pdf(file_path)
        elif suffix in (".docx", ".doc"):
            raw_docs = self._load_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        full_text = "\n\n".join(d.page_content for d in raw_docs)
        page_map = {i: doc.metadata.get("page", i) for i, doc in enumerate(raw_docs)}

        if strategy == "semantic":
            chunks = self._semantic_chunk(full_text)
        else:
            chunks = self.recursive_splitter.split_text(full_text)

        result = []
        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            result.append(
                {
                    "text": chunk.strip(),
                    "metadata": {
                        "filename": filename,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "strategy": strategy,
                        "char_count": len(chunk),
                    },
                }
            )

        logger.info(f"Ingested '{filename}': {len(result)} chunks (strategy={strategy})")
        return result

    # ── Loaders ────────────────────────────────────────────────────────────────

    def _load_pdf(self, path: str):
        loader = PyPDFLoader(path)
        return loader.load()

    def _load_docx(self, path: str):
        loader = Docx2txtLoader(path)
        return loader.load()

    # ── Chunking ───────────────────────────────────────────────────────────────

    def _semantic_chunk(self, text: str) -> list[str]:
        """
        Split on French section headers, then recursively chunk each section
        to respect the max chunk_size. This preserves medical document structure.
        """
        # Split on detected section headers
        parts = _FRENCH_SECTION_RE.split(text)
        sections = []
        buffer = ""
        for part in parts:
            if _FRENCH_SECTION_RE.match(part):
                if buffer.strip():
                    sections.append(buffer.strip())
                buffer = part
            else:
                buffer += part
        if buffer.strip():
            sections.append(buffer.strip())

        # If no headers detected, fall back to recursive
        if len(sections) <= 1:
            return self.recursive_splitter.split_text(text)

        # Recursively chunk each section
        final_chunks = []
        for section in sections:
            if len(section) <= settings.chunk_size:
                final_chunks.append(section)
            else:
                final_chunks.extend(self.recursive_splitter.split_text(section))

        return final_chunks
