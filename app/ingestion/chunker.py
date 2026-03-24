# app/ingestion/chunker.py
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any, Tuple, Optional
import os
import re

HEADER_RE = re.compile(r"(?m)^(#{1,6})\s+(.+?)\s*$")


class DocumentChunker:
    """
    Section-first chunking:
      1) Split document into sections by markdown headings (#..######)
      2) Chunk within each section (overlap stays within the section)
      3) Prepend section_path into each chunk text to strengthen retrieval
    """

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 80):
        # Do NOT include heading separators here; we split by headings first.
        self.inner_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n- ", "\n", ". ", " ", ""],
        )

    def _split_sections(self, text: str) -> List[Dict[str, Any]]:
        text = (text or "").strip()
        matches = list(HEADER_RE.finditer(text))
        if not matches:
            return [{"level": 0, "title": None, "path": None, "body": text}]

        sections: List[Dict[str, Any]] = []
        stack: List[Tuple[int, str]] = []

        for i, m in enumerate(matches):
            level = len(m.group(1))
            title = m.group(2).strip()

            # maintain heading stack (hierarchical path)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            path = " > ".join(t for (_lvl, t) in stack)

            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()

            sections.append({"level": level, "title": title, "path": path, "body": body})

        return sections

    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        meta0 = (metadata or {}).copy()

        # Infer doc_type from source if missing
        meta0.setdefault(
            "doc_type",
            os.path.splitext(str(meta0.get("source") or ""))[1].lstrip(".").lower() or None,
        )

        # Defaults
        meta0.setdefault("page", None)
        meta0.setdefault("department", "general")
        meta0.setdefault("access_scope", "internal")

        sections = self._split_sections(text)

        chunked_docs: List[Tuple[str, Dict[str, Any]]] = []
        global_chunk_index = 0

        for section_index, sec in enumerate(sections):
            title: Optional[str] = sec.get("title")
            path: Optional[str] = sec.get("path")
            body: str = (sec.get("body") or "").strip()

            # Keep at least one chunk even if the section has no body
            parts = self.inner_splitter.split_text(body) if body else [""]

            for chunk_in_section, part in enumerate(parts):
                md = meta0.copy()
                md["chunk_index"] = global_chunk_index
                md["section_index"] = section_index
                md["chunk_in_section"] = chunk_in_section
                md["section"] = title or ""
                md["section_path"] = path or (title or "")

                # Put heading/path into the chunk text so embedding + BM25 latch onto it
                if md["section_path"]:
                    chunk_text = f"## {md['section_path']}\n\n{part}".strip()
                else:
                    chunk_text = (part or "").strip()

                if chunk_text:
                    chunked_docs.append((chunk_text, md))
                    global_chunk_index += 1

        return chunked_docs


chunker = DocumentChunker()