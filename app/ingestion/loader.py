from __future__ import annotations

from typing import Any, Dict, Tuple, List, Iterator
import os
import json

from pypdf import PdfReader
from docx import Document

# For ordered iteration of paragraphs + tables in a DOCX
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.table import CT_Tbl  # type: ignore
from docx.oxml.text.paragraph import CT_P  # type: ignore


class DocumentLoader:
    def load_file(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            return self._load_pdf(file_path)
        if ext == ".docx":
            return self._load_docx(file_path)
        if ext in [".txt", ".md"]:
            return self._load_text(file_path)
        if ext == ".json":
            return self._load_json(file_path)
        raise ValueError(f"Unsupported file type: {ext}")

    def _load_pdf(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        reader = PdfReader(file_path)
        parts = []
        for i, page in enumerate(reader.pages, start=1):
            t = ((page.extract_text() or "").strip())
            if t:
                # Add page marker so chunking has anchors
                parts.append(f"\n## Page {i}\n{t}")
        text = "\n\n".join(parts).strip()

        metadata = {
            "source": os.path.basename(file_path),
            "doc_type": "pdf",
            "pages": len(reader.pages),
        }
        return text, metadata

    def _iter_block_items(self, doc: Document) -> Iterator[Paragraph | Table]:
        """Yield paragraphs and tables in document order."""
        body = doc.element.body
        for child in body.iterchildren():
            if isinstance(child, CT_P):
                yield Paragraph(child, doc)
            elif isinstance(child, CT_Tbl):
                yield Table(child, doc)

    def _para_is_list(self, para: Paragraph) -> bool:
        try:
            return para._p.pPr is not None and para._p.pPr.numPr is not None
        except Exception:
            return False

    def _load_docx(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        doc = Document(file_path)
        out_lines: list[str] = []

        for block in self._iter_block_items(doc):
            if isinstance(block, Paragraph):
                t = (block.text or "").strip()
                if not t:
                    continue

                style_name = (getattr(block.style, "name", "") or "").lower()

                # Headings
                if "heading" in style_name:
                    out_lines.append(f"\n## {t}\n")
                    continue

                # Lists
                if self._para_is_list(block):
                    out_lines.append(f"- {t}")
                else:
                    out_lines.append(t)

            else:
                # Table -> convert to bullets
                table = block
                rows = []
                for row in table.rows:
                    cells = [(" ".join((c.text or "").split())).strip() for c in row.cells]
                    cells = [c for c in cells if c]
                    if not cells:
                        continue
                    rows.append(cells)

                if not rows:
                    continue

                out_lines.append("\n### Table\n")
                for r in rows:
                    if len(r) >= 2:
                        out_lines.append(f"- {r[0]}: {r[1]}")
                    else:
                        out_lines.append(f"- {r[0]}")

        text = "\n\n".join(out_lines).strip()

        metadata = {
            "source": os.path.basename(file_path),
            "doc_type": "docx",
        }
        return text, metadata

    def _load_text(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        metadata = {
            "source": os.path.basename(file_path),
            "doc_type": os.path.splitext(file_path)[1][1:],  # txt or md
        }
        return text, metadata

    def _load_json(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        """
        Q/A JSON format supported:
        [
          {"id": 1, "question": "...", "answer": "...", "source": "..."},
          ...
        ]
        Each entry becomes its own section for clean retrieval.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        sections: list[str] = []

        if isinstance(data, list) and all(isinstance(x, dict) for x in data):
            looks_like_qa = any(("question" in x and "answer" in x) for x in data)
            if looks_like_qa:
                for obj in data:
                    q = str(obj.get("question") or "").strip()
                    a = str(obj.get("answer") or "").strip()
                    if not q and not a:
                        continue

                    _id = obj.get("id", "")
                    src = str(obj.get("source") or "").strip()

                    title = q if q else f"Entry {_id}".strip()
                    meta_line = f"ID: {_id}" if _id != "" else "ID: (not provided)"
                    if src:
                        meta_line += f" | Source: {src}"

                    sections.append(f"## {title}\n{meta_line}\n\n{a}".strip())

                text = "\n\n".join(sections).strip()
            else:
                # Non-QA list: keep raw JSON
                text = "## JSON Document\n\n```json\n" + json.dumps(data, ensure_ascii=False, indent=2) + "\n```"
        else:
            # dict or other structures
            text = "## JSON Document\n\n```json\n" + json.dumps(data, ensure_ascii=False, indent=2) + "\n```"

        metadata = {
            "source": os.path.basename(file_path),
            "doc_type": "json",
        }
        return text, metadata


document_loader = DocumentLoader()