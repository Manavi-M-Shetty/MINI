# app/services/rag.py
from __future__ import annotations
 
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple
 
from sentence_transformers import SentenceTransformer
 
from app.agents.base import BaseAgent
from app.config import settings
from app.services.cache import cache_service
from app.services.llm_google import google_llm
from app.services.reranker import reranker
from app.services.vector_store import vector_store
 
logger = logging.getLogger("uvicorn.error")
 
RAG_DEBUG = os.getenv("RAG_DEBUG", "false").lower() == "true"
FALLBACK = "I couldn't find that in the internal company documents."
CACHE_VARIANT = getattr(settings, "cache_version", "v200")
 
ENABLE_BM25 = os.getenv("ENABLE_BM25", "false").lower() == "true"
try:
    if ENABLE_BM25:
        from app.services.bm25 import bm25_service  # type: ignore
    else:
        bm25_service = None
except Exception:
    bm25_service = None
 
 
STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are",
    "what", "how", "steps", "step", "please", "give", "me", "tell", "about", "explain",
    "can", "you", "i", "we", "our", "my", "your", "this", "that", "it", "do", "does",
    "show", "list", "find", "get",
}
 
FOCUS_EXCLUDE = {
    "agent", "desktop", "application", "system", "page", "screen",
    "click", "select", "choose", "open", "enter", "menu", "tab", "option", "button",
    "use", "using", "view",
    "change", "configure", "setup", "set", "steps", "step", "how",
}
 
INITIALISM_STOPWORDS = set(STOPWORDS) | {
    "login", "log", "signin", "sign", "station", "ldap", "password", "username", "credential",
}
 
 
def _looks_like_fallback_text(ans: str) -> bool:
    if not ans:
        return True
    t = ans.strip().lower()
    t = t.replace("couldn’t", "couldn't")
    t = re.sub(r"\s+", " ", t).rstrip(" >\t\r\n")
    fb = FALLBACK.strip().lower()
    return t == fb or t.startswith(fb)
 
 
class RAGPipeline:
    def __init__(self) -> None:
        self.embedding_model = SentenceTransformer(settings.embedding_model)
 
    # -------------------------
    # Debug helpers
    # -------------------------
    def _preview(self, text: str, n: int = 220) -> str:
        text = (text or "").replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        return text[:n]
 
    def _log_chunks(
        self,
        label: str,
        docs: List[str],
        metas: List[Dict[str, Any]],
        scores: Optional[List[float]] = None,
        k: int = 5,
    ) -> None:
        if not RAG_DEBUG:
            return
        logger.info("==== %s (top %d / %d) ====", label, min(k, len(docs)), len(docs))
        for i, (d, m) in enumerate(list(zip(docs, metas))[:k], start=1):
            s = ""
            if scores is not None and (i - 1) < len(scores):
                s = f" score={scores[i-1]:.6f}"
            logger.info(
                "%s #%d%s source=%s section=%s chunk_index=%s preview=%r",
                label,
                i,
                s,
                m.get("source"),
                m.get("section"),
                m.get("chunk_index"),
                self._preview(d),
            )
 
    # -------------------------
    # Tokenization / normalization
    # -------------------------
    def _normalize_token(self, t: str) -> str:
        t = (t or "").strip().lower()
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            return t[:-1]
        return t
 
    def _tokens(self, text: str) -> List[str]:
        toks = re.findall(r"[a-z0-9]+", (text or "").lower())
        return [self._normalize_token(t) for t in toks if t]
 
    def _content_tokens(self, text: str) -> List[str]:
        toks = self._tokens(text)
        return [t for t in toks if t and t not in STOPWORDS]
 
    def _clean_query_for_retrieval(self, q: str) -> str:
        cleaned = " ".join(self._content_tokens(q)).strip()
        return cleaned or (q.strip() if q else "")
 
    def _focus_terms(self, query: str) -> List[str]:
        toks = self._content_tokens(query)
        out: List[str] = []
        seen = set()
        for t in toks:
            if t in FOCUS_EXCLUDE:
                continue
            if len(t) >= 5 and t not in seen:
                seen.add(t)
                out.append(t)
        return out[:6]
 
    # -------------------------
    # Retrieval helpers
    # -------------------------
    def _embed_query(self, text: str) -> List[float]:
        text = (text or "").strip()
        if "bge" in (settings.embedding_model or "").lower():
            text = f"query: {text}"
        emb = self.embedding_model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return emb[0].tolist()
 
    def _query_variants(self, q: str) -> List[str]:
        q = (q or "").strip()
        if not q:
            return []
        cleaned = self._clean_query_for_retrieval(q)
        variants = [q]
        if cleaned and cleaned.lower() != q.lower():
            variants.append(cleaned)
 
        ql = q.lower()
        if "login" in ql:
            variants.append(re.sub(r"\blogin\b", "log in", q, flags=re.IGNORECASE))
        if "log in" in ql:
            variants.append(re.sub(r"\blog\s+in\b", "login", q, flags=re.IGNORECASE))
 
        out: List[str] = []
        seen = set()
        for v in variants:
            vv = v.strip()
            if not vv:
                continue
            key = vv.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(vv)
        return out
 
    def _merge_unique(
        self,
        docs_a: List[str],
        metas_a: List[Dict[str, Any]],
        docs_b: List[str],
        metas_b: List[Dict[str, Any]],
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        seen = set()
        out_docs: List[str] = []
        out_metas: List[Dict[str, Any]] = []
        for d, m in list(zip(docs_a, metas_a)) + list(zip(docs_b, metas_b)):
            key = (m.get("source"), m.get("chunk_index"))
            if key in seen:
                continue
            seen.add(key)
            out_docs.append(d)
            out_metas.append(m)
        return out_docs, out_metas
 
    def _source_ext_ok(self, meta: Dict[str, Any], agent: BaseAgent) -> bool:
        if not agent.allowed_doc_types:
            return True
        src = (meta.get("source") or "").lower()
        doc_type = (meta.get("doc_type") or "").lower()
 
        if doc_type and doc_type in agent.allowed_doc_types:
            return True
        for ext in agent.allowed_doc_types:
            if src.endswith(f".{ext}"):
                return True
        return False
 
    # -------------------------
    # How-to detection
    # -------------------------
    def _looks_like_howto(self, q: str) -> bool:
        ql = (q or "").lower()
        if any(k in ql for k in ["log in", "login", "sign in", "signin"]):
            return True
        if re.search(r"\bhow\s+(do|does|can)\b", ql):
            return True
        return any(k in ql for k in ["how to", "steps", "procedure", "step-by-step", "set up", "setup", "configure"])
 
    # -------------------------
    # Extractive draft builders
    # -------------------------
    def _extract_bullets(self, text: str, max_items: int = 40) -> List[str]:
        items: List[str] = []
 
        # line bullets
        for ln in (text or "").splitlines():
            t = ln.strip()
            if t.startswith("- "):
                b = t[2:].strip()
                if b:
                    items.append(b)
            elif t.startswith("•"):
                b = t.lstrip("•").strip()
                if b:
                    items.append(b)
            if len(items) >= max_items:
                return items
 
        # inline bullets: "... such as: - A - B - C"
        if not items:
            for ln in (text or "").splitlines():
                if " - " not in ln:
                    continue
                ll = ln.lower()
                if ":" not in ln and "such as" not in ll:
                    continue
                parts = [p.strip() for p in ln.split(" - ")]
                for p in parts[1:]:
                    if 2 <= len(p) <= 120:
                        items.append(p)
                    if len(items) >= max_items:
                        return items
 
        return items
 
    def _humanize(self, s: str) -> str:
        t = re.sub(r"\s+", " ", (s or "")).strip()
        t = re.sub(
            r"^Click\s+displayed\s+on\s+the\s+calendar\.?$",
            "On the calendar, click the add icon/button.",
            t,
            flags=re.IGNORECASE,
        )
        if t and not re.search(r"[.!?]$", t):
            t += "."
        return t
 
    def _draft_procedure(self, combined: str) -> Optional[str]:
        bullets = self._extract_bullets(combined, max_items=50)
        if len(bullets) < 2:
            return None
        steps = [self._humanize(b) for b in bullets]
        return "\n".join(f"{i}. {st}" for i, st in enumerate(steps, start=1)).strip()
 
    def _draft_overview(self, combined: str) -> Optional[str]:
        if not combined.strip():
            return None
        flat = re.sub(r"\s+", " ", combined).strip()
        sents = re.split(r"(?<=[.!?])\s+", flat)
        overview = " ".join(sents[:2]).strip()[:350].strip()
 
        bullets = self._extract_bullets(combined, max_items=6)
        out: List[str] = []
        if overview:
            out.append(overview)
        if bullets:
            out.append("")
            out.extend(f"- {self._humanize(b).rstrip('.')}" for b in bullets[:6])
        return "\n".join(out).strip() if out else None
 
    # -------------------------
    # LLM prompt helpers
    # -------------------------
    def _extract_final(self, text: str) -> str:
        if not text:
            return ""
        m = re.search(r"<final>\s*(.*?)\s*</final>", text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            return m.group(1).strip()
        m2 = re.search(r"<final>\s*(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
        if m2:
            return m2.group(1).strip()
        return text.strip()
 
    def _format_answer(self, text: str) -> str:
        if not text:
            return ""
        t = text.strip()
        t = re.sub(r"^\s*answer:\s*", "", t, flags=re.IGNORECASE).strip()
        t = re.sub(r"(?m)^\s*\*\s+", "- ", t)
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        return t
 
    def _llm_answer(self, query: str, context: str, draft: str) -> str:
        system_prompt = (
            "You are an internal company documentation assistant.\n"
            "You must answer using ONLY the provided CONTEXT.\n"
            "\n"
            "If the CONTEXT does not contain the answer, output EXACTLY:\n"
            f"{FALLBACK}\n"
            "\n"
            "Answer style rules:\n"
            "1) If the question is Yes/No (starts with Can/Does/Do/Is/Are/Will/Should/Could), "
            "the first line MUST start with exactly 'Yes.' or 'No.' and one short sentence explanation.\n"
            "2) Otherwise start with a 1–2 sentence direct answer (no preface like 'Based on the context').\n"
            "3) Then include up to 5 bullets with key details.\n"
            "4) If the question asks for steps/procedure, output a numbered list (1., 2., 3.), one step per line.\n"
            "\n"
            "Grounding rules:\n"
            "- Do NOT invent UI labels, buttons, settings, or steps.\n"
            "- If a detail is not stated in CONTEXT, say 'Not specified in the guide.'\n"
            "- Combine relevant info across multiple CONTEXT chunks; do not answer using only the first chunk.\n"
            "- Remove document formatting: do NOT copy headings like '## ...' into the final answer.\n"
            "- Do NOT mention the word CONTEXT or sources.\n"
            "\n"
            "Output format:\n"
            "Return ONLY the final answer wrapped once like this:\n"
            "<final>...your answer...</final>\n"
            "Do not include any other <final> tags anywhere."
    )
        user_prompt = (
            f"QUESTION:\n{query}\n\n"
            f"DRAFT (may be empty):\n{draft.strip() if draft else ''}\n\n"
            f"CONTEXT:\n{context}\n"
        )
        raw = google_llm.generate(system_prompt, user_prompt)
        ans = self._format_answer(self._extract_final(raw))
        return ans.strip()
 
    # -------------------------
    # Main
    # -------------------------
    def run(self, query: str, agent: BaseAgent) -> Dict[str, Any]:
        query = query or ""
        normalized_query = query.lower().strip()
        retrieval_query = self._clean_query_for_retrieval(query)
        is_howto = self._looks_like_howto(query)
 
        if RAG_DEBUG:
            logger.info("RAG query=%r retrieval_query=%r agent=%s", query, retrieval_query, agent.name)
            logger.info("BM25 enabled=%s", bm25_service is not None)
 
        # Cache
        cached = cache_service.get(agent.name, CACHE_VARIANT, normalized_query)
        if cached and cached.get("answer") and cached.get("answer") != FALLBACK:
            return {**cached, "cached": True}
 
        # Retrieve
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []
 
        for qv in self._query_variants(query):
            q_emb = self._embed_query(qv)
            r = vector_store.query(q_emb, n_results=agent.top_k_retrieval, where=agent.retrieval_where)
            docs_v = (r.get("documents") or [[]])[0]
            metas_v = (r.get("metadatas") or [[]])[0]
            documents, metadatas = self._merge_unique(documents, metadatas, docs_v, metas_v)
 
        if bm25_service is not None:
            try:
                bm_docs, bm_metas = bm25_service.query(  # type: ignore[attr-defined]
                    retrieval_query, top_k=agent.top_k_retrieval, where=agent.retrieval_where
                )
                documents, metadatas = self._merge_unique(documents, metadatas, bm_docs, bm_metas)
            except Exception as e:
                logger.warning("BM25 query failed (ignored): %s", str(e))
 
        if not documents:
            return {"answer": FALLBACK, "citations": [], "agent": agent.name, "query_type": "unknown", "cached": False}
 
        # Filter doc types
        filtered_docs: List[str] = []
        filtered_metas: List[Dict[str, Any]] = []
        for d, m in zip(documents, metadatas):
            if self._source_ext_ok(m, agent):
                filtered_docs.append(d)
                filtered_metas.append(m)
 
        if not filtered_docs:
            return {"answer": FALLBACK, "citations": [], "agent": agent.name, "query_type": "unknown", "cached": False}
 
        # Rerank
        reranked = reranker.rerank(query, filtered_docs, filtered_metas, top_k=agent.top_k_final)
        if not reranked:
            return {"answer": FALLBACK, "citations": [], "agent": agent.name, "query_type": "unknown", "cached": False}
 
        if RAG_DEBUG:
            rr_docs = [d for (d, _m, _s) in reranked]
            rr_metas = [m for (_d, m, _s) in reranked]
            rr_scores = [float(s) for (_d, _m, s) in reranked]
            self._log_chunks("RERANK", rr_docs, rr_metas, scores=rr_scores, k=5)
 
        # Select context chunks (multi-chunk for every query)
        best_doc, best_meta, _best_score = reranked[0]
        best_source = best_meta.get("source")
        best_section = best_meta.get("section")
 
        if is_howto:
            same_section = [r for r in reranked if r[1].get("source") == best_source and r[1].get("section") == best_section]
            use = same_section[:4] if same_section else reranked[:4]
            use.sort(key=lambda x: int(x[1].get("chunk_index") or 0))
        else:
            use = reranked[:4]
 
        context = "\n\n---\n\n".join((d or "").strip() for (d, _m, _s) in use).strip()
 
        citations = [{"source": best_source or "unknown", "page": None, "section": best_section}]
 
        # Build extractive DRAFT (for rewrite)
        draft = self._draft_procedure(context) if is_howto else self._draft_overview(context)
        draft = draft or ""
 
        # Always call LLM
        try:
            answer = self._llm_answer(query, context=context, draft=draft)
        except Exception:
            logger.exception("LLM generation failed")
            # If LLM fails, return draft if we have it; else fallback
            answer = draft.strip() or FALLBACK
 
        # If LLM outputs fallback but we have a draft, do a rewrite-only second pass
        if _looks_like_fallback_text(answer) and draft.strip():
            try:
                answer2 = self._llm_answer(
                    query="Rewrite the DRAFT to be clear and friendly. Do NOT output the fallback sentence.",
                    context=context,
                    draft=draft,
                )
                if not _looks_like_fallback_text(answer2):
                    answer = answer2
                else:
                    answer = draft.strip()
            except Exception:
                answer = draft.strip()
 
        # Final fallback handling
        if _looks_like_fallback_text(answer):
            return {"answer": FALLBACK, "citations": [], "agent": agent.name, "query_type": "unknown", "cached": False}
 
        response: Dict[str, Any] = {
            "answer": answer.strip(),
            "citations": citations,
            "agent": agent.name,
            "query_type": "unknown",
            "cached": False,
        }
        cache_service.set(agent.name, CACHE_VARIANT, normalized_query, response)
        return response
 
 
rag_pipeline = RAGPipeline()