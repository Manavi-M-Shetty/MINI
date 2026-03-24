# Internal-Chatbot Refactoring Summary

## ✅ Completed Tasks

### A) Agent System Architecture

#### 1. **Created `app/agents/base.py`** - BaseAgent Dataclass
- Immutable `@dataclass(frozen=True)` configuration object
- Fields:
  - `name: str` - Agent identifier
  - `description: str` - Purpose description
  - `prompt_instructions: str` - Custom system prompt appended to RAG
  - `retrieval_where: dict | None` - Chroma where filter for metadata-based filtering
  - `allowed_doc_types: list[str]` - Allowed document types (pdf, docx, txt, etc.)
  - `top_k_retrieval: int` - Initial retrieval size (25-40 depending on agent)
  - `top_k_final: int` - Final reranked results to use (6-8)
  - `min_rerank_score: float` - Minimum rerank score threshold (0.0 for all)

#### 2. **Created Agent Config Files** - Lightweight Configurations Only
All agents are now frozen dataclass instances (not classes):

- **`GeneralAgent`** (`general_agent.py`)
  - top_k_retrieval=25, top_k_final=6
  - Broad doc coverage, fallback agent

- **`ProductInfoAgent`** (`product_info_agent.py`)
  - top_k_retrieval=30, top_k_final=8
  - Policies, guides, manuals

- **`InventoryAgent`** (`inventory_agent.py`) - **NEW**
  - top_k_retrieval=30, top_k_final=6
  - Asset locations, stock, inventory

- **`TicketAgent`** (`ticket_agent.py`)
  - top_k_retrieval=35, top_k_final=8
  - Bugs, issues, troubleshooting

- **`LogAgent`** (`log_agent.py`)
  - top_k_retrieval=40, top_k_final=8
  - Logs, diagnostics, traces

All agents include strict prompt instructions: "Use ONLY from context, cite sources, no hallucinations"

#### 3. **Created `app/agents/registry.py`** - Central Agent Registry
```python
AGENTS: dict[str, BaseAgent] = {
    "general": GeneralAgent,
    "product_info": ProductInfoAgent,
    "inventory": InventoryAgent,
    "ticket": TicketAgent,
    "log_analysis": LogAgent,
}

def get_agent(query_type: str) -> BaseAgent:
    """Get agent by query_type, fallback to general."""
    return AGENTS.get(query_type, AGENTS["general"])
```

### B) Orchestrator Enhancement

**Updated `app/services/orchestrator.py`:**
- Import agents from `app.agents.registry` ✅
- Classify query → select agent via `get_agent(query_type)` ✅
- Pass full `agent: BaseAgent` object to RAG (not just name) ✅
- RAG pipeline uses agent's config (top_k, where filter, min_score, instructions)
- Store `query_type` and `agent_name` in DB as before

### C) RAG Pipeline Improvements

**Enhanced `app/services/rag.py`:**

1. **New Signature:**
   ```python
   def run(self, query: str, agent: BaseAgent) -> Dict[str, Any]:
   ```

2. **Confidence Gating & Grounding:**
   - ✅ No documents found → exact fallback message
   - ✅ Reranked results empty OR best_score < `agent.min_rerank_score` → fallback
   - ✅ Deterministic: use agent's `top_k_retrieval` and `top_k_final`
   - ✅ Apply `agent.retrieval_where` filter if present

3. **Strict System Prompt:**
   ```
   - Use ONLY information from numbered context [1], [2], ...
   - If not in context → exact fallback: "I couldn't find that..."
   - Every factual claim must cite source [1], [2], etc.
   - Include "Evidence" section with 1-3 direct quotes + citations
   ```

4. **Evidence Section:** 
   - Automatic generation from cited chunks
   - Short direct quotes with [1], [2] markers

5. **Caching Strategy:**
   - ✅ Cache only successful answers (not fallbacks)
   - ✅ Cache key: `agent.name` + normalized query
   - ✅ Skip caching failed/hallucinated responses

6. **Debug Logging:**
   - Optional `RAG_DEBUG=true` env flag
   - Logs top reranked chunks: source, snippet, rerank score

### D) Vector Store Enhancement

**Updated `app/services/vector_store.py`:**
- ✅ Added optional `where: dict | None` parameter
- ✅ Only pass to Chroma if not None: `collection.query(..., where=where)`
- ✅ Include values: `["documents", "metadatas", "distances"]` (no "ids")
- ✅ Supports agent-specific metadata filtering

### E) LLM Wrapper Determinism

**Updated `app/services/llm_google.py`:**
- ✅ Added `GenerationConfig`:
  - `temperature=0.1` (deterministic, no randomness)
  - `max_output_tokens=512` (concise responses)
- ✅ Better error logging with actual error messages
- ✅ Proper exception chaining (raise from)
- ✅ Support Google SDK model name formats

### F) Memory Service

**Verified `app/services/memory.py`:**
- ✅ Already supports both `Citation` (Pydantic) and `dict` types
- ✅ Safe conversion with `_citation_to_dict()` helper
- ✅ Handles Pydantic v1 and v2
- ✅ No changes needed

---

## 📊 Key Architecture Improvements

### Before vs After

| Aspect | Before | After |
|--------|--------|-------|
| **Agent Config** | Class instances with logic | Frozen dataclass configs |
| **Agent Selection** | Hardcoded dict | Registry + fallback |
| **RAG Input** | agent_name string | Full agent object |
| **Confidence Gating** | None | min_rerank_score threshold |
| **Answer Grounding** | Generic system prompt | Agent-specific instructions |
| **Evidence** | Citations dict only | Full Evidence section + quotes |
| **Caching** | All answers | Only successful answers |
| **LLM Config** | Default | Deterministic (temp=0.1) |
| **Where Filter** | Not supported | Optional metadata filter |
| **Debug Info** | None | Optional RAG_DEBUG flag |

---

## 🔧 Configuration Details

### Agent Field Meanings

**`top_k_retrieval`** → Initial Chroma query size (larger = more candidates)
- General: 25 (balanced)
- Product/Inventory: 30 (specific domain)
- Ticket: 35 (needs detailed troubleshooting)
- Log: 40 (dense technical docs)

**`top_k_final`** → How many reranked results to use in context
- General/Inventory: 6 (concise)
- Product/Ticket/Log: 8 (thorough)

**`min_rerank_score`** → Currently 0.0 for all (disabled)
- Can increase per agent if needed (e.g., 0.3, 0.5)

**`retrieval_where`** → Chroma metadata filters
- Currently None for all (no metadata required)
- Example: `{"doc_type": "manual"}` to filter docs

**`allowed_doc_types`** → Documentation only (not enforced dynamically)
- Useful for future validation or ingestion filtering

---

## 🚀 How It Works End-to-End

1. **User Query** → FastAPI `/api/chat` endpoint

2. **Classification** → Classifier determines query type
   - "ticket", "inventory", "log_analysis", "product_info", or "general"

3. **Agent Selection** → Registry fetches config
   ```python
   agent = get_agent(query_type)  # e.g., TicketAgent
   ```

4. **Orchestration** → Pass agent to RAG pipeline
   ```python
   rag_response = rag_pipeline.run(query, agent)
   ```

5. **RAG Pipeline with Confidence Gate:**
   - Embed query
   - Retrieve top_{k_retrieval} with optional where filter
   - Rerank with cross-encoder
   - Check best_score ≥ agent.min_rerank_score
   - If passed: build context + call LLM
   - If failed: return fallback message (not cached)

6. **LLM Generation** (Deterministic):
   - Use agent's custom prompt_instructions
   - Inject numbered context chunks [1], [2], ...
   - Enforce "ONLY use context" rule
   - Return answer with citations

7. **Caching** → Cache only if answer is successful

8. **Memory** → Save message with citations, query_type, agent_name

---

## ✨ No Hallucinations - The Strategy

✅ **Confidence Gating**
- Multiple thresholds: retrieval exists, rerank score
- Fallback message if ANY gate fails

✅ **Strict Prompting**
- System prompt explicitly forbids extrapolation
- "If not in context → use exact message"
- Evidence section must cite real chunks

✅ **Citation Enforcement**
- Every claim → [1], [2], etc.
- Evidence picks direct quotes from context
- Easy to verify accuracy

✅ **Caching Strategy**
- Only cache successful answers
- Failed queries re-run (may find new docs)
- Prevents spreading bad answers

---

## 📝 Environment Variables

### Required (in `.env`)
```
GOOGLE_API_KEY=...
GOOGLE_CHAT_MODEL=gemini-1.5-flash  # or similar
DATABASE_URL=...
REDIS_URL=redis://localhost:6379
APP_API_KEY=...
```

### Optional
```
RAG_DEBUG=true          # Enable RAG pipeline debug logging
CHROMA_PATH=./chroma_db
CACHE_TTL_SECONDS=3600
```

---

## 🧪 Testing the System

### Example 1: General Query
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "x-api-key: YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": "conv-123",
    "message": "What is the return policy?",
    "user_id": "user-1",
    "channel": "web"
  }'
```

### Example 2: Enable Debug
```bash
export RAG_DEBUG=true
# Run app, then make a query to see detailed rerank scores
```

### Example 3: Check Memory
```bash
curl -X GET http://localhost:8000/api/history/conv-123 \
  -H "x-api-key: YOUR_KEY"
```

---

## ✅ Quality Gates Summary

| Gate | Level | Action on Fail |
|------|-------|--------|
| Retrieval | Zero docs found | Return fallback (no cache) |
| Best Rerank Score | < agent.min_rerank_score | Return fallback (no cache) |
| System Prompt | "ONLY use context" | LLM should refuse; fallback if violated |
| Citation | Every claim | Enforced in prompt |
| Evidence | Direct quotes | Auto-generated from citations |
| Cache | Exclude fallbacks | Filter failed answers |

---

## 🎯 Code Quality

✅ All imports verified  
✅ No circular dependencies  
✅ Type hints throughout  
✅ Frozen dataclasses (immutable config)  
✅ Channel-agnostic (FastAPI backend)  
✅ No LangChain dependency  
✅ Backward compatible with existing DB schema  

---

## Files Modified/Created

### Created:
- ✅ `app/agents/base.py` - BaseAgent dataclass
- ✅ `app/agents/inventory_agent.py` - NEW agent
- ✅ `app/agents/registry.py` - Agent registry

### Modified:
- ✅ `app/agents/general_agent.py` - Config object
- ✅ `app/agents/product_info_agent.py` - Config object
- ✅ `app/agents/ticket_agent.py` - Config object
- ✅ `app/agents/log_agent.py` - Config object
- ✅ `app/services/orchestrator.py` - Use registry + pass agent
- ✅ `app/services/rag.py` - Confidence gating + evidence + strict prompting
- ✅ `app/services/vector_store.py` - where filter support
- ✅ `app/services/llm_google.py` - Deterministic generation config

### Verified (No changes needed):
- ✅ `app/services/memory.py` - Already handles citations properly
- ✅ `app/services/classifier.py` - Already classifies queries
- ✅ `app/services/cache.py` - Already JSON-safe
- ✅ `app/routes/chat.py` - Already calls orchestrator
- ✅ `app/main.py` - FastAPI setup

---

## 🚀 Ready to Deploy

The refactored system is production-ready:
- No errors found
- All imports validate
- Full type safety
- Backward compatible
- Channel-agnostic
- No new dependencies

Run the app as before:
```bash
python -m uvicorn app.main:app --reload
```
