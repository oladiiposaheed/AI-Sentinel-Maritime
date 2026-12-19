# AI Sentinel Maritime

> Grounded maritime compliance assistant for NIMASA officers — chat, voice, and vessel vision in one platform.

**NIMASA-BEAP Hackathon 2026 submission** by **Saheed Oladiipo** (Founder & Lead AI Engineer).

---

## The problem

Nigerian maritime officers currently check Cabotage compliance by manually flipping through long rulebooks, hand-calculating the 2% Cabotage surcharge, and cross-referencing licensing rules by hand. It's slow, it's error-prone, and — because non-compliant vessels slip through unlogged — it costs NIMASA revenue every day.

Field officers have no fast way to look up answers on the move. And foreign maritime systems cost ₦180–220 million — out of reach for Nigeria's jetties.

## What this platform does

**AI Sentinel Maritime** combines four tools on a standard laptop (no GPU required):

- **NIMASA ChatBot** — Text Q&A grounded in 8 official NIMASA/Maritime PDFs (Cabotage Act 2003, NIMASA Act 2007, Merchant Shipping Act 2007, implementation guidelines, and 4 marine notices). Every answer cites the source PDF and page. When the answer isn't in the documents, it says so — **no hallucinated facts**.
- **Velo Voice Agent** — Hands-free voice assistant for patrol boats and field officers. Live transcript + spoken answer, with the same grounding guarantees as text.
- **Vessel Vision** — ONNX 6-class ship detection on CPU (cargo, container, bulk, ore, fishing, passenger). Detects vessel class from an image upload, then links to applicable compliance obligations.
- **2% Cabotage Surcharge Calculator** — Natural-language calculation of the statutory 2% surcharge on gross coastal contract earnings, plus legal liability lookup.

## Architecture

```
                    ┌──────────────────────────────┐
                    │      Next.js Dashboard       │
                    │  Chat │ Voice │ Vision       │
                    └──────────────┬───────────────┘
                                   │
                       ┌───────────┴─────────────┐
                       │                         │
              ┌────────▼────────┐    ┌───────────▼──────────┐
              │ Compliance API  │    │  Vision API (ONNX)   │
              │ Django Ninja    │    │  Django Ninja        │
              │ :8001           │    │  :8000               │
              └────────┬────────┘    └──────────────────────┘
                       │
              ┌────────▼──────────────────────────────────┐
              │ RAG Pipeline                              │
              │  BM25 (lexical)  ─┐                       │
              │  FAISS (semantic) ─┴─ RRF fusion          │
              │       → Jina cross-encoder reranker       │
              │       → Groq gpt-oss-120b (with fallback) │
              └───────────────────────────────────────────┘
```

### Repository layout

```
nimasa/
├── ai_sentinel_maritime/     # Django Ninja RAG + compliance API (port 8001)
│   ├── api/                  # routes.py, main.py
│   ├── services/             # retrieval, reranker, rag_chain, pdf_indexer, voice
│   ├── compliance_core/      # Django settings, urls, manage.py
│   └── data/
│       ├── docs/             # 8 NIMASA/Maritime PDFs
│       └── faiss_index/      # prebuilt FAISS index + chunks.jsonl
├── frontend/                 # Next.js 16 dashboard (port 3000)
│   └── src/
│       ├── app/              # page.tsx (ChatBot + Voice tabs)
│       ├── components/       # MaritimeBriefView, VoiceAgentView, TextChatbotView, VisionView
│       └── lib/              # chatbotApi.ts, sentinelApi.ts, visionClient.ts, voiceSpeech.ts
└── sentinel-ml/              # PyTorch / YOLO / OpenCV vessel detection training pipeline
    ├── src/                  # prepare_seaships.py, train.py, export_onnx.py
    └── data/                 # (not committed — SeaShips dataset excluded via .gitignore)
```

### Key technical choices

- **Retrieval**: BM25 lexical + FAISS semantic (Jina `jina-embeddings-v3`) → Reciprocal Rank Fusion → Jina cross-encoder reranker (`jina-reranker-v2-base-multilingual`). The reranker is what lets "penalties" find Section 35's "liable on conviction / fine / forfeiture" without hardcoded keyword hints.
- **Generation**: Groq `openai/gpt-oss-120b` with `reasoning_effort: low` for latency; automatic failover to `gpt-oss-20b`, then `qwen/qwen3-32b` on rate-limit or server errors.
- **Grounding**: The system prompt forbids inline citations; a post-processor strips them if the LLM disobeys. If the answer contains any of the standard "not in documents" phrases, the response returns `grounded: false` with empty citations.
- **Voice**: Browser Web Speech API for STT (Chrome/Edge), browser `speechSynthesis` for TTS — **no cloud TTS round-trip**, saving ~0.5–1s per turn. Deepgram TTS is opt-in only via the `voice_name` field.
- **Vision training**: `sentinel-ml/` contains the PyTorch + YOLO training pipeline (SeaShips dataset → 6-class detector → ONNX export). The deployed ONNX model lives at `ai_sentinel_maritime/models/sentinel_detector.onnx`.

## Quick start

### Prerequisites

- Python 3.10+
- Node.js 18+
- API keys: **Jina** (embeddings + reranker), **Groq** (LLM)

### Setup

```bash
# 1. Clone
git clone https://github.com/oladiiposaheed/AI-Sentinel-Maritime.git
cd AI-Sentinel-Maritime/ai_sentinel_maritime

# 2. Create virtual environment
python -m venv ../venv
../venv/Scripts/activate        # Windows
# source ../venv/bin/activate   # macOS/Linux
pip install -r requirements.txt

# 3. Configure secrets
cp .env.example .env
# Edit .env and set:
#   JINA_API_KEY=...
#   GROQ_API_KEY=...
#   FAISS_INDEX_PATH=data/faiss_index

# 4. Start the compliance backend (port 8001)
cd compliance_core
python manage.py runserver 127.0.0.1:8001
```

In a **new terminal**:

```bash
# 5. Start the frontend (port 3000)
cd frontend
npm install
npm run dev
```

Open http://localhost:3000

### Health check

```bash
curl http://127.0.0.1:8001/api/compliance/health
# → {"status":"ok","service":"ai_sentinel_maritime","port":8001,"index_exists":true}
```

### Rebuilding the index (optional)

The FAISS index is committed to the repo so judges can run immediately. To rebuild from the source PDFs:

```bash
cd ai_sentinel_maritime
python -c "from services.pdf_indexer import build_indexer; idx = build_indexer(); idx.build_and_save_index(force=True)"
```

Takes ~13 minutes (Jina embedding rate limit).

## Corpus

**8 NIMASA/Maritime PDFs, 2,869 chunks indexed:**

| Document                                                    | Pages |
| ----------------------------------------------------------- | ----- |
| Coastal and Inland Shipping (Cabotage) Act 2003             | 18    |
| NIMASA Act 2007                                             | 38    |
| Merchant Shipping Act 2007                                  | 699   |
| Guidelines on Implementation of Coastal and Inland Shipping | 26    |
| Marine Notice MN 1/26/SN01 — Operation Zero Tolerance       | 1     |
| Marine Notice — MARPOL Annex VI Fuel Sulphur Limit          | 1     |
| Marine Notice — Vessel Registry / AIS / IMO / Call Sign     | 1     |
| Nigerian Maritime Administration and Safety Agency          | 12    |

## Example queries

Try these after starting the platform:

- `What are the four core Cabotage requirements for a vessel operating in Nigerian coastal trade?`
- `What is the minimum fine for contravening Section 22 (failure to register)?`
- `What is the 2% Cabotage surcharge and how is it collected?`
- `A vessel earns ₦50,000,000 on a coastal contract. What is the surcharge payable?`
- `If the Nigerian joint-venture partner must hold at least 60% equity and the vessel is valued at ₦400,000,000, what is the minimum value    the Nigerian partner must contribute?`
- `What does "in-transit call" mean under the Cabotage Act?`
- `Explain everything about the Cabotage Act`
- `What is the minimum equity stake a Nigerian partner must hold in a Cabotage joint venture?`
- `What is the maximum validity period of a Cabotage waiver?`
- `What is the minimum fine for a body corporate that provides false information under the Act?`
- `What is the minimum fine for an individual providing false information?`
- `What is the minimum fine for contravening Sections 3–6?`
- `Can a vessel built abroad but forfeited to the Nigerian government be registered under the "built in Nigeria" requirement?`
- `What is the minimum fine for contravening Section 22 (failure to register)?`
- `What is the difference between a Cabotage waiver and a Cabotage licence?`
- `A vessel earns ₦50,000,000 on a coastal contract. Calculate the Cabotage surcharge payable and who must remit it.`
- `What is the interest rate for the CVFF loan?` → _correctly responds "not in documents"_

## Known limitations

- **Internet required at runtime** — Jina embeddings + rerank, Groq LLM. Phase 3 edge deployment will swap to local models (sentence-transformers + llama.cpp).
- **No live vessel feed** — the vision path accepts image uploads, not RTSP streams.
- **No authentication** — demo / pilot only, not production-hardened.
- **Single-process vector store** — one FAISS index for 8 PDFs; needs distributed vector DB for 100+ documents.

## Team

**Saheed Oladiipo** — Founder & Lead AI Engineer
**NIMASA-BEAP Hackathon 2026**

---

_Built for Nigeria's Blue Economy — helping NIMASA officers enforce maritime law faster, capture unlogged revenue, and modernize coastal monitoring without expensive foreign systems._
