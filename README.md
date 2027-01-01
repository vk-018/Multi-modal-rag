# Multimodal RAG

An end-to-end multimodal Retrieval-Augmented Generation system for intelligent document question answering across text, tables, scanned content and images.

The application combines semantic search, keyword retrieval, visual retrieval, cross-encoder reranking and multimodal LLM generation to produce context-grounded answers with source citations.

## Features

- PDF, DOCX and TXT document ingestion
- Layout-aware PDF text extraction
- Table extraction and Markdown conversion
- Image extraction and OCR
- Header and footer removal
- Token-aware recursive chunking
- Text embeddings using Sentence Transformers
- Visual embeddings using CLIP
- Persistent vector storage using Qdrant
- Dense and BM25 sparse retrieval
- Hybrid retrieval using Reciprocal Rank Fusion
- Cross-encoder reranking
- Text-to-image retrieval
- Multimodal answer generation using Gemini
- Conversational query rewriting
- Source citations and visual evidence
- Document-specific metadata filtering
- Retrieval and generation evaluation
- FastAPI REST backend
- React and TypeScript frontend

## System Architecture

### Document Indexing

```mermaid
flowchart TD
    A[PDF / DOCX / TXT] --> B[Document Ingestion]
    B --> C[Text / Tables / OCR]
    B --> D[Extracted Images]
    C --> E[Preprocessing]
    E --> F[Token-aware Chunking]
    F --> G[MiniLM Text Embeddings]
    D --> H[CLIP Image Embeddings]
    G --> I[Qdrant Text Collection]
    H --> J[Qdrant Image Collection]
```

### Retrieval and Generation

```mermaid
flowchart TD
    A[User Query] --> B[Conversational Query Rewriting]
    B --> C[Dense Retrieval]
    B --> D[BM25 Retrieval]
    B --> E[CLIP Image Retrieval]
    C --> F[Reciprocal Rank Fusion]
    D --> F
    F --> G[Cross-Encoder Reranking]
    G --> H[Multimodal Context]
    E --> H
    H --> I[Gemini LLM]
    I --> J[Citation Validation]
    J --> K[Grounded Answer]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python, TypeScript |
| Document parsing | PyMuPDF, pdfplumber, python-docx |
| OCR | Tesseract, OpenCV |
| Text embeddings | all-MiniLM-L6-v2 |
| Image embeddings | CLIP ViT-B/32 |
| Vector database | Qdrant |
| Sparse retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion |
| Reranking | ms-marco-MiniLM-L-6-v2 |
| LLM | Google Gemini |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React, Vite, TypeScript |
| Logging | Structlog |
| Testing | Pytest |

## Project Structure

```text
multimodal-rag/
├── src/
│   ├── api/
│   ├── core/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── chunking/
│   ├── embeddings/
│   ├── vectorstore/
│   ├── retrieval/
│   ├── generation/
│   ├── evaluation/
│   ├── pipeline/
│   └── utils/
├── frontend/
├── tests/
├── data/
├── storage/
├── evaluate_retrieval.py
├── evaluate_generation.py
├── requirements.txt
├── .env.example
└── README.md
```

## Installation

### Prerequisites

- Python 3.12
- Node.js compatible with the installed Vite version
- Git
- Gemini API key
- Tesseract OCR installed on the system

### 1. Clone the repository

```bash
git clone <repository-url>
cd multimodal-rag
```

### 2. Create a Python virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install backend dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a reference.

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Select a Gemini model available to your API account. Configure the Tesseract executable path if it is not available through the system PATH.

The default application configuration uses local persistent Qdrant storage and does not require a separately running Qdrant server.

### 5. Start the backend

```bash
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Swagger documentation:

http://127.0.0.1:8000/docs

### 6. Start the frontend

Open a separate terminal.

```bash
cd frontend
npm install
npm run dev
```

Configure `frontend/.env`:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Open:

http://localhost:5173

Embedding and reranking models may be downloaded automatically during the first run.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health check |
| POST | `/documents/upload` | Upload and index a document |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{document_id}` | Delete a document |
| POST | `/chat` | Conversational question answering |
| DELETE | `/chat/{session_id}` | Clear conversation history |
| GET | `/images/{chunk_id}` | Retrieve visual evidence |

## Retrieval Strategy

The system combines dense semantic retrieval and BM25 keyword retrieval using Reciprocal Rank Fusion.

A cross-encoder reranks the resulting textual candidates to improve their relevance to the query.

Visual retrieval is performed independently using CLIP text and image embeddings in a shared embedding space.

Text and image evidence are then supplied to the multimodal generation model.

## Evaluation

The application supports evaluation at both retrieval and generation levels.

### Retrieval Metrics

- Precision@K (page-level coverage proxy)
- Recall@K
- Mean Reciprocal Rank
- Hit Rate
- Retrieval latency

### Generation Metrics

- Faithfulness
- Answer correctness
- Answer relevance
- Citation correctness
- Citation completeness
- Abstention accuracy
- False abstention rate
- End-to-end latency

Generation evaluation uses a custom LLM-as-a-judge implementation with manually verified reference answers.

### Benchmark Results

Benchmark results will be published after running the evaluation scripts against the verified evaluation dataset.

```bash
python evaluate_retrieval.py
python evaluate_generation.py
```

## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

Verify the frontend build:

```bash
cd frontend
npm run build
```

## Screenshots

Application screenshots and demonstration video will be added after end-to-end verification.

## Limitations

- Conversation sessions are stored in memory.
- Local Qdrant storage is intended for single-process application execution.
- BM25 retrieval rebuilds the searchable corpus for each query.
- Image retrieval and textual retrieval use separate embedding spaces.
- Citation validation verifies source identifiers but does not guarantee factual correctness.
- LLM-based evaluation may introduce judge bias.
- Gemini generation requires internet access and an API key.
- Authentication, multi-user isolation and cloud deployment are outside the current scope.

## Future Improvements

- Persistent conversation storage
- Streaming answer generation
- Scalable sparse retrieval
- Independent evaluation models
- Docker containerization and cloud deployment

## Author

Abhay Shankar