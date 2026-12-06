# 🎬 MNEMOS — Live Multimodal RAG for Video & Audio Streams

A production-quality **Live Multimodal Retrieval-Augmented Generation** system that watches video streams, understands what's happening (speech, objects, text, scenes), builds a searchable knowledge base, and answers natural-language questions — **100% free, open-source, fully local**.

## ✨ Features

- **🎤 Speech Recognition**: faster-whisper with word-level timestamps
- **👁️ Object Detection**: YOLO11n detecting 80+ object classes
- **📖 OCR**: EasyOCR / PaddleOCR for on-screen text extraction
- **🖼️ Scene Captioning**: Florence-2 for natural language scene descriptions
- **🔍 Visual Search**: CLIP image embeddings for text-to-image search
- **🧠 Semantic Search**: BGE embeddings + ChromaDB vector database
- **💬 RAG Q&A**: Local LLM via Ollama for grounded question answering
- **📊 Hierarchical Memory**: 5-min / 15-min / hourly rolling summaries
- **🔗 Hybrid Retrieval**: Semantic + keyword + metadata + time filtering
- **🎨 Rich Dashboard**: Gradio UI with video player, timeline, chat, and search

## 🖥️ Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | RTX 3050 4GB | RTX 3060 12GB |
| RAM | 16 GB | 32 GB |
| Storage | 10 GB free | 50 GB free |
| CPU | 4 cores | 8+ cores |

## 🚀 Quick Start

### 1. Prerequisites

- **Python 3.12+**
- **FFmpeg** ([download](https://ffmpeg.org/download.html))
- **Ollama** ([download](https://ollama.com))

### 2. Install

```bash
# Clone the repository
cd c:\Projects\Mnemos

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows

# Install dependencies
pip install -e .

# For GPU support (CUDA):
pip install -e ".[gpu]"

# For development tools:
pip install -e ".[dev]"
```

### 3. Setup Ollama

```bash
# Start Ollama server
ollama serve

# Pull a model (in another terminal)
ollama pull llama3.2:3b
```

### 4. Run

```bash
# Start the MNEMOS server
python -m app.main

# Open the dashboard
# http://localhost:8000/dashboard
```

### 5. Docker (Alternative)

```bash
cd docker
docker-compose up -d

# Pull an LLM model into the Ollama container
docker exec mnemos-ollama ollama pull llama3.2:3b
```

## 📁 Project Structure

```
app/
├── api/              # FastAPI routes (ingest, query, stream, health)
├── services/
│   ├── ingestion/    # Video source factory, frame extraction, audio
│   ├── audio/        # faster-whisper transcription, speaker detection
│   ├── vision/       # YOLO, OCR, Florence-2, CLIP
│   ├── fusion/       # Event builder, chunk builder
│   ├── rag/          # Summarizer, embedder, retriever, memory
│   └── llm/          # Ollama client, prompt templates
├── storage/          # ChromaDB + SQLite
├── frontend/         # Gradio dashboard
└── main.py           # FastAPI entry point
```

## 💬 Example Questions

```
"When did someone enter the room?"
"What text appeared on the projector?"
"When was the coffee cup visible?"
"Who mentioned Docker?"
"Summarize the first hour."
"What happened between 5:00 and 10:00?"
"Show all appearances of whiteboards."
```

## 🔧 Configuration

Edit `config/settings.yaml` or use environment variables with `MNEMOS_` prefix:

```bash
MNEMOS_DEVICE__TYPE=cuda
MNEMOS_WHISPER__MODEL_SIZE=base.en
MNEMOS_LLM__MODEL=llama3.2:3b
MNEMOS_CHUNKING__STRATEGY=hybrid
```

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/ingest/file` | Upload and process video |
| POST | `/api/ingest/url` | Process YouTube URL |
| GET | `/api/ingest/status/{id}` | Check processing status |
| POST | `/api/query` | RAG question answering |
| POST | `/api/search` | Semantic search |
| GET | `/api/chunks/{video_id}` | List all chunks |
| GET | `/api/timeline/{video_id}` | Timeline visualization data |
| GET | `/api/health` | System health check |
| WS | `/api/ws/processing/{id}` | Live processing updates |
| WS | `/api/ws/query` | Streaming RAG responses |

## 🧪 Testing

```bash
# Unit tests
pytest tests/unit/ -v

# Integration tests (requires Ollama)
pytest tests/integration/ -v

# All tests with coverage
pytest --cov=app tests/
```

## 📜 License

MIT License — Free and open source.
