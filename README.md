# Mnemos

Ask questions about video and audio. Mnemos transcribes speech, detects objects, reads on-screen text and captions scenes, then indexes everything so you can search and query it in plain language. It runs locally.

![Mnemos landing page](docs/landing.png)

## Features

- Speech transcription with word-level timestamps (faster-whisper)
- Object detection (YOLO11n)
- On-screen text extraction (EasyOCR or PaddleOCR)
- Scene captioning (Florence-2)
- Text-to-image search (CLIP)
- Semantic search (BGE embeddings, ChromaDB)
- Question answering with a local LLM through Ollama
- Rolling 5-minute, 15-minute and hourly summaries
- Hybrid retrieval: semantic, keyword, metadata and time filters
- Gradio dashboard and React frontend

## Requirements

- Python 3.12+
- FFmpeg
- Ollama
- Recommended: an NVIDIA GPU with 4 GB+ VRAM, 16 GB RAM, 10 GB free disk

## Setup

```bash
git clone https://github.com/ketan13089/mnemos.git
cd mnemos
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -e .        # add ".[gpu]" for CUDA, ".[dev]" for dev tools
```

Start Ollama and pull a model:

```bash
ollama serve
ollama pull llama3.2:3b
```

Run the server, then open http://localhost:8000/dashboard:

```bash
python -m app.main
```

With Docker:

```bash
cd docker
docker-compose up -d
docker exec mnemos-ollama ollama pull llama3.2:3b
```

## Project structure

```
app/
├── api/          # FastAPI routes
├── services/
│   ├── ingestion/  # video sources, frame and audio extraction
│   ├── audio/      # transcription, speaker detection
│   ├── vision/     # YOLO, OCR, Florence-2, CLIP
│   ├── fusion/     # event and chunk builders
│   ├── rag/        # embedder, retriever, summarizer, memory
│   └── llm/        # Ollama client
├── storage/      # ChromaDB and SQLite
├── frontend/     # Gradio dashboard
└── main.py       # entry point
```

## Configuration

Edit `config/settings.yaml`, or set environment variables with the `MNEMOS_` prefix (see `.env.example`):

```bash
MNEMOS_DEVICE__TYPE=cuda
MNEMOS_WHISPER__MODEL_SIZE=base.en
MNEMOS_LLM__MODEL=llama3.2:3b
```

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/ingest/file` | Upload and process a video |
| POST | `/api/ingest/url` | Process a YouTube URL |
| GET | `/api/ingest/status/{id}` | Processing status |
| POST | `/api/query` | Ask a question |
| POST | `/api/search` | Semantic search |
| GET | `/api/chunks/{video_id}` | List chunks |
| GET | `/api/timeline/{video_id}` | Timeline data |
| GET | `/api/health` | Health check |
| WS | `/api/ws/processing/{id}` | Live processing updates |
| WS | `/api/ws/query` | Streaming answers |

## Tests

```bash
pytest tests/unit/ -v
pytest tests/integration/ -v  # requires Ollama
```

## License

MIT
