"""
Gradio frontend dashboard for MNEMOS.

Provides a rich interactive UI with:
  - Video upload and YouTube URL input
  - Live processing status
  - Transcript display
  - Object detection visualization
  - OCR text display
  - Scene captions
  - Timeline with chunk browser
  - Search with filters
  - Chat interface for RAG Q&A
"""

from __future__ import annotations

import logging
from typing import Any

import gradio as gr

logger = logging.getLogger(__name__)


def create_dashboard() -> gr.Blocks:
    """Create the Gradio Blocks dashboard."""

    # Custom CSS for premium look
    custom_css = """
    .container { max-width: 1400px; margin: auto; }
    .header { 
        text-align: center; 
        padding: 20px; 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .header h1 { color: white; font-size: 2em; margin: 0; }
    .header p { color: rgba(255,255,255,0.85); margin: 5px 0 0; }
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85em;
        font-weight: 600;
    }
    .status-processing { background: #fef3c7; color: #92400e; }
    .status-completed { background: #d1fae5; color: #065f46; }
    .status-failed { background: #fee2e2; color: #991b1b; }
    """

    with gr.Blocks(
        title="MNEMOS - Live Multimodal RAG",
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="blue",
        ),
        css=custom_css,
    ) as demo:
        # State
        current_video_id = gr.State(value=None)

        # Header
        gr.HTML("""
        <div class="header">
            <h1>🎬 MNEMOS — Live Multimodal RAG</h1>
            <p>Upload a video, watch AI understand it, then ask questions about what happened</p>
        </div>
        """)

        with gr.Tabs() as tabs:
            # ===================================================================
            # TAB 1: UPLOAD & PROCESS
            # ===================================================================
            with gr.Tab("📤 Upload & Process", id="upload"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### Upload Video File")
                        video_upload = gr.File(
                            label="Drag & drop a video file",
                            file_types=["video"],
                            type="filepath",
                        )
                        gr.Markdown("### Or Enter YouTube URL")
                        youtube_url = gr.Textbox(
                            label="YouTube URL",
                            placeholder="https://www.youtube.com/watch?v=...",
                        )
                        with gr.Row():
                            chunk_strategy = gr.Dropdown(
                                choices=["time", "scene", "hybrid"],
                                value="time",
                                label="Chunking Strategy",
                            )
                            process_btn = gr.Button(
                                "🚀 Start Processing",
                                variant="primary",
                                size="lg",
                            )

                    with gr.Column(scale=1):
                        gr.Markdown("### Processing Status")
                        status_display = gr.JSON(label="Status", value={})
                        refresh_btn = gr.Button("🔄 Refresh Status")

                process_output = gr.Textbox(
                    label="Processing Log",
                    lines=5,
                    interactive=False,
                )

            # ===================================================================
            # TAB 2: EXPLORE
            # ===================================================================
            with gr.Tab("🔍 Explore", id="explore"):
                with gr.Row():
                    video_selector = gr.Dropdown(
                        label="Select Video",
                        choices=[],
                        interactive=True,
                    )
                    load_video_btn = gr.Button("Load Video Data")

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 📊 Timeline")
                        timeline_display = gr.JSON(
                            label="Chunk Timeline",
                            value=[],
                        )

                    with gr.Column(scale=2):
                        gr.Markdown("### 📝 Chunk Details")
                        chunk_details = gr.Dataframe(
                            headers=[
                                "Index", "Time Range", "Summary",
                                "Objects", "Speaker", "OCR"
                            ],
                            label="Chunks",
                            wrap=True,
                        )

            # ===================================================================
            # TAB 3: ASK QUESTIONS (RAG)
            # ===================================================================
            with gr.Tab("💬 Ask Questions", id="chat"):
                gr.Markdown("### Ask anything about the video content")

                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            label="Video Q&A",
                            height=400,
                        )
                        with gr.Row():
                            question_input = gr.Textbox(
                                label="Your Question",
                                placeholder="What happened in the first 5 minutes?",
                                scale=4,
                            )
                            ask_btn = gr.Button("Ask", variant="primary", scale=1)

                    with gr.Column(scale=1):
                        gr.Markdown("### 🔧 Filters")
                        filter_video = gr.Dropdown(
                            label="Video",
                            choices=[],
                        )
                        filter_speaker = gr.Textbox(
                            label="Speaker",
                            placeholder="Speaker 1",
                        )
                        filter_objects = gr.Textbox(
                            label="Objects (comma-separated)",
                            placeholder="laptop, person",
                        )
                        filter_start = gr.Number(label="Start Time (seconds)")
                        filter_end = gr.Number(label="End Time (seconds)")
                        search_type = gr.Radio(
                            choices=["hybrid", "semantic", "keyword"],
                            value="hybrid",
                            label="Search Type",
                        )

                gr.Markdown("### 📋 Retrieved Sources")
                sources_display = gr.JSON(label="Retrieved Chunks", value=[])

            # ===================================================================
            # TAB 4: SEARCH
            # ===================================================================
            with gr.Tab("🔎 Search", id="search"):
                with gr.Row():
                    search_query = gr.Textbox(
                        label="Search Query",
                        placeholder="whiteboard, deployment, meeting...",
                        scale=3,
                    )
                    search_btn = gr.Button("Search", variant="primary", scale=1)

                search_results = gr.Dataframe(
                    headers=["Score", "Time Range", "Text Preview", "Objects", "Speaker"],
                    label="Search Results",
                    wrap=True,
                )

            # ===================================================================
            # TAB 5: SYSTEM STATUS
            # ===================================================================
            with gr.Tab("⚙️ System", id="system"):
                system_status = gr.JSON(label="System Health", value={})
                check_health_btn = gr.Button("Check System Health")

                gr.Markdown("### Example Questions")
                gr.Markdown("""
                - *"When did someone enter the room?"*
                - *"What text appeared on the projector?"*
                - *"When was the coffee cup visible?"*
                - *"What happened after the meeting started?"*
                - *"Who mentioned Docker?"*
                - *"Summarize the first hour."*
                - *"Show all appearances of whiteboards."*
                """)

        # ===================================================================
        # EVENT HANDLERS
        # ===================================================================

        def process_video(file_path, url, strategy):
            """Start processing a video file or YouTube URL."""
            import httpx

            source = file_path or url
            if not source:
                return "Please upload a file or enter a URL.", {}

            try:
                with httpx.Client(timeout=30) as client:
                    if file_path:
                        with open(file_path, "rb") as f:
                            response = client.post(
                                "http://localhost:8000/api/ingest/file",
                                files={"file": (file_path.split("/")[-1].split("\\")[-1], f)},
                                data={"chunk_strategy": strategy},
                            )
                    else:
                        response = client.post(
                            "http://localhost:8000/api/ingest/url",
                            json={"url": url, "chunk_strategy": strategy},
                        )

                    if response.status_code == 200:
                        data = response.json()
                        return (
                            f"✅ Processing started! Video ID: {data.get('video_id', 'unknown')}",
                            data,
                        )
                    else:
                        return f"❌ Error: {response.text}", {}
            except Exception as e:
                return f"❌ Connection error: {e}. Is the server running?", {}

        def check_status(status_data, current_log=""):
            """Check processing status."""
            import httpx

            video_id = status_data.get("video_id") if isinstance(status_data, dict) else None
            if not video_id:
                return current_log, {"message": "No video being processed"}

            try:
                with httpx.Client(timeout=10) as client:
                    response = client.get(f"http://localhost:8000/api/ingest/status/{video_id}")
                    data = response.json()
                    
                    stage = data.get("current_stage")
                    status = data.get("status")
                    
                    log = f"Status: {status}\n"
                    if stage:
                        log += f"Current Stage: {stage}\n"
                        
                    return log, data
            except Exception as e:
                return current_log, {"error": str(e)}

        def load_videos():
            """Load available videos for selection."""
            import httpx
            try:
                with httpx.Client(timeout=10) as client:
                    response = client.get("http://localhost:8000/api/ingest/videos")
                    videos = response.json()
                    choices = [(f"{v['id'][:8]}... - {v['filename']}", v['id']) for v in videos]
                    return gr.update(choices=choices)
            except Exception:
                return gr.update(choices=[])

        def load_video_data(selection):
            """Load timeline and chunk data for a selected video."""
            import httpx

            if not selection:
                return [], []

            video_id = selection

            try:
                with httpx.Client(timeout=10) as client:
                    # Get chunks
                    response = client.get(f"http://localhost:8000/api/chunks/{video_id}")
                    if response.status_code != 200:
                        return [], []

                    chunks = response.json()
                    chunk_table = []
                    for c in chunks:
                        start_m = f"{int(c['start_time'] // 60):02d}:{int(c['start_time'] % 60):02d}"
                        end_m = f"{int(c['end_time'] // 60):02d}:{int(c['end_time'] % 60):02d}"
                        chunk_table.append([
                            c.get("chunk_index", 0),
                            f"{start_m}-{end_m}",
                            (c.get("summary") or "")[:100],
                            ", ".join(c.get("objects") or []),
                            c.get("speaker") or "",
                            ", ".join(c.get("ocr_texts") or [])[:50],
                        ])

                    timeline = [
                        {
                            "time": f"{int(c['start_time'] // 60):02d}:{int(c['start_time'] % 60):02d}",
                            "summary": (c.get("summary") or "")[:60],
                        }
                        for c in chunks[:20]
                    ]

                    return timeline, chunk_table
            except Exception as e:
                return [{"error": str(e)}], []

        def ask_question(question, history, video_filter, speaker, objects, start, end, stype):
            """Ask a RAG question about video content."""
            import httpx

            if not question.strip():
                return history, []

            # Extract video_id from filter
            video_id = video_filter if video_filter else None

            payload = {
                "question": question,
                "video_id": video_id,
                "speaker": speaker or None,
                "objects": [o.strip() for o in objects.split(",")] if objects else None,
                "start_time": start if start else None,
                "end_time": end if end else None,
                "search_type": stype,
            }

            try:
                with httpx.Client(timeout=120) as client:
                    response = client.post(
                        "http://localhost:8000/api/query",
                        json=payload,
                    )
                    data = response.json()
                    answer = data.get("answer", "No answer generated.")
                    sources = data.get("sources", [])

                    history = history or []
                    history.append({"role": "user", "content": question})
                    history.append({"role": "assistant", "content": answer})

                    return history, sources
            except Exception as e:
                history = history or []
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": f"Error: {e}. Is the server running?"})
                return history, []

        def do_search(query):
            """Perform semantic search."""
            import httpx

            if not query.strip():
                return []

            try:
                with httpx.Client(timeout=30) as client:
                    response = client.post(
                        "http://localhost:8000/api/search",
                        json={"query": query, "top_k": 10},
                    )
                    data = response.json()
                    rows = []
                    for r in data.get("results", []):
                        meta = r.get("metadata", {})
                        start = meta.get("start_time", 0)
                        end = meta.get("end_time", 0)
                        start_str = f"{int(start // 60):02d}:{int(start % 60):02d}"
                        end_str = f"{int(end // 60):02d}:{int(end % 60):02d}"
                        rows.append([
                            round(r.get("score", 0), 3),
                            f"{start_str}-{end_str}",
                            (r.get("text") or "")[:150],
                            meta.get("objects", ""),
                            meta.get("speaker", ""),
                        ])
                    return rows
            except Exception as e:
                return [[0, "Error", str(e), "", ""]]

        def check_system_health():
            """Check system health."""
            import httpx
            try:
                with httpx.Client(timeout=10) as client:
                    response = client.get("http://localhost:8000/api/health/detailed")
                    return response.json()
            except Exception as e:
                return {"error": str(e), "hint": "Is the MNEMOS server running? Start with: python -m app.main"}

        # Wire up events
        process_btn.click(
            fn=process_video,
            inputs=[video_upload, youtube_url, chunk_strategy],
            outputs=[process_output, status_display],
        )
        refresh_btn.click(fn=check_status, inputs=[status_display, process_output], outputs=[process_output, status_display])

        # Explore tab
        demo.load(fn=load_videos, outputs=[video_selector])
        load_video_btn.click(
            fn=load_video_data,
            inputs=[video_selector],
            outputs=[timeline_display, chunk_details],
        )

        # Chat tab
        demo.load(fn=load_videos, outputs=[filter_video])
        ask_btn.click(
            fn=ask_question,
            inputs=[
                question_input, chatbot, filter_video,
                filter_speaker, filter_objects,
                filter_start, filter_end, search_type,
            ],
            outputs=[chatbot, sources_display],
        )
        question_input.submit(
            fn=ask_question,
            inputs=[
                question_input, chatbot, filter_video,
                filter_speaker, filter_objects,
                filter_start, filter_end, search_type,
            ],
            outputs=[chatbot, sources_display],
        )

        # Search tab
        search_btn.click(fn=do_search, inputs=[search_query], outputs=[search_results])
        search_query.submit(fn=do_search, inputs=[search_query], outputs=[search_results])

        # System tab
        check_health_btn.click(fn=check_system_health, outputs=[system_status])

    return demo
