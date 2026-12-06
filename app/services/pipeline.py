"""
Main processing pipeline orchestrating all AI modules.

Coordinates video ingestion, audio extraction, parallel vision processing,
event fusion, chunk building, summarization, and embedding storage.

Designed for RTX 3050 4GB: runs vision models sequentially to manage VRAM.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from app.config import get_settings
from app.dependencies import (
    get_chunk_builder,
    get_event_builder,
    get_image_embedder,
    get_memory_manager,
    get_metadata_store,
    get_object_detector,
    get_ocr_engine,
    get_scene_captioner,
    get_summarizer,
    get_transcriber,
    get_vector_store,
    get_video_ingestor,
)
from app.services.audio.speaker_detector import SpeakerDetector
from app.services.ingestion.audio_extractor import AudioExtractor
from app.services.ingestion.source_factory import create_video_source

logger = logging.getLogger(__name__)


class ProcessingPipeline:
    """
    End-to-end video processing pipeline.

    Pipeline stages:
      1. Video source preparation (download if YouTube)
      2. Audio extraction via FFmpeg
      3. Frame extraction with FPS sampling
      4. Speech-to-text transcription
      5. Vision processing (YOLO → OCR → Florence-2 → CLIP) [sequential on 4GB GPU]
      6. Event fusion
      7. Chunk building
      8. Summarization via LLM
      9. Embedding and storage
      10. Hierarchical memory generation
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._executor = ThreadPoolExecutor(max_workers=2)

    async def process_video(
        self,
        video_id: str,
        source_uri: str,
        chunk_strategy: str = "time",
    ) -> dict[str, Any]:
        """
        Run the full processing pipeline for a video.

        Args:
            video_id: Database video ID.
            source_uri: Path, URL, or device identifier.
            chunk_strategy: Chunking strategy (time, scene, hybrid).

        Returns:
            Processing statistics.
        """
        start_time = time.time()
        metadata_store = get_metadata_store()
        vector_store = get_vector_store()

        logger.info(
            "Pipeline starting",
            extra={"video_id": video_id, "source": source_uri},
        )

        try:
            # ---------------------------------------------------------------
            # Stage 1: Prepare video source
            # ---------------------------------------------------------------
            logger.info("Stage 1: Preparing video source")
            metadata_store.update_video_stage(video_id, "Stage 1: Preparing video source")
            source = create_video_source(source_uri, self._settings)
            video_metadata = source.prepare()

            # Update video record with metadata
            metadata_store.update_video_metadata(
                video_id,
                duration_seconds=video_metadata.duration_seconds,
                fps=video_metadata.fps,
                width=video_metadata.width,
                height=video_metadata.height,
                filename=video_metadata.filename,
            )

            # Create processing session
            session = metadata_store.create_session(video_id)

            # ---------------------------------------------------------------
            # Stage 2: Extract audio
            # ---------------------------------------------------------------
            logger.info("Stage 2: Extracting audio")
            metadata_store.update_video_stage(video_id, "Stage 2: Extracting audio")
            audio_extractor = AudioExtractor(self._settings)
            audio_path = None

            if video_metadata.source_type in ("file", "youtube"):
                try:
                    audio_path = await asyncio.get_event_loop().run_in_executor(
                        self._executor,
                        audio_extractor.extract_full_audio,
                        video_metadata.filepath,
                    )
                except Exception as e:
                    logger.warning(f"Audio extraction failed: {e}")

            # ---------------------------------------------------------------
            # Stage 3: Extract frames
            # ---------------------------------------------------------------
            logger.info("Stage 3: Extracting frames")
            metadata_store.update_video_stage(video_id, "Stage 3: Extracting frames")
            video_ingestor = get_video_ingestor()
            frames: list[np.ndarray] = []
            timestamps: list[float] = []

            for extracted_frame in video_ingestor.extract_frames(source, video_metadata):
                frames.append(extracted_frame.frame)
                timestamps.append(extracted_frame.timestamp)

            logger.info(f"Extracted {len(frames)} frames")

            if not frames:
                metadata_store.update_video_status(video_id, "failed")
                return {"error": "No frames extracted"}

            # ---------------------------------------------------------------
            # Stage 4: Transcription
            # ---------------------------------------------------------------
            transcript_result = None
            if audio_path:
                logger.info("Stage 4: Transcribing audio")
                metadata_store.update_video_stage(video_id, "Stage 4: Transcribing audio")
                transcriber = get_transcriber()
                try:
                    transcript_result = await asyncio.get_event_loop().run_in_executor(
                        self._executor,
                        transcriber.transcribe,
                        audio_path,
                    )
                    logger.info(
                        f"Transcription: {len(transcript_result.segments)} segments, "
                        f"{transcript_result.word_count} words"
                    )
                    # Free GPU memory for vision models
                    transcriber.unload_model()
                except Exception as e:
                    logger.error(f"Transcription failed: {e}")

            # ---------------------------------------------------------------
            # Stage 5: Vision processing (sequential to manage 4GB VRAM)
            # ---------------------------------------------------------------
            logger.info("Stage 5: Vision processing")
            metadata_store.update_video_stage(video_id, "Stage 5: Vision processing")

            # 5a: Object Detection (YOLO - small, fast)
            logger.info("  5a: Object detection (YOLO11n)")
            metadata_store.update_video_stage(video_id, "Stage 5a: Object detection")
            object_detector = get_object_detector()
            detection_results: list[Any] = []
            try:
                for i, frame in enumerate(frames):
                    result = object_detector.detect(frame, timestamps[i], i)
                    detection_results.append(result)
                object_detector.unload_model()
            except Exception as e:
                logger.error(f"Object detection failed: {e}")
                detection_results = [None] * len(frames)

            # 5b: OCR
            logger.info("  5b: OCR text detection")
            metadata_store.update_video_stage(video_id, "Stage 5b: OCR text detection")
            ocr_engine = get_ocr_engine()
            ocr_results: list[Any] = []
            try:
                for i, frame in enumerate(frames):
                    if i % max(1, len(frames) // 10) == 0:
                        logger.info(f"    OCR progress: frame {i}/{len(frames)}")
                    ocr_result = ocr_engine.detect_text(frame, timestamps[i], i)
                    ocr_results.append(ocr_result)
            except Exception as e:
                logger.error(f"OCR failed: {e}")
                ocr_results = [None] * len(frames)
            finally:
                if hasattr(ocr_engine, 'unload_model'):
                    ocr_engine.unload_model()

            # 5c: Scene Captioning (Florence-2 - heavier, ~460MB)
            logger.info("  5c: Scene captioning (Florence-2)")
            metadata_store.update_video_stage(video_id, "Stage 5c: Scene captioning")
            scene_captioner = get_scene_captioner()
            captions = []
            try:
                # Caption only keyframes or every Nth frame to save time
                caption_interval = max(1, len(frames) // 50)  # At most 50 captions
                for i, frame in enumerate(frames):
                    if i % caption_interval == 0:
                        caption = scene_captioner.caption(frame, timestamps[i])
                        captions.append(caption)
                    else:
                        captions.append(captions[-1] if captions else "")
                scene_captioner.unload_model()
            except Exception as e:
                logger.error(f"Captioning failed: {e}")
                captions = [""] * len(frames)

            # 5d: Image Embeddings (CLIP - on CPU)
            logger.info("  5d: Image embeddings (CLIP)")
            metadata_store.update_video_stage(video_id, "Stage 5d: Image embeddings")
            image_embedder = get_image_embedder()
            frame_embeddings = []
            try:
                frame_embeddings = image_embedder.embed_frames_batch(frames)
            except Exception as e:
                logger.error(f"Image embedding failed: {e}")

            # Store frame embeddings in ChromaDB
            if frame_embeddings:
                frame_ids = [f"{video_id}_frame_{i}" for i in range(len(frame_embeddings))]
                frame_metas = [
                    {
                        "video_id": video_id,
                        "timestamp": ts,
                        "objects": ", ".join(
                            detection_results[i].object_names
                            if i < len(detection_results) and detection_results[i]
                            else []
                        ),
                        "caption": captions[i] if i < len(captions) else "",
                    }
                    for i, ts in enumerate(timestamps)
                ]
                vector_store.add_frames_batch(frame_ids, frame_embeddings, frame_metas)

            # ---------------------------------------------------------------
            # Stage 6: Event fusion
            # ---------------------------------------------------------------
            logger.info("Stage 6: Fusing events")
            metadata_store.update_video_stage(video_id, "Stage 6: Fusing events")
            event_builder = get_event_builder()

            # Build speaker labels
            speaker_labels: dict[float, str] = {}
            if transcript_result:
                speaker_detector = SpeakerDetector()
                turns = speaker_detector.detect_speaker_turns(transcript_result)
                for turn in turns:
                    speaker_labels[turn.start] = turn.speaker_label

            fused_events = event_builder.build_events(
                frame_timestamps=timestamps,
                transcript=transcript_result,
                detections=[d for d in detection_results if d is not None],
                ocr_results=[o for o in ocr_results if o is not None],
                captions=captions,
                speaker_labels=speaker_labels,
            )

            # Store events in SQLite
            event_dicts = [
                {
                    "video_id": video_id,
                    **e.to_dict(),
                }
                for e in fused_events
            ]
            metadata_store.create_events_batch(event_dicts)

            # ---------------------------------------------------------------
            # Stage 7: Chunk building
            # ---------------------------------------------------------------
            logger.info("Stage 7: Building chunks")
            metadata_store.update_video_stage(video_id, "Stage 7: Building chunks")
            from app.config import ChunkStrategy
            chunk_builder = get_chunk_builder()
            strategy_map = {
                "time": ChunkStrategy.TIME,
                "scene": ChunkStrategy.SCENE,
                "hybrid": ChunkStrategy.HYBRID,
            }
            strategy = strategy_map.get(chunk_strategy, ChunkStrategy.TIME)
            chunks = chunk_builder.build_chunks(fused_events, strategy=strategy)
            logger.info(f"Built {len(chunks)} chunks")

            # ---------------------------------------------------------------
            # Stage 8: Summarization + embedding
            # ---------------------------------------------------------------
            logger.info("Stage 8: Summarizing and embedding chunks")
            metadata_store.update_video_stage(video_id, "Stage 8: Summarizing and embedding chunks")
            summarizer = get_summarizer()

            for chunk in chunks:
                # Generate summary
                try:
                    summary = await summarizer.summarize_chunk(
                        transcript=chunk.transcript,
                        caption=chunk.caption,
                        objects=chunk.objects,
                        ocr_texts=chunk.ocr_texts,
                        speaker=chunk.speaker,
                        start_time=chunk.start_time,
                        end_time=chunk.end_time,
                    )
                    chunk.summary = summary
                except Exception as e:
                    logger.error(f"Summarization failed for chunk {chunk.chunk_index}: {e}")
                    chunk.summary = chunk.transcript[:200] if chunk.transcript else ""

                # Extract keywords
                try:
                    keywords = await summarizer.extract_keywords(chunk.to_text())
                except Exception:
                    keywords = []

                # Store chunk in SQLite
                chunk_record = metadata_store.create_chunk(
                    video_id=video_id,
                    chunk_index=chunk.chunk_index,
                    start_time=chunk.start_time,
                    end_time=chunk.end_time,
                    transcript=chunk.transcript,
                    objects=chunk.objects,
                    ocr_texts=chunk.ocr_texts,
                    caption=chunk.caption,
                    summary=chunk.summary,
                    keywords=keywords,
                    speaker=chunk.speaker,
                    scene_type=chunk.scene_type,
                    chunk_type=chunk.chunk_type,
                )

                # Store embedding in ChromaDB
                vector_store.add_chunk(
                    chunk_id=chunk_record.id,
                    text=chunk.to_text(),
                    metadata=chunk.to_metadata(video_id),
                )

                # Update chunk with embedding reference
                metadata_store.update_chunk_embedding_id(chunk_record.id, chunk_record.id)

            # ---------------------------------------------------------------
            # Stage 9: Hierarchical memory
            # ---------------------------------------------------------------
            logger.info("Stage 9: Generating hierarchical summaries")
            try:
                memory_manager = get_memory_manager()
                await memory_manager.generate_summaries(video_id)
            except Exception as e:
                logger.error(f"Memory generation failed: {e}")

            # ---------------------------------------------------------------
            # Stage 10: Finalize
            # ---------------------------------------------------------------
            elapsed = time.time() - start_time
            metadata_store.update_video_status(video_id, "completed")
            metadata_store.complete_session(
                session.id,
                total_chunks=len(chunks),
                total_events=len(fused_events),
            )

            stats = {
                "video_id": video_id,
                "frames_extracted": len(frames),
                "events_created": len(fused_events),
                "chunks_created": len(chunks),
                "transcript_words": transcript_result.word_count if transcript_result else 0,
                "processing_time_seconds": round(elapsed, 1),
                "status": "completed",
            }

            logger.info("Pipeline complete", extra=stats)

            # Cleanup
            source.cleanup()
            return stats

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            metadata_store.update_video_status(video_id, "failed")
            source.cleanup() if 'source' in dir() else None
            raise
