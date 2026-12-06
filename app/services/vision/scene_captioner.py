"""
Scene captioning using Microsoft Florence-2.

Generates natural language descriptions of video frames.
E.g., "A woman is presenting slides while three people are seated."
"""

from __future__ import annotations

import logging

import numpy as np

from app.config import DeviceType, Settings

logger = logging.getLogger(__name__)


class SceneCaptioner:
    """
    Florence-2-base scene captioner.

    Generates detailed captions describing frame content.
    On RTX 3050 4GB: loaded to GPU on-demand, unloaded after batch to free VRAM.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None
        self._processor = None
        self._model_name = settings.captioning.model
        self._task_prompt = settings.captioning.task_prompt
        self._max_new_tokens = settings.captioning.max_new_tokens
        self._num_beams = settings.captioning.num_beams

        if settings.captioning.device == DeviceType.AUTO:
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = settings.captioning.device.value

        self._torch_dtype = settings.captioning.torch_dtype

    def _ensure_model(self) -> None:
        """Lazy-load Florence-2 model."""
        if self._model is not None:
            return

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoProcessor

        # Patch for Florence-2 bug on newer transformers versions
        if not hasattr(transformers.PretrainedConfig, "forced_bos_token_id"):
            transformers.PretrainedConfig.forced_bos_token_id = None

        dtype = torch.float16 if self._torch_dtype == "float16" and self._device == "cuda" else torch.float32

        logger.info(
            "Loading Florence-2 model",
            extra={"model": self._model_name, "device": self._device, "dtype": str(dtype)},
        )

        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            self._model = self._model.to(self._device)
            logger.info(f"Florence-2 loaded on {self._device}")
        except Exception as e:
            logger.warning(f"Failed to load Florence-2 on {self._device}: {e}")
            if self._device == "cuda":
                logger.info("Falling back to CPU for Florence-2")
                self._device = "cpu"
                self._model = AutoModelForCausalLM.from_pretrained(
                    self._model_name,
                    torch_dtype=torch.float32,
                    trust_remote_code=True,
                )
            else:
                raise

        self._processor = AutoProcessor.from_pretrained(
            self._model_name,
            trust_remote_code=True,
        )

        logger.info("Florence-2 model loaded")

    def caption(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0,
    ) -> str:
        """
        Generate a caption for a single frame.

        Args:
            frame: BGR image (OpenCV format).
            timestamp: Frame timestamp.

        Returns:
            Natural language caption string.
        """
        self._ensure_model()
        assert self._model is not None and self._processor is not None

        import cv2
        import torch
        from PIL import Image

        # Convert BGR to RGB PIL Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        # Prepare inputs
        inputs = self._processor(
            text=self._task_prompt,
            images=image,
            return_tensors="pt",
        ).to(self._device)

        # Handle dtype conversion for pixel values
        if self._device == "cuda" and self._torch_dtype == "float16":
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

        # Generate
        with torch.no_grad():
            generated_ids = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                num_beams=self._num_beams,
            )

        # Decode
        generated_text = self._processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )[0]

        # Post-process
        parsed = self._processor.post_process_generation(
            generated_text,
            task=self._task_prompt,
            image_size=(image.width, image.height),
        )

        # Extract caption text from parsed result
        caption = ""
        if isinstance(parsed, dict):
            caption = parsed.get(self._task_prompt, str(parsed))
        else:
            caption = str(parsed)

        return caption.strip()

    def caption_batch(
        self,
        frames: list[np.ndarray],
        timestamps: list[float],
    ) -> list[str]:
        """
        Generate captions for a batch of frames.

        Processes frames one at a time (Florence-2 doesn't batch well
        with variable inputs) but keeps the model loaded.

        Args:
            frames: List of BGR images.
            timestamps: Corresponding timestamps.

        Returns:
            List of caption strings.
        """
        captions = []
        for frame, ts in zip(frames, timestamps):
            try:
                caption = self.caption(frame, ts)
                captions.append(caption)
            except Exception as e:
                logger.error(f"Caption failed at {ts:.1f}s: {e}")
                captions.append("")

        logger.info(
            "Batch captioning complete",
            extra={"count": len(captions), "non_empty": sum(1 for c in captions if c)},
        )
        return captions

    def unload_model(self) -> None:
        """Unload model to free VRAM for other models."""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Florence-2 model unloaded")
