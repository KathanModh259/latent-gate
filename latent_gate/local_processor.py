"""
Local Processor — X-Encoder + Predictor (runs on Ollama, FREE)

Speed Optimizations:
  1. Uses FastClient (connection pooling + keep_alive)
  2. One short model call per image
"""

import re
import base64
import time
import logging
import io
from pathlib import Path

from latent_gate.config import PipelineConfig
from latent_gate.payload import SemanticPayload
from latent_gate.cache import PayloadCache
from latent_gate.fast_client import FastClient

logger = logging.getLogger("latent_gate.local")

_LIST_LINE_RE = re.compile(r"^[\s*]*(Objects|Actions|Colors)[\s*]*:[\s*]*", re.I | re.M)


class LocalProcessor:
    """
    Handles all local (free) processing via Ollama.

    Two stages:
      X-Encode: Image → Raw visual extraction (via multimodal model)
      Predict:  Raw extraction → Structured SemanticPayload
    """

    # Plain text on purpose: given a JSON template, llava:7b copied the template back
    # ("obj1", "1 sentence"), and in forced-JSON mode it invented or skipped visible text.
    EXTRACTION_PROMPT = (
        "Describe this image in two sentences. Quote any text you can read.\n"
        "Then write three more lines, each a short comma-separated list, "
        "starting with Objects:, Actions: and Colors:"
    )

    def __init__(self, config: PipelineConfig, client: FastClient = None):
        self.config = config
        self.client = client or FastClient(config)
        self.cache = PayloadCache(config) if config.enable_caching else None

    # ----------------------------------------------------------------
    # Image Handling
    # ----------------------------------------------------------------

    @staticmethod
    def encode_image_to_base64(image_path: str, max_dimension: int = 0) -> str:
        """Read an image file and return its base64 encoding."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"):
            raise ValueError(f"Unsupported image format: {path.suffix}")

        if max_dimension and max_dimension > 0:
            resized = LocalProcessor._try_resize_image(path, max_dimension)
            if resized:
                return base64.b64encode(resized).decode("utf-8")

        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    @staticmethod
    def _try_resize_image(path: Path, max_dimension: int) -> bytes:
        """Resize large images when Pillow is available; otherwise keep original bytes."""
        try:
            from PIL import Image
        except ImportError:
            return b""

        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                longest = max(width, height)
                if longest <= max_dimension:
                    return b""

                scale = max_dimension / longest
                new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
                resample = getattr(Image, "Resampling", Image).LANCZOS
                image = image.convert("RGB")
                image.thumbnail(new_size, resample)

                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=85, optimize=True)
                logger.debug(
                    "Resized image before vision processing: %sx%s -> %sx%s",
                    width,
                    height,
                    image.size[0],
                    image.size[1],
                )
                return buffer.getvalue()
        except Exception as e:
            logger.debug(f"Image resize skipped for {path}: {e}")
            return b""

    # ----------------------------------------------------------------
    # Stage 1: X-Encoder (Vision Extraction)
    # ----------------------------------------------------------------

    def x_encode(self, image_path: str) -> str:
        """
        X-Encoder: Extract raw visual semantics using local multimodal model.
        Uses FastClient for connection pooling + keep_alive.
        """
        logger.info(f"X-Encoder: Processing '{image_path}' with {self.config.vision_model}")

        image_b64 = self.encode_image_to_base64(
            image_path,
            max_dimension=self.config.max_image_dimension,
        )

        raw_output = self.client.ollama_generate(
            model=self.config.vision_model,
            prompt=self.EXTRACTION_PROMPT,
            images=[image_b64],
            max_tokens=self.config.max_local_summary_tokens,
        )

        logger.debug(f"X-Encoder output ({len(raw_output)} chars)")
        return raw_output

    # ----------------------------------------------------------------
    # Stage 2: Predictor (Structured Compression)
    # ----------------------------------------------------------------

    def predict(self, raw_extraction: str) -> SemanticPayload:
        """Split the model's reply into a description and its Objects/Actions/Colors lists."""
        text, *rest = _LIST_LINE_RE.split(raw_extraction.strip())
        lists = {}
        for label, items in zip(rest[::2], rest[1::2]):
            items = items.strip().split("\n")[0].strip(" .")
            found = [x.strip() for x in items.split(",") if x.strip()]
            lists.setdefault(label.lower(), [] if found in (["none"], ["None"]) else found)
        return SemanticPayload(
            scene_description=" ".join(text.split()),
            objects_detected=lists.get("objects", []),
            actions_activities=lists.get("actions", []),
            dominant_colors=lists.get("colors", []),
            extraction_model=self.config.vision_model,
        )

    # ----------------------------------------------------------------
    # Full Local Pipeline
    # ----------------------------------------------------------------

    def process(self, image_path: str) -> SemanticPayload:
        """
        Full local pipeline: X-Encode → Predict → SemanticPayload
        """
        start_time = time.time()

        # Check cache first
        if self.cache:
            cached = self.cache.get(image_path)
            if cached:
                logger.info("Cache hit — instant return")
                return cached

        # Stage 1: X-Encode
        raw = self.x_encode(image_path)

        # Stage 2: Predict
        payload = self.predict(raw)
        payload.extraction_time_ms = (time.time() - start_time) * 1000
        payload.source_image = image_path

        # Cache the result
        if self.cache:
            self.cache.put(image_path, payload)

        logger.info(
            f"Local done: ~{payload.estimated_token_count} tokens, "
            f"{payload.extraction_time_ms:.0f}ms"
        )
        return payload
