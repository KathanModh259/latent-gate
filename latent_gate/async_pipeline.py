"""
Async Pipeline — Async versions of core LatentGate methods.

Provides non-blocking versions of the pipeline for use in async applications.
Uses asyncio.to_thread() to run synchronous operations in a thread pool.

Features:
  - Async versions of all query methods
  - Concurrent processing for multiple queries
  - Integration with async frameworks (FastAPI, aiohttp, etc.)
"""

import asyncio
import functools
from typing import Optional, List

from latent_gate.config import PipelineConfig
from latent_gate.pipeline import LatentGatePipeline


def _threaded(name: str):
    """Async version of a LatentGatePipeline method, run in a worker thread."""

    @functools.wraps(getattr(LatentGatePipeline, name))
    async def call(self, *args, **kwargs):
        return await asyncio.to_thread(getattr(self.pipeline, name), *args, **kwargs)

    return call


class AsyncLatentGatePipeline:
    """
    Async wrapper for LatentGatePipeline.

    Usage:
        async with AsyncLatentGatePipeline(config) as pipeline:
            result = await pipeline.query("photo.jpg", "What is this?")
            result = await pipeline.query_text("Long prompt...")
    """

    def __init__(self, config: Optional[PipelineConfig] = None, preload: bool = True):
        from latent_gate.config_loader import get_config

        self.config = config or get_config()
        self._pipeline: Optional[LatentGatePipeline] = None
        self._preload = preload

    async def __aenter__(self):
        await self._init_pipeline()
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def _init_pipeline(self):
        """Initialize the pipeline in a thread."""

        def _init():
            return LatentGatePipeline(self.config, preload=self._preload)

        self._pipeline = await asyncio.to_thread(_init)

    async def close(self):
        """Clean up resources."""
        if self._pipeline:
            await asyncio.to_thread(self._pipeline.close)
            self._pipeline = None

    @property
    def pipeline(self) -> LatentGatePipeline:
        """Get the underlying pipeline."""
        if not self._pipeline:
            raise RuntimeError(
                "Pipeline not initialized. Use 'async with' or call _init_pipeline()"
            )
        return self._pipeline

    query = _threaded("query")
    query_text = _threaded("query_text")
    query_conversation = _threaded("query_conversation")
    query_documents = _threaded("query_documents")
    query_universal = _threaded("query_universal")
    query_batch = _threaded("query_batch")

    # ================================================================
    # Concurrent Processing Methods
    # ================================================================

    async def query_many_images(
        self, image_paths: List[str], question: str, max_concurrent: int = 3
    ) -> List[dict]:
        """Ask the same question about several images, at most `max_concurrent` at a time."""
        return await self._query_many(self.query, image_paths, question, max_concurrent)

    async def query_many_texts(
        self, texts: List[str], question: str = "", max_concurrent: int = 3
    ) -> List[dict]:
        """Query several texts, at most `max_concurrent` at a time."""
        return await self._query_many(self.query_text, texts, question, max_concurrent)

    @staticmethod
    async def _query_many(query, items: List[str], question: str, max_concurrent: int):
        semaphore = asyncio.Semaphore(max_concurrent)

        async def one(item: str) -> dict:
            async with semaphore:
                return await query(item, question)

        return await asyncio.gather(*(one(item) for item in items))

    # ================================================================
    # Utility Methods
    # ================================================================

    def reset_selective_decoder(self):
        """Reset the selective decoder state."""
        self.pipeline.reset_selective_decoder()

    @property
    def stats(self) -> dict:
        """Get selective decoding statistics."""
        return self.pipeline.selective_decoder.stats
