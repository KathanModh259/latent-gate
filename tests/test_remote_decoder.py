"""Tests for RemoteDecoder factory and formatting."""

import json
from unittest.mock import MagicMock, patch

import pytest

from latent_gate.config import PipelineConfig
from latent_gate.fast_client import FastClient
from latent_gate.pipeline import _FallbackDecoderWrapper
from latent_gate.remote_decoder import (
    create_decoder,
    OpenAIDecoder,
    AnthropicDecoder,
    BedrockDecoder,
    GoogleDecoder,
    OllamaRemoteDecoder,
)


class TestDecoderFactory:

    def test_create_openai(self):
        config = PipelineConfig(remote_provider="openai")
        decoder = create_decoder(config)
        assert isinstance(decoder, OpenAIDecoder)

    def test_create_anthropic(self):
        config = PipelineConfig(remote_provider="anthropic")
        decoder = create_decoder(config)
        assert isinstance(decoder, AnthropicDecoder)

    def test_create_google(self):
        config = PipelineConfig(remote_provider="google")
        decoder = create_decoder(config)
        assert isinstance(decoder, GoogleDecoder)

    def test_create_ollama(self):
        config = PipelineConfig(remote_provider="ollama")
        decoder = create_decoder(config)
        assert isinstance(decoder, OllamaRemoteDecoder)

    def test_create_unknown_defaults_to_openai(self):
        config = PipelineConfig(remote_provider="unknown_provider")
        decoder = create_decoder(config)
        assert isinstance(decoder, OpenAIDecoder)

    def test_custom_base_url(self):
        config = PipelineConfig(
            remote_provider="openai",
            remote_base_url="https://custom.endpoint.com/v1",
        )
        decoder = create_decoder(config)
        assert isinstance(decoder, OpenAIDecoder)
        assert decoder.base_url == "https://custom.endpoint.com/v1"


def test_google_stream_reads_server_sent_events():
    client = MagicMock()
    event = {"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]}
    client.post_stream.return_value.iter_lines.return_value = [
        b"data: " + json.dumps(event).encode(),
        b"",
    ]
    decoder = GoogleDecoder(PipelineConfig(remote_provider="google"), client)
    assert list(decoder.decode_stream("x", "")) == ["Hi"]
    assert client.post_stream.call_args.args[0].endswith("?alt=sse")


def test_bedrock_stream_unwraps_chunks():
    boto3 = MagicMock()
    chunk = {"type": "content_block_delta", "delta": {"text": "Hi"}}
    boto3.client.return_value.invoke_model_with_response_stream.return_value = {
        "body": [{"chunk": {"bytes": json.dumps(chunk).encode()}}]
    }
    decoder = BedrockDecoder(PipelineConfig(remote_provider="bedrock"), MagicMock())
    with patch.dict("sys.modules", {"boto3": boto3}):
        assert list(decoder.decode_stream("x", "")) == ["Hi"]


def test_ollama_context_grows_with_the_prompt():
    """Ollama silently drops the start of a prompt that exceeds num_ctx."""
    assert FastClient.context_size("short", 200) == 2048
    assert FastClient.context_size("word " * 6000, 200) >= 6200


def test_fallback_never_restarts_a_half_streamed_answer():
    def broken(*_):
        yield "half"
        raise ConnectionError("dropped")

    primary, fallback = MagicMock(decode_stream=broken), MagicMock()
    stream = _FallbackDecoderWrapper(primary, fallback).decode_stream("x", "")
    assert next(stream) == "half"
    with pytest.raises(ConnectionError):
        next(stream)
    fallback.decode_stream.assert_not_called()
