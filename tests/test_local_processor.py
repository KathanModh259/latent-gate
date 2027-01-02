"""Tests for LocalProcessor helper methods (no Ollama required)."""

import pytest
from latent_gate.config import PipelineConfig
from latent_gate.local_processor import LocalProcessor


class TestLocalProcessorHelpers:

    def setup_method(self):
        config = PipelineConfig(enable_caching=False)
        self.processor = LocalProcessor(config)

    def test_predict_splits_description_and_lists(self):
        payload = self.processor.predict(
            'A kitchen with a sign\nthat reads "OPEN".\n'
            "Objects: stove, fridge, table.\n**Actions:** cooking\nColors: white, brown"
        )
        assert payload.scene_description == 'A kitchen with a sign that reads "OPEN".'
        assert payload.objects_detected == ["stove", "fridge", "table"]
        assert payload.actions_activities == ["cooking"]
        assert payload.dominant_colors == ["white", "brown"]
        assert payload.extraction_model == self.processor.config.vision_model

    def test_predict_treats_none_as_empty(self):
        payload = self.processor.predict("A wall.\nObjects: wall\nActions: None\nColors: none")
        assert payload.objects_detected == ["wall"]
        assert payload.actions_activities == []
        assert payload.dominant_colors == []

    def test_predict_keeps_a_reply_without_lists(self):
        payload = self.processor.predict("  Just a photo of a dog.  ")
        assert payload.scene_description == "Just a photo of a dog."
        assert payload.objects_detected == []

    def test_predict_empty_reply(self):
        assert self.processor.predict("").is_empty()

    def test_encode_image_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            self.processor.encode_image_to_base64("nonexistent_image.jpg")

    def test_encode_image_bad_format(self):
        # Create a temp file with bad extension
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"fake data")
            temp_path = f.name
        try:
            with pytest.raises(ValueError, match="Unsupported"):
                self.processor.encode_image_to_base64(temp_path)
        finally:
            os.unlink(temp_path)
