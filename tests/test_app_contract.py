from app.providers.base import OcrProvider
from app.schemas import OcrResult


class DummyProvider(OcrProvider):
    name = "dummy"

    def extract(self, image_bytes: bytes) -> OcrResult:
        return OcrResult.empty(provider=self.name, raw_text="synthetic glucose 105")


def test_provider_contract_returns_three_layer_schema():
    result = DummyProvider().extract(b"fake-image")

    assert "fasting_glucose" in result.normalized_fields
    assert result.normalized_fields["fasting_glucose"].value is None
    assert result.normalized_fields["fasting_glucose"].confidence == 0.0
    assert result.raw.text == "synthetic glucose 105"
    assert result.raw.regions == []
