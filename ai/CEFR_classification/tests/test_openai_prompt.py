import json
import sys
from types import SimpleNamespace

import pytest
import pandas as pd

import evaluate
from cefr_models.openai_prompt import OpenAIPromptClassifier


class _FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = (
            self.content.pop(0)
            if isinstance(self.content, list)
            else self.content
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                )
            ]
        )


def _with_fake_response(model, content):
    completions = _FakeCompletions(content)
    model._client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return completions


def test_fit_is_noop_and_predict_cache_prevents_duplicate_api_calls():
    model = OpenAIPromptClassifier(model_name="test-model")
    model.fit(["A short text."], ["A2"])
    completions = _with_fake_response(
        model,
        json.dumps(
            {"predictions": [{"id": 0, "cefr_level": "B1"}]}
        ),
    )

    assert model.predict(["A short text."]) == ["B1"]
    probabilities = model.predict_proba(["A short text."])

    assert probabilities == [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]
    assert len(completions.calls) == 1
    assert completions.calls[0]["model"] == "test-model"
    assert completions.calls[0]["temperature"] == 0


def test_predict_sends_multiple_texts_per_request_and_keeps_order():
    model = OpenAIPromptClassifier(model_name="test-model", batch_size=2)
    completions = _with_fake_response(
        model,
        [
            json.dumps(
                {
                    "predictions": [
                        {"id": 0, "cefr_level": "B1"},
                        {"id": 1, "cefr_level": "B2"},
                    ]
                }
            ),
            json.dumps(
                {"predictions": [{"id": 0, "cefr_level": "C1"}]}
            ),
        ],
    )

    predictions = model.predict(["text one", "text two", "text three", "text two"])

    assert predictions == ["B1", "B2", "C1", "B2"]
    assert len(completions.calls) == 2
    first_batch = json.loads(completions.calls[0]["messages"][1]["content"])
    second_batch = json.loads(completions.calls[1]["messages"][1]["content"])
    assert len(first_batch["texts"]) == 2
    assert len(second_batch["texts"]) == 1


def test_save_and_load_preserve_prompt_model_configuration(tmp_path):
    model = OpenAIPromptClassifier(
        model_name="test-model",
        base_url="https://api.example.test/v1",
        base_url_env="TEST_BASE_URL",
        api_key_env="TEST_API_KEY",
    )
    model.save(tmp_path)

    loaded = OpenAIPromptClassifier.load(tmp_path)

    assert loaded.params == model.params


def test_client_uses_jedha_environment_configuration(monkeypatch):
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setenv("JEDHA_AI_API_KEY", "test-key")
    monkeypatch.setenv("JEDHA_AI_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=fake_openai))

    model = OpenAIPromptClassifier()
    model._get_client()

    assert captured == {
        "api_key": "test-key",
        "base_url": "https://api.example.test/v1",
    }


def test_evaluation_config_creates_prompt_model_without_registry():
    model = evaluate.load_evaluation_model(
        {
            "model": {
                "name": "openai_prompt",
                "config": {"model_name": "gpt-4o-mini"},
            }
        }
    )

    assert isinstance(model, OpenAIPromptClassifier)
    assert model.params["model_name"] == "gpt-4o-mini"


def test_direct_evaluation_calls_model_with_texts(monkeypatch):
    class FakeTracker:
        def __init__(self, **kwargs):
            pass
        def start(self):
            pass
        def stop(self):
            return 0.0

    monkeypatch.setattr(evaluate, "EmissionsTracker", FakeTracker)
    model = OpenAIPromptClassifier(model_name="gpt-4o-mini")
    completions = _with_fake_response(
        model,
        json.dumps(
            {"predictions": [{"id": 0, "cefr_level": "B1"}]}
        ),
    )

    predictions, emissions = evaluate.predict_with_carbon(
        model,
        pd.DataFrame({"text": ["The text to classify."]}),
    )

    assert predictions == ["B1"]
    assert emissions == 0.0
    assert "The text to classify." in completions.calls[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    "content",
    [
        '{"predictions":[{"id":0,"cefr_level":"D1"}]}',
        '{"predictions":[{"id":1,"cefr_level":"B1"}]}',
        "not JSON",
    ],
)
def test_invalid_model_output_is_rejected(content):
    model = OpenAIPromptClassifier(model_name="test-model")
    _with_fake_response(model, content)

    with pytest.raises(ValueError):
        model.predict(["A short text."])
