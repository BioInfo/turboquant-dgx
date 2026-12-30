"""Server tests with a stand-in model, so they run without a GPU."""

import asyncio

import pytest
import torch

pytest.importorskip("fastapi")

from server import app as server_app
from server.models import ChatCompletionRequest


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "prompt"

    def encode(self, text, return_tensors=None):
        return torch.tensor([[1, 2, 3]])

    def decode(self, ids, skip_special_tokens=True):
        return "ok"


class FakeModel:
    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        return torch.cat([input_ids, torch.tensor([[4]])], dim=1)


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(server_app, "_model", fake)
    monkeypatch.setattr(server_app, "_tokenizer", FakeTokenizer())
    monkeypatch.setitem(server_app._config, "device", "cpu")
    return fake


def ask(**fields):
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **fields)
    return asyncio.run(server_app.chat_completions(request))


@pytest.mark.parametrize("temperature, samples", [(0, False), (None, True), (0.5, True)])
def test_temperature_zero_turns_sampling_off(model, temperature, samples):
    ask(temperature=temperature)
    assert model.kwargs["do_sample"] is samples


def test_reports_the_model_it_loaded(model):
    listed = asyncio.run(server_app.list_models()).data[0].id
    assert listed == server_app._config["model_id"]
    assert ask(model="something-else").model == listed
