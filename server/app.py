"""FastAPI server with OpenAI-compatible API for TurboQuant inference.

Start with:
    python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
"""

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from server.models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    HealthResponse,
    ModelInfo,
    ModelListResponse,
    UsageInfo,
)
from turboquant.cache import TurboQuantCache

logger = logging.getLogger(__name__)

# Global state
_model = None
_tokenizer = None
_cache = None
_config = {
    "model_id": os.environ.get("TURBOQUANT_MODEL", "Qwen/Qwen3-32B"),
    "num_bits": int(os.environ.get("TURBOQUANT_BITS", "4")),
    "quantization": os.environ.get("TURBOQUANT_WEIGHT_QUANT", "none"),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "max_new_tokens": int(os.environ.get("TURBOQUANT_MAX_TOKENS", "2048")),
}


def load_model():
    """Load model with optional weight quantization + TurboQuant cache."""
    global _model, _tokenizer, _cache

    model_id = _config["model_id"]
    quant = _config["quantization"]
    device = _config["device"]

    logger.info(f"Loading model: {model_id}")
    logger.info(f"Weight quantization: {quant}")
    logger.info(f"TurboQuant KV cache: {_config['num_bits']}-bit")
    logger.info(f"Device: {device}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    _tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    load_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16,
    }

    if quant == "nf4":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        load_kwargs["device_map"] = "auto"
    elif quant == "gptq":
        load_kwargs["device_map"] = "auto"
    elif quant == "awq":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = "auto"

    _model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    _model.eval()

    _cache = TurboQuantCache(num_bits=_config["num_bits"])

    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        logger.info(f"Model loaded. GPU memory: {alloc:.1f} GB")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting TurboQuant server...")
    load_model()
    logger.info("Server ready.")
    yield
    logger.info("Shutting down...")
    global _model, _tokenizer, _cache
    del _model, _tokenizer, _cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="TurboQuant Inference Server",
    description="OpenAI-compatible API serving quantized Qwen models with TurboQuant KV cache",
    version="0.1.0",
    lifespan=lifespan,
)


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Build prompt
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        prompt = _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        input_ids = _tokenizer.encode(prompt, return_tensors="pt").to(_config["device"])
        prompt_len = input_ids.shape[1]

        max_new = min(request.max_tokens or 2048, _config["max_new_tokens"])
        temperature = 0.7 if request.temperature is None else request.temperature

        # Generate
        # Note: For Phase 1, we create a fresh cache per request.
        # Persistent cache across requests is Phase 3 optimization.
        cache = TurboQuantCache(num_bits=_config["num_bits"])

        gen_kwargs = {
            "max_new_tokens": max_new,
            "temperature": max(temperature, 0.01),
            "top_p": request.top_p or 0.95,
            "do_sample": temperature > 0.01,
            "past_key_values": cache,
            "use_cache": True,
        }

        if request.top_k is not None:
            gen_kwargs["top_k"] = request.top_k
        if request.repetition_penalty is not None and request.repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = request.repetition_penalty

        with torch.no_grad():
            output = _model.generate(input_ids, **gen_kwargs)

        output_ids = output[0][prompt_len:]
        response_text = _tokenizer.decode(output_ids, skip_special_tokens=True)
        completion_tokens = len(output_ids)

        return ChatCompletionResponse(
            model=_config["model_id"],
            choices=[
                ChatCompletionChoice(
                    message=ChatMessage(role="assistant", content=response_text),
                    finish_reason="stop" if completion_tokens < max_new else "length",
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_len,
                completion_tokens=completion_tokens,
                total_tokens=prompt_len + completion_tokens,
            ),
        )

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise HTTPException(status_code=507, detail="GPU out of memory")
    except Exception as e:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/models")
async def list_models():
    return ModelListResponse(
        data=[
            ModelInfo(
                id=_config["model_id"],
                context_window=131072,
            )
        ]
    )


@app.get("/health")
async def health():
    if _model is None:
        return HealthResponse(
            status="loading",
            model=_config["model_id"],
            gpu_memory_allocated_gb=0,
            gpu_memory_reserved_gb=0,
            cache_seq_length=0,
            turboquant_bits=_config["num_bits"],
        )

    alloc = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    reserved = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0
    seq_len = _cache.get_seq_length() if _cache else 0

    return HealthResponse(
        status="ready",
        model=_config["model_id"],
        gpu_memory_allocated_gb=round(alloc, 2),
        gpu_memory_reserved_gb=round(reserved, 2),
        cache_seq_length=seq_len,
        turboquant_bits=_config["num_bits"],
    )
