# TurboQuant-DGX

A PyTorch version of [TurboQuant (ICLR 2026)](https://arxiv.org/abs/2504.19874), which shrinks the memory a language model uses for its context (the KV cache). It's for people who run Hugging Face models on their own GPU and want longer contexts. I built and tested it on an NVIDIA DGX Spark.

## What it does

It stores the cache in 2 to 4 bits per number, using PolarQuant (rotation + Lloyd-Max quantization). QJL (1-bit error correction) is in the library as a separate module, and the cache doesn't use it yet. By default it quantizes only the keys, because quantizing the values hurts the output more. Pass `quantize_values=True` to do both. The 3-bit setting isn't packed yet, so each number still takes a full byte.

## Results

- **1,000 experiments** across Qwen3 (0.6B, 4B, 14B, 32B) and Mistral-7B
- **3.88x smaller KV cache** at 4 bits with keys and values both quantized, and 0.995 cosine similarity on the quantized vectors
- **9.1x faster Triton kernel** at 4,096 tokens, after an AI agent spent 51 iterations on it
- By calculation, Qwen3-32B has room for a **524K token context** on a 128GB GPU at 4 bits, keys and values both quantized. At FP16 the limit is 128K. I haven't run it at that length, and Qwen has only [validated the model up to 131K](https://huggingface.co/Qwen/Qwen3-32B).

Small models lose quality at low bit widths. The [white paper](docs/whitepaper.md) has the results for each model size, and the raw numbers are in [results/benchmarks](results/benchmarks).

## What's in the repo

```
turboquant/           # Core library
  codebook.py         # Lloyd-Max quantization
  polarquant.py       # PolarQuant (rotation + quantization)
  qjl.py             # Johnson-Lindenstrauss error correction
  packing.py          # Bit-packing (4-bit, 2-bit)
  cache.py            # TurboQuantCache (HF-compatible)
  kernels/            # Triton fused attention kernel
tests/                # Unit, edge-case and end-to-end tests
autoresearch/         # Scripts that ran the experiments
benchmarks/           # Speed, quality and context length
server/               # OpenAI-style chat server (FastAPI)
scripts/              # Download a model, start the server
docs/                 # White paper, research summary, audit reports
```

## Quick start

The library runs on a CPU. The Triton kernel, the benchmarks and the experiment scripts need Linux and an NVIDIA GPU, and the tests that need a GPU are skipped without one.

```bash
git clone https://github.com/BioInfo/turboquant-dgx.git
cd turboquant-dgx
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the tests
PYTHONPATH=. pytest tests/ -v
```

Use it with a Hugging Face model:

```python
from turboquant import TurboQuantCache

cache = TurboQuantCache(num_bits=4)
output = model.generate(input_ids, past_key_values=cache, use_cache=True)
```

On a machine with a GPU:

```bash
# Start the chat server on port 8000 (loads Qwen/Qwen3-32B, about 64 GB)
./scripts/start-server.sh 8000

# Or pick a smaller model
TURBOQUANT_MODEL=Qwen/Qwen3-0.6B ./scripts/start-server.sh 8000

# Run the parameter sweep on Qwen3-0.6B
python autoresearch/batch_sweep.py
```

The server listens on every network interface and has no login, so keep it on a network you trust.

## Dendrite

[Dendrite](https://github.com/BioInfo/dendrite), my inference engine in Rust, uses the same quantization and doesn't have to unpack the cache first. I write about both on [my blog](https://ai.rundatarun.io).

## Hardware

NVIDIA DGX Spark GB10 (128GB VRAM, Blackwell architecture).

## License

MIT

## Citation

If you use this code, please cite the original TurboQuant paper:

```bibtex
@inproceedings{turboquant2026,
  title={TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate},
  author={Zandieh, Amir and Daliri, Majid and Hadian, Majid and Mirrokni, Vahab},
  booktitle={ICLR},
  year={2026},
  url={https://arxiv.org/abs/2504.19874}
}
```
