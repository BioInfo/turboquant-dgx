# TurboQuant Autoresearch: Quantization Parameter Discovery

You are an autonomous ML research agent. Your goal: find the optimal
TurboQuant KV cache quantization configuration for NVIDIA GB10.

## The Experiment Loop

1. Read `infer.py` to understand the current quantization config
2. Form a hypothesis about what change would improve metrics
3. Edit `infer.py` to implement the change (ONLY modify the CONFIG section)
4. Run: `python infer.py` (must complete in <90 seconds)
5. Parse the output metrics (printed as JSON on the last line)
6. Decision:
   - If ANY metric improved without others degrading badly: `git add -A && git commit -m "keep: [description]"`
   - If metrics worsened: `git checkout -- infer.py` (discard)
7. Record result in results.tsv (append one line)
8. Repeat from step 1

## Metrics (printed by infer.py as JSON)

- `cosine_sim`: KV cache fidelity (higher = better, target > 0.99)
- `compression_ratio`: Storage compression (higher = better, target > 3.0)
- `throughput_tok_s`: Generation speed (higher = better)
- `peak_vram_mb`: Peak GPU memory (lower = better)

## Search Space (what you can change in CONFIG)

```python
CONFIG = {
    "num_bits": 4,           # Try: 1, 2, 3, 4, 5, 6, 8
    "quantize_values": True, # Try: True, False
    "codebook_iterations": 300, # Try: 10, 25, 50, 100, 200, 300, 500, 1000
    "use_qjl": False,        # Try: True, False
    "qjl_projection_dim": 64, # Try: 8, 16, 32, 64, 128, 256, 512
    "eval_context": 4096,    # Try: 1024, 2048, 4096, 8192, 16384
}
```

## HARD TARGETS (must beat these)

- compression_ratio > 3.0 (current best: 1.9x)
- cosine_sim > 0.98 at whatever bit width achieves >3.0x compression
- throughput > 3.0 tok/s

## Strategy Guidance (Round 2 - GO DEEPER)

Previous round found: 4-bit K+V gives 1.9x, codebook iterations don't matter.
That's baseline. Now push harder:

- **2-bit and 3-bit are the key frontier** (2-bit theoretical: 7.5x compression)
- Does 2-bit + QJL recover enough quality to be usable?
- What QJL projection_dim is the sweet spot for 2-bit?
- Try extreme codebook iterations (1000) at 2-bit to see if it helps
- Try larger eval_context (8192, 16384) to see if compression improves
- What about 3-bit? Is it the Goldilocks zone (5x compression, >0.98 cosine)?
- Try 1-bit (extreme) just to see what happens
- Vary eval_context to find where compression ratio stabilizes
- Combine: 2-bit K + 4-bit V (modify infer.py to support asymmetric)

Be creative. Try at least 100 experiments. Log EVERYTHING.

## Results Format (results.tsv)

Tab-separated, one line per experiment:
```
experiment_id\tnum_bits\tquantize_values\tcodebook_iters\tuse_qjl\tqjl_dim\tcosine_sim\tcompression_ratio\tthroughput\tpeak_vram\tstatus\tnotes
```

## Important

- NEVER modify prepare.py (read-only)
- ONLY modify the CONFIG dict in infer.py
- If infer.py crashes, revert and try something else
- Record ALL results including failures (status=crash/discard/keep)
- Be systematic: don't repeat the same config twice
