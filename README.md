# HormigaAI

**Local AI for modest hardware: keep the hot experts in RAM, the cold experts on SSD, and measure everything.**

HormigaAI is an experiment in democratizing local LLM inference. The first target is DeepSeek-V2-Lite on a Mac mini M1 with 16 GB of unified memory.

The idea is simple: a Mixture-of-Experts model does not activate every expert for every token. The always-active parts should stay resident. Routed experts should be indexed, laid out contiguously, cached explicitly with a RAM budget, and prefetched when they are likely to be needed.

## Status

v0.1 design and GGUF inspector. No modified runtime yet.

## What exists now

- `tools/inspect_gguf.py`: dependency-free GGUF inspector.
  - Reads header, metadata and tensor table without loading weights.
  - Detects routed expert tensors such as `blk.1.ffn_gate_exps.weight`.
  - Builds a per-layer/per-expert index with absolute file offsets and byte sizes.
  - Warns about old DeepSeek MLA conversions that may disable compact KV cache.
  - Exports the full index as JSON.
- `docs/architecture.md`: v0.1 architecture.
- `docs/deepseek-v2-lite.md`: model-specific notes and memory arithmetic.
- `tests/test_inspect_gguf.py`: synthetic GGUF test.

## Quick start

```bash
python3 tools/inspect_gguf.py /path/to/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf --experts
python3 tools/inspect_gguf.py /path/to/model.gguf --json experts.json
python3 -m unittest discover -s tests -v
```

## Roadmap

1. Inspect DeepSeek-V2-Lite GGUF and verify expert layout.
2. Trace router selections in llama.cpp without changing output.
3. Reorder experts into a contiguous arena file.
4. Add explicit expert cache with a RAM budget.
5. Add prefetch and metrics: cache hits, SSD bytes, swap, tokens/s.
6. Explore dense-to-MoE conversion and domain-guided pruning.

## Principles

- Exact mode first: same experts, same weights, same output.
- Honest benchmarks: separate prefill and decode.
- No magic claims: if it does not help on real hardware, publish that too.
- Small hardware is the target, not an afterthought.
