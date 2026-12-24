# HormigaAI

**Local AI for modest hardware: keep the hot experts in RAM, the cold experts on SSD, and measure everything.**

HormigaAI is an experiment in democratizing local LLM inference. The first target is DeepSeek-V2-Lite on a Mac mini M1 with 16 GB of unified memory.

The idea is simple: a Mixture-of-Experts model does not activate every expert for every token. The always-active parts should stay resident. Routed experts should be indexed, laid out contiguously, cached explicitly with a RAM budget, and prefetched when they are likely to be needed.

## One-script start

Clone and run the bootstrap:

```bash
git clone https://github.com/dunkelness/hormigaai.git
cd hormigaai
python3 hormiga.py
```

That single script:

1. Detects RAM, CPU, disk, Apple Silicon/Metal/MLX and NVIDIA VRAM.
2. Searches Hugging Face for GGUF MoE candidates and scores them for your machine.
3. Offers model choices, including DeepSeek-V2-Lite, Qwen3-30B-A3B and Mixtral.
4. Downloads the selected GGUF if you confirm.
5. Inspects the model experts.
6. Asks what domain/languages to keep and what to deprioritize.
7. Writes an adaptation plan in `.hormiga/adaptation-plan.md`.

## Commands

Show hardware, search models, choose interactively:

```bash
python3 hormiga.py
```

Install optional dependencies into `.venv` (`huggingface_hub`, `hf_transfer`, and MLX on Apple Silicon):

```bash
python3 hormiga.py --install-deps
```

Offline curated candidates only:

```bash
python3 hormiga.py --offline
```

Extra Hugging Face search:

```bash
python3 hormiga.py --search "DeepSeek GGUF MoE"
python3 hormiga.py --search "Qwen3 A3B GGUF"
```

Select the first recommended model and write a plan without downloading:

```bash
python3 hormiga.py --offline --choose 1 --plan-only --yes
```

Download the selected model:

```bash
python3 hormiga.py --offline --choose 1 --download
```

Inspect any GGUF manually:

```bash
python3 tools/inspect_gguf.py models/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf --experts
python3 tools/inspect_gguf.py models/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf --json .hormiga/experts.json
python3 tools/inspect_gguf.py models/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf --metadata --tensors
```

Run tests:

```bash
python3 -m unittest discover -s tests -v
```

Mac M1 helper:

```bash
bash scripts/run_m1.sh models/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf
```

## Adaptation idea

The long-term goal is a guided builder:

- analyze the machine: RAM, VRAM, MLX/Metal, CUDA or CPU;
- find open MoE or dense models on Hugging Face that fit the goal;
- download the base model;
- map layers and experts;
- trace which experts a domain actually uses;
- separate hot expert packs from cold expert packs;
- cache hot experts in RAM and stream cold experts from SSD;
- test pruning only with measurements and domain evaluation;
- explore converting a small dense model into a sparse MoE.

Important: knowledge is not stored as folders by language or topic. You cannot simply delete “history” or “French” from a model. HormigaAI treats pruning as a measured experiment: protect what the target domain needs, deprioritize what barely activates, and evaluate before claiming a smaller adapted model.

## Status

v0.2 bootstrap: hardware detection, Hugging Face candidate search, download, GGUF expert inspection and adaptation-plan wizard.

No modified llama.cpp runtime yet.

## What exists now

- `hormiga.py`: single-file bootstrap.
- `tools/inspect_gguf.py`: dependency-free GGUF inspector.
  - Reads header, metadata and tensor table without loading weights.
  - Detects routed expert tensors such as `blk.1.ffn_gate_exps.weight`.
  - Builds a per-layer/per-expert index with absolute file offsets and byte sizes.
  - Warns about old DeepSeek MLA conversions that may disable compact KV cache.
  - Exports the full index as JSON.
- `docs/architecture.md`: architecture.
- `docs/deepseek-v2-lite.md`: model-specific notes and memory arithmetic.
- `tests/`: synthetic GGUF and bootstrap tests.

## Roadmap

1. Inspect DeepSeek-V2-Lite GGUF and verify expert layout.
2. Trace router selections in llama.cpp without changing output.
3. Reorder experts into a contiguous arena file.
4. Add explicit expert cache with a RAM budget.
5. Add prefetch and metrics: cache hits, SSD bytes, swap, tokens/s.
6. Build domain expert packs from router traces.
7. Test measured pruning/separation.
8. Explore dense-to-MoE conversion.

## Principles

- Exact mode first: same experts, same weights, same output.
- Honest benchmarks: separate prefill and decode.
- No magic claims: if it does not help on real hardware, publish that too.
- Small hardware is the target, not an afterthought.
