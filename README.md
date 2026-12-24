# HormigaAI

**Local AI for modest hardware: keep the hot experts in RAM, the cold experts on SSD, and measure everything.**

HormigaAI is an experiment in democratizing local LLM inference. The first target is DeepSeek-V2-Lite on a Mac mini M1 with 16 GB of unified memory.

The idea is simple: a Mixture-of-Experts model does not activate every expert for every token. The always-active parts should stay resident. Routed experts should be indexed, laid out contiguously, cached explicitly with a RAM budget, and prefetched when they are likely to be needed.

## One-script start

macOS, Linux or Android/Termux:

```bash
curl -fsSL https://raw.githubusercontent.com/dunkelness/hormigaai/main/install.sh | sh
```

Windows: download `install.bat` from this repository and double-click it. It clones or updates HormigaAI, checks Git/Python and starts the bootstrap.

Manual start:

```bash
git clone https://github.com/dunkelness/hormigaai.git
cd hormigaai
python3 hormiga.py
```

No command-line options are needed. It shows total/free RAM, VRAM, disk and a menu to choose from.

That single script:

1. Detects RAM, CPU, disk, Apple Silicon/Metal/MLX and NVIDIA VRAM.
2. Searches Hugging Face for GGUF MoE candidates and scores them for your machine.
3. Offers model choices, including DeepSeek-V2-Lite, Qwen3-30B-A3B and Mixtral.
4. Downloads the selected GGUF if you confirm.
5. Inspects the model experts.
6. Asks what domain/languages to keep and what to deprioritize.
7. Writes an adaptation plan in `.hormiga/adaptation-plan.md`.

## Commands

Normal users only need:

```bash
python3 hormiga.py
```

Advanced commands remain available:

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

Analyze a model deeply: layers, experts, resident base, cache scenarios and router index:

```bash
python3 hormiga.py analyze models/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf --target-ram-gb 8 --profile coding-spanish
```

Build the contiguous SSD expert arena/cache file:

```bash
python3 hormiga.py cache models/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf --target-ram-gb 8 --profile coding-spanish
```

Outputs land in `.hormiga/`: `model-analysis.md`, `model-analysis.json`, `router-index.json`, `expert-cache.hcache` and `expert-cache-manifest.json`.

Adapt the plan to any machine, from an 8 GB laptop to a 128 GB workstation:

```bash
python3 hormiga.py adapt --ram-gb 8 --disk-free-gb 40 --model-gb 9.653 --network-mbps 300 --profile coding-spanish
python3 hormiga.py adapt --ram-gb 16 --disk-free-gb 100 --model-gb 18.557
python3 hormiga.py adapt --ram-gb 128 --disk-free-gb 500 --model-gb 400 --network-mbps 1000
```

Plan a remote Hugging Face model without downloading it first:

```bash
python3 hormiga.py adapt --ram-gb 16 --disk-free-gb 60 --model-gb 400   --remote-repo tensorblock/DeepSeek-V2-Lite-Chat-GGUF   --remote-file DeepSeek-V2-Lite-Chat-Q4_K_M.gguf
```

HormigaAI treats network as a cold tier: index remotely, fetch the GGUF header by HTTP Range, keep base/hot experts on SSD, and request cold experts only when routed.

Open the local web tool console:

```bash
python3 hormiga.py web
# http://127.0.0.1:8765
```

The console is chat-like, with visible tools for hardware, model candidates, files, plan, GGUF analysis and cache building. It binds to localhost and does not expose arbitrary shell execution.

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

v0.8 functional runtime: one-command installers, hardware detection, Hugging Face candidate search, download, deep GGUF/MoE analysis, router index, SSD expert-cache builder, adaptation-plan wizard and local web tool console.

No modified llama.cpp runtime yet.

## What exists now

- `install.sh` / `install.bat`: clone-or-update installers for macOS/Linux/Termux and Windows.
- `hormiga.py`: single-file bootstrap and command entry point.
- `tools/model_analysis.py`: deep model analysis, router index and SSD expert-cache builder.
- `tools/web_console.py`: local chat-like tool console.
- `docs/engine-decision.md`: why llama.cpp is the base, not Ollama or a from-scratch engine.
- `docs/vision.md`: adaptive memory hierarchy, network cold tier and product ideas.
- `tools/adaptive_plan.py`: 8 GB to 128 GB planner and Hugging Face range-streaming plan.
- `tools/remote_gguf.py`: remote GGUF header/map builder using HTTP Range; no full model download.
- `tools/dynamic_cache.py`: dynamic RAM/SSD/network expert-cache policy, prediction and simulator.
- `docs/dynamic-cache.md`: menu-first UX, remote map and cache policy.
- `tools/memory_policy.py`: RAM reserved for context/operations; weights bounded to hot set, SSD cache and CDN cold tier.
- `tools/chunk_store.py`: SSD chunk cache for HTTP Range weight chunks.
- `tools/agent_harness.py`: correctness-first tool harness for files, allowlisted commands and verification.
- `docs/correctness-first.md`: why finishing correctly beats instant tokens for programming.
- `tools/runtime.py`: functional llama.cpp runtime, quantization catalog, tiny-model test and inference.
- `tools/catalog.py`: discover many GGUF models on Hugging Face and classify MoE vs dense adaptation.
- `tools/benchmark_profiles.py`: M1 8 GB vs 16 GB budget/cache benchmark profiles.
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
