# 🐜 HormigaAI

### Local MoE AI for ordinary machines. RAM for thinking, SSD/CDN for weights.

HormigaAI adapts large GGUF/MoE models to modest hardware: 8 GB laptops, 16 GB Mac mini, creator PCs, workstations and, later, Android.

It does **not** fill RAM with the whole model. RAM is reserved for context, KV cache, operations and tools. Weights live in a hierarchy:

```text
VRAM / unified hot set
        ↓
RAM expert cache
        ↓
SSD expert arena / chunk cache
        ↓
Hugging Face CDN cold experts by HTTP Range
```

> Correctness over instant tokens. For programming, finishing with files created, commands run and tests verified beats answering fast and running out of memory.

## Quick start

macOS / Linux / Termux:

```bash
curl -fsSL https://raw.githubusercontent.com/dunkelness/hormigaai/main/install.sh | sh
```

Windows: download `install.bat` and double-click it.

Already cloned:

```bash
cd hormigaai
git pull
python3 hormiga.py
```

No command-line options needed. HormigaAI inspects RAM, VRAM, disk, backend and shows a menu.

## Menu

1. Recommended local model for this machine
2. Try a huge remote model from Hugging Face without downloading it all
3. Analyze a GGUF already on disk
4. Simulate dynamic RAM/SSD/network expert cache
5. Open local web console
6. Install optional dependencies
7. Automatic memory policy: RAM for context/operations, weights on SSD/CDN
8. Correctness-first agent harness demo
9. Functional test: llama.cpp + tiny model + inference + file/command verification
10. Catalog models and quantizations
11. Discover many GGUF models on Hugging Face
12. Benchmark profiles: M1 8 GB vs M1 16 GB budgets/cache
13. Full report test: on-demand chunks + inference + hello-world project

## Web console and llama.cpp Settings

```bash
python3 hormiga.py
# choose 5
```

Open `http://127.0.0.1:8765`.

The **Settings** panel shows llama.cpp options with explanations and an **AUTO** button that fills optimal values from hardware and memory policy, including context/KV, GPU layers, threads, batch/micro-batch, flash attention, mmap ON, mlock OFF, `--cpu-moe` when supported, sampling, RoPE, split mode, tensor placement and server options. AUTO can launch the functional llama.cpp test with those parameters.

## Proof on a normal PC without GPU

Functional test already passed on a plain Linux x86_64 machine:

- 4 cores
- 7.8 GiB RAM
- CPU only, no GPU
- Qwen2.5 0.5B Instruct Q4_K_M
- Prompt: **92.1 tokens/s**
- Generation: **21.8 tokens/s**
- Created and executed `hello_hormiga.py`
- Verified output: `HormigaAI funcional`

That is usable local AI on ordinary hardware. The next step is measuring MoE expert streaming on real M1 8/16 GB machines.

## Scope

HormigaAI aims to adapt **any GGUF model**:

- **MoE models:** remote/local expert map, dynamic expert cache, prediction, prefetch, SSD arena, CDN cold experts.
- **Dense models:** tensor/layer map, mmap paging, quantization/context/KV adaptation, future MoEfication lab.
- **Huge models:** fetch GGUF header by HTTP Range, build remote map, download base/hot chunks, request cold experts only when routed.
- **Precision packs:** Q3/Q4 cold experts, Q8/FP16 critical experts when source precision exists.
- **Agent use:** local web console, tool harness, file creation, allowlisted commands, verification before declaring done.

## Objectives

1. Run useful local AI on 8/16 GB machines without sustained swap.
2. Make huge MoE models accessible without terabytes of local disk.
3. Learn expert heat by profile: coding, Spanish, industrial IT, documents, chat.
4. Publish honest benchmarks: RAM, swap, SSD bytes, network bytes, prefill/decode, quality.
5. Patch llama.cpp for router traces, explicit expert cache, prefetch and metrics.
6. Keep the user experience menu-first and automatic.

## Architecture

```text
hormiga.py                 menu-first bootstrap
tools/runtime.py           functional llama.cpp runtime
tools/catalog.py           Hugging Face GGUF discovery
tools/remote_gguf.py       remote GGUF header/map by HTTP Range
tools/dynamic_cache.py     RAM/SSD/network expert cache + prediction
tools/memory_policy.py     RAM for context/operations policy
tools/chunk_store.py       SSD chunk cache
tools/llama_settings.py    llama.cpp settings catalog + AUTO optimizer
tools/web_console.py       local web console + Settings
tools/agent_harness.py     files/commands/verification harness
tools/projects.py          project folders where HormigaAI writes files
tools/on_demand.py         selected expert chunk download orchestration
tools/report_test.py       full functional report test
tools/model_analysis.py    GGUF analysis + expert arena
tools/inspect_gguf.py      GGUF inspector + expert index
```

See `docs/FILEMAP.md` for every file, objective and TODO.

## Status

Working now: installers, hardware detection, menu-first UX, Hugging Face discovery, remote GGUF map, dynamic cache, memory policy, SSD chunk store, functional llama.cpp runtime, web Settings AUTO, agent harness, M1 benchmark profiles.

Next: real M1 measurements, llama.cpp router trace patch, explicit expert cache inside inference, CDN expert fetch during generation, profile packs, Android tier.

## License

To be decided by the project owner. Upstream llama.cpp and model licenses apply to their respective components/models.
