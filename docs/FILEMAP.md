# HormigaAI file map

Every file, what it does, its objective and TODOs.

## Root

- `README.md` — project presentation, scope, objectives, quick start, proof, status.
  - TODO: screenshots, benchmark table from real M1 runs, license.
- `hormiga.py` — menu-first bootstrap; detects hardware, shows options, routes to tools.
  - Objective: no command-line options for normal users.
  - TODO: richer model choice flow, profile selection, resume state.
- `install.sh` — macOS/Linux/Termux installer; clones/updates and starts HormigaAI.
  - TODO: Android/Termux polish, checksum/signature story.
- `install.bat` — Windows installer; clones/updates and starts HormigaAI.
  - TODO: test on clean Windows, Python/Git guidance.
- `.gitignore` — ignores models, vendor binaries, caches and local state.

## Tools

- `tools/runtime.py` — functional llama.cpp runtime; downloads prebuilt llama.cpp, downloads tiny model, runs inference, verifies agent file/command.
  - TODO: run selected catalog model, stream output, use Settings AUTO command fully.
- `tools/catalog.py` — discovers many GGUF repos on Hugging Face; classifies MoE vs dense adaptation.
  - TODO: pagination, quality/license filters, quantization picker UI.
- `tools/remote_gguf.py` — builds remote GGUF expert map by HTTP Range without downloading tensor data.
  - TODO: pin commit revision, verify hashes, fetch resident tensors.
- `tools/dynamic_cache.py` — dynamic RAM/SSD/network expert-cache policy, transition learning, prediction, simulator.
  - TODO: feed real router traces, tune eviction, export profile heat maps.
- `tools/memory_policy.py` — automatic RAM budgets: context/operations first, bounded hot weights, SSD/CDN hierarchy, precision policy.
  - TODO: live memory-pressure feedback, per-model KV estimates.
- `tools/chunk_store.py` — SSD cache for HTTP Range weight chunks with manifest, hash, uses and eviction.
  - TODO: concurrent fetch, resume, integrity verification against source hash.
- `tools/llama_settings.py` — llama.cpp settings catalog, AUTO optimizer and command builder.
  - TODO: parse full installed `llama-cli --help`, learned per-model settings.
- `tools/web_console.py` — local web console, tools, Settings panel, AUTO launch.
  - TODO: streaming chat, model picker, benchmark cards, settings persistence.
- `tools/agent_harness.py` — correctness-first file/command/verification harness with allowlisted commands.
  - TODO: model-driven action loop, diff view, test retry/fix loop.
- `tools/model_analysis.py` — deep GGUF/MoE analysis, router index, SSD expert arena builder.
  - TODO: profile heat in arena layout, compression/precision packs.
- `tools/inspect_gguf.py` — dependency-free GGUF header/metadata/tensor inspector and expert index.
  - TODO: more GGUF variants, split GGUF support.
- `tools/adaptive_plan.py` — 8 GB to 128 GB adaptive planner and remote streaming plan.
  - TODO: merge with memory policy/settings AUTO.
- `tools/projects.py` — project folders, hello-world multi-language creation/verification.
  - TODO: project picker in web console, git init option.
- `tools/on_demand.py` — selected expert chunk download from CDN into SSD store.
  - TODO: router-trace driven selection during generation.
- `tools/report_test.py` — full report: downloads, times, t/s, context, experts, answer.
  - TODO: benchmark cards and history.
- `tools/benchmark_profiles.py` — M1 8/16 GB and larger budget/cache benchmark profiles.
  - TODO: real-machine benchmark import and comparison.

## Docs

- `docs/vision.md` — product vision and memory hierarchy.
- `docs/architecture.md` — architecture notes.
- `docs/engine-decision.md` — why llama.cpp is the base.
- `docs/dynamic-cache.md` — menu UX, remote map and cache policy.
- `docs/correctness-first.md` — correctness over speed philosophy.
- `docs/deepseek-v2-lite.md` — first MoE target analysis.
- `docs/FILEMAP.md` — this file.

## Tests

- `tests/test_hormiga.py` — bootstrap fit/scoring.
- `tests/test_inspect_gguf.py` — synthetic GGUF inspector.
- `tests/test_model_analysis.py` — analysis/cache/web tools.
- `tests/test_adaptive_plan.py` — adaptive tiers/storage/remote URL.
- `tests/test_remote_and_cache.py` — remote map and dynamic cache.
- `tests/test_memory_agent.py` — memory policy and agent harness.

## Global TODO

1. Real M1 16 GB and M1 8 GB benchmark runs.
2. llama.cpp patch: router trace, expert cache hooks, prefetch, metrics.
3. CDN expert fetch during generation.
4. Profile packs: coding-Spanish, industrial-EDI, documents, chat.
5. Web console streaming, model picker and benchmark cards.
6. Android/Termux tier.
7. License, contribution guide, issue templates, release notes.
