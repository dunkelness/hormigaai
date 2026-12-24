#!/usr/bin/env python3
"""HormigaAI single-file bootstrap.

One script to:
  1. detect RAM, CPU, Apple Silicon/MLX and NVIDIA VRAM;
  2. install optional Python dependencies into a local virtualenv;
  3. search Hugging Face for GGUF MoE candidates that fit the machine;
  4. download a selected model file;
  5. inspect its experts and write an adaptation plan.

The adaptation plan is intentionally honest: v0.2 maps and measures experts.
Pruning, separating expert packs and dense-to-MoE conversion are later stages
that must be validated with router traces and domain evaluations.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
STATE_DIR = ROOT / ".hormiga"
VENV_DIR = ROOT / ".venv"
HF_API = "https://huggingface.co/api/models"
HF_RESOLVE = "https://huggingface.co/{repo}/resolve/main/{filename}?download=true"

CURATED = [
    {
        "name": "DeepSeek-V2-Lite-Chat Q4_K_M",
        "repo": "tensorblock/DeepSeek-V2-Lite-Chat-GGUF",
        "filename": "DeepSeek-V2-Lite-Chat-Q4_K_M.gguf",
        "size_gb": 9.653,
        "total_b": 15.7,
        "active_b": 2.4,
        "kind": "moe",
        "notes": "First HormigaAI target. 64 routed experts/layer, 6 active.",
    },
    {
        "name": "Qwen3-30B-A3B Q4_K_M",
        "repo": "tensorblock/Qwen_Qwen3-30B-A3B-GGUF",
        "filename": "Qwen3-30B-A3B-Q4_K_M.gguf",
        "size_gb": 18.557,
        "total_b": 30.5,
        "active_b": 3.3,
        "kind": "moe",
        "notes": "Extreme SSD-streaming case for 16 GB machines.",
    },
    {
        "name": "Mixtral-8x7B-Instruct Q4_K_M",
        "repo": "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF",
        "filename": "mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf",
        "size_gb": 26.44,
        "total_b": 46.7,
        "active_b": 12.9,
        "kind": "moe",
        "notes": "Large classic MoE. Needs much more RAM/VRAM or expert streaming.",
    },
]


@dataclass
class Hardware:
    os: str
    machine: str
    cpu: str
    cpu_cores: int | None
    ram_gb: float | None
    disk_free_gb: float
    apple_silicon: bool
    mlx_available: bool
    metal_available: bool
    nvidia: list[dict[str, Any]]
    backend: str
    usable_memory_gb: float


def run_text(command: list[str], timeout: int = 8) -> str:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def detect_ram_gb() -> float | None:
    system = platform.system()
    if system == "Darwin":
        value = run_text(["sysctl", "-n", "hw.memsize"])
        if value.isdigit():
            return int(value) / 1024**3
    if system == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024**2
        except OSError:
            pass
    if system == "Windows":
        value = run_text(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ]
        )
        if value.isdigit():
            return int(value) / 1024**3
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return pages * page_size / 1024**3
    except (ValueError, OSError, AttributeError):
        return None


def detect_nvidia() -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    output = run_text(
        [
            exe,
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            gpus.append(
                {
                    "name": parts[0],
                    "vram_total_gb": float(parts[1]) / 1024,
                    "vram_free_gb": float(parts[2]) / 1024,
                    "driver": parts[3],
                }
            )
    return gpus


def module_available(name: str) -> bool:
    return shutil.which(name) is not None or _importable(name)


def _importable(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def detect_hardware() -> Hardware:
    system = platform.system()
    machine = platform.machine()
    apple = system == "Darwin" and machine in {"arm64", "aarch64"}
    ram = detect_ram_gb()
    nvidia = detect_nvidia()
    mlx = apple and _importable("mlx")
    metal = apple
    disk_free = shutil.disk_usage(ROOT).free / 1024**3

    if nvidia:
        backend = "cuda"
        usable = max(g["vram_free_gb"] for g in nvidia) + (ram or 0) * 0.55
    elif apple:
        backend = "metal+mlx" if mlx else "metal"
        usable = (ram or 0) * 0.72
    else:
        backend = "cpu"
        usable = (ram or 0) * 0.72

    cpu = platform.processor() or machine
    if system == "Darwin":
        cpu = run_text(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu

    return Hardware(
        os=f"{system} {platform.release()}",
        machine=machine,
        cpu=cpu,
        cpu_cores=os.cpu_count(),
        ram_gb=ram,
        disk_free_gb=disk_free,
        apple_silicon=apple,
        mlx_available=mlx,
        metal_available=metal,
        nvidia=nvidia,
        backend=backend,
        usable_memory_gb=round(usable, 2),
    )


def print_hardware(hw: Hardware) -> None:
    print("Hardware")
    print(f"  OS: {hw.os} ({hw.machine})")
    print(f"  CPU: {hw.cpu} | cores: {hw.cpu_cores}")
    print(f"  RAM: {hw.ram_gb:.1f} GiB" if hw.ram_gb else "  RAM: unknown")
    print(f"  Disk free here: {hw.disk_free_gb:.1f} GiB")
    print(f"  Backend: {hw.backend}")
    print(f"  Apple Silicon: {hw.apple_silicon} | Metal: {hw.metal_available} | MLX: {hw.mlx_available}")
    if hw.nvidia:
        for gpu in hw.nvidia:
            print(
                f"  NVIDIA: {gpu['name']} | VRAM {gpu['vram_free_gb']:.1f}/"
                f"{gpu['vram_total_gb']:.1f} GiB free | driver {gpu['driver']}"
            )
    else:
        print("  NVIDIA: not detected")
    print(f"  Planning memory budget: {hw.usable_memory_gb:.1f} GiB")


def install_dependencies(hw: Hardware) -> None:
    """Create .venv and install optional helpers. Core script stays stdlib-only."""
    if not VENV_DIR.exists():
        print(f"Creating virtualenv: {VENV_DIR}")
        subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
    python = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    packages = ["huggingface_hub", "hf_transfer"]
    if hw.apple_silicon:
        packages += ["mlx", "mlx-lm"]
    print("Installing: " + ", ".join(packages))
    subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "--upgrade", *packages], check=True)
    print("Dependencies ready. Re-run with .venv python for MLX/HF helpers if needed.")


def fit_label(size_gb: float, hw: Hardware) -> str:
    if size_gb <= hw.usable_memory_gb * 0.9:
        return "fits resident"
    if size_gb <= hw.usable_memory_gb * 1.45:
        return "expert-cache / SSD streaming candidate"
    return "too large for first run"


def score_candidate(candidate: dict[str, Any], hw: Hardware) -> float:
    size = float(candidate.get("size_gb") or 999)
    active = float(candidate.get("active_b") or 99)
    score = 100.0
    score -= max(0.0, size - hw.usable_memory_gb) * 4.0
    score -= active * 1.5
    if candidate.get("kind") == "moe":
        score += 15
    if "DeepSeek-V2-Lite" in str(candidate.get("name")):
        score += 12
    return round(score, 1)


def hf_search(query: str, limit: int = 12) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {"search": query, "filter": "gguf", "sort": "downloads", "direction": -1, "limit": limit, "full": "true"}
    )
    request = urllib.request.Request(
        f"{HF_API}?{params}", headers={"User-Agent": "HormigaAI/0.2"}
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        models = json.load(response)

    candidates = []
    for model in models:
        repo = model.get("id", "")
        siblings = model.get("siblings") or []
        ggufs = [s for s in siblings if str(s.get("rfilename", "")).lower().endswith(".gguf")]
        if not ggufs:
            continue
        # Prefer Q4_K_M, then Q4, then smallest named file. Sizes need a repo call,
        # so search results are marked unknown unless curated data exists.
        ggufs.sort(key=lambda s: (0 if "q4_k_m" in s["rfilename"].lower() else 1, s["rfilename"]))
        filename = ggufs[0]["rfilename"]
        candidates.append(
            {
                "name": repo,
                "repo": repo,
                "filename": filename,
                "size_gb": None,
                "total_b": None,
                "active_b": None,
                "kind": "moe" if re.search(r"moe|mixtral|deepseek|qwen3-30b|a3b", repo, re.I) else "unknown",
                "downloads": model.get("downloads"),
                "notes": "Hugging Face search result; verify size/license before download.",
            }
        )
    return candidates


def collect_candidates(hw: Hardware, query: str | None, offline: bool) -> list[dict[str, Any]]:
    candidates = [dict(c) for c in CURATED]
    if not offline:
        searches = [query] if query else ["DeepSeek-V2-Lite GGUF", "Qwen3 MoE GGUF", "Mixtral GGUF"]
        seen = {(c["repo"], c["filename"]) for c in candidates}
        for search in searches:
            if not search:
                continue
            try:
                for candidate in hf_search(search):
                    key = (candidate["repo"], candidate["filename"])
                    if key not in seen:
                        candidates.append(candidate)
                        seen.add(key)
            except Exception as exc:
                print(f"Hugging Face search failed for {search!r}: {exc}", file=sys.stderr)
    for candidate in candidates:
        size = candidate.get("size_gb")
        candidate["fit"] = fit_label(float(size), hw) if size else "size unknown"
        candidate["score"] = score_candidate(candidate, hw) if size else 0
    return sorted(candidates, key=lambda c: c["score"], reverse=True)


def print_candidates(candidates: list[dict[str, Any]]) -> None:
    print("\nModel candidates")
    for i, c in enumerate(candidates, 1):
        size = f"{c['size_gb']:.2f} GiB" if c.get("size_gb") else "size ?"
        active = f"active {c['active_b']}B" if c.get("active_b") else "active ?"
        print(f"{i:2}. {c['name']} | {size} | {active} | {c['fit']} | score {c['score']}")
        print(f"    {c['repo']} :: {c['filename']}")
        print(f"    {c['notes']}")


def download_candidate(candidate: dict[str, Any], destination: Path) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = HF_RESOLVE.format(
        repo=candidate["repo"],
        filename=urllib.parse.quote(candidate["filename"]),
    )
    print(f"Downloading {candidate['repo']} :: {candidate['filename']}")
    print(f"To: {destination}")
    request = urllib.request.Request(url, headers={"User-Agent": "HormigaAI/0.2"})
    tmp = destination.with_suffix(destination.suffix + ".part")
    downloaded = tmp.stat().st_size if tmp.exists() else 0
    if downloaded:
        request.add_header("Range", f"bytes={downloaded}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        total_header = response.headers.get("Content-Length")
        total = downloaded + int(total_header) if total_header else None
        mode = "ab" if downloaded and response.status == 206 else "wb"
        if mode == "wb":
            downloaded = 0
        with tmp.open(mode) as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 / total
                    print(f"\r  {downloaded/1024**3:.2f}/{total/1024**3:.2f} GiB ({pct:.1f}%)", end="")
        print()
    tmp.replace(destination)
    return destination


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or default


def adaptation_wizard(candidate: dict[str, Any], hw: Hardware, model_path: Path | None) -> dict[str, Any]:
    print("\nAdaptation questions")
    domain = ask("Main domain to keep", "coding, Spanish, industrial IT, EDI, logistics")
    languages = ask("Languages to keep", "Spanish, English")
    drop = ask("Knowledge/domains to deprioritize", "unused languages, unrelated trivia")
    target_ram = ask("Target resident RAM GiB", str(max(4, int((hw.ram_gb or 16) * 0.55))))
    context = ask("Target context tokens", "4096")
    quality = ask("Quality rule", "exact first; prune only after evaluation")
    return {
        "model": candidate,
        "model_path": str(model_path) if model_path else None,
        "hardware": asdict(hw),
        "domain_to_keep": domain,
        "languages_to_keep": languages,
        "deprioritize": drop,
        "target_resident_ram_gb": float(target_ram),
        "target_context": int(context),
        "quality_rule": quality,
        "stages": [
            "1. Inspect GGUF and build expert index",
            "2. Trace router selections on domain prompts",
            "3. Measure expert locality, cache hits, SSD bytes, RAM and swap",
            "4. Reorder experts into contiguous arena packs",
            "5. Cache hot experts; stream cold experts from SSD",
            "6. Only then test pruning/separation with domain evaluation",
            "7. Explore dense-to-MoE conversion on a small dense model",
        ],
        "warning": "Knowledge is distributed across weights. Do not delete languages/topics as folders; use activation/importance measurements and evaluation.",
    }


def write_plan(plan: dict[str, Any]) -> tuple[Path, Path]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    json_path = STATE_DIR / "adaptation-plan.json"
    md_path = STATE_DIR / "adaptation-plan.md"
    json_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# HormigaAI adaptation plan",
        "",
        f"Model: {plan['model']['name']}",
        f"Repo: {plan['model']['repo']}",
        f"File: {plan['model']['filename']}",
        f"Domain to keep: {plan['domain_to_keep']}",
        f"Languages to keep: {plan['languages_to_keep']}",
        f"Deprioritize: {plan['deprioritize']}",
        f"Target resident RAM: {plan['target_resident_ram_gb']} GiB",
        f"Target context: {plan['target_context']}",
        f"Quality rule: {plan['quality_rule']}",
        "",
        "## Stages",
        "",
        *[f"- {stage}" for stage in plan["stages"]],
        "",
        f"> {plan['warning']}",
        "",
    ]
    md_path.write_text("\n".join(lines))
    return json_path, md_path


def inspect_model(model_path: Path) -> None:
    inspector = ROOT / "tools" / "inspect_gguf.py"
    if inspector.exists():
        output = STATE_DIR / "experts.json"
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, str(inspector), str(model_path), "--experts", "--json", str(output)],
            check=False,
        )


def interactive_menu() -> int:
    """No-command-line-options experience for normal users."""
    hw = detect_hardware()
    print("HormigaAI")
    print("=========")
    print_hardware(hw)
    print("\nWhat do you want to do?")
    print("  1. Recommended local model for this machine")
    print("  2. Try a huge remote model from Hugging Face without downloading it all")
    print("  3. Analyze a GGUF already on disk")
    print("  4. Simulate dynamic RAM/SSD/network expert cache")
    print("  5. Open local web console")
    print("  6. Install optional dependencies")
    print("  7. Automatic memory policy: RAM for context/operations, weights on SSD/CDN")
    print("  8. Correctness-first agent harness demo: create file, run command, verify")
    print("  9. Functional test: build llama.cpp, download tiny model, infer, create/run file")
    print(" 10. Catalog models and quantizations to choose from")
    print(" 11. Discover many GGUF models on Hugging Face")
    print(" 12. Benchmark profiles: M1 8 GB vs M1 16 GB budgets/cache")
    print(" 13. Full report test: on-demand chunks + inference + hello-world project")
    print("  0. Exit")
    choice = ask("Choose an option", "1")

    if choice == "0":
        return 0
    if choice == "13":
        sys.path.insert(0, str(ROOT / "tools"))
        import report_test

        return report_test.main([])
    if choice == "11":
        sys.path.insert(0, str(ROOT / "tools"))
        import catalog

        return catalog.main([])
    if choice == "12":
        sys.path.insert(0, str(ROOT / "tools"))
        import benchmark_profiles

        return benchmark_profiles.main([])
    if choice in {"9", "10"}:
        sys.path.insert(0, str(ROOT / "tools"))
        import runtime

        return runtime.main(["test" if choice == "9" else "catalog"])
    if choice == "7":
        sys.path.insert(0, str(ROOT / "tools"))
        import memory_policy

        return memory_policy.main(
            [
                "--ram-gb",
                str(hw.ram_gb or 16),
                "--disk-free-gb",
                str(hw.disk_free_gb),
                "--model-gb",
                ask("Model size GiB", "9.653"),
            ]
        )
    if choice == "8":
        sys.path.insert(0, str(ROOT / "tools"))
        import agent_harness

        return agent_harness.main([])
    if choice == "6":
        install_dependencies(hw)
        return 0
    if choice == "5":
        sys.path.insert(0, str(ROOT / "tools"))
        import web_console

        return web_console.main([])
    if choice == "4":
        sys.path.insert(0, str(ROOT / "tools"))
        import dynamic_cache

        ram_cache = ask("RAM expert-cache budget GiB", str(max(1, int((hw.ram_gb or 16) * 0.35))))
        ssd_cache = ask("SSD expert-cache budget GiB", str(max(5, int(hw.disk_free_gb * 0.5))))
        network = ask("Network speed Mbps", "300")
        return dynamic_cache.main(
            ["--ram-gb", ram_cache, "--ssd-gb", ssd_cache, "--network-mbps", network]
        )
    if choice == "3":
        model = ask("Path to GGUF model")
        if not model:
            print("No model path given.")
            return 2
        sys.path.insert(0, str(ROOT / "tools"))
        import model_analysis

        profile = ask("Profile name", "general")
        return model_analysis.main([model, "--profile", profile, "--build-cache"])
    if choice == "2":
        print("\nRemote huge-model mode")
        print("HormigaAI will fetch only the GGUF header by HTTP Range and build a remote expert map.")
        print("Example repo: tensorblock/DeepSeek-V2-Lite-Chat-GGUF")
        print("Example file: DeepSeek-V2-Lite-Chat-Q4_K_M.gguf")
        repo = ask("Hugging Face repo", "tensorblock/DeepSeek-V2-Lite-Chat-GGUF")
        filename = ask("GGUF filename", "DeepSeek-V2-Lite-Chat-Q4_K_M.gguf")
        revision = ask("Revision/commit", "main")
        sys.path.insert(0, str(ROOT / "tools"))
        import remote_gguf

        return remote_gguf.main([repo, filename, "--revision", revision])

    # Default: recommended local model flow.
    return main(["--offline"])


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return interactive_menu()
    if argv and argv[0] in {"analyze", "cache"}:
        sys.path.insert(0, str(ROOT / "tools"))
        import model_analysis

        rest = argv[1:]
        if argv[0] == "cache" and "--build-cache" not in rest:
            rest.append("--build-cache")
        return model_analysis.main(rest)
    if argv and argv[0] == "adapt":
        sys.path.insert(0, str(ROOT / "tools"))
        import adaptive_plan

        return adaptive_plan.main(argv[1:])
    if argv and argv[0] == "web":
        sys.path.insert(0, str(ROOT / "tools"))
        import web_console

        return web_console.main(argv[1:])

    parser = argparse.ArgumentParser(description="HormigaAI bootstrap: hardware, models, download, adaptation plan")
    parser.add_argument("--install-deps", action="store_true", help="create .venv and install HF/MLX helpers")
    parser.add_argument("--search", help="extra Hugging Face search query")
    parser.add_argument("--offline", action="store_true", help="only curated candidates, no HF search")
    parser.add_argument("--choose", type=int, help="candidate number to select without menu")
    parser.add_argument("--download", action="store_true", help="download selected candidate")
    parser.add_argument("--yes", action="store_true", help="accept defaults in wizard")
    parser.add_argument("--plan-only", action="store_true", help="write adaptation plan without downloading")
    args = parser.parse_args(argv)

    hw = detect_hardware()
    print_hardware(hw)
    if args.install_deps:
        install_dependencies(hw)

    candidates = collect_candidates(hw, args.search, args.offline)
    print_candidates(candidates)

    choice = args.choose
    if choice is None and not args.yes:
        raw = ask("\nChoose model number", "1")
        choice = int(raw)
    choice = choice or 1
    if not 1 <= choice <= len(candidates):
        print(f"Invalid choice: {choice}", file=sys.stderr)
        return 2
    candidate = candidates[choice - 1]
    print(f"\nSelected: {candidate['name']}")

    model_path = MODELS_DIR / candidate["filename"]
    should_download = args.download
    if not should_download and not args.plan_only and not args.yes:
        should_download = ask("Download it now? y/n", "n").lower().startswith("y")
    if should_download:
        if candidate.get("size_gb") and candidate["size_gb"] > hw.disk_free_gb:
            print("Not enough free disk for this model.", file=sys.stderr)
            return 3
        model_path = download_candidate(candidate, model_path)
        inspect_model(model_path)
    elif not model_path.exists():
        model_path = None

    if args.yes:
        plan = {
            "model": candidate,
            "model_path": str(model_path) if model_path else None,
            "hardware": asdict(hw),
            "domain_to_keep": "coding, Spanish, industrial IT, EDI, logistics",
            "languages_to_keep": "Spanish, English",
            "deprioritize": "unused languages, unrelated trivia",
            "target_resident_ram_gb": max(4, int((hw.ram_gb or 16) * 0.55)),
            "target_context": 4096,
            "quality_rule": "exact first; prune only after evaluation",
            "stages": [
                "1. Inspect GGUF and build expert index",
                "2. Trace router selections on domain prompts",
                "3. Measure expert locality, cache hits, SSD bytes, RAM and swap",
                "4. Reorder experts into contiguous arena packs",
                "5. Cache hot experts; stream cold experts from SSD",
                "6. Only then test pruning/separation with domain evaluation",
                "7. Explore dense-to-MoE conversion on a small dense model",
            ],
            "warning": "Knowledge is distributed across weights. Do not delete languages/topics as folders; use activation/importance measurements and evaluation.",
        }
    else:
        plan = adaptation_wizard(candidate, hw, model_path)

    json_path, md_path = write_plan(plan)
    print(f"\nPlan written: {md_path}")
    print(f"Plan JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
