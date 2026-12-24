#!/usr/bin/env python3
"""Functional HormigaAI runtime on top of upstream llama.cpp.

v0.7 goal: executable and testable today.
  - clone/build llama.cpp if llama-cli is missing;
  - catalog GGUF quantizations from Hugging Face;
  - download a selected quantization;
  - run inference with mmap so weights are paged from SSD;
  - optionally run a correctness-first agent loop with file/command tools.

Patched expert streaming comes next; this runtime proves the user-facing loop.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import zipfile
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import agent_harness

CATALOG = [
    {
        "name": "Qwen2.5 0.5B Instruct (tiny functional test)",
        "repo": "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
        "kind": "dense-tiny",
        "note": "Fast proof that HormigaAI runs end to end.",
    },
    {
        "name": "Qwen3 30B A3B (MoE, many quantizations)",
        "repo": "unsloth/Qwen3-30B-A3B-GGUF",
        "kind": "moe",
        "note": "128 experts, 8 active; quantizations from UD-IQ1 to BF16.",
    },
    {
        "name": "DeepSeek-V2-Lite Chat (MoE target)",
        "repo": "tensorblock/DeepSeek-V2-Lite-Chat-GGUF",
        "kind": "moe",
        "note": "First HormigaAI expert-cache target.",
    },
]


def hf_files(repo: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    request = urllib.request.Request(url, headers={"User-Agent": "HormigaAI/0.7"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.load(response)
    files = []
    for sibling in data.get("siblings", []):
        name = sibling.get("rfilename", "")
        if name.endswith(".gguf"):
            size = sibling.get("size") or sibling.get("lfs", {}).get("size")
            files.append({"filename": name, "size_bytes": size})
    return sorted(files, key=lambda f: f["size_bytes"] or 0)


def quantization_label(filename: str) -> str:
    match = re.search(r"(UD-[A-Z0-9_]+|IQ\d_[A-Z]+|Q\d(?:_K)?(?:_[A-Z0-9]+)?|BF16|F16|f16)", filename)
    return match.group(1) if match else "unknown"


def download_hf(repo: str, filename: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    url = (
        "https://huggingface.co/"
        + urllib.parse.quote(repo, safe="/")
        + "/resolve/main/"
        + urllib.parse.quote(filename, safe="/")
        + "?download=true"
    )
    tmp = destination.with_suffix(destination.suffix + ".part")
    # Parallel HTTP Range download: CDN-friendly and much faster for GGUF files.
    head = urllib.request.Request(url, headers={"User-Agent": "HormigaAI/0.8"}, method="HEAD")
    try:
        with urllib.request.urlopen(head, timeout=60) as response:
            total = int(response.headers.get("Content-Length") or 0)
    except Exception:
        total = 0
    if total > 64 * 1024 * 1024:
        chunk = 64 * 1024 * 1024
        ranges = [(start, min(total - 1, start + chunk - 1)) for start in range(0, total, chunk)]
        with tmp.open("wb") as out:
            out.truncate(total)

        def fetch(part: tuple[int, int]) -> None:
            start, end = part
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "HormigaAI/0.8", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=300) as response:
                if response.status != 206:
                    raise RuntimeError(f"CDN did not honor Range; status={response.status}")
                data = response.read()
            with tmp.open("r+b") as out:
                out.seek(start)
                out.write(data)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, ranges))
    else:
        request = urllib.request.Request(url, headers={"User-Agent": "HormigaAI/0.8"})
        with urllib.request.urlopen(request, timeout=300) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
    tmp.replace(destination)
    return destination


def find_llama_cli() -> Path | None:
    for candidate in [
        shutil.which("llama-cli"),
        str(ROOT / "vendor/llama.cpp/build/bin/llama-cli"),
        str(ROOT / "vendor/llama.cpp/build/bin/Release/llama-cli.exe"),
    ]:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    prebuilt = ROOT / "vendor" / "prebuilt"
    if prebuilt.exists():
        for name in ("llama-cli", "llama-cli.exe"):
            found = list(prebuilt.rglob(name))
            if found:
                return found[0]
    return None


def download_prebuilt_llama_cpp() -> Path | None:
    """Download official llama.cpp binary release; much faster than building."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine == "arm64":
        wanted = "bin-macos-arm64.tar.gz"
    elif system == "Linux" and machine in {"x86_64", "amd64"}:
        wanted = "bin-ubuntu-x64.tar.gz"
    elif system == "Linux" and machine in {"arm64", "aarch64"}:
        wanted = "bin-ubuntu-arm64.tar.gz"
    elif system == "Windows" and machine in {"amd64", "x86_64"}:
        wanted = "bin-win-cpu-x64.zip"
    else:
        return None
    request = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=1",
        headers={"User-Agent": "HormigaAI/0.7"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        releases = json.load(response)
    asset = next((a for a in releases[0]["assets"] if a["name"].endswith(wanted)), None)
    if not asset:
        return None
    dest_dir = ROOT / "vendor" / "prebuilt"
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / asset["name"]
    req = urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": "HormigaAI/0.7"})
    with urllib.request.urlopen(req, timeout=300) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest_dir)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(dest_dir, filter="data")
    cli = find_llama_cli()
    if cli and system != "Windows":
        cli.chmod(cli.stat().st_mode | 0o111)
    return cli


def ensure_llama_cpp() -> Path:
    existing = find_llama_cli()
    if existing:
        return existing
    prebuilt = download_prebuilt_llama_cpp()
    if prebuilt:
        return prebuilt
    vendor = ROOT / "vendor" / "llama.cpp"
    if not vendor.exists():
        vendor.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(vendor)],
            check=True,
        )
    build = vendor / "build"
    cmake_args = ["cmake", "-S", str(vendor), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"]
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        cmake_args.append("-DGGML_METAL=ON")
    subprocess.run(cmake_args, check=True)
    subprocess.run(
        ["cmake", "--build", str(build), "--config", "Release", "--target", "llama-cli", "-j", "2"],
        check=True,
    )
    cli = find_llama_cli()
    if not cli:
        raise RuntimeError("llama-cli build finished but binary was not found")
    return cli


def run_inference(
    *,
    model: Path,
    prompt: str,
    context: int = 4096,
    predict: int = 256,
    gpu_layers: int | None = None,
) -> str:
    cli = ensure_llama_cpp()
    if gpu_layers is None:
        gpu_layers = 99 if platform.system() == "Darwin" else 0
    command = [
        str(cli),
        "-m",
        str(model),
        "-p",
        prompt,
        "-n",
        str(predict),
        "-c",
        str(context),
        "--temp",
        "0.2",
        "-ngl",
        str(gpu_layers),
        "--no-display-prompt",
        "--single-turn",
    ]
    # mmap is default in llama.cpp; weights page from SSD instead of copying all to RAM.
    try:
        help_text = subprocess.run([str(cli), "--help"], text=True, capture_output=True, timeout=30).stdout
    except Exception:
        help_text = ""
    if "--cpu-moe" in help_text:
        command.append("--cpu-moe")
    proc = subprocess.run(command, text=True, capture_output=True, timeout=1800, check=False, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-4000:] or proc.stdout[-4000:])
    return proc.stdout.strip()


def functional_test() -> dict[str, Any]:
    """Download tiny model, run inference, create/run a file through harness."""
    repo = CATALOG[0]["repo"]
    filename = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    model = download_hf(repo, filename, ROOT / "models" / filename)
    answer = run_inference(
        model=model,
        prompt="Responde en español en una frase: ¿qué es HormigaAI si usa RAM para contexto y SSD/CDN para pesos?",
        context=2048,
        predict=96,
    )
    harness = agent_harness.AgentHarness(ROOT / ".hormiga" / "agent-workspace")
    harness.write_file("hello_hormiga.py", "print('HormigaAI funcional')\n")
    harness.run_command("python3 hello_hormiga.py")
    report = {
        "ok": bool(answer) and harness.report()["ok"],
        "model": str(model),
        "model_bytes": model.stat().st_size,
        "answer": answer,
        "agent": harness.report(),
    }
    output = ROOT / ".hormiga" / "functional-test.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def print_catalog() -> None:
    for item in CATALOG:
        print(f"\n{item['name']} [{item['kind']}]")
        print(item["repo"], "-", item["note"])
        try:
            for file in hf_files(item["repo"]):
                size_gb = (file["size_bytes"] or 0) / 1e9
                print(f"  {quantization_label(file['filename']):12} {size_gb:7.2f} GB  {file['filename']}")
        except Exception as exc:
            print(f"  Could not list files: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Functional HormigaAI runtime")
    parser.add_argument("action", choices=["catalog", "test", "chat"], nargs="?", default="test")
    parser.add_argument("--prompt", default="Hola, preséntate en una frase.")
    args = parser.parse_args(argv)
    if args.action == "catalog":
        print_catalog()
        return 0
    if args.action == "test":
        report = functional_test()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 1
    repo = CATALOG[0]["repo"]
    filename = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    model = download_hf(repo, filename, ROOT / "models" / filename)
    print(run_inference(model=model, prompt=args.prompt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
