#!/usr/bin/env python3
"""Local HormigaAI web console with chat-like commands and visible tools.

Binds to localhost by default. No arbitrary shell execution: tools are a fixed
allowlist (hardware, candidates, analyze, plan, files).
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import hormiga  # noqa: E402
import llama_settings  # noqa: E402
import model_analysis  # noqa: E402
import projects  # noqa: E402
import runtime  # noqa: E402

HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HormigaAI Console</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#0f1115;color:#e8eaf0}
header{padding:16px 20px;border-bottom:1px solid #262b36}main{display:grid;grid-template-columns:280px 1fr;min-height:calc(100vh - 73px)}
aside{border-right:1px solid #262b36;padding:16px}button{display:block;width:100%;margin:8px 0;padding:10px;border-radius:10px;border:1px solid #394150;background:#171b23;color:#e8eaf0;text-align:left;cursor:pointer}
section{padding:16px}#log{white-space:pre-wrap;background:#12161e;border:1px solid #262b36;border-radius:14px;padding:16px;min-height:55vh;overflow:auto}
form{display:flex;gap:8px;margin-top:12px}input{flex:1;padding:12px;border-radius:10px;border:1px solid #394150;background:#171b23;color:#e8eaf0}
.send{width:auto;background:#f59e0b;color:#111;border:0;font-weight:700}.hint{color:#9aa3b2;font-size:14px;line-height:1.5}
@media(max-width:760px){main{grid-template-columns:1fr}aside{border-right:0;border-bottom:1px solid #262b36}}
</style></head><body>
<header><strong>HormigaAI Console</strong> <span class="hint">local tools for MoE on modest hardware</span></header>
<main><aside>
<button onclick="tool('hardware')">Hardware</button>
<button onclick="tool('candidates')">Model candidates</button>
<button onclick="tool('files')">Project files</button>
<button onclick="tool('plan')">Adaptation plan</button>
<button onclick="loadSettings()">Settings: llama.cpp AUTO</button>
<button onclick="launchAuto()">AUTO + launch llama.cpp test</button>
<button onclick="tool('hello-project')">Create hello-world project</button>
<div id="settings" class="hint"></div>
<p class="hint">Chat commands:<br><code>hardware</code><br><code>models</code><br><code>analyze models/model.gguf</code><br><code>cache models/model.gguf</code><br><code>files</code></p>
</aside><section><div id="log">HormigaAI ready. Try: hardware</div>
<form onsubmit="send(event)"><input id="msg" autocomplete="off" placeholder="Ask HormigaAI or run a tool command"><button class="send">Send</button></form>
</section></main>
<script>
const log=document.getElementById('log');
function show(x){log.textContent=typeof x==='string'?x:JSON.stringify(x,null,2)}
async function tool(name){const r=await fetch('/api/tool?name='+encodeURIComponent(name));show(await r.json())}
async function loadSettings(){const r=await fetch('/api/settings');const d=await r.json();show(d);
document.getElementById('settings').innerHTML='<h3>llama.cpp settings</h3>'+d.settings.map(s=>`<label>${s.label}<br><input value="${d.values[s.key] ?? ''}" title="${s.help}"></label>`).join('')+'<p>'+d.notes.join('<br>')+'</p><code>'+d.command.join(' ')+'</code>'}
async function launchAuto(){const r=await fetch('/api/launch-auto',{method:'POST'});show(await r.json())}
async function send(e){e.preventDefault();const input=document.getElementById('msg');const message=input.value;input.value='';
const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message})});show(await r.json())}
</script></body></html>"""


def safe_model_path(raw: str) -> Path:
    path = (ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
    if ROOT not in path.parents and path != ROOT:
        # Allow absolute model paths chosen by the local user, but only .gguf files.
        if path.suffix.lower() != ".gguf":
            raise ValueError("Only .gguf model files can be analyzed.")
    return path


def run_tool(name: str, arg: str = "") -> dict[str, Any]:
    hw = hormiga.detect_hardware()
    if name == "hardware":
        return {"tool": name, "hardware": hormiga.asdict(hw)}
    if name in {"candidates", "models"}:
        return {"tool": name, "candidates": hormiga.collect_candidates(hw, None, offline=True)}
    if name == "files":
        files = []
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and ".git" not in path.parts and ".venv" not in path.parts:
                files.append(str(path.relative_to(ROOT)))
        return {"tool": name, "files": files[:300]}
    if name == "hello-project":
        return {"tool": name, "project": projects.hello_world_project("hello-world", ROOT)}
    if name == "plan":
        plan = ROOT / ".hormiga" / "adaptation-plan.md"
        return {"tool": name, "plan": plan.read_text() if plan.exists() else "No plan yet. Run: python3 hormiga.py"}
    if name in {"analyze", "cache"}:
        if not arg:
            return {"tool": name, "error": f"Usage: {name} models/your-model.gguf"}
        model = safe_model_path(arg)
        result = model_analysis.analyze_model(model, profile="web-console")
        paths = model_analysis.write_analysis(result, ROOT / ".hormiga")
        output: dict[str, Any] = {
            "tool": name,
            "analysis": result["analysis"],
            "written": {k: str(v) for k, v in paths.items()},
        }
        if name == "cache":
            cache = ROOT / ".hormiga" / "expert-cache.hcache"
            manifest = model_analysis.build_expert_cache(model, cache)
            output["expert_cache"] = str(cache)
            output["expert_cache_bytes"] = manifest["cache_file_bytes"]
        return output
    return {"error": f"Unknown tool: {name}", "tools": ["hardware", "models", "files", "plan", "analyze <model.gguf>", "cache <model.gguf>"]}


def chat(message: str) -> dict[str, Any]:
    text = message.strip()
    lower = text.lower()
    if lower in {"hardware", "hw", "ram", "vram"}:
        return run_tool("hardware")
    if lower in {"models", "candidates", "modelos"}:
        return run_tool("candidates")
    if lower in {"files", "archivos"}:
        return run_tool("files")
    if lower in {"plan", "adaptation"}:
        return run_tool("plan")
    if lower.startswith("project "):
        name = text.split(maxsplit=1)[1]
        return {"tool": "project", "project": str(projects.create_project(name, ROOT))}
    if lower in {"hello", "hello world", "hello-world"}:
        return run_tool("hello-project")
    if lower.startswith("analyze "):
        return run_tool("analyze", text.split(maxsplit=1)[1])
    if lower.startswith("cache "):
        return run_tool("cache", text.split(maxsplit=1)[1])
    return {
        "assistant": "I can run local HormigaAI tools. Try: hardware, models, files, plan, analyze models/model.gguf, cache models/model.gguf.",
        "tools": ["hardware", "models", "files", "plan", "analyze", "cache"],
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_bytes(HTML.encode(), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/settings":
            self.send_json(llama_settings.auto_settings())
            return
        if parsed.path == "/api/tool":
            name = parse_qs(parsed.query).get("name", ["hardware"])[0]
            self.send_json(run_tool(name))
            return
        self.send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path == "/api/launch-auto":
            try:
                settings = llama_settings.auto_settings()
                report = runtime.functional_test()
                self.send_json({"settings": settings, "launch": report})
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=400)
            return
        if urlparse(self.path).path != "/api/chat":
            self.send_json({"error": "not found"}, status=404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        try:
            self.send_json(chat(str(payload.get("message", ""))))
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=400)

    def send_json(self, data: dict[str, Any], status: int = 200) -> None:
        self.send_bytes(json.dumps(data, indent=2, ensure_ascii=False).encode(), "application/json", status)

    def send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HormigaAI local web console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"HormigaAI console: http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
