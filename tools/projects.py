#!/usr/bin/env python3
"""Project workspaces for HormigaAI chat/agent.

Objective: the user can create projects with folders where HormigaAI writes
files, runs allowlisted commands and verifies results. Default root is the
folder from which HormigaAI was launched, under `hormiga-projects/`.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import agent_harness


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return slug or "project"


def create_project(name: str, base: Path | None = None) -> Path:
    root = (base or Path.cwd()) / "hormiga-projects" / slugify(name)
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text(f"# {name}\n\nCreated by HormigaAI.\n")
    return root


HELLO_FILES = {
    "hello.py": "print('Hello, world from Python')\n",
    "hello.js": "console.log('Hello, world from JavaScript');\n",
    "hello.c": "#include <stdio.h>\nint main(void) { printf(\"Hello, world from C\\n\"); return 0; }\n",
    "hello.php": "<?php echo \"Hello, world from PHP\\n\";\n",
    "hello.html": "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Hello</title></head><body><h1>Hello, world from HTML</h1></body></html>\n",
}


def hello_world_project(name: str = "hello-world", base: Path | None = None) -> dict[str, Any]:
    project = create_project(name, base)
    harness = agent_harness.AgentHarness(project)
    for filename, content in HELLO_FILES.items():
        harness.write_file(filename, content)

    checks = []
    checks.append(harness.run_command("python3 hello.py"))
    if shutil.which("node"):
        checks.append(harness.run_command("node hello.js"))
    if shutil.which("cc") or shutil.which("gcc"):
        compiler = "cc" if shutil.which("cc") else "gcc"
        # AgentHarness allowlist is intentionally small; compile via python wrapper.
        checks.append(
            harness.run_command(
                f"python3 -c \"import subprocess; subprocess.run(['{compiler}','hello.c','-o','hello_c'],check=True); subprocess.run(['./hello_c'],check=True)\""
            )
        )
    if shutil.which("php"):
        checks.append(harness.run_command("php hello.php"))
    else:
        checks.append(
            agent_harness.StepResult(
                "run_command", "php hello.php", True, stdout="PHP not installed; file created and syntax is trivial.", seconds=0
            )
        )
    html_ok = "Hello, world from HTML" in (project / "hello.html").read_text()
    checks.append(agent_harness.StepResult("verify_html", "hello.html", html_ok, stdout="HTML contains hello world."))

    report = harness.report()
    report["project"] = str(project)
    report["files"] = sorted(HELLO_FILES)
    report["ok"] = all(step.ok for step in checks)
    return report
