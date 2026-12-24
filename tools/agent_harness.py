#!/usr/bin/env python3
"""Correctness-first local agent harness for HormigaAI.

The model may be slow because weights stream from SSD/CDN. For programming,
that is acceptable if the final result is right: files created, commands run,
tests verified, errors reported honestly.

This harness is the tool layer a local model will call. It does not give the
model arbitrary shell access: commands are allowlisted, run inside a workspace,
timed out, and logged.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ALLOWED_COMMANDS = {
    "python3",
    "python",
    "pytest",
    "git",
    "ls",
    "cat",
    "sed",
    "grep",
    "find",
    "npm",
    "node",
}


@dataclass
class StepResult:
    kind: str
    detail: str
    ok: bool
    stdout: str = ""
    stderr: str = ""
    seconds: float = 0.0


class AgentHarness:
    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.log: list[StepResult] = []

    def _safe_path(self, relative: str) -> Path:
        path = (self.workspace / relative).resolve()
        if self.workspace not in path.parents and path != self.workspace:
            raise ValueError(f"Path escapes workspace: {relative}")
        return path

    def write_file(self, relative: str, content: str) -> StepResult:
        start = time.time()
        path = self._safe_path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        result = StepResult("write_file", relative, True, seconds=round(time.time() - start, 3))
        self.log.append(result)
        return result

    def run_command(self, command: str, timeout: int = 120) -> StepResult:
        parts = shlex.split(command)
        if not parts or parts[0] not in ALLOWED_COMMANDS:
            result = StepResult("run_command", command, False, stderr="Command not allowlisted")
            self.log.append(result)
            return result
        start = time.time()
        try:
            proc = subprocess.run(
                parts,
                cwd=self.workspace,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            result = StepResult(
                "run_command",
                command,
                proc.returncode == 0,
                stdout=proc.stdout[-8000:],
                stderr=proc.stderr[-8000:],
                seconds=round(time.time() - start, 3),
            )
        except subprocess.TimeoutExpired as exc:
            result = StepResult(
                "run_command",
                command,
                False,
                stdout=(exc.stdout or "")[-8000:] if isinstance(exc.stdout, str) else "",
                stderr=f"Timeout after {timeout}s",
                seconds=round(time.time() - start, 3),
            )
        self.log.append(result)
        return result

    def verify(self, command: str = "python3 -m unittest discover -s tests -v") -> StepResult:
        return self.run_command(command)

    def report(self) -> dict[str, Any]:
        return {
            "workspace": str(self.workspace),
            "ok": all(step.ok for step in self.log),
            "steps": [asdict(step) for step in self.log],
            "philosophy": "Correctness over speed; verify before declaring done.",
        }


def demo(workspace: Path) -> dict[str, Any]:
    harness = AgentHarness(workspace)
    harness.write_file(
        "hormiga_agent_demo.py",
        "def add(a, b):\n    return a + b\n\nif __name__ == '__main__':\n    print(add(2, 3))\n",
    )
    harness.run_command("python3 hormiga_agent_demo.py")
    return harness.report()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HormigaAI correctness-first agent harness demo")
    parser.add_argument("--workspace", type=Path, default=Path(".hormiga/agent-workspace"))
    args = parser.parse_args(argv)
    report = demo(args.workspace)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
