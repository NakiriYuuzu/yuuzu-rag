#!/usr/bin/env python3
"""Run yuuzu-rag's formal verification suite: Z3 SMT proofs + TLA+/TLC model checks.

Usage:
  uv run --with z3-solver python .agents/skills/formal-invariants/scripts/check_formal.py [--model all|z3|breaker|lifecycle] [--fail-on-finding]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import urllib.request

SKILL_DIR = pathlib.Path(__file__).resolve().parent.parent
SPECS_DIR = SKILL_DIR / "specs"
Z3_SCRIPT = SKILL_DIR / "scripts" / "prove_invariants.py"

TLA2TOOLS_URL = "https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar"
TLA2TOOLS_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
DOCKER_JRE_IMAGE = "eclipse-temurin:21-jre-alpine"


def ensure_tla2tools() -> pathlib.Path:
    env_jar = os.environ.get("TLA2TOOLS")
    if env_jar and pathlib.Path(env_jar).is_file():
        return pathlib.Path(env_jar)
    cache_dir = pathlib.Path.home() / ".cache" / "yuuzu-formal"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jar = cache_dir / "tla2tools.jar"
    if not jar.is_file():
        urllib.request.urlretrieve(TLA2TOOLS_URL, jar)
    digest = hashlib.sha256(jar.read_bytes()).hexdigest()
    if digest != TLA2TOOLS_SHA256:
        raise RuntimeError(
            f"tla2tools.jar checksum mismatch: got {digest}, expected {TLA2TOOLS_SHA256}"
        )
    return jar


def run_tlc(spec_name: str, cfg_name: str, jar: pathlib.Path) -> dict:
    spec_path = SPECS_DIR / spec_name
    cfg_path = SPECS_DIR / cfg_name
    java = os.environ.get("JAVA") or shutil.which("java")
    if java:
        cmd = [
            java,
            "-XX:+UseParallelGC",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-workers",
            "1",
            "-fp",
            "0",
            "-deadlock",
            "-config",
            str(cfg_path),
            str(spec_path),
        ]
        # Wait: keep deadlock checking ON (remove -deadlock)!
        cmd.remove("-deadlock")
        cwd = str(SPECS_DIR)
        runner = f"local-java ({java})"
    else:
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{jar.parent}:/tools:ro",
            "-v",
            f"{SPECS_DIR}:/specs:ro",
            "-w",
            "/tmp",
            DOCKER_JRE_IMAGE,
            "java",
            "-XX:+UseParallelGC",
            "-cp",
            "/tools/tla2tools.jar",
            "tlc2.TLC",
            "-workers",
            "1",
            "-fp",
            "0",
            "-metadir",
            "/tmp/tlc-states",
            "-config",
            f"/specs/{cfg_name}",
            f"/specs/{spec_name}",
        ]
        cwd = None
        runner = f"docker ({DOCKER_JRE_IMAGE})"

    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    out = proc.stdout + "\n" + proc.stderr
    states_match = re.search(
        r"(\d+) states generated, (\d+) distinct states found", out
    )
    violated_match = re.search(r"Error: Invariant (\w+) is violated\.", out)
    deadlock = "Error: Deadlock reached." in out
    passed = proc.returncode == 0 and "Model checking completed. No error has been found." in out

    # Extract shortest counterexample trace if present
    trace_lines = []
    in_trace = False
    for line in out.splitlines():
        if line.startswith("Error: The behavior up to this point is:") or line.startswith(
            "State 1:"
        ):
            in_trace = True
        if in_trace:
            if line.startswith("Finished in ") or line.startswith("Progress("):
                break
            trace_lines.append(line)

    return {
        "spec": spec_name,
        "config": cfg_name,
        "runner": runner,
        "exit_code": proc.returncode,
        "status": "PROVED" if passed else ("DEADLOCK" if deadlock else "COUNTEREXAMPLE"),
        "violated_invariant": violated_match.group(1) if violated_match else None,
        "states_generated": int(states_match.group(1)) if states_match else None,
        "distinct_states": int(states_match.group(2)) if states_match else None,
        "trace": "\n".join(trace_lines).strip() if trace_lines else None,
        "raw_tail": "\n".join(out.strip().splitlines()[-12:]),
    }


def run_tlc_all_invariants(spec_name: str, cfg_name: str, jar: pathlib.Path) -> list[dict]:
    """Like /statechart: when an invariant breaks, drop it from a temp config and
    re-run TLC until every remaining invariant is individually checked."""
    base_cfg = (SPECS_DIR / cfg_name).read_text(encoding="utf-8")
    findings = []
    dropped: list[str] = []
    for _ in range(10):
        if not dropped:
            res = run_tlc(spec_name, cfg_name, jar)
        else:
            lines = [
                ln
                for ln in base_cfg.splitlines()
                if ln.strip() not in dropped
            ]
            tmp_cfg = SPECS_DIR / f".tmp_{cfg_name}"
            try:
                tmp_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
                res = run_tlc(spec_name, tmp_cfg.name, jar)
            finally:
                if tmp_cfg.exists():
                    tmp_cfg.unlink()
        res["dropped_previously"] = list(dropped)
        findings.append(res)
        if res["status"] == "PROVED" or not res["violated_invariant"]:
            break
        dropped.append(res["violated_invariant"])
    return findings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        choices=["all", "z3", "breaker", "lifecycle"],
        default="all",
    )
    ap.add_argument("--fail-on-finding", action="store_true")
    args = ap.parse_args()

    report: dict = {}
    has_finding = False

    if args.model in ("all", "z3"):
        proc = subprocess.run(
            [sys.executable, str(Z3_SCRIPT)],
            capture_output=True,
            text=True,
            check=True,
        )
        z3_results = json.loads(proc.stdout)
        report["z3"] = z3_results
        if any(r["status"] != "PROVED" for r in z3_results):
            has_finding = True

    if args.model in ("all", "breaker", "lifecycle"):
        jar = ensure_tla2tools()
        report["tlc"] = {}
        if args.model in ("all", "breaker"):
            br = run_tlc_all_invariants("CircuitBreaker.tla", "CircuitBreaker.cfg", jar)
            report["tlc"]["CircuitBreaker"] = br
            if any(r["status"] != "PROVED" for r in br):
                has_finding = True
        if args.model in ("all", "lifecycle"):
            lc_d2 = run_tlc_all_invariants(
                "DocumentLifecycle.tla", "DocumentLifecycle.cfg", jar
            )
            lc_d1 = run_tlc_all_invariants(
                "DocumentLifecycle.tla", "DocumentLifecycle_d1.cfg", jar
            )
            report["tlc"]["DocumentLifecycle_d2"] = lc_d2
            report["tlc"]["DocumentLifecycle_d1"] = lc_d1
            if any(r["status"] != "PROVED" for r in lc_d2 + lc_d1):
                has_finding = True

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.fail_on_finding and has_finding:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
