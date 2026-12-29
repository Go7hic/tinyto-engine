#!/usr/bin/env python3
"""Verify that all first-party crates use AGPL-3.0-only and all third-party production
dependencies carry a valid permissive SPDX license expression (evaluating AND vs OR).
"""

import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

FIRST_PARTY_CRATES = {
    "tinyimg-entropy",
    "tinypng",
    "tinyjpeg",
    "tinywebp",
    "tinyavif",
    "tinyjxl",
    "tinytiff",
    "tinybmp",
    "tinydng",
    "tinyheic",
    "tinyhevc",
    "tinybrotli",
    "tinybzip2",
    "tinyzstd",
    "tinylzma",
    "tinyjbig2",
    "tinyaudio",
    "tinygif",
    "tinygif-fuzz",
    "tinygif-wasm",
    "tinyimg",
    "tinymedia-hevc",
    "tinyto",
    "tinyto-ffi",
    "tinyto-wasm",
}

PERMISSIVE_TOKENS = {
    "MIT",
    "APACHE-2.0",
    "BSD-2-CLAUSE",
    "BSD-3-CLAUSE",
    "ZLIB",
    "ISC",
    "0BSD",
    "UNLICENSE",
    "CC0-1.0",
    "MPL-2.0",
    "BSL-1.0",
    "UNICODE-3.0",
    "UNICODE-DFS-2016",
    "CDLA-PERMISSIVE-2.0",
}

COPYLEFT_MARKERS = ("GPL", "LGPL", "AGPL", "SSPL", "EUPL")


def normalize_token(raw: str) -> str:
    token = raw.strip().strip("()").upper()
    if " WITH " in token:
        token = token.split(" WITH ", 1)[0].strip()
    return token


def spdx_is_permissive(expr: str) -> bool:
    if not expr or expr.strip() == "(none)":
        return False
    cleaned = expr.replace("(", " ").replace(")", " ")
    or_branches = re.split(r"\s+OR\s+|\s*/\s*", cleaned, flags=re.IGNORECASE)
    for branch in or_branches:
        and_clauses = re.split(r"\s+AND\s+", branch, flags=re.IGNORECASE)
        if not and_clauses:
            continue
        all_ok = True
        for clause in and_clauses:
            tok = normalize_token(clause)
            if not tok or any(bad in tok for bad in COPYLEFT_MARKERS) or tok not in PERMISSIVE_TOKENS:
                all_ok = False
                break
        if all_ok:
            return True
    return False


def audit_manifest(manifest: pathlib.Path, extra_args: list[str]) -> tuple[set[str], list[tuple[str, str, str]]]:
    cmd = ["cargo", "metadata", "--format-version", "1", "--manifest-path", str(manifest)] + extra_args
    meta = json.loads(subprocess.check_output(cmd, text=True))
    pkgs = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    workspace_ids = set(meta.get("workspace_members", []))

    stack = [p["id"] for p in meta["packages"] if p["id"] in workspace_ids]
    visited: set[str] = set()
    while stack:
        pid = stack.pop()
        if pid in visited:
            continue
        visited.add(pid)
        for dep in nodes[pid]["deps"]:
            kinds = [dk["kind"] for dk in dep.get("dep_kinds", [])]
            if any(k in (None, "build") for k in kinds):
                stack.append(dep["pkg"])

    violations = []
    third_party: set[str] = set()
    for pid in sorted(visited):
        pkg = pkgs[pid]
        name = pkg["name"]
        lic = pkg.get("license") or ""
        is_local = pkg.get("source") is None and pathlib.Path(pkg["manifest_path"]).resolve().is_relative_to(ROOT)
        if is_local and name in FIRST_PARTY_CRATES:
            if lic != "AGPL-3.0-only":
                violations.append((name, pkg["version"], f"expected AGPL-3.0-only, got {lic!r}"))
            continue
        third_party.add(f"{name}@{pkg['version']}")
        if not spdx_is_permissive(lic):
            violations.append((name, pkg["version"], lic or "(missing license)"))
    return third_party, violations


def main() -> int:
    all_third_party: set[str] = set()
    all_violations: list[tuple[str, str, str]] = []
    manifests = [
        (ROOT / "Cargo.toml", ["--all-features"]),
        (ROOT / "bindings" / "wasm" / "Cargo.toml", []),
    ]
    for manifest, extra in manifests:
        if not manifest.exists():
            continue
        tp, viols = audit_manifest(manifest, extra)
        all_third_party |= tp
        all_violations.extend(viols)

    if all_violations:
        print("FAIL: License audit violations detected:", file=sys.stderr)
        for name, ver, lic in sorted(set(all_violations)):
            print(f"  - {name} {ver}: {lic}", file=sys.stderr)
        return 1

    print(
        f"OK: Audited {len(all_third_party)} third-party production crates across workspace + WASM "
        f"(--all-features) - 0 copyleft/unlicensed dependencies; all first-party crates verified AGPL-3.0-only."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
