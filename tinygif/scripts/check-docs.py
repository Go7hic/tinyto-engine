#!/usr/bin/env python3
"""Check common local inline/reference Markdown links, excluding code examples."""

import argparse
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
INLINE = re.compile(r"\[[^\]]*\]\(\s*(?:<([^>\n]+)>|([^\s)]+))(?:\s+\"[^\"]*\")?\s*\)")
REFERENCE = re.compile(r"^[ \t]{0,3}\[[^\]\n]+\]:[ \t]*(?:\n[ \t]*)?(?:<([^>\n]+)>|(\S+))", re.MULTILINE)
FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)", re.DOTALL)


def blank(text):
    return "".join("\n" if char == "\n" else " " for char in text)


def prose(text):
    """Mask common code regions while retaining offsets for line diagnostics."""
    fence = None
    indented = False
    blank_before = True
    lines = []
    for line in text.splitlines(keepends=True):
        is_indented = line.startswith(("    ", "\t"))
        if not fence and is_indented and (blank_before or indented):
            indented = True
            lines.append(blank(line))
            continue
        match = FENCE.match(line)
        if match:
            marker = match[1]
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not line[match.end():].strip():
                fence = None
            lines.append(blank(line))
            blank_before = True
            continue
        if fence:
            lines.append(blank(line))
            continue
        blank_before = not line.strip()
        if not blank_before:
            indented = False
        lines.append(line)
    return CODE_SPAN.sub(lambda match: blank(match[0]), "".join(lines))


def local_links(text):
    text = prose(text)
    for pattern in (INLINE, REFERENCE):
        for match in pattern.finditer(text):
            url = urlsplit(match[1] or match[2])
            if not url.scheme and not url.netloc and url.path:
                yield text.count("\n", 0, match.start()) + 1, unquote(url.path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="Markdown files, relative to the repository root")
    args = parser.parse_args()
    if args.files:
        paths = [ROOT / name for name in args.files]
    else:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.md"],
            cwd=ROOT, check=True, capture_output=True,
        )
        paths = [ROOT / name for name in result.stdout.decode("utf-8").split("\0") if name]
    errors = []
    links = 0
    for path in sorted(set(paths)):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            errors.append(f"{path}: {error}")
            continue
        for number, target in local_links(text):
            links += 1
            resolved = (path.parent / target).resolve()
            if not resolved.is_relative_to(ROOT) or not resolved.exists():
                errors.append(f"{path.relative_to(ROOT)}:{number}: missing or nonportable target: {target}")
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Checked {len(set(paths))} Markdown files, {links} local links")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
