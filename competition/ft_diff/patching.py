"""Strict unified-diff parsing and application (git-apply style: counts must agree, context must match exactly).

Hunk start lines are hints: a hunk applies where its old block matches the file, nearest the hinted line. A hunk whose
old block matches nowhere, or whose header counts disagree with its body, is rejected. No whitespace or fuzz tolerance
beyond trailing carriage returns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(ValueError):
    pass


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_lines: list[str]
    new_lines: list[str]
    removed: int
    added: int


def extract_diff(text: str) -> str:
    """The diff inside a model reply: from the first `--- ` line followed by `+++ ` to the end or a closing fence."""
    lines = text.replace("\r\n", "\n").split("\n")
    for i in range(len(lines) - 1):
        if lines[i].startswith("--- ") and lines[i + 1].startswith("+++ "):
            body = []
            for line in lines[i:]:
                if line.startswith("```"):
                    break
                body.append(line)
            return "\n".join(body).rstrip("\n") + "\n"
    raise PatchError("no unified diff header found")


def parse_diff(diff: str, path: str, strict_counts: bool = True) -> list[Hunk]:
    lines = diff.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) < 3 or not lines[0].startswith("--- ") or not lines[1].startswith("+++ "):
        raise PatchError("missing file header")
    names = {lines[0][4:].split("\t")[0].strip(), lines[1][4:].split("\t")[0].strip()}
    if not names <= {f"a/{path}", f"b/{path}", path}:
        raise PatchError(f"diff names {sorted(names)}, expected {path}")
    hunks: list[Hunk] = []
    i = 2
    while i < len(lines):
        m = _HUNK.match(lines[i])
        if not m:
            raise PatchError(f"expected hunk header, got {lines[i][:40]!r}")
        old_start, old_n = int(m[1]), int(m[2]) if m[2] is not None else 1
        new_n = int(m[4]) if m[4] is not None else 1
        i += 1
        old, new, removed, added = [], [], 0, 0
        while i < len(lines) and not lines[i].startswith("@@ "):
            line = lines[i]
            if line.startswith("\\"):  # "\ No newline at end of file"
                i += 1
                continue
            tag, text = (line[0], line[1:]) if line else (" ", "")
            if tag == " ":
                old.append(text)
                new.append(text)
            elif tag == "-":
                old.append(text)
                removed += 1
            elif tag == "+":
                new.append(text)
                added += 1
            else:
                raise PatchError(f"bad hunk line {line[:40]!r}")
            i += 1
        if strict_counts and (len(old) != old_n or len(new) != new_n):
            raise PatchError(f"hunk counts -{old_n} +{new_n} disagree with body -{len(old)} +{len(new)}")
        if removed + added == 0:
            raise PatchError("hunk changes nothing")
        hunks.append(Hunk(old_start, old, new, removed, added))
    if not hunks:
        raise PatchError("no hunks")
    return hunks


def apply_hunks(source: str, hunks: list[Hunk]) -> str:
    lines = source.split("\n")
    trailing_newline = lines and lines[-1] == ""
    if trailing_newline:
        lines.pop()
    shift = 0
    for hunk in hunks:
        n = len(hunk.old_lines)
        hint = hunk.old_start - 1 + shift
        matches = [s for s in range(0, len(lines) - n + 1) if [x.rstrip("\r") for x in lines[s : s + n]] == hunk.old_lines]
        if not matches:
            raise PatchError(f"hunk at line {hunk.old_start} does not match the file")
        at = min(matches, key=lambda s: abs(s - hint))
        lines[at : at + n] = hunk.new_lines
        shift += len(hunk.new_lines) - n
    return "\n".join(lines) + ("\n" if trailing_newline else "")


def apply_reply(source: str, reply: str, path: str, strict_counts: bool = True) -> tuple[str, int]:
    """(patched source, changed line count) for a model reply, or PatchError. `strict_counts=False` ignores the
    header counts (as a lenient `patch` would) and is used only for the secondary `lenient_pass` metric."""
    hunks = parse_diff(extract_diff(reply), path, strict_counts)
    return apply_hunks(source, hunks), sum(h.removed + h.added for h in hunks)
