#!/usr/bin/env python3
"""Shared mental-eval.v1 schema parser, canonicalizer, and validator."""

from __future__ import annotations

import re

AXES = ("M", "E", "T", "I", "O", "F", "R")
DOMAIN_CODES = ("BD", "CRT", "ENV", "FN", "ISO", "NON", "OVR", "REC", "RL", "SL", "SLF", "ST", "WK")
PATTERN_CODES = ("AVD", "CAT", "CON", "COP", "DEN", "NEU", "PHY", "RUM", "SLB", "VNT", "WIN")

DOMAIN_SET = frozenset(DOMAIN_CODES)
PATTERN_SET = frozenset(PATTERN_CODES)

LINE_RE = re.compile(
    r"^M([0-9]) E([0-9]) T([0-9]) I([0-9]) O([0-9]) F([0-9]) R([0-9])"
    r" \| D:([A-Z]{2,3}(?:,[A-Z]{2,3}){0,2})"
    r" \| P:([A-Z]{3}(?:,[A-Z]{3}){0,2})$"
)


def canonicalize_tags(tags: list[str], allowed: frozenset[str], solo_code: str) -> list[str] | None:
    cleaned = []
    seen = set()
    for t in tags:
        code = t.strip().upper()
        if not code:
            continue
        if code not in allowed:
            return None
        if code not in seen:
            seen.add(code)
            cleaned.append(code)
    if not cleaned:
        return None
    if solo_code in cleaned:
        if len(cleaned) > 1:
            cleaned = [c for c in cleaned if c != solo_code]
        else:
            return [solo_code]
    cleaned = sorted(cleaned)[:3]
    return cleaned


def parse_eval_line(text: str, strict_order: bool = False) -> dict | None:
    raw = text.strip()
    m = LINE_RE.match(raw)
    if not m:
        return None
    axes = {axis: int(m.group(i + 1)) for i, axis in enumerate(AXES)}
    domains = m.group(8).split(",")
    patterns = m.group(9).split(",")

    if any(d not in DOMAIN_SET for d in domains):
        return None
    if any(p not in PATTERN_SET for p in patterns):
        return None
    if "NON" in domains and len(domains) > 1:
        return None
    if "NEU" in patterns and len(patterns) > 1:
        return None
    if len(set(domains)) != len(domains):
        return None
    if len(set(patterns)) != len(patterns):
        return None
    if strict_order:
        if domains != sorted(domains) or patterns != sorted(patterns):
            return None
    return {
        "axes": axes,
        "domains": domains,
        "patterns": patterns,
    }


def format_eval_line(axes: dict[str, int], domains: list[str], patterns: list[str]) -> str | None:
    for a in AXES:
        if a not in axes or not (0 <= int(axes[a]) <= 9):
            return None
    doms = canonicalize_tags(domains, DOMAIN_SET, "NON")
    pats = canonicalize_tags(patterns, PATTERN_SET, "NEU")
    if not doms or not pats:
        return None
    ax_str = " ".join(f"{a}{int(axes[a])}" for a in AXES)
    return f"{ax_str} | D:{','.join(doms)} | P:{','.join(pats)}"


def extract_and_canonicalize(raw_output: str) -> str | None:
    """Try to extract a valid mental-eval.v1 line from model output (for teacher labeling)."""
    for line in raw_output.splitlines():
        s = line.strip().strip("`").strip()
        if not s:
            continue
        parsed = parse_eval_line(s, strict_order=False)
        if parsed:
            return format_eval_line(parsed["axes"], parsed["domains"], parsed["patterns"])
        # Tolerate unsorted or duplicate tags from teacher before canonicalizing
        m = LINE_RE.match(s)
        if m:
            axes = {axis: int(m.group(i + 1)) for i, axis in enumerate(AXES)}
            doms = m.group(8).split(",")
            pats = m.group(9).split(",")
            out = format_eval_line(axes, doms, pats)
            if out:
                return out
    return None
