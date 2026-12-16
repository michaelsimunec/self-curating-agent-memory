"""Repair: find replaced facts whose page line still reads as current, and mark them."""

from __future__ import annotations

from . import facts as fx
from .memory import Memory


def repair(mem: Memory, apply: bool = False) -> list[int]:
    """Return the ids of replaced facts shown as current on a page. Dry run unless `apply` is set."""
    stale = []
    for f in mem.store.facts(live_only=False):
        if f.live:
            continue
        rel = fx.page_for(mem, f)
        if mem.pages.line_is_live(rel, f.id):
            stale.append(f.id)
            if apply:
                fx.update_fact(mem, f)
    return stale
