"""Core modules of the TNB framework.

Four modules, each with a small interface:
  CandidateGenerator  collects plausible replacement values from four sources
  EditScheduler       builds single edit neighbors, round robin under a budget
  ReplayEngine        executes neighbors through a user supplied adapter
  Explainer           runs the pipeline and returns an ExplanationPacket

An environment adapter is any object with:
  replay(actions) -> bool          True when the replayed trajectory succeeds
Optional:
  lookup(identifier) -> iterable   read only values keyed by an id in the run
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional


@dataclass
class Step:
    tool: str
    arguments: dict
    observation: Any = None


@dataclass
class Edit:
    step: int
    kind: str                      # replace | delete | insert
    argument: Optional[str] = None
    index: Optional[int] = None
    original: Any = None
    replacement: Any = None
    candidate_rank: int = 0

    def apply(self, steps: list[Step]) -> list[Step]:
        out = copy.deepcopy(steps)
        if self.kind == "delete":
            del out[self.step]
        elif self.kind == "replace":
            if self.index is None:
                out[self.step].arguments[self.argument] = self.replacement
            else:
                out[self.step].arguments[self.argument][self.index] = self.replacement
        elif self.kind == "insert":
            out.insert(self.step, Step(self.argument, dict(self.replacement)))
        return out


@dataclass
class ExplanationPacket:
    boundary_steps: list[int]
    flipping_edits: list[Edit]
    replays_used: int
    flip_found: bool

    def summary(self) -> str:
        if not self.flip_found:
            return f"No flipping edit found in {self.replays_used} replays."
        e = self.flipping_edits[0]
        return (f"Step {e.step} is on the boundary: {e.kind} "
                f"{e.argument} {e.original!r} -> {e.replacement!r} "
                f"flips failure to success ({self.replays_used} replays).")


def _scalars(obj: Any, key: str = "") -> Iterable[tuple[str, Any]]:
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _scalars(v, str(k))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _scalars(v, key)
    elif isinstance(obj, (str, int, float)) and not isinstance(obj, bool):
        yield key, obj


class CandidateGenerator:
    """Collects candidates from observations, instruction, schema, lookups."""

    def __init__(self, schema_priors: Optional[dict] = None,
                 lookup: Optional[Callable] = None, cap: int = 15):
        self.schema_priors = schema_priors or {}
        self.lookup = lookup
        self.cap = cap

    def pool(self, steps: list[Step], instruction: str = "") -> list[tuple[str, Any, str]]:
        pool: list[tuple[str, Any, str]] = []
        for s in steps:
            pool += [(k, v, "observation") for k, v in _scalars(s.observation)]
            pool += [(k, v, "observation") for k, v in _scalars(s.arguments)]
        for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.-]*", instruction):
            pool.append(("", tok, "instruction"))
            if tok.isdigit():
                pool.append(("", int(tok), "instruction"))
        if self.lookup:
            ids = {v for _, v in
                   (x for s in steps for x in _scalars(s.arguments))
                   if isinstance(v, str) and any(c.isdigit() for c in v)}
            for i in ids:
                try:
                    pool += [(k, v, "lookup") for k, v in _scalars(self.lookup(i))]
                except Exception:
                    pass
        return pool

    def rank(self, pool, argument: str, current: Any) -> list[Any]:
        scored: dict[Any, tuple] = {}
        for key, value, source in pool:
            if type(value) is not type(current) or value == current:
                continue
            score = (0 if key == argument else 1,
                     {"lookup": 0, "observation": 1, "instruction": 2}.get(source, 3),
                     0 if str(value)[:1].isdigit() == str(current)[:1].isdigit() else 1)
            if value not in scored or score < scored[value]:
                scored[value] = score
        ranked = [v for v, _ in sorted(scored.items(), key=lambda kv: kv[1])]
        priors = [v for v in self.schema_priors.get(argument, []) if v != current]
        return (ranked + [p for p in priors if p not in ranked])[: self.cap]


class EditScheduler:
    """Single edit neighbors, round robin across argument slots."""

    def __init__(self, budget_per_step: int = 60):
        self.budget_per_step = budget_per_step

    def schedule(self, steps, generator: CandidateGenerator, pool) -> list[Edit]:
        slots = []
        for i, s in enumerate(steps):
            for arg, val in s.arguments.items():
                items = enumerate(val) if isinstance(val, list) else [(None, val)]
                for idx, cur in items:
                    cands = generator.rank(pool, arg, cur)
                    slots.append([Edit(i, "replace", arg, idx, cur, c, r)
                                  for r, c in enumerate(cands)])
        edits: list[Edit] = [Edit(i, "delete") for i in range(len(steps))]
        per_step: dict[int, int] = {}
        depth = 0
        while any(depth < len(s) for s in slots):
            for s in slots:
                if depth < len(s) and per_step.get(s[depth].step, 0) < self.budget_per_step:
                    edits.append(s[depth])
                    per_step[s[depth].step] = per_step.get(s[depth].step, 0) + 1
            depth += 1
        return edits


class ReplayEngine:
    def __init__(self, adapter):
        self.adapter = adapter

    def flips(self, steps: list[Step]) -> bool:
        actions = [(s.tool, s.arguments) for s in steps]
        try:
            return bool(self.adapter.replay(actions))
        except Exception:
            return False


class Explainer:
    """End to end framework entry point.

    >>> packet = Explainer(adapter).explain(failed_steps, instruction)
    >>> print(packet.summary())
    """

    def __init__(self, adapter, schema_priors=None, budget_per_step=60, cap=15):
        self.generator = CandidateGenerator(
            schema_priors, getattr(adapter, "lookup", None), cap)
        self.scheduler = EditScheduler(budget_per_step)
        self.engine = ReplayEngine(adapter)

    def explain(self, steps: list[Step], instruction: str = "") -> ExplanationPacket:
        pool = self.generator.pool(steps, instruction)
        edits = self.scheduler.schedule(steps, self.generator, pool)
        flipping, used = [], 0
        for edit in edits:
            used += 1
            if self.engine.flips(edit.apply(steps)):
                flipping.append(edit)
        flipping.sort(key=lambda e: e.candidate_rank)
        return ExplanationPacket(
            sorted({e.step for e in flipping}), flipping, used, bool(flipping))
