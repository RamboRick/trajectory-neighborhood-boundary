"""Pilot 1a: trajectory neighborhood boundary explanation on tau2-bench.

No LLM yet. For each task we take the gold tool trajectory, inject one
failure by corrupting one argument of a mutating step with a plausible wrong
value from the trajectory observations, then explain the failure without
using the gold trajectory: generate a neighborhood of single edits (delete a
step, or replace one argument value with a value seen in the trajectory
observations), replay each edited trajectory in a fresh environment, and
report the step whose edit flips the database outcome back to success.

Success is the tau2-bench DB check: final database hash equals the hash
produced by the gold actions. This validates edit operators, replay, and
localization on a real benchmark environment. Natural LLM failures are
pilot 1b and need a model API key or a local open weight model.

Run from workspace/xai-trajectory-boundary:
  PYTHONPATH=vendor/tau2-bench/src .venv/bin/python experiments/pilot_tau2.py
"""
import copy
import json
import os
import random
import re
import statistics
import sys
import time

# httpx in this VM chokes on the proxy env; tau2 imports litellm at package load.
for k in list(os.environ):
    if "proxy" in k.lower():
        del os.environ[k]
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from tau2.domains.airline.environment import get_environment as airline_env
from tau2.domains.airline.environment import get_tasks as airline_tasks
from tau2.domains.retail.environment import get_environment as retail_env
from tau2.domains.retail.environment import get_tasks as retail_tasks

SEED = 20261228
MAX_TASKS_PER_DOMAIN = 15
MAX_EDITS_PER_STEP = 30

DOMAINS = {
    "retail": (retail_env, retail_tasks),
    "airline": (airline_env, airline_tasks),
}


def replay(env_ctor, actions):
    """Replay tool actions in a fresh env. Returns (db_hash, observations, errors)."""
    env = env_ctor()
    observations, errors = [], 0
    for a in actions:
        try:
            obs = env.make_tool_call(a["name"], requestor=a.get("requestor", "assistant"),
                                     **copy.deepcopy(a["arguments"]))
            observations.append(obs)
        except Exception:
            errors += 1
            observations.append(None)
    return env.get_db_hash(), observations, errors


def scalars(obj, out=None):
    if out is None:
        out = []
    if isinstance(obj, dict):
        for v in obj.values():
            scalars(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            scalars(v, out)
    elif isinstance(obj, (str, int, float, bool)) and obj not in ("", None):
        out.append(obj)
    return out


def shape(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    s = str(v)
    return re.sub(r"[0-9]", "9", re.sub(r"[A-Za-z]", "a", s))[:24]


def candidate_values(pool, current):
    """Same type pool values, most format-similar first."""
    seen, cands = set(), []
    for v in pool:
        if type(v) is not type(current) or v == current or v in seen:
            continue
        seen.add(v)
        cands.append(v)
    cands.sort(key=lambda v: (shape(v) != shape(current),
                              abs(len(str(v)) - len(str(current)))))
    return cands


def arg_slots(arguments):
    """Yield (key, index_or_None, value) for scalar args and list elements."""
    for k, v in arguments.items():
        if isinstance(v, list):
            for i, el in enumerate(v):
                if isinstance(el, (str, int, float, bool)):
                    yield k, i, el
        elif isinstance(v, (str, int, float, bool)):
            yield k, None, v


def apply_edit(actions, step, key, index, value):
    edited = copy.deepcopy(actions)
    if key is None:  # delete step
        del edited[step]
    elif index is None:
        edited[step]["arguments"][key] = value
    else:
        edited[step]["arguments"][key][index] = value
    return edited


def explain(env_ctor, actions, gold_hash, pool):
    """Neighborhood search. Returns (flip_steps, edits_tried, best_edit)."""
    flip_steps, edits, best = [], 0, None
    for step in range(len(actions)):
        step_edits = [(None, None, None)]  # delete step
        for key, index, value in arg_slots(actions[step]["arguments"]):
            for cand in candidate_values(pool, value)[:12]:
                step_edits.append((key, index, cand))
        for key, index, cand in step_edits[:MAX_EDITS_PER_STEP]:
            edited = apply_edit(actions, step, key, index, cand)
            h, _, _ = replay(env_ctor, edited)
            edits += 1
            if h == gold_hash:
                flip_steps.append(step)
                if best is None:
                    best = {"step": step, "tool": actions[step]["name"],
                            "edit": "delete" if key is None else f"{key} -> {cand}"}
                break  # one flip per step is enough for localization
    return flip_steps, edits, best


def main():
    rng = random.Random(SEED)
    rows = []
    t0 = time.time()
    for domain, (env_ctor, get_tasks) in DOMAINS.items():
        tasks = get_tasks()
        rng.shuffle(tasks)
        done = 0
        for task in tasks:
            if done >= MAX_TASKS_PER_DOMAIN:
                break
            crit = task.evaluation_criteria
            if not crit or not crit.actions or not (2 <= len(crit.actions) <= 8):
                continue
            if task.initial_state is not None:
                continue
            actions = [{"name": a.name, "arguments": copy.deepcopy(a.arguments),
                        "requestor": a.requestor} for a in crit.actions]
            env = env_ctor()
            mutating = [i for i, a in enumerate(actions)
                        if env._is_mutating_tool(a["name"])]
            if not mutating:
                continue
            gold_hash, gold_obs, gold_err = replay(env_ctor, actions)
            if gold_err:
                continue
            pool = scalars(gold_obs) + scalars([a["arguments"] for a in actions])
            # Inject one failure into a mutating step.
            injected = None
            for step in rng.sample(mutating, len(mutating)):
                slots = list(arg_slots(actions[step]["arguments"]))
                rng.shuffle(slots)
                for key, index, value in slots:
                    cands = [c for c in candidate_values(pool, value)
                             if shape(c) == shape(value)][:8]
                    for cand in cands:
                        failed = apply_edit(actions, step, key, index, cand)
                        h, obs, err = replay(env_ctor, failed)
                        if h != gold_hash and err == 0:
                            injected = (step, failed, obs)
                            break
                    if injected:
                        break
                if injected:
                    break
            if not injected:
                continue
            step, failed, obs = injected
            failed_pool = scalars(obs) + scalars([a["arguments"] for a in failed])
            flips, edits, best = explain(env_ctor, failed, gold_hash, failed_pool)
            rows.append({
                "domain": domain, "task_id": str(task.id),
                "n_steps": len(actions), "injected_step": step,
                "flip_steps": flips, "edits_tried": edits, "best_edit": best,
                "localized": bool(flips) and flips[0] == step,
                "in_flip_set": step in flips,
            })
            done += 1
            print(f"{domain} task {task.id}: steps={len(actions)} injected={step} "
                  f"flips={flips} edits={edits} localized={rows[-1]['localized']}",
                  flush=True)
    n = len(rows)
    result = {
        "n_injected_failures": n,
        "localization_accuracy_first_flip": round(
            sum(r["localized"] for r in rows) / n, 4) if n else None,
        "injected_step_in_flip_set_rate": round(
            sum(r["in_flip_set"] for r in rows) / n, 4) if n else None,
        "flip_found_rate": round(
            sum(bool(r["flip_steps"]) for r in rows) / n, 4) if n else None,
        "mean_flip_set_size": round(
            statistics.mean(len(r["flip_steps"]) for r in rows), 2) if n else None,
        "mean_edits_tried": round(
            statistics.mean(r["edits_tried"] for r in rows), 1) if n else None,
        "random_baseline": round(
            statistics.mean(1 / r["n_steps"] for r in rows), 4) if n else None,
        "wall_seconds": round(time.time() - t0, 1),
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    with open(os.path.join(os.path.dirname(__file__), "pilot_tau2_results.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
