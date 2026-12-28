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
import os
MAX_TASKS_PER_DOMAIN = int(os.environ.get("MAX_TASKS_PER_DOMAIN", "15"))
MAX_EDITS_PER_STEP = 60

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


def scalars(obj, out=None, key=""):
    """Collect (key_context, value) pairs from nested observations.

    Observations may be JSON strings; parse them so key context survives.
    """
    if out is None:
        out = []
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    if isinstance(obj, str) and obj[:1] in "{[":
        try:
            obj = json.loads(obj)
        except Exception:
            pass
    if isinstance(obj, dict):
        for k, v in obj.items():
            scalars(v, out, str(k))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            scalars(v, out, key)
    elif isinstance(obj, (str, int, float, bool)) and obj not in ("", None):
        out.append((key, obj))
    return out


def shape(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    s = str(v)
    return re.sub(r"[0-9]", "9", re.sub(r"[A-Za-z]", "a", s))[:24]


def candidate_values(pool, current, arg_key=""):
    """Same type pool values ranked by plausibility for this argument.

    Ranking signals, strongest first: value seen under a key matching the
    argument name, value seen under an id-like key, format match with the
    current value, frequency in observations. Pilot 1a v1 ranked by format
    alone and found flips in only 16% of cases, because id pools are huge
    and the correct value was usually past the candidate cap.
    """
    from collections import Counter
    freq = Counter(v for _, v in pool)
    best_key = {}
    for k, v in pool:
        if type(v) is not type(current) or v == current:
            continue
        if v not in best_key or len(k) > len(best_key[v]):
            best_key[v] = k
    arg_tokens = set(arg_key.lower().split("_")) - {"id", "ids", "new"}

    address_args = {"city", "state", "zip", "address1", "address2", "country"}

    def rank(v):
        k = best_key[v].lower()
        key_match = bool(arg_tokens & set(k.split("_"))) or arg_key.lower() in k
        id_like = k.endswith("_id") or k == "id" or "item" in k
        # V4 residual failures: correct values sourced from the user
        # instruction (address fields) or from lookup tools (variant ids)
        # were in the pool but ranked too low. Boost those sources when the
        # argument type matches where such values live.
        source_boost = (
            (k == "user_instruction" and arg_key.lower() in address_args)
            or ("item" in arg_key.lower() and k.startswith("item_id"))
            or (arg_key.lower() in ("origin", "destination") and k == "airport_code")
            or (arg_key.lower() == "state" and k == "state")
        )
        return (not key_match, not source_boost, not id_like,
                shape(v) != shape(current),
                -freq[v], abs(len(str(v)) - len(str(current))))
    return sorted(best_key, key=rank)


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


US_STATES = "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split()

LOOKUP_TOOLS = {
    "product_id": "get_product_details",
    "order_id": "get_order_details",
    "user_id": "get_user_details",
    "reservation_id": "get_reservation_details",
}


def expand_pool(env_ctor, pool, task):
    """Add candidate sources beyond trajectory observations.

    V3 failures were all cases where the correct value was not in the
    observation pool at all: it came from the user instruction (a new
    address state, a baggage count), from a small integer range, or from a
    lookup the agent could have run (product variants for an exchange).
    Neighborhood generation therefore draws from four sources: observations,
    user instruction tokens, schema priors (state codes, small ints), and
    read only lookup tools keyed by ids already in the trajectory.
    """
    extra = []
    text = ""
    try:
        text = task.user_scenario.instructions.model_dump_json()
    except Exception:
        pass
    for tok in re.findall(r"[A-Za-z0-9#][A-Za-z0-9#_-]*", text):
        extra.append(("user_instruction", tok))
    # V6 entity aware extraction: address fields and airport codes parsed
    # from the instruction structure instead of treated as plain tokens.
    for m in re.finditer(r"([A-Z][a-z]+(?: [A-Z][a-z]+)?),?\s+([A-Z]{2})\s+(\d{5})", text):
        extra += [("city", m.group(1)), ("state", m.group(2)), ("zip", m.group(3))]
    for m in re.finditer(r"\b(\d{5})\b", text):
        extra.append(("zip", m.group(1)))
    for m in re.finditer(r"\b([A-Z]{3})\b", text):
        extra.append(("airport_code", m.group(1)))
    for s in US_STATES:
        extra.append(("state", s))
    for i in range(7):
        extra.append(("count", i))
    env = env_ctor()
    seen = set()
    for key, value in list(pool):
        tool = LOOKUP_TOOLS.get(key)
        if not tool or not isinstance(value, str) or (tool, value) in seen:
            continue
        seen.add((tool, value))
        try:
            obs = env.make_tool_call(tool, **{key: value})
            extra.extend(scalars(obs))
            variants = getattr(obs, "variants", None)
            if isinstance(variants, dict):
                for vid, var in variants.items():
                    tag = "item_id_available" if getattr(var, "available", False) else "item_id"
                    extra.append((tag, vid))
        except Exception:
            pass
    return pool + extra


def _replay_job(job):
    domain, edited = job
    h, _, _ = replay(DOMAINS[domain][0], edited)
    return h


def explain(domain, actions, gold_hash, pool):
    """Neighborhood search. Returns (flip_steps, edits_tried, best_edit).

    All candidate edits are generated first, then replayed in parallel.
    Edits tried therefore counts the full neighborhood, not an early stop.
    """
    from concurrent.futures import ProcessPoolExecutor
    jobs, meta = [], []
    for step in range(len(actions)):
        # Round robin across argument slots so every argument gets its top
        # candidates tried before the per step cap cuts in. V2 appended all
        # candidates of the first argument first, so later arguments (often
        # the corrupted one) were never reached.
        per_slot = []
        for key, index, value in arg_slots(actions[step]["arguments"]):
            per_slot.append([(key, index, cand)
                             for cand in candidate_values(pool, value, key)[:15]])
        step_edits = [(None, None, None)]  # delete step
        for i in range(15):
            for slot in per_slot:
                if i < len(slot):
                    step_edits.append(slot[i])
        for key, index, cand in step_edits[:MAX_EDITS_PER_STEP]:
            jobs.append((domain, apply_edit(actions, step, key, index, cand)))
            meta.append((step, key, cand))
    with ProcessPoolExecutor(max_workers=4) as ex:
        hashes = list(ex.map(_replay_job, jobs))
    flip_steps, best = [], None
    for (step, key, cand), h in zip(meta, hashes):
        if h == gold_hash and step not in flip_steps:
            flip_steps.append(step)
            if best is None:
                best = {"step": step, "tool": actions[step]["name"],
                        "edit": "delete" if key is None else f"{key} -> {cand}"}
    return flip_steps, len(jobs), best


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
                    cands = [c for c in candidate_values(pool, value, key)
                             if shape(c) == shape(value)][:8]
                    for cand in cands:
                        failed = apply_edit(actions, step, key, index, cand)
                        h, obs, err = replay(env_ctor, failed)
                        if h != gold_hash and err == 0:
                            injected = (step, failed, obs, key, value, cand)
                            break
                    if injected:
                        break
                if injected:
                    break
            if not injected:
                continue
            step, failed, obs, inj_key, inj_orig, inj_cand = injected
            failed_pool = expand_pool(env_ctor, scalars(obs) + scalars([a["arguments"] for a in failed]), task)
            ranked = candidate_values(failed_pool, inj_cand, inj_key)
            orig_rank = ranked.index(inj_orig) if inj_orig in ranked else None
            flips, edits, best = explain(domain, failed, gold_hash, failed_pool)
            rows.append({
                "domain": domain, "task_id": str(task.id),
                "n_steps": len(actions), "injected_step": step,
                "flip_steps": flips, "edits_tried": edits, "best_edit": best,
                "injected_arg": inj_key, "original_value_rank": orig_rank,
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
