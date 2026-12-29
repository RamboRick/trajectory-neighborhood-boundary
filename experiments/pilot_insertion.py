"""Insertion edits for omission failures.

Inject omission by deleting one state changing step from a gold trajectory,
then search single inserted calls: every state changing tool, arguments
filled from the ranked candidate pool, inserted at the end of the trajectory
and replayed. A flip means the inserted call repairs the omission.
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "experiments")
from pilot_tau2 import DOMAINS, _replay_job, candidate_values, expand_pool, replay, scalars

MUTATING = {
    "retail": ["cancel_pending_order", "exchange_delivered_order_items",
               "modify_pending_order_address", "modify_pending_order_items",
               "modify_pending_order_payment", "modify_user_address",
               "return_delivered_order_items"],
    "airline": ["book_reservation", "cancel_reservation", "send_certificate",
                "update_reservation_baggages", "update_reservation_flights",
                "update_reservation_passengers"],
}


def tool_required_args(env, name):
    for tool in env.get_tools():
        if tool.name == name:
            schema = tool.openai_schema["function"]["parameters"]
            return schema.get("required", list(schema.get("properties", {}))), schema.get("properties", {})
    return [], {}


def inserted_candidates(domain, pool, cap=800):
    env = DOMAINS[domain][0]()
    cands = []
    for name in MUTATING[domain]:
        required, props = tool_required_args(env, name)
        per_arg = []
        for arg in required:
            typ = props.get(arg, {}).get("type", "string")
            dummy = {"string": "", "integer": 0, "number": 0.0, "boolean": True,
                     "array": []}.get(typ, "")
            if typ == "array":
                vals = [[v] for v in candidate_values(pool, "", arg)[:5]]
            else:
                vals = candidate_values(pool, dummy, arg)[:4]
            per_arg.append(vals or [dummy])
        scored = []
        for combo in itertools.product(*[range(len(v)) for v in per_arg]):
            args = {a: per_arg[i][combo[i]] for i, a in enumerate(required)}
            scored.append((sum(combo), {"name": name, "arguments": args}))
        scored.sort(key=lambda x: x[0])
        cands.extend(c for _, c in scored[:80])
    return cands[:cap]


def main():
    rows = []
    import os
    for domain in os.environ.get("DOMAINS", "retail,airline").split(","):
        env_ctor, get_tasks = DOMAINS[domain]
        done = 0
        for task in get_tasks():
            if done >= 15:
                break
            actions = [{"name": a.name, "arguments": a.arguments}
                       for a in (task.evaluation_criteria.actions or [])]
            if task.initial_state or not (2 <= len(actions) <= 8):
                continue
            gold_hash, obs, errors = replay(env_ctor, actions)
            if errors:
                continue
            mut_idx = [i for i, a in enumerate(actions) if a["name"] in MUTATING[domain]]
            if not mut_idx:
                continue
            drop = mut_idx[-1]
            failed = actions[:drop] + actions[drop + 1:]
            fh, fobs, ferr = replay(env_ctor, failed)
            if fh == gold_hash:
                continue
            pool = expand_pool(env_ctor, scalars(fobs) + scalars([a["arguments"] for a in failed]), task)
            cands = inserted_candidates(domain, pool)
            jobs = [(domain, failed + [c]) for c in cands]
            with ProcessPoolExecutor(max_workers=2) as ex:
                hashes = list(ex.map(_replay_job, jobs))
            flips = [cands[i] for i, h in enumerate(hashes) if h == gold_hash]
            rows.append({"domain": domain, "task_id": str(task.id),
                         "dropped_tool": actions[drop]["name"],
                         "candidates_tried": len(cands),
                         "flip_found": bool(flips),
                         "flip_tool": flips[0]["name"] if flips else None})
            done += 1
            print(rows[-1], flush=True)
    json.dump(rows, open("experiments/pilot_insertion_results.json", "w"), indent=2)
    print(json.dumps({"n": len(rows), "flip_found": sum(r["flip_found"] for r in rows)}))


if __name__ == "__main__":
    main()
