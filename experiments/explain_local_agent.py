"""Explain natural failures from the local model agent with our method."""
import json
import sys

sys.path.insert(0, "experiments")
from pilot_tau2 import DOMAINS, expand_pool, explain, scalars
from tau2.domains.retail.environment import get_tasks

results = json.load(open("experiments/pilot_local_agent_results.json"))
tasks = {str(t.id): t for t in get_tasks()}
out = []
for r in results:
    if r["success"]:
        continue
    task = tasks[r["task_id"]]
    actions = [{"name": c["name"], "arguments": c.get("arguments", {})} for c in r["calls"]
               if c["name"] not in ("PARSE_ERROR", "DONE")]
    pool = scalars(r["observations"]) + scalars([a["arguments"] for a in actions])
    pool = expand_pool(DOMAINS["retail"][0], pool, task)
    flips, edits, best = explain("retail", actions, r["gold_hash"], pool)
    row = {"task_id": r["task_id"], "calls": len(actions), "flip_steps": flips,
           "edits_tried": edits, "best_edit": best}
    out.append(row)
    print(row, flush=True)
json.dump(out, open("experiments/explain_local_agent_results.json", "w"), indent=2)
print(json.dumps({"failures": len(out),
                  "flip_found": sum(bool(r["flip_steps"]) for r in out)}))
