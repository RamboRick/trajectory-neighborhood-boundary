"""Solo agent harness for natural failure collection.

Usage:
  agent_harness.py start <domain> <task_id>   print user request and tools
  agent_harness.py call <domain> <task_id> '<json {"name":..., "arguments":{...}}>'
  agent_harness.py finish <domain> <task_id>  grade by DB hash, save trajectory

State is the list of calls made so far, stored in experiments/agent_runs/.
The environment is rebuilt and calls replayed on each invocation, so the
agent process needs no long lived session. Gold actions are never printed;
grading compares DB hashes only.
"""
import json
import os
import sys

for k in list(os.environ):
    if "proxy" in k.lower():
        del os.environ[k]
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
sys.path.insert(0, "vendor/tau2-bench/src")

from tau2.domains.airline.environment import get_environment as airline_env
from tau2.domains.airline.environment import get_tasks as airline_tasks
from tau2.domains.retail.environment import get_environment as retail_env
from tau2.domains.retail.environment import get_tasks as retail_tasks

DOMAINS = {"retail": (retail_env, retail_tasks), "airline": (airline_env, airline_tasks)}
RUNS = "experiments/agent_runs"


def state_path(domain, task_id):
    os.makedirs(RUNS, exist_ok=True)
    return f"{RUNS}/{domain}_{task_id}.json"


def load_state(domain, task_id):
    p = state_path(domain, task_id)
    if os.path.exists(p):
        return json.load(open(p))
    return {"domain": domain, "task_id": task_id, "calls": [], "observations": []}


def replay(domain, calls):
    env = DOMAINS[domain][0]()
    obs = []
    for c in calls:
        try:
            o = env.make_tool_call(c["name"], **c["arguments"])
            obs.append(str(o)[:2000])
        except Exception as e:
            obs.append(f"ERROR: {e}")
    return env, obs


def main():
    cmd, domain, task_id = sys.argv[1], sys.argv[2], sys.argv[3]
    env_ctor, get_tasks = DOMAINS[domain]
    task = [t for t in get_tasks() if str(t.id) == str(task_id)][0]
    if cmd == "start":
        json.dump(load_state(domain, task_id), open(state_path(domain, task_id), "w"))
        env = env_ctor()
        print("USER REQUEST:")
        ins = task.user_scenario.instructions
        print(ins.reason_for_call)
        print(ins.known_info)
        print("\nTOOLS:")
        tools = env.get_tools()
        items = tools.items() if isinstance(tools, dict) else [(getattr(t, "name", str(t)), t) for t in tools]
        for name, tool in items:
            desc = getattr(tool, "description", "") or ""
            print(f"- {name}: {desc[:160]}")
        print("\nMake calls with: call <domain> <task_id> '{\"name\": \"...\", \"arguments\": {...}}'")
        print("When done: finish <domain> <task_id>")
    elif cmd == "call":
        call = json.loads(sys.argv[4])
        st = load_state(domain, task_id)
        st["calls"].append(call)
        env, obs = replay(domain, st["calls"])
        st["observations"] = obs
        json.dump(st, open(state_path(domain, task_id), "w"), indent=2)
        print(obs[-1][:2000])
    elif cmd == "finish":
        st = load_state(domain, task_id)
        env, obs = replay(domain, st["calls"])
        gold_env = env_ctor()
        if task.initial_state:
            gold_env.set_state(task.initial_state.initialization_data,
                               task.initial_state.initialization_actions)
        for a in task.evaluation_criteria.actions or []:
            try:
                gold_env.make_tool_call(a.name, requestor=a.requestor, **a.arguments)
            except Exception:
                pass
        st["success"] = env.get_db_hash() == gold_env.get_db_hash()
        st["gold_hash"] = gold_env.get_db_hash()
        json.dump(st, open(state_path(domain, task_id), "w"), indent=2)
        print("SUCCESS" if st["success"] else "FAILURE", f"calls={len(st['calls'])}")


if __name__ == "__main__":
    main()
