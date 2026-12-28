"""Pilot 1b: natural failures from a small local model agent.

Qwen2.5-1.5B-Instruct GGUF via llama.cpp, solo mode: the agent gets the
user request directly and acts through retail tools until it says DONE.
Graded by final DB hash against gold actions (never shown to the agent).
"""
import json
import os
import re
import sys
import time

for k in list(os.environ):
    if "proxy" in k.lower():
        del os.environ[k]
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
sys.path.insert(0, "vendor/tau2-bench/src")

from llama_cpp import Llama
from tau2.domains.retail.environment import get_environment, get_tasks

MODEL = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
TASK_IDS = [5, 6, 7, 8, 9, 10, 11, 12, 15, 16]
MAX_CALLS = 20


def tool_specs(env):
    lines = []
    for tool in env.get_tools():
        name = tool.name
        try:
            schema = tool.openai_schema["function"]["parameters"]
            props = schema.get("properties", {})
            args = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in props.items())
        except Exception:
            args = ""
        lines.append(f"- {name}({args}): {str(getattr(tool, "_get_description", lambda: "")())[:200]}")
    return "\n".join(lines)


def run_task(llm, task):
    env = get_environment()
    ins = task.user_scenario.instructions
    system = (
        "You are a retail customer service agent with tools. "
        "Reply with exactly one JSON object per turn, no other text. "
        'To call a tool: {"name": "tool_name", "arguments": {...}}. '
        'When the request is fully handled: {"name": "DONE", "arguments": {}}. '
        "Authenticate the user first with find_user_id_by_name_zip using their name and zip. "
        "Look up orders and products before changing anything. "
        "Use exact ids from observations."
    )
    user = f"User request: {ins.reason_for_call}\nKnown info: {ins.known_info}\n\nTools:\n{tool_specs(env)}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    calls, observations = [], []
    for step in range(MAX_CALLS):
        out = llm.create_chat_completion(messages, max_tokens=300, temperature=0.2)
        text = out["choices"][0]["message"]["content"].strip()
        m = re.search(r"\{.*\}", text, re.S)
        try:
            call = json.loads(m.group(0)) if m else {"name": "PARSE_ERROR", "arguments": {}}
        except Exception:
            call = {"name": "PARSE_ERROR", "arguments": {}}
        if call.get("name") == "DONE":
            break
        calls.append(call)
        try:
            obs = str(env.make_tool_call(call["name"], **call.get("arguments", {})))[:1500]
        except Exception as e:
            obs = f"ERROR: {e}"
        observations.append(obs)
        messages.append({"role": "assistant", "content": json.dumps(call)})
        messages.append({"role": "user", "content": f"Observation: {obs}\nNext JSON call or DONE."})
    gold_env = get_environment()
    for a in task.evaluation_criteria.actions or []:
        try:
            gold_env.make_tool_call(a.name, requestor=a.requestor, **a.arguments)
        except Exception:
            pass
    return {
        "task_id": str(task.id),
        "success": env.get_db_hash() == gold_env.get_db_hash(),
        "gold_hash": gold_env.get_db_hash(),
        "calls": calls,
        "observations": observations,
    }


def main():
    llm = Llama(model_path=MODEL, n_ctx=8192, n_threads=4, verbose=False)
    tasks = {str(t.id): t for t in get_tasks()}
    results = []
    for tid in TASK_IDS:
        t0 = time.time()
        r = run_task(llm, tasks[str(tid)])
        r["seconds"] = round(time.time() - t0, 1)
        results.append(r)
        print(f"retail {tid}: {'SUCCESS' if r['success'] else 'FAILURE'} calls={len(r['calls'])} {r['seconds']}s", flush=True)
        json.dump(results, open("experiments/pilot_local_agent_results.json", "w"), indent=2)
    n = len(results)
    print(json.dumps({"tasks": n, "success": sum(r["success"] for r in results),
                      "failures": sum(not r["success"] for r in results)}))


if __name__ == "__main__":
    main()
