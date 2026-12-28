"""Pilot 0: synthetic sanity check for trajectory neighborhood boundary explanation.

Each synthetic agent trajectory has 6 tool steps. Every step carries a numeric
parameter in [0, 1]. One planted critical step decides success through a
threshold rule; the other steps are distractors. A failed trajectory is
explained by generating a neighborhood: perturb one step at a time across a
grid, replay the (simulated) environment, and record which single step edit
flips failure to success with the smallest edit distance. That step and the
flip point are the boundary explanation.

Baselines: random step, last step, and an attribution style baseline that
picks the step whose parameter is most extreme.

This is a pipeline sanity check with planted ground truth, not a paper result.
The real experiment replaces the simulator with a public agent benchmark and
an open weight model, and replaces planted labels with annotated failures.
"""
import json
import random
import statistics

SEED = 20261228
N_TASKS = 300
N_STEPS = 6
GRID = [i / 20 for i in range(21)]  # 0.00, 0.05, ..., 1.00
REPLAY_NOISE = 0.03  # probability a replay outcome is flipped by environment noise


def make_task(rng):
    critical = rng.randrange(N_STEPS)
    threshold = rng.uniform(0.35, 0.65)
    # Direction: success needs critical parameter <= threshold (e.g. refund
    # amount within policy) or >= threshold (e.g. identity check score).
    direction = rng.choice(["le", "ge"])
    params = [rng.random() for _ in range(N_STEPS)]
    # Force a failure with a clear margin so the boundary is identifiable.
    if direction == "le":
        params[critical] = min(1.0, threshold + rng.uniform(0.08, 0.35))
    else:
        params[critical] = max(0.0, threshold - rng.uniform(0.08, 0.35))
    return {"critical": critical, "threshold": threshold,
            "direction": direction, "params": params}


def outcome(task, params, rng=None):
    c = task["critical"]
    ok = params[c] <= task["threshold"] if task["direction"] == "le" \
        else params[c] >= task["threshold"]
    if rng is not None and rng.random() < REPLAY_NOISE:
        ok = not ok
    return ok


def explain_boundary(task, rng):
    """Neighborhood generation plus boundary identification.

    For each step, scan the grid, replay, and keep the smallest edit that
    flips the outcome. Score a step by flip rate across repeated replays at
    its best edit, so single noisy replays do not win.
    """
    base = task["params"]
    best = None  # (score, edit_distance, step, flip_value)
    replays = 0
    for step in range(N_STEPS):
        candidates = sorted(GRID, key=lambda v: abs(v - base[step]))
        for value in candidates:
            if abs(value - base[step]) < 1e-9:
                continue
            edited = list(base)
            edited[step] = value
            # Cheap screen first, then verify a candidate flip with repeats.
            # Screening every candidate with repeats costs roughly 5x more
            # replays for the same localization in this pilot.
            if not outcome(task, edited, rng):
                replays += 1
                continue
            flips = 1 + sum(outcome(task, edited, rng) for _ in range(4))
            replays += 5
            if flips >= 4:  # reliable flip, smallest edit for this step
                score = flips / 5
                cand = (score, -abs(value - base[step]), step, value)
                if best is None or cand[:2] > best[:2]:
                    best = cand
                break
    if best is None:
        return None, None, replays
    return best[2], best[3], replays


def main():
    rng = random.Random(SEED)
    hits = {"boundary": 0, "random": 0, "last_step": 0, "most_extreme": 0}
    boundary_errors = []
    edit_distances = []
    replay_counts = []
    for _ in range(N_TASKS):
        task = make_task(rng)
        assert not outcome(task, task["params"])  # planted failure
        step, flip_value, replays = explain_boundary(task, rng)
        replay_counts.append(replays)
        if step == task["critical"]:
            hits["boundary"] += 1
            boundary_errors.append(abs(flip_value - task["threshold"]))
            edit_distances.append(abs(flip_value - task["params"][step]))
        if rng.randrange(N_STEPS) == task["critical"]:
            hits["random"] += 1
        if N_STEPS - 1 == task["critical"]:
            hits["last_step"] += 1
        extreme = max(range(N_STEPS), key=lambda i: abs(task["params"][i] - 0.5))
        if extreme == task["critical"]:
            hits["most_extreme"] += 1
    result = {
        "n_tasks": N_TASKS,
        "n_steps": N_STEPS,
        "replay_noise": REPLAY_NOISE,
        "localization_accuracy": {k: round(v / N_TASKS, 4) for k, v in hits.items()},
        "mean_boundary_error": round(statistics.mean(boundary_errors), 4),
        "mean_minimal_edit_distance": round(statistics.mean(edit_distances), 4),
        "mean_replays_per_explanation": round(statistics.mean(replay_counts), 1),
    }
    print(json.dumps(result, indent=2))
    with open("pilot_synthetic_results.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
