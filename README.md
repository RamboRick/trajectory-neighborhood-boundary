# Where the Trajectory Flips: Neighborhood Boundary Explanations for LLM Agent Failures

Code and paper source for trajectory neighborhood boundary explanations of
LLM agent failures, by Fanghao Song and Chang Liu (Ohio University).

## Summary

When an LLM agent fails a task, people usually ask a judge model which step
went wrong. That answer is a guess, and it is hard to verify. This project
takes a different route. Given a failed trajectory, it builds a neighborhood
of nearby trajectories by editing one step at a time, replays each edit in
the environment, and reports the smallest edit that flips the failure to
success. That step, that argument, and that flip point are the explanation.
Anyone can check the claim with one replay.

## Method

The framework has four modules, and each one can be swapped out:

1. **Candidate generator.** Collects replacement values from four sources
   that an auditor can actually access: earlier observations, the user
   instruction, schema priors, and read only lookups keyed by identifiers
   already in the trace. No LLM proposes repairs, and no oracle is used.
2. **Edit scheduler.** Builds single step edits (replace one argument value,
   or delete one step) and tries them round robin across argument slots, so
   one argument cannot eat the whole replay budget.
3. **Replay engine.** Runs each edited trajectory through an environment
   adapter and records whether the outcome flips.
4. **Boundary identifier.** Picks the smallest flipping edit and returns an
   explanation packet: the boundary step, the edited argument, the original
   and replacement values, the number of replays used, and a plain summary.

The input is a failed structured trajectory plus the user instruction and an
adapter with a `replay(actions)` method. An optional `lookup(identifier)`
method lets the candidate generator pull in related records. The middle of
the pipeline is fully automatic and needs no LLM calls. The method needs
structured tool calls, a resettable environment, and an outcome that can be
checked automatically.

## Quickstart

The `tnb` package is the framework API. This toy example succeeds only when
the address zip code is 17602, and the failed trajectory used 17601:

```python
from tnb import Explainer, Step


class ToyEnv:
    """Succeeds only when the address zip is 17602."""
    def replay(self, actions):
        return any(a[0] == "modify_address" and a[1].get("zip") == "17602"
                   for a in actions)


failed = [
    Step("find_user", {"user_id": "u1"}, {"name": "Gab", "zip": "17602"}),
    Step("modify_address", {"user_id": "u1", "zip": "17601"}, {"ok": True}),
]
packet = Explainer(ToyEnv()).explain(failed, "change my zip to 17602")
print(packet.summary())
```

Run it with:

```bash
python3 examples/quickstart.py
```

It prints which step sits on the boundary, the replacement value that flips
the outcome, and how many replays the search used. To explain failures from
your own agent, replace `ToyEnv` with an adapter for your environment. The
adapter needs one method, `replay(actions)`, where `actions` is a list of
`(tool_name, arguments)` pairs, returning `True` when the task succeeds.

## Results

On 57 injected failures covering every eligible retail and airline task in
the public tau-bench family (tau2-bench), the method localizes the faulty
step with **79% accuracy**, which is **2.7 times the random baseline**, at a
cost of about **159 replays per failure**. Eligibility means gold
trajectories of 2 to 8 steps, no initial state, and at least one tool that
changes the database, which leaves 46 retail tasks and 11 airline tasks, with
one injected failure per task. A failure is injected by corrupting one
argument of a mutating step with a plausible wrong value, and success means
the final database state matches the gold state.

Two honest limits show up in the experiments. First, when the correct value
never enters the candidate pool, or sits past the edit budget, the search
misses. Second, omission failures, where the agent never made the needed
call, need insertion edits. Insertion works for some retail return tasks but
is a harder combinatorial problem, and the paper reports it as such.

## Repository layout

- `tnb/` the framework package (`Explainer`, `Step`, `Edit`,
  `CandidateGenerator`, `EditScheduler`, `ReplayEngine`,
  `ExplanationPacket`)
- `examples/quickstart.py` the toy example above
- `experiments/` pilot scripts and result files
  - `pilot_synthetic.py` synthetic sanity check, not a paper result
  - `pilot_tau2.py` injected failure localization on tau2-bench
  - `pilot_local_agent.py` and `explain_local_agent.py` natural failures
    from a small local model
  - `pilot_insertion.py` insertion edits for omission failures
  - `agent_harness.py` solo agent runner used to collect trajectories
- `paper/` LaTeX source (`main.tex`, `references.bib`)

## Reproducing the experiments

The tau2-bench experiments need a local checkout of tau2-bench under
`vendor/tau2-bench` (not included in this repository) and its Python
dependencies. With that in place:

```bash
PYTHONPATH=vendor/tau2-bench/src MAX_TASKS_PER_DOMAIN=200 \
  python3 experiments/pilot_tau2.py
```

`MAX_TASKS_PER_DOMAIN=200` runs every eligible task and reproduces the
57 failure headline result. Smaller values run a subset. Result files land
next to the scripts as JSON. The local model experiments use a small
quantized Qwen2.5 model file under `models/` (not included) through
llama-cpp-python, on CPU.

## Citation

If you use this code, please cite the paper. Citation details will be added
here once the venue is final:

```bibtex
@misc{song2026trajectoryflips,
  author = {Song, Fanghao and Liu, Chang},
  title  = {Where the Trajectory Flips: Neighborhood Boundary
            Explanations for {LLM} Agent Failures},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

## License

MIT. See [LICENSE](LICENSE).
