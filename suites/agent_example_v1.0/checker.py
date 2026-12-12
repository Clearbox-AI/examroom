"""agent_example v1.0: episode checker (frozen with the suite, hash-covered).

This is the template for an `agent` suite's checker.  examroom calls
`score(item, episode)` once per episode, where

  episode = {"steps": [{"tool", "arguments", "result"}, ...],   # every call the model made
             "final": "<the model's last reply>",
             "stop":  "final" | "max_turns"}

and the item's `target` is a JSON spec written by the authoring script:

  calls    reference trajectory [{"tool", "arguments"}, ...]   (replayed by the
  final    reference answer                                     conformance test)
  require  calls the model must make: {"tool", "args" (must match exactly),
           "error_ok" (the call is expected to return an error)}
  facts    regexes the answer must match (case-insensitive)

Scoring:
  0  no final answer, or the answer states a number that neither the request nor
     any tool result contains (the model made it up)
  else 0.5 * share of required calls made + 0.5 * share of facts stated
     (facts alone when no call is required)
"""

from __future__ import annotations

import json
import re

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", ".")) for n in _NUMBER.findall(text)}


def unsupported_numbers(final: str, prompt: str, steps: list[dict]) -> list[float]:
    """Numbers in the answer that appear neither in the request nor in a tool result."""
    allowed = _numbers(prompt) | _numbers(json.dumps([s["result"] for s in steps]))
    return sorted(n for n in _numbers(final) if n not in allowed)


def _made(req: dict, step: dict) -> bool:
    return (step["tool"] == req["tool"] and step["arguments"] == req.get("args", step["arguments"])
            and ("error" not in step["result"] or req.get("error_ok", False)))


def score(item, episode: dict) -> dict:
    spec = json.loads(item.target)
    final, steps = episode["final"], episode["steps"]
    if episode["stop"] != "final" or not final.strip():
        return {"score": 0.0, "failed": [f"no final answer ({episode['stop']})"],
                "tiers": {"calls": 0.0, "facts": 0.0, "faithful": 0.0}}
    made_up = unsupported_numbers(final, item.prompt, steps)
    if made_up:
        return {"score": 0.0, "failed": [f"unsupported number {n:g}" for n in made_up],
                "tiers": {"calls": 0.0, "facts": 0.0, "faithful": 0.0}}
    missed_calls = [r for r in spec["require"] if not any(_made(r, s) for s in steps)]
    missed_facts = [f for f in spec["facts"] if not re.search(f, final, re.I)]
    calls = 1 - len(missed_calls) / len(spec["require"]) if spec["require"] else 1.0
    facts = 1 - len(missed_facts) / len(spec["facts"]) if spec["facts"] else 1.0
    total = 0.5 * calls + 0.5 * facts if spec["require"] else facts
    return {"score": round(total, 4),
            "failed": [f"missing call {r['tool']}({json.dumps(r.get('args', {}))})" for r in missed_calls]
                      + [f"missing fact /{f}/" for f in missed_facts],
            "tiers": {"calls": round(calls, 4), "facts": round(facts, 4), "faithful": 1.0}}
