#!/usr/bin/env python3
"""Cross-checkpoint greedy action agreement on fixed demo states.

Both checkpoints must be dueling_ddqn exports. Legacy BC (`net.*`) only
initialises the encoder under load_state, so BC-vs-anything agreement is
meaningless and is rejected here.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch

from train_fresh_p4_ddqn import DuelingQ, load_state

ROOT = Path(__file__).resolve().parent
DEMO_V6 = ROOT.parent / "outputs" / "p3_bc_dataset_v6"
DEMO_V5 = ROOT.parent / "outputs" / "p3_bc_dataset_v5"


def load_states(limit: int = 256) -> list[torch.Tensor]:
    demos = []
    for base in (DEMO_V6, DEMO_V5):
        if not base.is_dir():
            continue
        for path in base.glob("**/fresh_demos.json"):
            for row in json.loads(path.read_text()):
                x = np.asarray(row["candidate_features"], np.float32)
                if x.ndim == 1:
                    x = x[None, :]
                demos.append(torch.tensor(x))
                if len(demos) >= limit:
                    return demos
    if not demos:
        raise SystemExit("no demo states found for agreement probe")
    return demos


def require_dueling(path: Path) -> None:
    doc = json.loads(path.read_text())
    if doc.get("architecture") != "dueling_ddqn":
        raise SystemExit(f"not dueling_ddqn: {path} arch={doc.get('architecture')}")


def greedy_actions(path: Path, states: list[torch.Tensor]) -> np.ndarray:
    require_dueling(path)
    q = DuelingQ()
    load_state(q, path)
    q.eval()
    acts = []
    with torch.no_grad():
        for x in states:
            acts.append(int(q(x).argmax()))
    return np.asarray(acts, dtype=np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--output", type=Path, default=None)
    a = p.parse_args()
    states = load_states(a.limit)
    b = greedy_actions(a.before, states)
    c = greedy_actions(a.after, states)
    agreement = float(np.mean(b == c))
    out = {
        "before": str(a.before),
        "after": str(a.after),
        "n_states": len(states),
        "action_agreement": agreement,
        "n_changed": int(np.count_nonzero(b != c)),
    }
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
