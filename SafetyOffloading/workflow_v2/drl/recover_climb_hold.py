#!/usr/bin/env python3
"""Recover a near-miss climb candidate by holding matched actions on a weak seed.

Starts from a candidate that already beats BC on some climb seeds but regresses
on one seed (e.g. Run46 B1: 22/28/16). Fine-tunes with:
  - CE toward matched (BC-tie) greedy actions on the weak-seed demos
  - CE toward the candidate's own greedy actions on keep-seed demos
so we try to restore the weak seed without wiping the gains.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_fresh_p4_ddqn import DuelingQ, load_state, write_model


def load_states_from_demos(paths: list[Path]) -> list[np.ndarray]:
    xs: list[np.ndarray] = []
    for path in paths:
        if not path.is_file():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            x = np.asarray(row["candidate_features"], np.float32)
            if x.ndim == 2 and len(x):
                xs.append(x)
    return xs


def greedy_actions(model: DuelingQ, xs: list[np.ndarray]) -> list[tuple[np.ndarray, int]]:
    out = []
    model.eval()
    with torch.no_grad():
        for x in xs:
            y = int(model(torch.tensor(x)).argmax().item())
            out.append((x, y))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, required=True, help="Near-miss candidate (e.g. B1 policy)")
    ap.add_argument("--hold-policy", type=Path, required=True, help="Matched/BC-tie policy for weak seed")
    ap.add_argument("--weak-demos", type=Path, nargs="+", required=True)
    ap.add_argument("--keep-demos", type=Path, nargs="*", default=[])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--hold-weight", type=float, default=2.0)
    ap.add_argument("--keep-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=46)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    init_doc = json.loads(args.init.read_text())
    dim = int(init_doc["input_dim"])
    model = DuelingQ(input_dim=dim)
    load_state(model, args.init, strict=True)
    hold = DuelingQ(input_dim=dim)
    load_state(hold, args.hold_policy, strict=True)
    hold.eval()

    weak_xs = load_states_from_demos(list(args.weak_demos))
    keep_xs = load_states_from_demos(list(args.keep_demos))
    if not weak_xs:
        raise RuntimeError("no weak-seed demo states")

    hold_data = greedy_actions(hold, weak_xs)
    # Preserve candidate decisions on keep seeds (1301/1303).
    keep_teacher = DuelingQ(input_dim=dim)
    load_state(keep_teacher, args.init, strict=True)
    keep_teacher.eval()
    keep_data = greedy_actions(keep_teacher, keep_xs) if keep_xs else []

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        hold_agree = 0
        keep_agree = 0
        order_h = rng.permutation(len(hold_data))
        for i in order_h:
            x, y = hold_data[int(i)]
            q = model(torch.tensor(x))
            loss = args.hold_weight * F.cross_entropy(q[None, :], torch.tensor([y]))
            if keep_data:
                j = int(rng.integers(0, len(keep_data)))
                xk, yk = keep_data[j]
                qk = model(torch.tensor(xk))
                loss = loss + args.keep_weight * F.cross_entropy(qk[None, :], torch.tensor([yk]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(float(loss.detach()))

        model.eval()
        with torch.no_grad():
            for x, y in hold_data[: min(256, len(hold_data))]:
                hold_agree += int(int(model(torch.tensor(x)).argmax()) == y)
            for x, y in keep_data[: min(256, len(keep_data))]:
                keep_agree += int(int(model(torch.tensor(x)).argmax()) == y)
        row = {
            "epoch": epoch,
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "hold_agree": hold_agree / max(1, min(256, len(hold_data))),
            "keep_agree": keep_agree / max(1, min(256, len(keep_data))) if keep_data else None,
            "n_hold": len(hold_data),
            "n_keep": len(keep_data),
        }
        history.append(row)
        print(json.dumps(row), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_model(args.output, model, "recover_climb_hold")
    args.report.write_text(json.dumps({"history": history, "init": str(args.init),
                                       "hold_policy": str(args.hold_policy)}, indent=2))
    print(json.dumps({"output": str(args.output), "report": str(args.report)}))


if __name__ == "__main__":
    main()
