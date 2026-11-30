#!/usr/bin/env python3
"""Finite CE warmup on oracle-winner demos (optional). Hard-off after --epochs.

Expects demos JSONL/JSON list with candidate_features + action_index (1-based),
optionally filtered to episodes where TU_oracle > TU_BC. If --demos missing/empty,
copies init to output unchanged.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from train_fresh_p4_ddqn import DuelingQ, INPUT_DIM, load_state, write_model


def load_rows(path: Path):
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "demos" in raw:
        raw = raw["demos"]
    rows = []
    for row in raw:
        x = np.asarray(row["candidate_features"], np.float32)
        y = int(row["action_index"]) - 1
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] < INPUT_DIM:
            x = np.pad(x, ((0, 0), (0, INPUT_DIM - x.shape[1])))
        elif x.shape[1] > INPUT_DIM:
            x = x[:, :INPUT_DIM]
        if 0 <= y < len(x):
            rows.append((x, y))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--demos", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model = DuelingQ(input_dim=INPUT_DIM)
    load_state(model, args.init)
    demos = load_rows(args.demos) if args.demos else []
    if not demos:
        write_model(args.output, model, "cpi_warmup_skipped_no_demos")
        print(json.dumps({"warmup": "skipped", "output": str(args.output)}))
        return
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        loss_sum = 0.0
        model.train()
        order = rng.permutation(len(demos))
        for i in order:
            x, y = demos[int(i)]
            q = model(torch.tensor(x))
            loss = F.cross_entropy(q[None, :], torch.tensor([y]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += float(loss.detach())
        print(json.dumps({"epoch": ep + 1, "mean_ce": loss_sum / len(demos)}), flush=True)
    write_model(args.output, model, "cpi_oracle_ce_warmup")
    print(json.dumps({"warmup": "done", "n_demos": len(demos), "output": str(args.output)}))


if __name__ == "__main__":
    main()
