#!/usr/bin/env python3
"""Fine-tune a held dueling policy on high-TU demos (no online TD).

Starts from a held checkpoint, imitates decisions from rollouts/evals that
already scored well, and stays close to the held policy via an anchor CE term.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_fresh_p4_ddqn import DuelingQ, load_state, write_model

ROOT = Path(__file__).resolve().parent
WF = ROOT.parent


def load_demo_file(path: Path):
    rows = []
    demos = json.loads(path.read_text(encoding="utf-8"))
    for row in demos:
        x = np.asarray(row["candidate_features"], np.float32)
        y = int(row["action_index"]) - 1
        kind = str(row.get("kind", ""))
        if x.ndim == 2 and 0 <= y < len(x):
            rows.append((x, y, kind, str(path)))
    return rows


def collect_high_tu_rows(run_roots: list[Path], min_tu: float):
    rows = []
    seen = set()
    for run_root in run_roots:
        if not run_root.exists():
            continue
        for summary in run_root.glob("**/workflow_v2/summary.json"):
            try:
                meta = json.loads(summary.read_text(encoding="utf-8"))
                tu = float(meta.get("total_value", 0.0))
            except Exception:
                continue
            if tu < min_tu:
                continue
            demo = summary.parent / "fresh_demos.json"
            if not demo.is_file():
                continue
            key = str(demo.resolve())
            if key in seen:
                continue
            seen.add(key)
            rows.extend(load_demo_file(demo))
    return rows


def collect_bc_rows(bc_root: Path, limit: int | None = None):
    rows = []
    for path in sorted(bc_root.glob("**/fresh_demos.json")):
        rows.extend(load_demo_file(path))
        if limit is not None and len(rows) >= limit:
            return rows[:limit]
    return rows


def agreement(model: DuelingQ, anchor: DuelingQ, data, n: int = 256) -> float:
    if not data:
        return 1.0
    idx = np.linspace(0, len(data) - 1, num=min(n, len(data)), dtype=int)
    same = 0
    model.eval()
    anchor.eval()
    with torch.no_grad():
        for i in idx:
            x = torch.tensor(data[i][0])
            same += int(model(x).argmax().item() == anchor(x).argmax().item())
    return same / len(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--min-tu", type=float, default=20.0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--anchor-weight", type=float, default=2.0)
    ap.add_argument("--bc-mix", type=int, default=2000, help="Max original BC demos mixed in")
    ap.add_argument("--data-root", action="append", default=[], help="Only use demos under these run roots")
    ap.add_argument("--seed", type=int, default=39)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.data_root:
        run_roots = [Path(p) for p in args.data_root]
    else:
        run_roots = [
            WF / "outputs" / "p4_corrected_run39",
            WF / "outputs" / "p4_corrected_run34",
            WF / "outputs" / "p4_corrected_run38",
        ]
    high = collect_high_tu_rows(run_roots, args.min_tu)
    bc = []
    if args.bc_mix > 0:
        bc_root = WF / "outputs" / "p3_bc_dataset_v6"
        bc = collect_bc_rows(bc_root, limit=args.bc_mix) if bc_root.exists() else []
    data = high + bc
    if not data:
        raise SystemExit("no demos found for fine-tune")

    model = DuelingQ()
    load_state(model, args.init)
    anchor = DuelingQ()
    load_state(anchor, args.init)
    anchor.eval()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(args.epochs):
        np.random.shuffle(data)
        losses = []
        correct = 0
        model.train()
        for x, y, _kind, _src in data:
            xt = torch.tensor(x)
            q = model(xt)
            loss = F.cross_entropy(q[None, :], torch.tensor([y]))
            if args.anchor_weight > 0:
                with torch.no_grad():
                    ay = torch.tensor([int(anchor(xt).argmax().item())])
                loss = loss + args.anchor_weight * F.cross_entropy(q[None, :], ay)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
            correct += int(q.argmax().item() == y)
        agr = agreement(model, anchor, data)
        row = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "train_accuracy": correct / len(data),
            "anchor_agreement": agr,
        }
        history.append(row)
        print(json.dumps(row), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_model(args.output, model, "dueling_held_finetune")
    # Keep a copy next to report for convenience.
    shutil.copy2(args.output, args.report.with_suffix(".policy.json"))
    report = {
        "init": str(args.init),
        "output": str(args.output),
        "n_high_tu": len(high),
        "n_bc_mix": len(bc),
        "n_total": len(data),
        "min_tu": args.min_tu,
        "epochs": args.epochs,
        "lr": args.lr,
        "anchor_weight": args.anchor_weight,
        "final_anchor_agreement": history[-1]["anchor_agreement"] if history else None,
        "history": history,
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(args.output), **{k: report[k] for k in ("n_high_tu", "n_bc_mix", "final_anchor_agreement")}}))


if __name__ == "__main__":
    main()
