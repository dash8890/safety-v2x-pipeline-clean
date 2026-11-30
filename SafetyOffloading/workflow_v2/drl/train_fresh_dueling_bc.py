#!/usr/bin/env python3
"""Train a true dueling-DDQN-shaped BC checkpoint from fresh demos.

This solves the architecture mismatch where online training was "initializing
from BC" but only loading the legacy scorer's encoder into the dueling model,
leaving value/advantage heads random.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_fresh_p4_ddqn import DuelingQ, write_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

_data = os.environ.get("FRESH_BC_DATA", "").strip()
DATA = Path(_data) if _data else (ROOT.parent / "outputs" / "p3_bc_dataset_v6")
if not DATA.exists():
    legacy = ROOT.parent / "outputs" / "p3_bc_dataset_v5"
    DATA = legacy if legacy.exists() else DATA

JSON_OUT = OUT / "fresh_candidate_bc_dueling.json"
PT_OUT = OUT / "fresh_candidate_bc_dueling.pt"
REPORT_OUT = OUT / "fresh_candidate_bc_dueling_report.json"


def load_rows():
    rows = []
    for path in DATA.glob("**/fresh_demos.json"):
        demos = json.loads(path.read_text(encoding="utf-8"))
        for row in demos:
            x = np.asarray(row["candidate_features"], np.float32)
            y = int(row["action_index"]) - 1
            kind = str(row.get("kind", ""))
            if x.ndim == 2 and 0 <= y < len(x):
                rows.append((x, y, kind))
    if not rows:
        raise RuntimeError(f"no complete fresh demos under {DATA}")
    return rows


def accuracy(model: DuelingQ, data):
    correct = 0
    by_kind = {}
    model.eval()
    with torch.no_grad():
        for x, y, kind in data:
            pred = int(model(torch.tensor(x)).argmax().item())
            ok = int(pred == y)
            correct += ok
            row = by_kind.setdefault(kind, [0, 0])
            row[0] += ok
            row[1] += 1
    return correct / len(data), {k: v[0] / v[1] for k, v in sorted(by_kind.items())}


def main():
    print(f"DATA={DATA}", flush=True)
    torch.manual_seed(17)
    np.random.seed(17)
    data = load_rows()
    model = DuelingQ()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)

    history = []
    for epoch in range(120):
        np.random.shuffle(data)
        losses = []
        correct = 0
        model.train()
        for x, y, _kind in data:
            q = model(torch.tensor(x))
            loss = F.cross_entropy(q[None, :], torch.tensor([y]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
            correct += int(q.argmax().item() == y)
        train_acc = correct / len(data)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "train_accuracy": train_acc})
        if epoch in (0, 19, 39, 79, 119):
            print(f"epoch={epoch+1} loss={np.mean(losses):.4f} acc={train_acc:.3f}", flush=True)

    torch.save(model.state_dict(), PT_OUT)
    write_model(JSON_OUT, model, "fresh_dueling_bc")
    final_acc, kind_acc = accuracy(model, data)
    report = {
        "examples": len(data),
        "data": str(DATA),
        "json_out": str(JSON_OUT),
        "pt_out": str(PT_OUT),
        "train_accuracy": final_acc,
        "accuracy_by_kind": kind_acc,
        "history": history,
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"examples": len(data), "train_accuracy": final_acc, "json_out": str(JSON_OUT)}))


if __name__ == "__main__":
    main()
