#!/usr/bin/env python3
"""Distill legacy Scorer BC (19/29) into dueling architecture.

The online recipe started from a dueling BC that only scored ~17/28/16.
Valid BC is the legacy fresh_candidate_bc.json. This script makes the
dueling warm-start imitate that teacher on the BC demo states.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_fresh_candidate_bc import Scorer
from train_fresh_p4_ddqn import DuelingQ, write_model

ROOT = Path(__file__).resolve().parent
WF = ROOT.parent
TEACHER = ROOT / "outputs" / "fresh_candidate_bc.json"
DATA = WF / "outputs" / "p3_bc_dataset_v6"
OUT_JSON = ROOT / "outputs" / "fresh_candidate_bc_dueling_matched.json"
OUT_PT = ROOT / "outputs" / "fresh_candidate_bc_dueling_matched.pt"
OUT_REPORT = ROOT / "outputs" / "fresh_candidate_bc_dueling_matched_report.json"


def load_teacher() -> Scorer:
    payload = json.loads(TEACHER.read_text(encoding="utf-8"))
    m = Scorer()
    sd = {k: torch.tensor(v) for k, v in payload["state_dict"].items()}
    m.load_state_dict(sd)
    m.eval()
    return m


def load_states():
    rows = []
    for path in DATA.glob("**/fresh_demos.json"):
        demos = json.loads(path.read_text(encoding="utf-8"))
        for row in demos:
            x = np.asarray(row["candidate_features"], np.float32)
            y = int(row["action_index"]) - 1
            if x.ndim == 2 and len(x) > 0:
                rows.append((x, y))
    if not rows:
        raise SystemExit(f"no demos under {DATA}")
    return rows


def teacher_action(teacher: Scorer, x: np.ndarray) -> int:
    with torch.no_grad():
        return int(teacher(torch.tensor(x)).argmax().item())


def main():
    torch.manual_seed(19)
    np.random.seed(19)
    teacher = load_teacher()
    states = load_states()

    # Build distillation targets = legacy BC greedy actions
    data = []
    teacher_vs_demo = 0
    for x, y_demo in states:
        y_t = teacher_action(teacher, x)
        teacher_vs_demo += int(y_t == y_demo)
        data.append((x, y_t, y_demo))

    student = DuelingQ()
    opt = torch.optim.Adam(student.parameters(), lr=3e-4)
    history = []
    for epoch in range(150):
        np.random.shuffle(data)
        losses = []
        match_teacher = 0
        match_demo = 0
        student.train()
        for x, y_t, y_demo in data:
            q = student(torch.tensor(x))
            # Primary: imitate legacy BC. Light aux: stay near demo labels.
            loss = F.cross_entropy(q[None, :], torch.tensor([y_t]))
            loss = loss + 0.25 * F.cross_entropy(q[None, :], torch.tensor([y_demo]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
            pred = int(q.argmax().item())
            match_teacher += int(pred == y_t)
            match_demo += int(pred == y_demo)
        row = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "agree_teacher": match_teacher / len(data),
            "agree_demo": match_demo / len(data),
        }
        history.append(row)
        if epoch in (0, 24, 49, 99, 149) or row["agree_teacher"] >= 0.995:
            print(json.dumps(row), flush=True)
        if row["agree_teacher"] >= 0.995 and epoch >= 40:
            break

    write_model(OUT_JSON, student, "dueling_distilled_from_legacy_bc")
    torch.save(student.state_dict(), OUT_PT)
    # Final agreement check
    student.eval()
    agree = 0
    with torch.no_grad():
        for x, y_t, _ in data:
            agree += int(int(student(torch.tensor(x)).argmax().item()) == y_t)
    report = {
        "teacher": str(TEACHER),
        "data": str(DATA),
        "n_states": len(data),
        "teacher_vs_demo_agree": teacher_vs_demo / len(data),
        "final_student_vs_teacher": agree / len(data),
        "output": str(OUT_JSON),
        "epochs_ran": len(history),
        "history": history,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_states", "teacher_vs_demo_agree", "final_student_vs_teacher", "output", "epochs_ran")}))


if __name__ == "__main__":
    main()
