#!/usr/bin/env python3
"""Build n-step, coverage-labelled replay from fresh physical WiLab traces.

Optional potential-based reward shaping (Ng et al. 1999):
  F = gamma^n * Phi(s_{t+n}) - Phi(s_t)
added to the existing n-step env return. Phi uses stage progress, slack, and
remote COMMIT_ACK counts reconstructed from events.csv + decision features.
"""
from __future__ import annotations
import json
import argparse
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path(__file__).resolve().parent / "outputs" / "fresh_p4_replay.npz"
GAMMA = 0.99
N_STEP = 3
# Penalise zero-progress decisions so Q(RRC with no utility gain) converges to
# a negative value instead of inflating toward the BC-bootstrapped positive.
STEP_PENALTY = 0.05
# Terminal bonus so TD targets align with episodic TU (CPI plan). β documented in manifest.
TERMINAL_TU_BETA = 0.1
W_STAGE = 1.0
W_SLACK = 0.25
W_REMOTE = 0.5


def decision_reward(decisions: list[dict], terminal: float, i: int, terminal_tu_beta: float = TERMINAL_TU_BETA) -> float:
    after = float(decisions[i + 1]["utility_before"]) if i + 1 < len(decisions) else terminal
    delta = after - float(decisions[i]["utility_before"])
    r = delta if delta > 0 else delta - STEP_PENALTY
    # Last decision: add β * terminal_TU so episodic utility enters the return.
    if i + 1 >= len(decisions):
        r = r + float(terminal_tu_beta) * float(terminal)
    return r


def _load_events(trace_path: Path) -> list[dict]:
    events_path = trace_path.parent / "events.csv"
    if not events_path.is_file():
        return []
    with events_path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _phi_series(decisions: list[dict], events: list[dict], n_workflows: int) -> np.ndarray:
    """Phi(s_t) aligned with each decision index; includes a terminal Phi at end+1."""
    n = len(decisions)
    stages_total = max(n_workflows * 4, 1)
    stage_done_t = [float(e["t_s"]) for e in events if e.get("type") == "STAGE_DONE"]
    remote_ack_t = [float(e["t_s"]) for e in events if e.get("type") == "COMMIT_ACK"]
    # Decision times plus episode end (for Phi after last transition).
    times = [float(d["t_s"]) for d in decisions]
    if times:
        end_t = max(times[-1], max((float(e["t_s"]) for e in events), default=times[-1]))
    else:
        end_t = 0.0
    eval_times = times + [end_t]
    phi = np.zeros(len(eval_times), dtype=np.float64)
    for i, t in enumerate(eval_times):
        n_done = sum(1 for x in stage_done_t if x <= t + 1e-12)
        n_ack = sum(1 for x in remote_ack_t if x <= t + 1e-12)
        if i < n:
            feats = np.asarray(decisions[i]["candidate_features"], np.float32)
            slack = float(np.mean(feats[:, 7])) if feats.ndim == 2 and feats.shape[1] > 7 else 0.0
        else:
            slack = 0.0
        slack = max(-1.0, min(2.0, slack))
        phi[i] = (
            W_STAGE * (n_done / stages_total)
            + W_SLACK * slack
            + W_REMOTE * (n_ack / max(n_workflows, 1))
        )
    return phi


def build_transitions(source: Path, pbrs: bool, terminal_tu_beta: float = TERMINAL_TU_BETA) -> tuple[list[dict], list[str], dict]:
    replay: list[dict] = []
    manifests: list[str] = []
    phi_stats = {"n_traces": 0, "phi_delta_abs_mean": 0.0, "shaped_diff_abs_mean": 0.0}
    abs_phi = []
    abs_diff = []
    for path in sorted(source.glob("**/fresh_trace.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        decisions = [d for d in raw["decisions"] if d.get("kind") != "STOP_PLAN"]
        if not decisions:
            continue
        terminal = float(raw["terminal_utility"])
        n_workflows = int(raw.get("n_workflows") or 30)
        events = _load_events(path)
        phi = _phi_series(decisions, events, n_workflows) if pbrs else None
        if pbrs and (events or True):
            phi_stats["n_traces"] += 1
        manifests.append(str(path))
        for i, current in enumerate(decisions):
            reward = 0.0
            last = i
            for k in range(N_STEP):
                j = i + k
                if j >= len(decisions):
                    break
                reward += (GAMMA ** k) * decision_reward(decisions, terminal, j, terminal_tu_beta)
                last = j
                if j + 1 == len(decisions):
                    break
            env_reward = float(reward)
            shaped_extra = 0.0
            if pbrs and phi is not None:
                # n-step telescoping potential: gamma^n Phi(s_{t+n}) - Phi(s_t)
                n_applied = last - i + 1
                next_idx = last + 1  # points into phi which has len = n_decisions+1
                shaped_extra = (GAMMA ** n_applied) * float(phi[next_idx]) - float(phi[i])
                reward = env_reward + shaped_extra
                abs_phi.append(abs(shaped_extra))
                abs_diff.append(abs(shaped_extra))
            done = last + 1 == len(decisions)
            next_features = (
                np.zeros((0, len(current["candidate_features"][0])), np.float32)
                if done
                else np.asarray(decisions[last + 1]["candidate_features"], np.float32)
            )
            features = np.asarray(current["candidate_features"], np.float32)
            action = int(current["action_index"]) - 1
            kind = str(current.get("kind", ""))
            rare = bool(reward > 0 or kind in {"RELEASE_EDGE", "REJECT_WORKFLOW"})
            row = {
                "cur": features,
                "action": action,
                "next": next_features,
                "reward": float(reward),
                "done": bool(done),
                "kind": kind,
                "coverage_bin": int(current.get("coverage_bin", 0)),
                "rare": rare,
                "source": str(path),
                "env_reward": env_reward,
                "shaped_extra": float(shaped_extra),
            }
            replay.append(row)
    if abs_phi:
        phi_stats["phi_delta_abs_mean"] = float(np.mean(abs_phi))
        phi_stats["shaped_diff_abs_mean"] = float(np.mean(abs_diff))
    return replay, manifests, phi_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pbrs", action="store_true", help="Add Ng potential-based shaping term")
    parser.add_argument("--terminal-tu-beta", type=float, default=TERMINAL_TU_BETA,
                        help="Add beta * terminal_TU on the last decision reward (CPI default 0.1)")
    args = parser.parse_args()
    beta = float(args.terminal_tu_beta)
    replay: list[dict] = []
    manifests: list[str] = []
    all_stats: list[dict] = []
    for source in args.source:
        part, man, stats = build_transitions(source, args.pbrs, terminal_tu_beta=beta)
        replay.extend(part)
        manifests.extend(man)
        all_stats.append({"source": str(source), **stats})
    if not replay:
        raise RuntimeError("no executable P4 exploration decisions found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, transitions=np.asarray(replay, dtype=object))
    env_r = np.asarray([float(x["env_reward"]) for x in replay])
    tot_r = np.asarray([float(x["reward"]) for x in replay])
    shaped = np.asarray([float(x["shaped_extra"]) for x in replay])
    summary = {
        "n_step": N_STEP,
        "gamma": GAMMA,
        "pbrs": bool(args.pbrs),
        "terminal_tu_beta": beta,
        "traces": manifests,
        "transitions": len(replay),
        "mean_env_reward": float(env_r.mean()),
        "mean_total_reward": float(tot_r.mean()),
        "mean_abs_shaped_extra": float(np.mean(np.abs(shaped))),
        "frac_shaped_nonzero": float(np.mean(np.abs(shaped) > 1e-12)),
        "rewards_identical_to_env": bool(np.allclose(env_r, tot_r)),
        "source_stats": all_stats,
        "phi_weights": {"stage": W_STAGE, "slack": W_SLACK, "remote": W_REMOTE},
    }
    manifest = args.output.with_suffix(".manifest.json")
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"transitions": len(replay), "output": str(args.output),
                      "manifest": str(manifest), "pbrs": args.pbrs,
                      "rewards_identical_to_env": summary["rewards_identical_to_env"],
                      "mean_abs_shaped_extra": summary["mean_abs_shaped_extra"]},
                     indent=2))


if __name__ == "__main__":
    main()
