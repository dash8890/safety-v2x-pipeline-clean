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


def decision_reward(
    decisions: list[dict],
    terminal: float,
    i: int,
    terminal_tu_beta: float = TERMINAL_TU_BETA,
    *,
    step_penalty: float = STEP_PENALTY,
) -> float:
    after = float(decisions[i + 1]["utility_before"]) if i + 1 < len(decisions) else terminal
    delta = after - float(decisions[i]["utility_before"])
    r = delta if delta > 0 or step_penalty <= 0 else delta - step_penalty
    # Last decision: add β * terminal_TU so episodic utility enters the return.
    if i + 1 >= len(decisions):
        r = r + float(terminal_tu_beta) * float(terminal)
    return r


def _as_mask(decision: dict, n_cand: int) -> np.ndarray:
    raw = decision.get("legal_action_mask")
    if raw is None:
        return np.ones(n_cand, dtype=bool)
    mask = np.asarray(raw, dtype=bool).reshape(-1)
    if mask.size != n_cand:
        out = np.ones(n_cand, dtype=bool)
        out[: min(n_cand, mask.size)] = mask[: min(n_cand, mask.size)]
        return out
    return mask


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


def build_transitions(
    source: Path,
    pbrs: bool,
    terminal_tu_beta: float = TERMINAL_TU_BETA,
    *,
    step_penalty: float = STEP_PENALTY,
    gamma: float = GAMMA,
    n_step: int = N_STEP,
) -> tuple[list[dict], list[str], dict]:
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
            for k in range(n_step):
                j = i + k
                if j >= len(decisions):
                    break
                reward += (gamma ** k) * decision_reward(
                    decisions, terminal, j, terminal_tu_beta, step_penalty=step_penalty)
                last = j
                if j + 1 == len(decisions):
                    break
            env_reward = float(reward)
            shaped_extra = 0.0
            if pbrs and phi is not None:
                # n-step telescoping potential: gamma^n Phi(s_{t+n}) - Phi(s_t)
                n_applied = last - i + 1
                next_idx = last + 1  # points into phi which has len = n_decisions+1
                shaped_extra = (gamma ** n_applied) * float(phi[next_idx]) - float(phi[i])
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
            cur_mask = _as_mask(current, features.shape[0])
            next_mask = (
                np.zeros(0, dtype=bool)
                if done
                else _as_mask(decisions[last + 1], next_features.shape[0])
            )
            row = {
                "cur": features,
                "cur_mask": cur_mask,
                "action": action,
                "next": next_features,
                "next_mask": next_mask,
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


def _rollout_id_from_path(path: Path) -> int | None:
    for part in path.parts:
        if part.startswith("rollout") and part[7:].isdigit():
            return int(part[7:])
    return None


def _summary_tu(trace_path: Path) -> float | None:
    summary = trace_path.parent / "summary.json"
    if not summary.is_file():
        return None
    try:
        return float(json.loads(summary.read_text(encoding="utf-8")).get("total_value"))
    except Exception:
        return None


def apply_pair_win_boost(
    replay: list[dict],
    *,
    win_dup: int,
    keep_loss_frac: float,
    rng: np.random.Generator,
) -> tuple[list[dict], dict]:
    """Reweight paired rollouts: odd=greedy, even=explore (tonight launcher).

    Winning explore traces (TU_explore > TU_greedy) are marked rare and duplicated.
    Losing explore traces are mostly dropped so TD is not dominated by bad deviations.
    Greedy champion traces are always kept.
    """
    tu_by_rollout: dict[int, float] = {}
    for row in replay:
        rid = _rollout_id_from_path(Path(str(row.get("source", ""))))
        if rid is None or rid in tu_by_rollout:
            continue
        tu = _summary_tu(Path(str(row["source"])))
        if tu is not None:
            tu_by_rollout[rid] = tu

    pair_du: dict[int, float] = {}
    for rid in sorted(tu_by_rollout):
        if rid % 2 == 0 and (rid - 1) in tu_by_rollout:
            pair_du[rid] = tu_by_rollout[rid] - tu_by_rollout[rid - 1]
            pair_du[rid - 1] = 0.0

    out: list[dict] = []
    stats = {
        "pairs": 0,
        "win_pairs": 0,
        "loss_pairs": 0,
        "tie_pairs": 0,
        "kept_win_transitions": 0,
        "kept_loss_transitions": 0,
        "dropped_loss_transitions": 0,
        "win_dup": int(win_dup),
        "keep_loss_frac": float(keep_loss_frac),
    }
    seen_pairs = set()
    for row in replay:
        rid = _rollout_id_from_path(Path(str(row.get("source", ""))))
        if rid is None:
            out.append(row)
            continue
        pair_id = (rid + 1) // 2
        if pair_id not in seen_pairs and rid % 2 == 0 and rid in pair_du:
            seen_pairs.add(pair_id)
            stats["pairs"] += 1
            du = pair_du[rid]
            if du > 0:
                stats["win_pairs"] += 1
            elif du < 0:
                stats["loss_pairs"] += 1
            else:
                stats["tie_pairs"] += 1

        if rid % 2 == 1:
            # greedy / reference
            row = dict(row)
            row["pair_du"] = 0.0
            row["pair_role"] = "greedy"
            out.append(row)
            continue

        du = float(pair_du.get(rid, 0.0))
        row = dict(row)
        row["pair_du"] = du
        row["pair_role"] = "explore"
        if du > 0:
            row["rare"] = True
            reps = max(1, int(win_dup))
            for _ in range(reps):
                out.append(row)
            stats["kept_win_transitions"] += reps
        elif du < 0:
            if rng.random() <= max(0.0, min(1.0, keep_loss_frac)):
                row["rare"] = False
                out.append(row)
                stats["kept_loss_transitions"] += 1
            else:
                stats["dropped_loss_transitions"] += 1
        else:
            out.append(row)
    return out, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pbrs", action="store_true", help="Add Ng potential-based shaping term")
    parser.add_argument("--terminal-tu-beta", type=float, default=TERMINAL_TU_BETA,
                        help="Add beta * terminal_TU on the last decision reward (CPI default 0.1)")
    parser.add_argument("--step-penalty", type=float, default=STEP_PENALTY)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--n-step", type=int, default=N_STEP)
    parser.add_argument("--tu-aligned", action="store_true",
                        help="Pure Delta-U reward: step_penalty=0, terminal_tu_beta=0")
    parser.add_argument("--pair-win-dup", type=int, default=0,
                        help="If >0, duplicate winning paired explore traces this many times")
    parser.add_argument("--pair-keep-loss-frac", type=float, default=1.0,
                        help="Fraction of losing paired explore transitions to retain")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    beta = float(args.terminal_tu_beta)
    step_penalty = float(args.step_penalty)
    gamma = float(args.gamma)
    n_step = int(args.n_step)
    if args.tu_aligned:
        beta = 0.0
        step_penalty = 0.0
    replay: list[dict] = []
    manifests: list[str] = []
    all_stats: list[dict] = []
    for source in args.source:
        part, man, stats = build_transitions(
            source, args.pbrs, terminal_tu_beta=beta,
            step_penalty=step_penalty, gamma=gamma, n_step=n_step)
        replay.extend(part)
        manifests.extend(man)
        all_stats.append({"source": str(source), **stats})
    pair_stats = None
    if int(args.pair_win_dup) > 0 or float(args.pair_keep_loss_frac) < 1.0 - 1e-12:
        rng = np.random.default_rng(int(args.seed))
        replay, pair_stats = apply_pair_win_boost(
            replay,
            win_dup=max(1, int(args.pair_win_dup)) if int(args.pair_win_dup) > 0 else 1,
            keep_loss_frac=float(args.pair_keep_loss_frac),
            rng=rng,
        )
        if int(args.pair_win_dup) <= 0:
            # keep_loss only: avoid unintended duplication
            pass
    if not replay:
        raise RuntimeError("no executable P4 exploration decisions found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, transitions=np.asarray(replay, dtype=object))
    env_r = np.asarray([float(x["env_reward"]) for x in replay])
    tot_r = np.asarray([float(x["reward"]) for x in replay])
    shaped = np.asarray([float(x["shaped_extra"]) for x in replay])
    summary = {
        "n_step": n_step,
        "gamma": gamma,
        "pbrs": bool(args.pbrs),
        "terminal_tu_beta": beta,
        "step_penalty": step_penalty,
        "tu_aligned": bool(args.tu_aligned),
        "pair_win_dup": int(args.pair_win_dup),
        "pair_keep_loss_frac": float(args.pair_keep_loss_frac),
        "pair_stats": pair_stats,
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
                      "pair_stats": pair_stats,
                      "rewards_identical_to_env": summary["rewards_identical_to_env"],
                      "mean_abs_shaped_extra": summary["mean_abs_shaped_extra"]},
                     indent=2))


if __name__ == "__main__":
    main()
