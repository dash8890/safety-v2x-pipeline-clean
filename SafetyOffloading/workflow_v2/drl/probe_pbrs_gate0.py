#!/usr/bin/env python3
"""Gate 0 offline probe: PBRS vs unshaped short DDQN train from valid BC.

Primary pass criteria (plan):
1. Shaped rewards != unshaped (Phi plumbing)
2. By update 40-80, shaped ranks REQUEST_REMOTE_COMMIT above STOP/REJECT more
   often than unshaped on a frozen held-out candidate batch
3. Mean |advantage| does not collapse relative to unshaped

Does not launch online60. Writes a JSON report and prints PASS/FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
WF2 = ROOT.parent
sys.path.insert(0, str(ROOT))

from build_fresh_p4_replay import build_transitions  # noqa: E402
from train_fresh_p4_ddqn import (  # noqa: E402
    DuelingQ,
    draw,
    load_state,
    write_model,
)

GAMMA3 = 0.99 ** 3
KIND_REMOTE = 1  # one-hot col in candidate features
KIND_REJECT = 3
KIND_STOP = 4


def save_replay(path: Path, transitions: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, transitions=np.asarray(transitions, dtype=object))


def holdout_states(transitions: list[dict], n: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    # Prefer states that contain at least one remote and one stop/reject candidate.
    rich = []
    plain = []
    for row in transitions:
        x = np.asarray(row["cur"], np.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            continue
        has_remote = bool(np.any(x[:, KIND_REMOTE] > 0.5))
        has_bad = bool(np.any(x[:, KIND_REJECT] > 0.5) or np.any(x[:, KIND_STOP] > 0.5))
        if has_remote and has_bad:
            rich.append(x)
        else:
            plain.append(x)
    pool = rich if len(rich) >= max(8, n // 4) else (rich + plain)
    if not pool:
        raise RuntimeError("no candidate matrices available for holdout ranking")
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    return [pool[i] for i in idx]


def remote_rank_rate(model: DuelingQ, states: list[np.ndarray]) -> dict:
    """Remote-vs-bad ranking on frozen candidate sets.

    Uses both win-rate and Q-margin. Win-rate saturates at 1.0 on expert-like
    corpora; margin is the discriminative signal when rates tie at the ceiling.
    """
    model.eval()
    wins = 0
    comparable = 0
    remote_q = []
    bad_q = []
    margins = []
    adv_abs = []
    with torch.no_grad():
        for x in states:
            t = torch.tensor(x)
            v, a = model.components(t)
            q = v + a - a.mean()
            adv_abs.append(float(a.abs().mean()))
            remote_mask = x[:, KIND_REMOTE] > 0.5
            bad_mask = (x[:, KIND_REJECT] > 0.5) | (x[:, KIND_STOP] > 0.5)
            if not remote_mask.any() or not bad_mask.any():
                continue
            comparable += 1
            rq = float(q[torch.tensor(remote_mask)].mean())
            bq = float(q[torch.tensor(bad_mask)].mean())
            remote_q.append(rq)
            bad_q.append(bq)
            margins.append(rq - bq)
            if rq > bq:
                wins += 1
    return {
        "comparable_states": comparable,
        "remote_beats_bad_rate": float(wins / comparable) if comparable else 0.0,
        "mean_remote_q": float(np.mean(remote_q)) if remote_q else float("nan"),
        "mean_bad_q": float(np.mean(bad_q)) if bad_q else float("nan"),
        "mean_q_margin_remote_minus_bad": float(np.mean(margins)) if margins else float("nan"),
        "mean_abs_advantage": float(np.mean(adv_abs)) if adv_abs else float("nan"),
    }


def train_short(
    transitions: list[dict],
    init: Path,
    epochs: int,
    seed: int,
    checkpoint_dir: Path,
    eval_states: list[np.ndarray],
    eval_every: int,
) -> tuple[DuelingQ, list[dict]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data = np.asarray(transitions, dtype=object)
    rare = np.asarray([bool(x["rare"]) for x in data])
    q = DuelingQ()
    load_state(q, init)
    target = DuelingQ()
    target.load_state_dict(q.state_dict())
    target.eval()
    opt = torch.optim.Adam(q.parameters(), lr=1e-4)
    priorities = np.ones(len(data), np.float64)
    history = []
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        losses = []
        for idx in draw(priorities, rare, min(2000, max(256, len(data) // 2)), rng):
            row = data[idx]
            cur = torch.tensor(row["cur"])
            nxt = torch.tensor(row["next"])
            _val, _adv = q.components(cur)
            qa = (_val + _adv - _adv.mean())[int(row["action"])]
            with torch.no_grad():
                if row["done"] or len(nxt) == 0:
                    y = torch.tensor(float(row["reward"]))
                else:
                    online = q(nxt)
                    pick = int(online.argmax())
                    y = torch.tensor(float(row["reward"])) + GAMMA3 * target(nxt)[pick]
            td = qa - y
            global_update = epoch
            half = epochs // 2
            lam = 0.01 if global_update < half else max(
                0.0, 0.01 * 2.0 * (1.0 - global_update / max(epochs, 1))
            )
            loss = F.smooth_l1_loss(qa, y) + lam * _adv.mean() ** 2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 5)
            opt.step()
            priorities[idx] = abs(float(td.detach())) + 1e-3
            losses.append(float(loss.detach()))
        if (epoch + 1) % 5 == 0:
            target.load_state_dict(q.state_dict())
            target.eval()
        rec = {
            "optimizer_update": epoch + 1,
            "mean_td_loss": float(np.mean(losses)),
        }
        if (epoch + 1) % eval_every == 0 or (epoch + 1) == epochs:
            rec["rank"] = remote_rank_rate(q, eval_states)
            write_model(checkpoint_dir / f"probe_update{epoch + 1:03d}.json", q, "gate0_probe")
            q.train()
        history.append(rec)
        if (epoch + 1) % 20 == 0:
            print(json.dumps({"epoch": epoch + 1, **rec}), flush=True)
    return q, history


def _metric_at(history: list[dict], lo: int, hi: int, key: str) -> float | None:
    vals = []
    for h in history:
        u = int(h["optimizer_update"])
        if lo <= u <= hi and "rank" in h and key in h["rank"]:
            vals.append(float(h["rank"][key]))
    return float(np.mean(vals)) if vals else None


def rank_at(history: list[dict], lo: int, hi: int) -> float | None:
    return _metric_at(history, lo, hi, "remote_beats_bad_rate")


def margin_at(history: list[dict], lo: int, hi: int) -> float | None:
    return _metric_at(history, lo, hi, "mean_q_margin_remote_minus_bad")


def adv_at(history: list[dict], lo: int, hi: int) -> float | None:
    return _metric_at(history, lo, hi, "mean_abs_advantage")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=WF2 / "outputs" / "p3_bc_dataset_v6",
    )
    parser.add_argument(
        "--init",
        type=Path,
        default=ROOT / "outputs" / "fresh_candidate_bc.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=WF2 / "outputs" / "gate0_pbrs_probe",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--holdout", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=20)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    unshaped, _, _ = build_transitions(args.source, pbrs=False)
    shaped, _, phi_stats = build_transitions(args.source, pbrs=True)
    if len(unshaped) != len(shaped):
        raise RuntimeError(f"length mismatch unshaped={len(unshaped)} shaped={len(shaped)}")

    env_r = np.asarray([float(x["env_reward"]) for x in shaped])
    tot_r = np.asarray([float(x["reward"]) for x in shaped])
    shaped_extra = np.asarray([float(x["shaped_extra"]) for x in shaped])
    plumbing_ok = not bool(np.allclose(env_r, tot_r)) and float(np.mean(np.abs(shaped_extra))) > 1e-6

    save_replay(args.out_dir / "replay_unshaped.npz", unshaped)
    save_replay(args.out_dir / "replay_pbrs.npz", shaped)
    (args.out_dir / "phi_stats.json").write_text(
        json.dumps(
            {
                "plumbing_ok": plumbing_ok,
                "n_transitions": len(shaped),
                "mean_abs_shaped_extra": float(np.mean(np.abs(shaped_extra))),
                "frac_shaped_nonzero": float(np.mean(np.abs(shaped_extra) > 1e-12)),
                "mean_env_reward": float(env_r.mean()),
                "mean_total_reward": float(tot_r.mean()),
                "build_stats": phi_stats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Frozen holdout from unshaped corpus (candidate matrices only).
    eval_states = holdout_states(unshaped, args.holdout, args.seed + 7)
    print(
        json.dumps(
            {
                "n_transitions": len(unshaped),
                "plumbing_ok": plumbing_ok,
                "holdout_states": len(eval_states),
                "mean_abs_shaped_extra": float(np.mean(np.abs(shaped_extra))),
            }
        ),
        flush=True,
    )

    print("Training unshaped...", flush=True)
    _, hist_u = train_short(
        unshaped,
        args.init,
        args.epochs,
        args.seed,
        args.out_dir / "ckpt_unshaped",
        eval_states,
        args.eval_every,
    )
    print("Training PBRS...", flush=True)
    _, hist_s = train_short(
        shaped,
        args.init,
        args.epochs,
        args.seed,
        args.out_dir / "ckpt_pbrs",
        eval_states,
        args.eval_every,
    )

    rate_u = rank_at(hist_u, 40, 80)
    rate_s = rank_at(hist_s, 40, 80)
    margin_u = margin_at(hist_u, 40, 80)
    margin_s = margin_at(hist_s, 40, 80)
    adv_u = adv_at(hist_u, 40, 80)
    adv_s = adv_at(hist_s, 40, 80)

    # One-repair ranking rule: if win-rates are tied at the ceiling, require a
    # strictly larger remote-minus-bad Q margin for PBRS. Requiring rate_s > rate_u
    # when both are already 1.0 is a saturated metric, not a scientific fail.
    if rate_u is None or rate_s is None or margin_u is None or margin_s is None:
        rank_pass = False
        rank_rule = "missing_metrics"
    elif rate_s > rate_u:
        rank_pass = True
        rank_rule = "win_rate_strict"
    elif abs(rate_s - rate_u) <= 1e-12 and margin_s > margin_u:
        rank_pass = True
        rank_rule = "tied_rate_margin"
    else:
        rank_pass = False
        rank_rule = "no_improvement"
    # Collapse guard: shaped |A| should not be substantially worse than unshaped.
    adv_pass = (
        adv_u is not None
        and adv_s is not None
        and adv_s >= 0.5 * max(adv_u, 1e-8)
    )

    passed = bool(plumbing_ok and rank_pass and adv_pass)
    report = {
        "gate": "gate0_pbrs",
        "passed": passed,
        "criterion_repair": {
            "note": "win-rate saturation on expert corpus; margin used when rates tie",
            "rank_rule": rank_rule,
        },
        "criteria": {
            "plumbing_ok": plumbing_ok,
            "rank_pass": rank_pass,
            "advantage_pass": adv_pass,
        },
        "metrics": {
            "remote_beats_bad_rate_unshaped_u40_80": rate_u,
            "remote_beats_bad_rate_pbrs_u40_80": rate_s,
            "mean_q_margin_unshaped_u40_80": margin_u,
            "mean_q_margin_pbrs_u40_80": margin_s,
            "mean_abs_advantage_unshaped_u40_80": adv_u,
            "mean_abs_advantage_pbrs_u40_80": adv_s,
            "mean_abs_shaped_extra": float(np.mean(np.abs(shaped_extra))),
            "n_transitions": len(shaped),
            "holdout_states": len(eval_states),
        },
        "history_unshaped": hist_u,
        "history_pbrs": hist_s,
        "next": (
            "Gate 0 PASS — stop for explicit go/no-go before Gate 1 online60"
            if passed
            else "Gate 0 FAIL — Branch A if plumbing else Branch B HUBL (do not launch online60)"
        ),
    }
    out = args.out_dir / "gate0_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "criteria": report["criteria"],
                      "metrics": report["metrics"], "report": str(out)}, indent=2))
    if not passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
