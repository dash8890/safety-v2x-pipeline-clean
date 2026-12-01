#!/usr/bin/env python3
"""Prioritized n-step Dueling Double-DQN training on physical WiLab traces.

Corrected BC-retention schedule: decays over the full 1,280-update training
budget (global_update / total_updates) instead of resetting each block.
"""
from __future__ import annotations
import json
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT / "outputs" / "fresh_p4_replay.npz"
BC = ROOT / "outputs" / "fresh_candidate_bc.json"
OUT = ROOT / "outputs" / "fresh_ddqn.json"
REPORT = ROOT / "outputs" / "fresh_p4_train_report.json"
_DEMO_V6 = ROOT.parent / "outputs" / "p3_bc_dataset_v6"
_DEMO_V5 = ROOT.parent / "outputs" / "p3_bc_dataset_v5"
DEMO = _DEMO_V6 if _DEMO_V6.exists() else _DEMO_V5
GAMMA3 = 0.99 ** 3


class NoisyLinear(nn.Module):
    """Factorised NoisyNet linear layer (Fortunato et al. 2017).

    Noise is active in train mode; eval mode uses deterministic mu weights.
    Factorised parameterisation: outer product of p+q independent noise scalars
    instead of p*q, keeping the noise parameter count O(p+q).
    """
    def __init__(self, in_features: int, out_features: int, sigma0: float = 0.25):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.weight_sigma = nn.Parameter(
            torch.full((out_features, in_features), sigma0 / in_features ** 0.5))
        self.bias_sigma = nn.Parameter(
            torch.full((out_features,), sigma0 / in_features ** 0.5))
        self.register_buffer('weight_eps', torch.zeros(out_features, in_features))
        self.register_buffer('bias_eps', torch.zeros(out_features))
        self._reset_parameters()
        self.sample_noise()

    def _reset_parameters(self):
        bound = 1.0 / self.in_features ** 0.5
        nn.init.uniform_(self.weight_mu, -bound, bound)
        nn.init.uniform_(self.bias_mu, -bound, bound)

    @staticmethod
    def _scale_noise(size: int) -> torch.Tensor:
        x = torch.randn(size)
        return x.sign() * x.abs().sqrt()

    def sample_noise(self):
        eps_in = self._scale_noise(self.in_features)
        eps_out = self._scale_noise(self.out_features)
        self.weight_eps.copy_(eps_out.outer(eps_in))
        self.bias_eps.copy_(eps_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            w = self.weight_mu + self.weight_sigma * self.weight_eps
            b = self.bias_mu + self.bias_sigma * self.bias_eps
        else:
            w = self.weight_mu
            b = self.bias_mu
        return F.linear(x, w, b)


INPUT_DIM = 22  # 16 legacy causal + 6 congestion/feasibility (CPI plan)


class DuelingQ(nn.Module):
    """Q(s,a)=V(s)+A(s,a)-mean_a A(s,a), for a variable candidate set.

    Value head and advantage head both use standard nn.Linear layers.
    Exploration is handled by epsilon/coverage annealing in the rollout;
    NoisyLinear was removed because its sigma failed to anneal, causing the
    advantage head to oscillate increasingly after block 9.
    """
    def __init__(self, input_dim: int = INPUT_DIM):
        super().__init__()
        self.input_dim = int(input_dim)
        self.encoder = nn.Sequential(nn.Linear(self.input_dim, 96), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1))
        self.advantage = nn.Sequential(
            nn.Linear(192, 64), nn.ReLU(), nn.Linear(64, 1))

    def sample_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.sample_noise()

    def _fit_in(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        if d == self.input_dim:
            return x
        if d > self.input_dim:
            return x[..., :self.input_dim]
        pad = torch.zeros(*x.shape[:-1], self.input_dim - d, dtype=x.dtype, device=x.device)
        return torch.cat((x, pad), dim=-1)

    def components(self, x):
        if x.ndim == 1:
            x = x[None, :]
        x = self._fit_in(x)
        h = self.encoder(x)
        state = h.mean(dim=0, keepdim=True)
        value = self.value(state).squeeze(-1).expand(h.shape[0])
        advantage = self.advantage(torch.cat((h, state.expand_as(h)), dim=1)).squeeze(-1)
        return value, advantage

    def forward(self, x):
        value, advantage = self.components(x)
        return value + advantage - advantage.mean()


def _pad_or_trim_linear_in(weight: torch.Tensor, bias: torch.Tensor, in_dim: int):
    """Adapt a Linear.*.weight [out,in_old] to [out,in_dim] by pad(0) or trim."""
    out_dim, in_old = weight.shape
    if in_old == in_dim:
        return weight, bias
    new_w = torch.zeros(out_dim, in_dim, dtype=weight.dtype)
    copy_in = min(in_old, in_dim)
    new_w[:, :copy_in] = weight[:, :copy_in]
    return new_w, bias


def load_state(model: DuelingQ, path: Path, *, strict: bool = False) -> None:
    doc = json.loads(path.read_text())
    state = doc["state_dict"]
    tensors = {k: torch.tensor(v) for k, v in state.items()}
    in_dim = int(getattr(model, "input_dim", INPUT_DIM))
    if strict and int(doc.get("input_dim", in_dim)) != in_dim:
        raise RuntimeError(f"strict load: checkpoint input_dim={doc.get('input_dim')} != model {in_dim}")
    if doc.get("architecture") == "dueling_ddqn":
        own = dict(model.named_parameters())
        loaded = 0
        for k, t in tensors.items():
            key = k
            if key not in own and key.replace('.weight', '.weight_mu') in own:
                key = key.replace('.weight', '.weight_mu')
            elif key not in own and key.replace('.bias', '.bias_mu') in own:
                key = key.replace('.bias', '.bias_mu')
            if key not in own:
                if strict:
                    raise RuntimeError(f"strict load: unexpected key {k}")
                continue
            if key.endswith("encoder.0.weight") or key.endswith("encoder.0.weight_mu"):
                if strict and t.shape[-1] != in_dim:
                    raise RuntimeError(f"strict load: encoder in {t.shape[-1]} != {in_dim}")
                if not strict:
                    t, _ = _pad_or_trim_linear_in(t, own[key.replace("weight", "bias").replace("weight_mu", "bias_mu")].data, in_dim)
            if own[key].shape == t.shape:
                own[key].data.copy_(t)
                loaded += 1
            elif not strict and own[key].ndim == 2 and t.ndim == 2 and own[key].shape[0] == t.shape[0]:
                padded, _ = _pad_or_trim_linear_in(t, torch.zeros(t.shape[0]), own[key].shape[1])
                own[key].data.copy_(padded)
                loaded += 1
            elif strict:
                raise RuntimeError(f"strict load: shape mismatch {key}: {tuple(own[key].shape)} vs {tuple(t.shape)}")
        if strict and loaded == 0:
            raise RuntimeError("strict load: no parameters loaded")
        return
    if "net.0.weight" in tensors:
        w, b = _pad_or_trim_linear_in(tensors["net.0.weight"], tensors["net.0.bias"], in_dim)
        model.encoder[0].weight.data.copy_(w)
        model.encoder[0].bias.data.copy_(b)


def load_demos():
    demos = []
    for path in DEMO.glob("**/fresh_demos.json"):
        for row in json.loads(path.read_text()):
            x = np.asarray(row["candidate_features"], np.float32)
            y = int(row["action_index"]) - 1
            if x.ndim == 1:
                x = x[None, :]
            if 0 <= y < len(x):
                demos.append((x, y))
    return demos


def draw(priorities, rare, count, rng):
    """PER sample with a guaranteed rare-transition share."""
    rare_i = np.flatnonzero(rare)
    normal_i = np.arange(len(priorities))
    n_rare = min(len(rare_i), max(1, count // 4))
    choose_rare = rng.choice(rare_i, n_rare, replace=len(rare_i) < n_rare,
                              p=priorities[rare_i] / priorities[rare_i].sum()) if len(rare_i) else np.empty(0, int)
    choose_all = rng.choice(normal_i, count - len(choose_rare), replace=True,
                             p=priorities / priorities.sum())
    return np.concatenate((choose_rare, choose_all))


def write_model(path: Path, model: DuelingQ, source: str) -> None:
    # For NoisyLinear layers, export only mu weights under the standard key names
    # (drop _sigma and _eps, rename weight_mu/bias_mu → weight/bias) so that the
    # MATLAB inference code (WorkflowPolicyFreshDDQN/bcScore) sees the same key
    # schema as plain Linear layers and requires no modification.
    state = {}
    for k, v in model.state_dict().items():
        if k.endswith('_sigma') or k.endswith('_eps'):
            continue
        k = k.replace('_mu', '')
        state[k] = v.detach().tolist()
    path.write_text(json.dumps({"architecture": "dueling_ddqn", "input_dim": int(getattr(model, "input_dim", INPUT_DIM)),
                                "encoder_hidden": 96, "head_hidden": 64, "state_dict": state,
                                "source": source}))


def fixed_state_metrics(model: DuelingQ, fixed_states, previous_actions, previous_q):
    q_values, values, advantages, actions = [], [], [], []
    model.eval()
    with torch.no_grad():
        for x in fixed_states:
            v, a = model.components(x)
            q = v + a - a.mean()
            q_values.extend(q.tolist()); values.extend(v.tolist()); advantages.extend(a.tolist())
            actions.append(int(q.argmax()))
    agreement = 1.0 if previous_actions is None else float(np.mean(np.asarray(actions) == previous_actions))
    q_values = np.asarray(q_values)
    drift = 0.0 if previous_q is None else float(np.mean(np.abs(q_values - previous_q)))
    return ({"q_p05": float(np.quantile(q_values, .05)), "q_p50": float(np.median(q_values)),
             "q_p95": float(np.quantile(q_values, .95)), "value_p05": float(np.quantile(values, .05)),
             "value_p50": float(np.median(values)), "value_p95": float(np.quantile(values, .95)),
             "advantage_p05": float(np.quantile(advantages, .05)), "advantage_p50": float(np.median(advantages)),
             "advantage_p95": float(np.quantile(advantages, .95)), "fixed_state_action_agreement": agreement,
             "q_mean_absolute_drift": drift}, np.asarray(actions), q_values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=ROOT / "outputs" / "p4_checkpoints")
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--replay", type=Path, default=REPLAY)
    parser.add_argument("--init", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=80)
    # Corrected BC retention: cumulative position in the full training budget.
    # Pass (block-1)*80 from the orchestrator so retention is global, not per-block.
    parser.add_argument("--global-update-start", type=int, default=0,
                        help="Cumulative optimizer updates completed before this block call")
    parser.add_argument("--total-updates", type=int, default=1280,
                        help="Total optimizer updates in the full training run (1280 for 16 main blocks)")
    parser.add_argument("--bc-weight", type=float, default=0.50,
                        help="BC regularisation weight; 0.0 disables BC loss entirely (keeps BC init)")
    parser.add_argument("--anchor-policy", type=Path, default=None,
                        help="Frozen reference policy to stay close to during online TD updates")
    parser.add_argument("--anchor-weight", type=float, default=0.0,
                        help="Cross-entropy weight toward anchor-policy greedy actions on replay states")
    parser.add_argument("--td-weight", type=float, default=1.0,
                        help="Scale on the TD/Bellman term. BC warm starts are classifiers, not "
                             "calibrated Q-functions; use <<1 (or 0) until value scale is stable.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate")
    parser.add_argument("--cql-alpha", type=float, default=0.0,
                        help="Conservative Q-Learning penalty weight; 0.0 disables CQL")
    parser.add_argument("--strict-init", action="store_true",
                        help="Fail if checkpoint dim/shapes do not match model exactly")
    parser.add_argument("--max-optimizer-steps", type=int, default=0,
                        help="If >0, run this many minibatch Adam steps total")
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--win-ce-weight", type=float, default=0.0,
                        help="CE toward actions from paired explore wins (pair_du>0). "
                             "Not BC imitation — pushes greedy argmax onto proven better actions.")
    args = parser.parse_args()
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    data = np.load(args.replay, allow_pickle=True)["transitions"]
    rare = np.asarray([bool(x["rare"]) for x in data])
    win_idx = np.flatnonzero(np.asarray([
        float(x.get("pair_du", 0.0) or 0.0) > 0 and str(x.get("pair_role", "")) == "explore"
        for x in data
    ]))
    init_path = args.init if args.init and args.init.is_file() else BC
    init_doc = json.loads(init_path.read_text())
    input_dim = int(init_doc.get("input_dim", INPUT_DIM))
    q = DuelingQ(input_dim=input_dim)
    load_state(q, init_path, strict=bool(args.strict_init))
    target = DuelingQ(input_dim=input_dim)
    target.load_state_dict(q.state_dict())
    target.eval()
    init_ref = DuelingQ(input_dim=input_dim)
    init_ref.load_state_dict(q.state_dict())
    init_ref.eval()
    anchor = None
    if args.anchor_policy and args.anchor_policy.is_file():
        anchor = DuelingQ(input_dim=input_dim)
        load_state(anchor, args.anchor_policy, strict=bool(args.strict_init))
        anchor.eval()
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)
    priorities = np.ones(len(data), np.float64)
    demos = load_demos() if args.bc_weight > 0 else []
    history = []
    fixed_states = [torch.tensor(row["cur"]) for row in data[:min(128, len(data))]]
    previous_actions = None
    previous_q = None
    bootstrap_gamma = float(args.gamma) ** int(args.n_step)

    def td_step(row):
        cur = torch.tensor(row["cur"])
        nxt = torch.tensor(row["next"])
        q.sample_noise()
        _val, _adv = q.components(cur)
        scores = _val + _adv - _adv.mean()
        qa = scores[int(row["action"])]
        with torch.no_grad():
            if row["done"] or len(nxt) == 0:
                y = torch.tensor(float(row["reward"]))
            else:
                online = q(nxt)
                mask = row.get("next_mask")
                if mask is not None and len(mask) == len(online):
                    legal = torch.as_tensor(mask, dtype=torch.bool)
                    if bool(legal.any()):
                        online = online.masked_fill(~legal, float("-inf"))
                pick = int(online.argmax())
                y = torch.tensor(float(row["reward"])) + bootstrap_gamma * target(nxt)[pick]
        td = qa - y
        cql_penalty = torch.logsumexp(q(cur), dim=0) - qa
        loss = args.td_weight * F.smooth_l1_loss(qa, y) + args.cql_alpha * cql_penalty
        if float(args.win_ce_weight) > 0 and float(row.get("pair_du", 0.0) or 0.0) > 0 \
                and str(row.get("pair_role", "")) == "explore":
            loss = loss + float(args.win_ce_weight) * F.cross_entropy(
                scores[None, :], torch.tensor([int(row["action"])]))
        if anchor is not None and args.anchor_weight > 0:
            with torch.no_grad():
                anchor_target = torch.tensor([int(anchor(cur).argmax())])
            loss = loss + args.anchor_weight * F.cross_entropy(q(cur)[None, :], anchor_target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 5)
        opt.step()
        return float(loss.detach()), abs(float(td.detach())), float(cql_penalty.detach()), float(row["reward"])

    def init_flip_rate() -> float:
        if not fixed_states:
            return 0.0
        flips = 0
        q.eval()
        with torch.no_grad():
            for x in fixed_states:
                flips += int(int(q(x).argmax()) != int(init_ref(x).argmax()))
        q.train()
        return float(flips) / float(len(fixed_states))

    if args.max_optimizer_steps and args.max_optimizer_steps > 0:
        steps = int(args.max_optimizer_steps)
        batch = max(1, int(args.minibatch_size))
        losses, abs_td_errors, cql_penalties, sampled_rewards = [], [], [], []
        for step in range(steps):
            # Prefer win transitions when win-CE is on and any exist.
            if float(args.win_ce_weight) > 0 and len(win_idx):
                n_win = max(1, batch // 2)
                choose_win = rng.choice(win_idx, size=min(n_win, len(win_idx)), replace=len(win_idx) < n_win)
                choose_rest = draw(priorities, rare, batch - len(choose_win), rng)
                idxs = np.concatenate((choose_win, choose_rest))
            else:
                idxs = draw(priorities, rare, batch, rng)
            batch_loss = 0.0
            batch_td = 0.0
            batch_cql = 0.0
            batch_rew = 0.0
            for idx in idxs:
                row = data[int(idx)]
                loss_v, td_v, cql_v, rew_v = td_step(row)
                priorities[int(idx)] = td_v + 1e-3
                batch_loss += loss_v; batch_td += td_v; batch_cql += cql_v; batch_rew += rew_v
            n = float(len(idxs))
            losses.append(batch_loss / n); abs_td_errors.append(batch_td / n)
            cql_penalties.append(batch_cql / n); sampled_rewards.append(batch_rew / n)
            # Hard target sync (epoch path already syncs; max_optimizer_steps previously never did).
            if (step + 1) % 64 == 0:
                target.load_state_dict(q.state_dict())
                target.eval()
            if (step + 1) % max(1, steps // 4) == 0 or step + 1 == steps:
                metrics, previous_actions, previous_q = fixed_state_metrics(
                    q, fixed_states, previous_actions, previous_q)
                q.train()
                flip = init_flip_rate()
                history.append({
                    "optimizer_update": step + 1,
                    "mean_td_loss": float(np.mean(losses[-64:])),
                    "mean_absolute_td_error": float(np.mean(abs_td_errors[-64:])),
                    "td_error_p50": float(np.median(abs_td_errors[-64:])),
                    "td_error_p95": float(np.quantile(abs_td_errors[-64:], .95)),
                    "mean_sampled_reward": float(np.mean(sampled_rewards[-64:])),
                    "sum_sampled_reward": float(np.sum(sampled_rewards[-64:])),
                    "mean_cql_penalty": float(np.mean(cql_penalties[-64:])),
                    "cql_alpha": args.cql_alpha, "td_weight": args.td_weight,
                    "win_ce_weight": args.win_ce_weight,
                    "n_win_transitions": int(len(win_idx)),
                    "init_action_flip_rate": flip,
                    "lr": args.lr, "bc_retention": 0.0,
                    "minibatch_size": batch,
                    "global_update": args.global_update_start + step,
                    "input_dim": input_dim, **metrics})
                print(json.dumps(history[-1]), flush=True)
    else:
        for epoch in range(args.epochs):
            losses = []
            cql_penalties = []
            abs_td_errors = []
            sampled_rewards = []
            global_update = args.global_update_start + epoch
            if args.td_weight <= 0:
                losses.append(0.0)
                abs_td_errors.append(0.0); cql_penalties.append(0.0); sampled_rewards.append(0.0)
            elif args.td_weight > 0:
                for idx in draw(priorities, rare, min(2000, max(512, len(data) // 2)), rng):
                    row = data[idx]
                    sampled_rewards.append(float(row["reward"]))
                    cur = torch.tensor(row["cur"])
                    q.sample_noise()
                    _val, _adv = q.components(cur)
                    loss_v, td_v, cql_v, _rew = td_step(row)
                    half = args.total_updates // 2
                    if global_update < half:
                        lam = 0.01
                    else:
                        lam = max(0.0, 0.01 * 2.0 * (1.0 - global_update / args.total_updates))
                    if lam > 0:
                        loss_reg = lam * (_adv.mean() ** 2)
                        opt.zero_grad(); loss_reg.backward(); opt.step()
                    priorities[idx] = td_v + 1e-3
                    losses.append(loss_v)
                    cql_penalties.append(cql_v)
                    abs_td_errors.append(td_v)
            retention = 0.0
            if args.td_weight > 0:
                retention = max(0.0, args.bc_weight * max(0.0, 1.0 - global_update / args.total_updates))
                if retention > 0 and demos:
                    for x, y in [demos[k] for k in rng.choice(len(demos), min(128, len(demos)), replace=False)]:
                        loss = retention * F.cross_entropy(q(torch.tensor(x))[None, :], torch.tensor([y]))
                        opt.zero_grad(); loss.backward(); opt.step()
            if args.td_weight > 0 and (epoch + 1) % 5 == 0:
                target.load_state_dict(q.state_dict()); target.eval()
            metrics, previous_actions, previous_q = fixed_state_metrics(q, fixed_states, previous_actions, previous_q)
            q.train()
            history.append({"optimizer_update": epoch + 1,
                            "mean_td_loss": float(np.mean(losses)) if losses else 0.0,
                            "mean_absolute_td_error": float(np.mean(abs_td_errors)) if abs_td_errors else 0.0,
                            "td_error_p50": float(np.median(abs_td_errors)) if abs_td_errors else 0.0,
                            "td_error_p95": float(np.quantile(abs_td_errors, .95)) if abs_td_errors else 0.0,
                            "mean_sampled_reward": float(np.mean(sampled_rewards)) if sampled_rewards else 0.0,
                            "sum_sampled_reward": float(np.sum(sampled_rewards)) if sampled_rewards else 0.0,
                            "mean_cql_penalty": float(np.mean(cql_penalties)) if cql_penalties else 0.0,
                            "cql_alpha": args.cql_alpha,
                            "td_weight": args.td_weight,
                            "lr": args.lr,
                            "priority_p50": float(np.median(priorities)),
                            "priority_p95": float(np.quantile(priorities, .95)),
                            "bc_retention": retention,
                            "global_update": global_update,
                            "input_dim": input_dim, **metrics})
            print(json.dumps(history[-1]), flush=True)
            if (epoch + 1) % args.checkpoint_every == 0:
                write_model(args.checkpoint_dir / f"dueling_ddqn_update{epoch + 1:03d}.json", q,
                            "dueling_double_dqn_checkpoint")
    write_model(args.output, q, "dueling_double_dqn")
    args.report.write_text(json.dumps({"architecture": "dueling_ddqn", "seed": args.seed,
                                  "optimizer_updates": args.epochs,
                                  "max_optimizer_steps": args.max_optimizer_steps,
                                  "global_update_start": args.global_update_start,
                                  "total_updates": args.total_updates,
                                  "input_dim": input_dim,
                                  "anchor_policy": str(args.anchor_policy) if args.anchor_policy else None,
                                  "anchor_weight": args.anchor_weight,
                                  "td_weight": args.td_weight,
                                  "lr": args.lr,
                                  "cql_alpha": args.cql_alpha,
                                  "gamma": args.gamma,
                                  "n_step": args.n_step,
                                  "history": history, "transitions": len(data),
                                  "rare_transitions": int(rare.sum())}, indent=2))


if __name__ == "__main__":
    main()
