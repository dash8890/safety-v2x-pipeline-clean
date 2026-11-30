# Session Starter — DRL P4 V2X Project

**Purpose:** Self-contained briefing for a new agent/session. No prior context needed.  
**Written:** 2026-11-28  
**Updated:** 2026-11-28 (Steps 1–2 complete: Run17 multi-seed confirmed; BC regenerated)  
**Repo state at handoff:** commit `80851c1` + uncommitted BC-regen artefacts, branch `master`, remote `https://github.com/dash8890/safety-v2x-pipeline-clean`

---

## 1. What This Project Is

A research project to train a **Dueling Double DQN (DDQN)** agent to outperform a **Behavior Cloning (BC)** baseline on a **C-V2X workflow offloading** task in a 5G NR-V2X vehicular network simulation (WiLab V2X simulator, MATLAB). The goal is to include this result in a research paper.

**The metric:** Terminal Utility (TU) = number of workflows (out of 30 per episode) that complete before their 750ms deadline.

**Working directory:** `C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline`  
**GitHub remote:** `https://github.com/dash8890/safety-v2x-pipeline-clean` (branch: `master`)  
**Key subdirectory for all DRL work:** `SafetyOffloading/workflow_v2/`

---

## 2. Confirmed State (as of 2026-11-28 late UTC)

### 2.1 BC has been regenerated (was degenerate; now remote-capable)

**Old (degenerate) checkpoint** preserved at `drl/outputs/fresh_candidate_bc.degenerate.json`:
all 150 v5 labels were `REJECT_WORKFLOW` (DropLowCongest + `phased_values` off ⇒ every workflow value=1 ⇒ always drop). TU=8, 0 remote stages.

**New checkpoint** at `drl/outputs/fresh_candidate_bc.json` (590 demos from `workflow_fresh_expert`, dataset `outputs/p3_bc_dataset_v6`):

| Checkpoint | Policy | Seed 1301 | Seed 1302 | Remote stages | Mean |
|---|---|---:|---:|---:|---:|
| degenerate BC | `workflow_fresh_bc` | 8 | 8 | 0 / 0 | 8 |
| **new BC (v6)** | `workflow_fresh_bc` | **19** | **29** | **22 / 30** | **24** |
| Run17 B12 | `workflow_fresh_ddqn` | 24 | 23 | >0 | 23.5 |

Evaluated via `runP4CheckpointSeedSweep` with `label="bc"`.

### 2.2 Run17 B12 generalises (Step 1 complete)

Seeds 1303–1312 (`outputs/p4_seed_sweep_1303_1312/run17_b12/`): mean TU **24.0** (range 10–30; 8/10 seeds ≥ 23). Degenerate BC on the same seeds was flat TU=8.

### 2.3 Research picture after valid BC

On seeds 1301/1302, **new BC mean = 24 ties Run17 B12 mean = 23.5**. Per-seed: DRL wins 1301 (+5), BC wins 1302 (+6). The old “DRL beats BC by +15” claim was against the degenerate checkpoint only.

Before claiming DRL>BC for the paper, compare new BC vs Run17 B12 on seeds 1303–1312 (and/or train Run22 from the new BC with CQL).

### 2.4 Why earlier DRL runs failed to converge

Degenerate BC had zero `REQUEST_REMOTE_COMMIT` coverage. DRL had to discover remote commit via bootstrap noise (Run17 luck). With valid BC, CQL is now appropriate (`--cql-alpha 0.1`).

### 2.5 Feasibility / accumulation notes (unchanged)

- TU≈24 on 1301 under Run17 is near an edge-congestion ceiling for late arrivals (not channel loss).
- Block accumulation in `run_p4_online60_training.ps1` works; missing piece is a performance floor guard.

---

## 3. Correct Next Steps (in order)

### Step 1 — Verify Run17 B12 generalises — DONE

Mean TU=24.0 on seeds 1303–1312.

### Step 2 — Regenerate BC from remote-capable expert — DONE

Implemented `policy/WorkflowPolicyFreshExpert.m` (A/C/D local, B remote after `hasCommitment`).  
Collected via `run_p4_regen_bc_v6.ps1` → `outputs/p3_bc_dataset_v6` (590 demos, 150 remote).  
BC train accuracy 99.8%. Verified on 1301/1302: mean TU=24 with remote stages > 0.

### Step 3 — Multi-seed BC vs Run17 (recommended before Run22)

```matlab
runP4CheckpointSeedSweep('outputs/seed_sweep_bc_v6_1303_1312', ...
    'drl/outputs/fresh_candidate_bc.json', 1303:1312, 'bc');
```

Compare to existing Run17 sweep mean 24.0. If BC ≈ Run17 across seeds, DRL has not yet beaten a valid baseline; Run22 must improve further.

### Step 4 — Run22 with CQL + floor-guarded accumulation

Now that valid BC exists:
- Enable CQL: `--cql-alpha 0.1` in `run_p4_online60_training.ps1`
- Add floor guard: after each block, 2-seed validation; revert `$weights` if TU drops > 2
- Init from **new** `fresh_candidate_bc.json`
- Use `-RunId 22`

---

## 4. What NOT to Do

- **Do not restore** `fresh_candidate_bc.degenerate.json` as the live BC path.
- **Do not use `runP4OnlineBlockProbes` to evaluate BC.** It routes through `workflow_fresh_ddqn`. Use `runP4CheckpointSeedSweep` with `label="bc"`.
- **Do not resume paused runs 2 or 3.** They used the degenerate BC initialization.
- **Do not claim +15 TU over BC** without specifying that was against the degenerate checkpoint.
- **Do not rerun the LOCAL-ONLY ablation.**

---

## 5. Key File Locations

| Item | Path (relative to `SafetyOffloading/workflow_v2/`) |
|---|---|
| **HANDOVER document** | `docs/HANDOVER_DRL_P4.md` |
| Best DRL policy (Run17 B12) | `outputs/p4_corrected_run17/training/update12/policy.json` |
| **New BC checkpoint** | `drl/outputs/fresh_candidate_bc.json` |
| Degenerate BC backup | `drl/outputs/fresh_candidate_bc.degenerate.json` |
| New BC demos | `outputs/p3_bc_dataset_v6/` |
| Fresh expert policy | `policy/WorkflowPolicyFreshExpert.m` |
| BC regen script | `run_p4_regen_bc_v6.ps1` |
| BC eval 1301/1302 | `outputs/seed_sweep_bc_v6_1301_1302/seed_sweep_results.json` |
| Run17 sweep 1303–1312 | `outputs/p4_seed_sweep_1303_1312/run17_b12/seed_sweep_results.json` |
| DDQN trainer (CQL via --cql-alpha) | `drl/train_fresh_p4_ddqn.py` |
| 60-rollout training orchestrator | `run_p4_online60_training.ps1` |
| Checkpoint seed sweep evaluator | `runP4CheckpointSeedSweep.m` |

---

## 6. Architecture Reference

```
Input: 16-feature candidate vector
  → encoder: Linear(16→96) → ReLU
  → value head:     Linear(96→64) → ReLU → Linear(64→1)   → V(s)
  → advantage head: Linear(192→64) → ReLU → Linear(64→1)  → A(s,a)
  → Q = V + (A - mean(A))   [dueling combination]

Training:
  - PER replay with 25% guaranteed rare-transition share
  - Batch cap: min(2000, max(512, len(data)//2))
  - Step-λ: flat 0.01 for global_update 0–239, linear decay to 0 for 240–479
  - --bc-weight 0.0 (BC regularisation disabled; BC used only as weight init)
  - --total-updates 480, --global-update-start (block-1)*40
  - --cql-alpha 0.0 until Run22; then start at 0.1 against regenerated BC
```

---

## 7. Environment and Constraints

- **OS:** Windows 10, PowerShell primary shell
- **MATLAB:** R2026a at `C:\Program Files\MATLAB\R2026a\bin\matlab.exe`
- **Python:** used for training scripts, replay building, convergence evaluation
- **Git remote:** `https://github.com/dash8890/safety-v2x-pipeline-clean` (branch: `master` — never `main`)
- **Commit attribution:** End all commit messages with `Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>`
- **Timezone:** ALL times must be in **UTC only**. Never use PKT or any other timezone.
- **Multi-line git commits in PowerShell:** write message to a `.txt` file, use `git commit -F <path>` — heredoc syntax does not work in PowerShell.
- **pycache:** After `git add SafetyOffloading/`, always run `git reset HEAD "SafetyOffloading/workflow_v2/drl/__pycache__/"` to unstage.

---

## 8. The One-Paragraph Summary

The old BC checkpoint was degenerate (TU=8, zero remote stages) because DropLowCongest demos rejected every workflow under the P3 config. Run17 B12 (mean TU=24 on seeds 1303–1312) remains a strong DRL artefact. BC has now been regenerated from `workflow_fresh_expert` (A/C/D local, B remote): 590 demos with 150 `REQUEST_REMOTE_COMMIT` labels; on seeds 1301/1302 the new BC scores TU 19/29 (mean 24) with remote stages 22/30. Against this valid baseline, Run17 no longer wins on mean TU over the two validation seeds. Next: multi-seed BC vs Run17 comparison, then Run22 with CQL + floor guard initialised from the new BC.
