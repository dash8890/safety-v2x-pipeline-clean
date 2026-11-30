import json
from pathlib import Path
import numpy as np
import torch
import sys
sys.path.insert(0, r"C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2\drl")
from train_fresh_p4_ddqn import DuelingQ, load_state

ROOT = Path(r"C:\Users\dash\Downloads\NewProject\safety-v2x-pipeline\SafetyOffloading\workflow_v2")
BC = ROOT / "drl" / "outputs" / "fresh_candidate_bc_dueling.json"
HELD = ROOT / "outputs" / "p4_corrected_run39" / "training" / "update03" / "policy.json"
# rejected updates that scored 18/26/15
REJ = [
    ROOT / "outputs" / "p4_corrected_run39" / "training" / "update05_REJECTED" / "policy.json",
    ROOT / "outputs" / "p4_corrected_run39" / "training" / "update04_REJECTED" / "policy.json",
]
for p in list(REJ):
    if not p.exists():
        # maybe REJECTED.txt in place
        alt = p.parent.parent / p.parent.name.replace("_REJECTED","") / "policy.json"
        if (ROOT / "outputs" / "p4_corrected_run39" / "training" / "update06" / "REJECTED.txt").exists():
            pass

def load_model(path):
    m = DuelingQ(); load_state(m, path); m.eval(); return m

def greedy(m, feats):
    x = torch.tensor(np.asarray(feats, np.float32))
    with torch.no_grad():
        return int(m(x).argmax().item())

def load_demos(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

bc_m = load_model(BC)
held_m = load_model(HELD)

# Seed-specific demos from BC eval and held B3 floor
pairs = {
    1301: {
        "bc": ROOT / "outputs" / "p4_bc_dueling_eval" / "seed1301" / "workflow_v2" / "fresh_demos.json",
        "held": None,
    },
    1302: {
        "bc": ROOT / "outputs" / "p4_bc_dueling_eval" / "seed1302" / "workflow_v2" / "fresh_demos.json",
        "held": None,
    },
    1303: {
        "bc": ROOT / "outputs" / "p4_bc_dueling_eval" / "seed1303" / "workflow_v2" / "fresh_demos.json",
        "held": None,
    },
}
# find held block03 floors
for seed in (1301,1302,1303):
    cands = list((ROOT / "outputs" / "p4_corrected_run39").glob(f"**/block03/seed{seed}/workflow_v2/fresh_demos.json"))
    if not cands:
        cands = list((ROOT / "outputs" / "p4_corrected_run39").glob(f"**/seed{seed}/workflow_v2/fresh_demos.json"))
    # prefer block03
    pref = [p for p in cands if "block03" in str(p)]
    pairs[seed]["held"] = (pref[0] if pref else (cands[0] if cands else None))

# summaries
def summary_tu(demo_path):
    if demo_path is None: return None
    s = demo_path.parent / "summary.json"
    if not s.exists(): return None
    return json.loads(s.read_text(encoding="utf-8")).get("total_value")

report = {"bc_vs_held_global_agreement": 0.7689, "per_seed": {}}
for seed, paths in pairs.items():
    row = {"bc_demo": str(paths["bc"]) if paths["bc"] else None,
           "held_demo": str(paths["held"]) if paths["held"] else None,
           "bc_tu": summary_tu(paths["bc"]),
           "held_tu": summary_tu(paths["held"])}
    # Compare both policies on held trajectory states and on BC trajectory states
    for label, p in (("on_held_traj", paths["held"]), ("on_bc_traj", paths["bc"])):
        if p is None or not Path(p).exists():
            row[label] = None
            continue
        demos = load_demos(p)
        n = 0; same = 0; held_match_logged = 0; bc_match_logged = 0
        # also margin: how often held picks logged action vs bc
        for d in demos:
            feats = d["candidate_features"]
            logged = int(d["action_index"]) - 1
            a_bc = greedy(bc_m, feats)
            a_h = greedy(held_m, feats)
            n += 1
            same += int(a_bc == a_h)
            held_match_logged += int(a_h == logged)
            bc_match_logged += int(a_bc == logged)
        row[label] = {
            "n": n,
            "bc_held_agree": same / n if n else None,
            "n_disagree": n - same,
            "held_matches_logged": held_match_logged / n if n else None,
            "bc_matches_logged": bc_match_logged / n if n else None,
        }
    report["per_seed"][seed] = row

# Rejected policy vs held on 1302 held traj
rej_paths = []
for name in ("update04_REJECTED", "update05_REJECTED", "update06", "update07"):
    p = ROOT / "outputs" / "p4_corrected_run39" / "training" / name / "policy.json"
    if p.exists():
        if name in ("update06", "update07") and not (p.parent / "REJECTED.txt").exists():
            # still include if REJECTED.txt
            if not (p.parent / "REJECTED.txt").exists():
                continue
        rej_paths.append(p)
    elif name.endswith("_REJECTED"):
        pass

# update06/07 may have REJECTED.txt
for name in ("update06", "update07"):
    p = ROOT / "outputs" / "p4_corrected_run39" / "training" / name / "policy.json"
    if p.exists():
        rej_paths.append(p)

held_1302 = pairs[1302]["held"]
rej_cmp = []
if held_1302 and held_1302.exists():
    demos = load_demos(held_1302)
    for rp in rej_paths:
        rm = load_model(rp)
        n=0; same=0; diffs=[]
        for d in demos:
            feats = d["candidate_features"]
            a_h = greedy(held_m, feats)
            a_r = greedy(rm, feats)
            n += 1
            if a_h == a_r:
                same += 1
            else:
                if len(diffs) < 8:
                    diffs.append({"logged": int(d["action_index"])-1, "held": a_h, "rej": a_r, "kind": d.get("kind")})
        rej_cmp.append({"policy": str(rp), "agree_on_held_1302_traj": same/n, "n_disagree": n-same, "examples": diffs})

report["rejected_vs_held_on_1302"] = rej_cmp
out = ROOT / "outputs" / "p4_diag_held_vs_bc.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
