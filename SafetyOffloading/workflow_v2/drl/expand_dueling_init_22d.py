#!/usr/bin/env python3
"""Pad a 16-D dueling (or legacy) checkpoint to 22-D CPI feature width."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from train_fresh_p4_ddqn import DuelingQ, INPUT_DIM, load_state, write_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    model = DuelingQ(input_dim=INPUT_DIM)
    load_state(model, args.init)
    write_model(args.output, model, f"expanded_to_{INPUT_DIM}d_from_{args.init.name}")
    doc = json.loads(args.output.read_text())
    print(json.dumps({"output": str(args.output), "input_dim": doc["input_dim"],
                      "encoder_in": list(torch.tensor(doc["state_dict"]["encoder.0.weight"]).shape)}, indent=2))


if __name__ == "__main__":
    main()
