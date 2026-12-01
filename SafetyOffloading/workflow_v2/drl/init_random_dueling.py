#!/usr/bin/env python3
"""Emit a randomly initialized 16-D dueling DDQN JSON (MATLAB-compatible)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from train_fresh_p4_ddqn import DuelingQ, write_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--input-dim", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(int(args.seed))
    model = DuelingQ(input_dim=int(args.input_dim))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_model(args.output, model, source=f"random_init_seed{args.seed}")
    print(f"wrote {args.output} input_dim={args.input_dim}")


if __name__ == "__main__":
    main()
