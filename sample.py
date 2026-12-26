#!/usr/bin/env python3
"""Sample new frames from a trained Hayate checkpoint.

Usage:
  python sample.py --ckpt out/hayate_v0.1.pt --meta out/slot_template.json \
      --seed 7 --frames 0 0.5 1 --out my_sample
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from hayate.model import HayateNet
from hayate.render import make_gif, render_slots
from hayate.gen import unflatten


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/hayate_v0.1.pt")
    ap.add_argument("--meta", default="out/slot_template.json")
    ap.add_argument("--seed", type=int, default=7, help="latent seed (z ~ N(0, I))")
    ap.add_argument("--frames", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--out", default="sample_out")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = HayateNet(z_dim=cfg["z_dim"], out_dim=cfg["out_dim"], hidden=cfg["hidden"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    meta = json.load(open(args.meta))

    z = np.random.default_rng(args.seed).standard_normal(8).astype(np.float32)
    imgs = []
    with torch.no_grad():
        for i, t in enumerate(args.frames):
            vec = model(torch.tensor(z[None, :]), torch.tensor([[float(t)]]))[0].numpy()
            slots = unflatten((vec + 1.0) * 256.0, meta)
            img = render_slots(slots, scale=2, seed=100 + i)
            img.save(os.path.join(args.out, f"frame_{i + 1}.png"))
            imgs.append(img)
    if len(imgs) > 1:
        make_gif(imgs, os.path.join(args.out, "sample.gif"))
    print("saved", len(imgs), "frame(s) to", args.out)


if __name__ == "__main__":
    main()
