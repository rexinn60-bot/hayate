#!/usr/bin/env python3
"""Hayate v0.2.1 — extreme camera probe: how far does the augmented model bend?

Runs a checkpoint on six cameras pushed even further than the standard OOD stress
set (zoom 3.9–4.6, pitch −0.75/−0.90, zoom 0.45/0.36) and renders one board:

    python probe_extreme.py --ckpt hayate_v0.2.1.pt --meta slot_template.json --out docs

Findings (v0.2.1 checkpoint from GitHub Actions run 51983879659):
  close_up  A  zoom 3.9 · yaw .45 · roll .35            -> holds
  close_up  B  zoom 4.6 · yaw .55 · roll .45            -> starts to bend (eyes deform)
  low_angle A  zoom 1.35 · pitch −.75 · roll −.42 · yaw .36 -> holds
  low_angle B  zoom 1.50 · pitch −.90 · roll −.50 · yaw .42 -> holds (head slightly loose)
  wide      A  zoom 0.45 · yaw .50 · roll .34           -> holds
  wide      B  zoom 0.36 · yaw .60 · roll .40           -> holds (tiny, scribbly but readable)
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from hayate.gen import unflatten
from hayate.gen_v2 import cond_vec
from hayate.model import HayateNet
from hayate.render import make_montage, render_slots

Z_STAR = np.array([0.42, 0.30, -0.35, 0.15, 0.55, 0.10, 0.20, 0.35], dtype=np.float32)
T = 0.43

CASES = [
    ("close_up A · zoom 3.9 · yaw .45", 2,
     dict(zoom=3.9, pan=(0, 96), roll=0.35, yaw=0.45, pitch=-0.08, f=3.4)),
    ("close_up B · zoom 4.6 · yaw .55", 2,
     dict(zoom=4.6, pan=(0, 96), roll=0.45, yaw=0.55, pitch=-0.08, f=3.4)),
    ("low_angle A · pitch -.75 · roll -.42", 1,
     dict(zoom=1.35, pan=(0, -70), roll=-0.42, yaw=0.36, pitch=-0.75, f=1.2)),
    ("low_angle B · pitch -.90 · roll -.50", 1,
     dict(zoom=1.50, pan=(0, -70), roll=-0.50, yaw=0.42, pitch=-0.90, f=1.2)),
    ("action_wide A · zoom .45 · yaw .50", 4,
     dict(zoom=0.45, pan=(-20, 26), roll=0.34, yaw=0.50, pitch=-0.08, f=1.1)),
    ("action_wide B · zoom .36 · yaw .60", 4,
     dict(zoom=0.36, pan=(-20, 26), roll=0.40, yaw=0.60, pitch=-0.08, f=1.1)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="hayate_v0.2.1.pt")
    ap.add_argument("--meta", default="slot_template.json")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--tag", default="v0.2.1")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = HayateNet(cfg["z_dim"], cfg["out_dim"], cfg["hidden"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    meta = json.load(open(args.meta))

    tiles, labels = [], []
    for i, (lab, si, cam) in enumerate(CASES):
        c = torch.tensor(cond_vec(Z_STAR, T, si, cam))[None, :]
        with torch.no_grad():
            v = model(c, torch.zeros(1, 1))[0].numpy()
        slots = unflatten((v + 1.0) * 256.0, meta)
        tiles.append(render_slots(slots, scale=2, seed=9100 + i))
        labels.append(lab)

    os.makedirs(args.out, exist_ok=True)
    fn = os.path.join(args.out, f"hayate_{args.tag}_extreme_probe.png")
    make_montage(
        tiles, labels, fn, cols=3, tile_size=480,
        title=f"HAYATE {args.tag} · pushing the NEW limit — how much further?",
        subtitle="beyond the stress set: zoom 3.9-4.6 (was 3.4) / pitch -0.75..-0.90 (was -0.60) / zoom 0.45-0.36 (was 0.55)",
    )
    print("saved", fn)


if __name__ == "__main__":
    main()
