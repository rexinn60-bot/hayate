#!/usr/bin/env python3
"""Hayate v0.2.x — out-of-distribution camera stress test + animation-standard checks.

* hayate_<tag>_ood_stress.png : cameras pushed 1.5–1.7x beyond the training range
* eval_<tag>.json             : automatic "entry animation standard" checklist,
                                every shot compared against the procedural ground truth
                                (point RMSE, frame-to-frame continuity ratio, bbox drift)
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from hayate.gen import unflatten
from hayate.gen_v2 import N_FRAMES, SHOT_NAMES, build_v2, cond_vec
from hayate.model import HayateNet
from hayate.render import make_montage, render_slots

Z_STAR = np.array([0.42, 0.30, -0.35, 0.15, 0.55, 0.10, 0.20, 0.35], dtype=np.float32)
TS = [i / (N_FRAMES - 1) for i in range(N_FRAMES)]

OOD = [
    ("close_up x1.5  ·  zoom 3.4 · yaw 0.45 · roll 0.35", 2, 0.43,
     dict(zoom=3.4, pan=(0, 96), roll=0.35, yaw=0.45, pitch=-0.08, f=3.4)),
    ("low_angle x1.7  ·  pitch -0.60 · roll -0.32", 1, 0.43,
     dict(zoom=1.22, pan=(0, -70), roll=-0.32, yaw=0.30, pitch=-0.60, f=1.2)),
    ("action_wide x0.75  ·  zoom 0.55 · yaw 0.42 · roll 0.28", 4, 0.43,
     dict(zoom=0.55, pan=(-20, 26), roll=0.28, yaw=0.42, pitch=-0.08, f=1.1)),
]

# gates for the "entry animation standard" verdict
GATE_RMSE_PX = 8.0
GATE_RATIO = (0.75, 1.25)
GATE_BBOX_PX = 24.0


def gen(model, z, t, si, meta, cam=None):
    c = torch.tensor(cond_vec(z, t, si, cam))[None, :]
    with torch.no_grad():
        v = model(c, torch.zeros(1, 1))[0].numpy()
    return unflatten((v + 1.0) * 256.0, meta)


def all_pts(slots):
    return np.concatenate([np.asarray(s["pts"]).reshape(-1, 2) for s in slots], 0)


def gray(img):
    return np.asarray(img.convert("L").resize((128, 128)), float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/hayate_v0.2.pt")
    ap.add_argument("--meta", default="out/slot_template.json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--tag", default="v0.2")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = HayateNet(cfg["z_dim"], cfg["out_dim"], cfg["hidden"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    meta = json.load(open(args.meta))

    # ---------------------------------------------------------- OOD stress board
    tiles, labels = [], []
    for i, (lab, si, t, cam) in enumerate(OOD):
        slots = gen(model, Z_STAR, t, si, meta, cam)
        img = render_slots(slots, scale=2, seed=8800 + i)
        img.save(os.path.join(args.out, f"ood_{i + 1}.png"))
        tiles.append(img)
        labels.append(lab)
    make_montage(
        tiles, labels, os.path.join(args.out, f"hayate_{args.tag}_ood_stress.png"),
        cols=3, tile_size=480,
        title=f"HAYATE {args.tag}  ·  out-of-distribution camera stress test",
        subtitle="the camera pushed 1.5-1.7x beyond anything seen in training - where does it bend?",
    )

    # ---------------------------------------------------------- animation-standard checklist
    report = {"model": ck.get("version", args.tag), "frames": len(SHOT_NAMES) * N_FRAMES, "shots": {}}
    all_finite = True
    for si, name in enumerate(SHOT_NAMES):
        errs, gd, md = [], [], []
        gpts, mpts = [], []
        gprev = mprev = None
        for t in TS:
            gt = build_v2(Z_STAR, t, si)
            mo = gen(model, Z_STAR, t, si, meta)
            p1, p2 = all_pts(gt), all_pts(mo)
            all_finite = all_finite and bool(np.isfinite(p2).all())
            errs.append(float(np.sqrt(((p1 - p2) ** 2).mean())))
            gpts.append(p1); mpts.append(p2)
            gs, ms = gray(render_slots(gt, scale=1, seed=7)), gray(render_slots(mo, scale=1, seed=7))
            if gprev is not None:
                gd.append(float(np.abs(gs - gprev).mean()))
                md.append(float(np.abs(ms - mprev).mean()))
            gprev, mprev = gs, ms
        ga, ma = np.vstack(gpts), np.vstack(mpts)
        gb = np.array([ga[:, 0].min(), ga[:, 1].min(), ga[:, 0].max(), ga[:, 1].max()])
        mb = np.array([ma[:, 0].min(), ma[:, 1].min(), ma[:, 0].max(), ma[:, 1].max()])
        ratio = float(np.mean(md) / np.mean(gd))
        drift = float(np.abs(gb - mb).max())
        ok = (float(np.mean(errs)) <= GATE_RMSE_PX and GATE_RATIO[0] <= ratio <= GATE_RATIO[1]
              and drift <= GATE_BBOX_PX)
        report["shots"][name] = {
            "rmse_px": round(float(np.mean(errs)), 2),
            "gt_frame_diff": round(float(np.mean(gd)), 2),
            "model_frame_diff": round(float(np.mean(md)), 2),
            "continuity_ratio": round(ratio, 2),
            "bbox_drift_px": round(drift, 1),
            "pass": ok,
        }
    gaps = {n: r for n, r in report["shots"].items() if not r["pass"]}
    report["gates"] = {
        "all_finite": all_finite,
        "max_rmse_px<=8": max(r["rmse_px"] for r in report["shots"].values()) <= GATE_RMSE_PX,
        "continuity_ratio_in_0.75..1.25": all(GATE_RATIO[0] <= r["continuity_ratio"] <= GATE_RATIO[1] for r in report["shots"].values()),
        "max_bbox_drift_px<=24": max(r["bbox_drift_px"] for r in report["shots"].values()) <= GATE_BBOX_PX,
    }
    report["gates"]["PASS"] = bool(all_finite and report["gates"]["max_rmse_px<=8"]
                                   and report["gates"]["continuity_ratio_in_0.75..1.25"]
                                   and report["gates"]["max_bbox_drift_px<=24"])
    report["failing_shots"] = list(gaps)
    json.dump(report, open(os.path.join(args.out, f"eval_{args.tag}.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
