#!/usr/bin/env python3
"""Hayate v0.1 — training script (designed for a 2-core CPU GitHub Actions runner).

The model learns to output the complete vector-stroke drawing (every point of
every stroke slot) from a style latent z and a frame time t.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F

from hayate.gen import build, controls_from_latent, flatten, slot_meta, unflatten
from hayate.model import HayateNet, count_params
from hayate.render import make_gif, make_montage, plot_loss, render_slots

# fixed latent used for the growth log / hero frames (chosen by the author)
Z_STAR = np.array([0.42, 0.30, -0.35, 0.15, 0.55, 0.10, 0.20, 0.35], dtype=np.float32)
FRAME_TIMES = [0.0, 0.5, 1.0]


def norm(v):
    return np.asarray(v, np.float32) / 256.0 - 1.0


def denorm(v):
    return (np.asarray(v, np.float32) + 1.0) * 256.0


def make_dataset(n: int, seed: int, log=print):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, 8)).astype(np.float32)
    tt = rng.random(n).astype(np.float32)
    key_idx = rng.random(n) < 0.34
    keys = np.array(FRAME_TIMES, np.float32)
    tt[key_idx] = keys[rng.integers(0, 3, int(key_idx.sum()))]

    t0 = time.time()
    meta = None
    Y = None
    for i in range(n):
        slots = build(controls_from_latent(Z[i], float(tt[i])))
        if i == 0:
            meta = slot_meta(slots)
            Y = np.zeros((n, sum(m["n"] for m in meta) * 2), np.float32)
        Y[i] = norm(flatten(slots))
        if i % 1000 == 0:
            log(f"  data  {i:5d}/{n}  ({time.time() - t0:.0f}s)")
    log(f"  data done: {n} samples, dim={Y.shape[1]}, {time.time() - t0:.1f}s")
    return Z, tt, Y, meta


def sample_slots(model, z, t, meta):
    model.eval()
    with torch.no_grad():
        zt = torch.tensor(np.asarray(z, np.float32)[None, :])
        tt = torch.tensor([[float(t)]], dtype=torch.float32)
        vec = model(zt, tt)[0].numpy()
    return unflatten(denorm(vec), meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--dataset", type=int, default=6144)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=256)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t_start = time.time()

    out = args.out
    for sub in ("frames", "growth", "variety"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    print("== 1. generating the ninja stroke dataset ==")
    Z, T, Y, meta = make_dataset(args.dataset, args.seed)
    D = Y.shape[1]
    json.dump(meta, open(os.path.join(out, "slot_template.json"), "w"))
    json.dump(
        {"z_star": Z_STAR.tolist(), "frame_times": FRAME_TIMES},
        open(os.path.join(out, "hero_latent.json"), "w"),
    )

    Zt = torch.from_numpy(Z)
    Tt = torch.from_numpy(T).unsqueeze(-1)
    Yt = torch.from_numpy(Y)

    model = HayateNet(z_dim=8, out_dim=D, hidden=args.hidden)
    n_params = count_params(model)
    print(f"== 2. HayateNet: {n_params:,} params, output dim {D} ==")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = args.dataset // args.batch
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_steps, eta_min=1e-5
    )

    # epochs at which we render a growth-log tile (same z_star, t=0.5)
    snap_epochs = sorted(
        set([0, 1, 2, 4, 8, 16, 32, 64, 100, args.epochs] + [args.epochs // 2])
    )
    snap_files = []

    def snapshot(ep):
        slots = sample_slots(model, Z_STAR, 0.5, meta)
        img = render_slots(slots, scale=2, seed=1700)  # same jitter seed every time
        fn = os.path.join(out, "growth", f"epoch_{ep:03d}.png")
        img.save(fn)
        snap_files.append((ep, fn))
        print(f"  [snapshot] epoch {ep} -> {fn}")

    history = []
    step = 0
    print("== 3. training ==")
    snapshot(0)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(args.dataset)
        for bi in range(steps_per_epoch):
            idx = perm[bi * args.batch : (bi + 1) * args.batch]
            # mix in a little fresh t noise so the time axis stays smooth/continuous
            t_jit = (Tt[idx] + torch.empty_like(Tt[idx]).uniform_(-0.03, 0.03)).clamp(0, 1)
            pred = model(Zt[idx], t_jit)
            loss = F.mse_loss(pred, Yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 10 == 0 or step == 1:
                history.append((step, float(loss.item())))
            if step % 200 == 0:
                print(
                    f"  epoch {ep:3d}/{args.epochs} step {step:4d} "
                    f"loss {loss.item():.5f} lr {sched.get_last_lr()[0]:.2e} "
                    f"({time.time() - t_start:.0f}s)"
                )
        if ep in snap_epochs:
            snapshot(ep)

    train_time = time.time() - t_start
    print(f"== training done in {train_time:.0f}s; final loss {history[-1][1]:.5f} ==")

    # ------------------------------------------------------------------ model file
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"z_dim": 8, "hidden": args.hidden, "out_dim": D},
            "version": "0.1",
            "stage": "genin",
        },
        os.path.join(out, "hayate_v0.1.pt"),
    )

    # ------------------------------------------------------------------ hero frames
    frames = []
    for i, t in enumerate(FRAME_TIMES):
        slots = sample_slots(model, Z_STAR, t, meta)
        img = render_slots(slots, scale=2, seed=2718 + i)
        img.save(os.path.join(out, "frames", f"frame_{i + 1}.png"))
        frames.append(img)
    make_gif(frames, os.path.join(out, "hayate_v0.1_3frames.gif"), duration=420)
    make_montage(
        frames,
        ["Frame 1 · t=0.00 · ready", "Frame 2 · t=0.50 · breath", "Frame 3 · t=1.00 · seal!"],
        os.path.join(out, "hayate_v0.1_frames.png"),
        cols=3,
        tile_size=520,
        title="HAYATE v0.1  ·  3-frame test  ·  ninja stroke model",
        subtitle="same latent z, frame time t = 0.00 / 0.50 / 1.00  —  output is pure vector strokes, hand-jittered by the renderer",
    )

    # ------------------------------------------------------------------ growth log montage
    tiles, labels = [], []
    for ep, fn in snap_files:
        tiles.append(Image.open(fn).convert("RGB"))
        labels.append("epoch 0 · random init" if ep == 0 else f"epoch {ep}")
    make_montage(
        tiles,
        labels,
        os.path.join(out, "hayate_v0.1_growth.png"),
        cols=4,
        tile_size=380,
        title="HAYATE v0.1  ·  growth log  ·  from ink-blot to ninja",
        subtitle="one fixed latent z, frame t=0.50, snapshots during the GitHub Actions training run",
    )

    # ------------------------------------------------------------------ variety
    rng = np.random.default_rng(args.seed + 7)
    vt, vl = [], []
    for k in range(4):
        zk = rng.standard_normal(8).astype(np.float32)
        slots = sample_slots(model, zk, 0.5, meta)
        img = render_slots(slots, scale=2, seed=3300 + k)
        img.save(os.path.join(out, "variety", f"z_{k + 1}.png"))
        vt.append(img)
        vl.append(f"z sample #{k + 1}")
    make_montage(
        vt,
        vl,
        os.path.join(out, "hayate_v0.1_variety.png"),
        cols=4,
        tile_size=380,
        title="HAYATE v0.1  ·  one model, many ninjas  ·  latent z sampling",
        subtitle="different random z ~ N(0, I), frame t=0.50",
    )

    # ------------------------------------------------------------------ loss chart + metrics
    plot_loss(history, os.path.join(out, "hayate_v0.1_loss.png"))
    metrics = {
        "model": "Hayate v0.1",
        "stage": "genin",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "params": n_params,
        "output_dim": int(D),
        "dataset": args.dataset,
        "epochs": args.epochs,
        "batch": args.batch,
        "steps": step,
        "final_loss": history[-1][1],
        "best_loss": min(h[1] for h in history),
        "wall_time_s": round(time.time() - t_start, 1),
        "torch": torch.__version__,
    }
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    json.dump(history, open(os.path.join(out, "loss_history.json"), "w"))
    print("== metrics ==")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()