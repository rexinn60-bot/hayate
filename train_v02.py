#!/usr/bin/env python3
"""Hayate v0.2 (Chunin) — scene & anime-camera training script.

Trains the same tiny MLP architecture on the harder v0.2 grammar:
  input : z(8) + t(1) + camera(7) + shot one-hot(6)  = 22 dims
  output: 122 stroke slots / 1666 vector points      = 3332 dims
Shots: hero, low_angle, close_up, high_angle, action_wide, moon_night
8 frames per shot (t = k/7).

--cam-jitter P adds camera-space augmentation: with probability P the camera
amplitude (zoom/pan/roll/yaw/pitch/f) is perturbed by a triangular distribution
reaching ~1.4-1.6x wider than the presets, so the model generalises across views.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from hayate.gen import flatten, slot_meta, unflatten
from hayate.gen_v2 import N_FRAMES, SHOTS, SHOT_NAMES, build_v2, cam_at, cond_vec
from hayate.model import HayateNet, count_params
from hayate.render import make_gif, make_montage, plot_loss, render_slots

Z_STAR = np.array([0.42, 0.30, -0.35, 0.15, 0.55, 0.10, 0.20, 0.35], dtype=np.float32)
IN_DIM = 22
FRAME_TS = [round(i / (N_FRAMES - 1), 4) for i in range(N_FRAMES)]

_DIM = 0  # set in main() before the fork pool is created


def _norm(v):
    return np.asarray(v, np.float32) / 256.0 - 1.0


def denorm(v):
    return (np.asarray(v, np.float32) + 1.0) * 256.0


def _cam_from_row(row):
    return dict(zoom=float(row[0]), pan=(float(row[1]), float(row[2])), roll=float(row[3]),
                yaw=float(row[4]), pitch=float(row[5]), f=float(row[6]))


def _build_chunk(args):
    zs, ts, shots, cams = args
    out = np.zeros((len(ts), _DIM), np.float32)
    for i in range(len(ts)):
        cam = _cam_from_row(cams[i]) if cams is not None else None
        slots = build_v2(zs[i], float(ts[i]), int(shots[i]), cam)
        out[i] = _norm(flatten(slots))
    return out


def make_dataset(n: int, seed: int, workers: int, cam_jitter: float = 0.0, log=print):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, 8)).astype(np.float32)
    shots = rng.integers(0, len(SHOTS), n).astype(np.int32)
    t = rng.random(n).astype(np.float32)
    keys = np.array(FRAME_TS, np.float32)
    mask = rng.random(n) < 0.55
    t[mask] = keys[rng.integers(0, N_FRAMES, int(mask.sum()))]

    C = np.zeros((n, IN_DIM), np.float32)
    cams = np.zeros((n, 7), np.float32)
    for i in range(n):
        si = int(shots[i])
        ti = float(t[i])
        cam = cam_at(si, ti)
        if cam_jitter > 0 and rng.random() < cam_jitter:
            # triangular perturbation in [-1, 1] (peak at 0): keeps the preset shots
            # crisp while reaching 1.4x–1.6x wider camera space than the presets
            tri = lambda: float(rng.random() + rng.random() - 1.0)
            cam = dict(
                zoom=cam["zoom"] * (1.0 + 0.42 * tri()),
                pan=(cam["pan"][0] + 16.0 * tri(), cam["pan"][1] + 16.0 * tri()),
                roll=cam["roll"] + 0.28 * tri(),
                yaw=cam["yaw"] + 0.22 * tri(),
                pitch=cam["pitch"] + 0.26 * tri(),
                f=cam["f"] * (1.0 + 0.28 * tri()),
            )
        cams[i] = [cam["zoom"], cam["pan"][0], cam["pan"][1], cam["roll"], cam["yaw"], cam["pitch"], cam["f"]]
        C[i] = cond_vec(Z[i], ti, si, cam)

    t0 = time.time()
    idx_chunks = np.array_split(np.arange(n), workers * 10)
    jobs = [(Z[idx], t[idx], shots[idx], cams[idx]) for idx in idx_chunks]
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("fork")) as ex:
        parts = list(ex.map(_build_chunk, jobs))
    Y = np.concatenate(parts, 0)
    log(f"  data done: {n} samples, dim={Y.shape[1]}, {time.time() - t0:.1f}s ({workers} workers)")
    return C, Y


def sample_slots(model, z, t, shot_idx, meta):
    model.eval()
    with torch.no_grad():
        c = torch.tensor(cond_vec(z, t, shot_idx))[None, :]
        vec = model(c, torch.zeros(1, 1))[0].numpy()
    return unflatten(denorm(vec), meta)


def main():
    global _DIM
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_v02")
    ap.add_argument("--tag", default="v0.2")
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--dataset", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=320)
    ap.add_argument("--cam-jitter", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    args = ap.parse_args()
    tag = args.tag

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t_start = time.time()

    out = args.out
    for sub in ("frames", "growth", "v2"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    probe = build_v2(Z_STAR, 0.5, 0)
    meta = slot_meta(probe)
    _DIM = sum(m["n"] for m in meta) * 2
    print(f"== {tag}: {len(meta)} slots, output dim {_DIM} ==")
    json.dump(meta, open(os.path.join(out, "slot_template.json"), "w"))
    json.dump({"z_star": Z_STAR.tolist(), "frame_times": FRAME_TS, "shots": SHOT_NAMES},
              open(os.path.join(out, "hero_latent.json"), "w"))

    print("== 1. generating the scene/camera stroke dataset ==")
    C, Y = make_dataset(args.dataset, args.seed, args.workers, args.cam_jitter)
    Ct = torch.from_numpy(C)
    Yt = torch.from_numpy(Y)

    model = HayateNet(z_dim=IN_DIM, out_dim=_DIM, hidden=args.hidden)
    n_params = count_params(model)
    print(f"== 2. HayateNet {tag}: {n_params:,} params (in {IN_DIM}, out {_DIM}) ==")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = args.dataset // args.batch
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    snap_epochs = sorted(set([0, 1, 2, 4, 8, 16, 32, 64, 120, args.epochs]))
    snap_files = []

    def snapshot(ep):
        slots = sample_slots(model, Z_STAR, 0.5, 0, meta)
        img = render_slots(slots, scale=2, seed=1700)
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
            loss = F.mse_loss(model(Ct[idx], torch.zeros(len(idx), 1)), Yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 10 == 0 or step == 1:
                history.append((step, float(loss.item())))
            if step % 400 == 0:
                print(f"  epoch {ep:3d}/{args.epochs} step {step:5d} loss {loss.item():.5f} "
                      f"lr {sched.get_last_lr()[0]:.2e} ({time.time() - t_start:.0f}s)")
        if ep in snap_epochs:
            snapshot(ep)

    print(f"== training done in {time.time() - t_start:.0f}s; final loss {history[-1][1]:.5f} ==")

    torch.save(
        {"state_dict": model.state_dict(),
         "config": {"z_dim": IN_DIM, "hidden": args.hidden, "out_dim": _DIM},
         "version": tag, "stage": "chunin"},
        os.path.join(out, f"hayate_{tag}.pt"),
    )

    # ------------------------------------------------------------ per-shot 8 frames
    for si, name in enumerate(SHOT_NAMES):
        frames = []
        for k, t in enumerate(FRAME_TS):
            slots = sample_slots(model, Z_STAR, t, si, meta)
            img = render_slots(slots, scale=2, seed=4100 + si * 13 + k)
            img.save(os.path.join(out, "frames", f"{name}_{k + 1}.png"))
            frames.append(img)
        gif_frames = [im.resize((640, 640), Image.LANCZOS) for im in frames]
        make_gif(gif_frames, os.path.join(out, "v2", f"shot_{name}.gif"), duration=200)
        make_montage(
            frames,
            [f"t={t:.2f}" for t in FRAME_TS],
            os.path.join(out, "v2", f"shot_{name}.png"),
            cols=4, tile_size=380,
            title=f"HAYATE {tag}  ·  shot: {name}  ·  8 frames",
            subtitle="same latent z, frame time t = 0.00 → 1.00  (ready → crouch → windup → throw → recover → seal → shuriken → pose)",
        )

    # ------------------------------------------------------------ six views board
    tv, lv = [], []
    t_board = 3 / 7
    for si, name in enumerate(SHOT_NAMES):
        slots = sample_slots(model, Z_STAR, t_board, si, meta)
        img = render_slots(slots, scale=2, seed=5200 + si)
        tv.append(img)
        lv.append(f"{name}  ·  t=0.43")
    make_montage(
        tv, lv, os.path.join(out, f"hayate_{tag}_six_views.png"),
        cols=3, tile_size=480,
        title=f"HAYATE {tag}  ·  one ninja, six anime cameras",
        subtitle="same latent z, same moment t=0.43 — only the camera rig & shot code change",
    )

    # ------------------------------------------------------------ limit test board
    picks = [("low_angle", 1.0), ("close_up", 1.0), ("high_angle", 3 / 7),
             ("action_wide", 4 / 7), ("moon_night", 6 / 7), ("hero", 1.0)]
    tl, ll = [], []
    for i, (name, t) in enumerate(picks):
        si = SHOT_NAMES.index(name)
        slots = sample_slots(model, Z_STAR, t, si, meta)
        img = render_slots(slots, scale=2, seed=6100 + i)
        tl.append(img)
        ll.append(f"{name}  ·  t={t:.2f}  ·  hardest frame")
    make_montage(
        tl, ll, os.path.join(out, f"hayate_{tag}_limit_test.png"),
        cols=3, tile_size=480,
        title=f"HAYATE {tag}  ·  limit test — peak frames of the hardest shots",
        subtitle="can the 1.3M-param stroke decoder hold up at max difficulty?",
    )

    # ------------------------------------------------------------ growth + loss + metrics
    tiles, labels = [], []
    for ep, fn in snap_files:
        tiles.append(Image.open(fn).convert("RGB"))
        labels.append("epoch 0 · random init" if ep == 0 else f"epoch {ep}")
    make_montage(
        tiles, labels, os.path.join(out, f"hayate_{tag}_growth.png"),
        cols=5, tile_size=330,
        title=f"HAYATE {tag}  ·  growth log  ·  hero shot, t=0.50",
        subtitle="same fixed latent z, snapshots during the GitHub Actions training run",
    )
    plot_loss(history, os.path.join(out, f"hayate_{tag}_loss.png"), title=f"HAYATE {tag} · training loss")

    metrics = {
        "model": f"Hayate {tag}",
        "stage": "chunin",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "params": n_params,
        "input_dim": IN_DIM,
        "output_dim": int(_DIM),
        "slots": len(meta),
        "shots": SHOT_NAMES,
        "frames_per_shot": N_FRAMES,
        "cam_jitter": args.cam_jitter,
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
