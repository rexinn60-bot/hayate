#!/usr/bin/env python3
"""Pack a compact docs bundle (resized previews + metrics + checkpoint) from a training output dir."""

from __future__ import annotations

import argparse
import json
import os
import shutil

from PIL import Image

from hayate.gen_v2 import SHOT_NAMES


def small_gif(frame_paths, dst, size=480, colors=64):
    ims = [Image.open(f).convert("RGB").resize((size, size), Image.LANCZOS).quantize(colors=colors) for f in frame_paths]
    ims[0].save(dst, save_all=True, append_images=ims[1:], duration=200, loop=0, optimize=True)


def shrink(src, dst, width=1500):
    im = Image.open(src).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(dst, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--tag", default="v0.2")
    ap.add_argument("--dst", default="out_docs")
    args = ap.parse_args()
    tag, out, dst = args.tag, args.out, args.dst
    os.makedirs(os.path.join(dst, "v2"), exist_ok=True)

    for fn in (f"hayate_{tag}_six_views.png", f"hayate_{tag}_limit_test.png",
               f"hayate_{tag}_ood_stress.png", f"hayate_{tag}_growth.png"):
        p = os.path.join(out, fn)
        if os.path.exists(p):
            shrink(p, os.path.join(dst, fn), 1500)
    p = os.path.join(out, f"hayate_{tag}_loss.png")
    if os.path.exists(p):
        shutil.copy2(p, os.path.join(dst, os.path.basename(p)))

    for name in SHOT_NAMES:
        p = os.path.join(out, "v2", f"shot_{name}.png")
        if os.path.exists(p):
            shrink(p, os.path.join(dst, "v2", f"shot_{name}.png"), 1400)
        fr = [os.path.join(out, "frames", f"{name}_{k + 1}.png") for k in range(8)]
        if all(os.path.exists(f) for f in fr):
            small_gif(fr, os.path.join(dst, "v2", f"shot_{name}.gif"))
        else:
            g = os.path.join(out, "v2", f"shot_{name}.gif")
            if os.path.exists(g):
                shutil.copy2(g, os.path.join(dst, "v2", f"shot_{name}.gif"))

    for fn in ("metrics.json", f"eval_{tag}.json", "loss_history.json", "slot_template.json", "hero_latent.json"):
        p = os.path.join(out, fn)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(dst, fn))
    pt = os.path.join(out, f"hayate_{tag}.pt")
    if os.path.exists(pt):
        shutil.copy2(pt, os.path.join(dst, f"hayate_{tag}.pt"))

    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dst) for f in fs)
    print(f"docs bundle: {total / 1048576:.1f} MB")
    print(json.dumps(sorted(os.listdir(dst))))


if __name__ == "__main__":
    main()
