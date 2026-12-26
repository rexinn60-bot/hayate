"""Hayate — rendering utilities: hand-drawn stroke renderer, GIF, montage, loss chart."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER = (252, 249, 242)
INK = (32, 32, 40)


def _font(size: int, bold: bool = True):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except Exception:
        return ImageFont.load_default()


def _smooth_noise(rng, n: int, amp: float):
    """Low-frequency wobble so lines feel hand-drawn."""
    k = max(3, n // 3)
    ctrl = rng.normal(0.0, amp, size=(k, 2))
    xi = np.linspace(0, k - 1, n)
    idx = np.arange(k)
    return np.stack([np.interp(xi, idx, ctrl[:, 0]), np.interp(xi, idx, ctrl[:, 1])], 1)


def render_slots(slots, scale: int = 2, seed: int = 7, size: int = 512, jitter: float = 1.25):
    """Render the ordered stroke slots into a hand-drawn looking RGB image."""
    W = size * scale
    rng = np.random.default_rng(seed)
    base = Image.new("RGBA", (W, W), PAPER + (255,))

    for i, s in enumerate(slots):
        raw = np.asarray(s["pts"], float)
        ext = float(np.ptp(raw, axis=0).max())
        if ext < 3.5:  # collapsed stroke (hidden kunai / shuriken) -> skip
            continue
        if s["kind"] == "line" and ext < 5.0:  # tiny leftover -> no stray ink dot
            continue
        pts = raw.copy()
        pts = pts + _smooth_noise(rng, len(pts), jitter)
        pts = pts * scale
        if s["kind"] == "fill":
            layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            d = ImageDraw.Draw(layer)
            col = tuple(s["color"]) + (int(s.get("alpha", 255)),)
            d.polygon([tuple(p) for p in pts], fill=col)
            base = Image.alpha_composite(base, layer)
        else:
            d = ImageDraw.Draw(base)
            w = max(1, int(round(s["w"] * scale)))
            col = tuple(s["color"]) + (255,)
            d.line([tuple(p) for p in pts], fill=col, width=w, joint="curve")
            r = w / 2.0
            for p in (pts[0], pts[-1]):
                d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=col)

    img = base.convert("RGB")

    # subtle paper grain + vignette
    arr = np.asarray(img).astype(np.float32)
    grain = np.random.default_rng(seed + 101).normal(0, 2.2, (W, W, 1))
    yy, xx = np.mgrid[0:W, 0:W]
    dist = np.sqrt((xx - W / 2) ** 2 + (yy - W / 2) ** 2) / (W * 0.72)
    vig = (1.0 - 0.055 * dist**2)[..., None]
    arr = np.clip((arr + grain) * vig, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_gif(frames, path, duration: int = 420):
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )


def make_montage(tiles, labels, path, cols: int = 4, title: str | None = None,
                 subtitle: str | None = None, bg=(24, 28, 38), fg=(244, 238, 222),
                 tile_size: int = 400):
    rows = (len(tiles) + cols - 1) // cols
    pad = 26
    head_h = (96 if title else 20) + (34 if subtitle else 0)
    W = cols * tile_size + (cols + 1) * pad
    H = head_h + rows * (tile_size + 44) + pad
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    y = 22
    if title:
        d.text((pad, y), title, font=_font(40), fill=fg)
        y += 58
    if subtitle:
        d.text((pad, y), subtitle, font=_font(21, False), fill=(168, 178, 198))
        y += 34
    top = head_h + 10
    for i, (tile, lab) in enumerate(zip(tiles, labels)):
        r, c = divmod(i, cols)
        x0 = pad + c * (tile_size + pad)
        y0 = top + r * (tile_size + 44)
        img.paste(tile.resize((tile_size, tile_size), Image.LANCZOS), (x0, y0))
        d.text((x0 + 4, y0 + tile_size + 8), lab, font=_font(22), fill=fg)
    img.save(path)
    return img


def plot_loss(history, path, title="HAYATE v0.1 · training loss"):
    """history: list of (step, mse). Draws a log-scale plot with PIL only."""
    W, H = 1280, 660
    img = Image.new("RGB", (W, H), (250, 247, 240))
    d = ImageDraw.Draw(img)
    L, R, T, B = 110, W - 50, 100, H - 80
    d.text((L, 28), title, font=_font(36), fill=INK)
    d.text((L, 72), "MSE on normalised stroke coordinates (log scale) — lower is better",
           font=_font(20, False), fill=(110, 110, 120))

    xs = np.array([h[0] for h in history], float)
    ys = np.array([h[1] for h in history], float)
    ly = np.log10(np.maximum(ys, 1e-8))
    ymin, ymax = float(np.floor(ly.min() * 2) / 2), float(np.ceil(ly.max() * 2) / 2)
    if ymax - ymin < 1:
        ymax = ymin + 1
    xmin, xmax = 0.0, float(xs.max())

    def X(v):
        return L + (v - xmin) / (xmax - xmin + 1e-9) * (R - L)

    def Y(v):
        return B - (v - ymin) / (ymax - ymin + 1e-9) * (B - T)

    # grid + y ticks
    v = ymin
    while v <= ymax + 1e-6:
        yy = Y(v)
        d.line([(L, yy), (R, yy)], fill=(224, 220, 210), width=1)
        d.text((18, yy - 10), f"1e{v:.1f}".replace(".0", ""), font=_font(20, False), fill=(110, 110, 120))
        v += 0.5
    # x ticks
    for k in range(6):
        xv = xmin + (xmax - xmin) * k / 5
        xx = X(xv)
        d.line([(xx, T), (xx, B)], fill=(236, 232, 224), width=1)
        d.text((xx - 22, B + 10), f"{int(xv)}", font=_font(20, False), fill=(110, 110, 120))
    d.text((R - 120, B + 40), "training step", font=_font(20, False), fill=(110, 110, 120))

    # curve
    pts = [(X(x), Y(y)) for x, y in zip(xs, ly)]
    d.line(pts, fill=(235, 100, 45), width=4, joint="curve")
    # final point marker
    fx, fy = pts[-1]
    d.ellipse([fx - 9, fy - 9, fx + 9, fy + 9], fill=(47, 93, 158))
    d.text((min(fx + 14, R - 210), fy - 36), f"final  {ys[-1]:.5f}", font=_font(22), fill=(47, 93, 158))
    img.save(path)
    return img