"""Hayate v0.2 (Chunin) — scene & anime-camera grammar.

Builds on the v0.1 stroke grammar (hayate/gen.py) and adds:

* a tiny 3D-ish **camera rig**: zoom / pan / dutch roll / yaw / pitch /
  perspective — every character stroke is projected through it;
* six **shots**: hero (v0.1 baseline), low_angle, close_up, high_angle,
  action_wide, moon_night;
* fixed **scene slot banks** (background + foreground effects): moon, clouds,
  shadow, speed lines, manga focus lines, flying kunai, dust, leaves;
* an 8-frame choreography (ready → crouch → windup → throw → recover →
  seal → shuriken → final pose).

Everything is still a fixed-order list of vector stroke slots, so the same
kind of tiny MLP can learn it end-to-end: (z, t, cam, shot one-hot) → points.
"""

from __future__ import annotations

import numpy as np

from .gen import INK, METAL, build as build_v1, circle, resample

# ------------------------------------------------------------------ palette
MOON = (247, 230, 158)
CLOUD = (250, 251, 253)
DUST = (222, 214, 198)
SHADOW = (176, 170, 156)
LEAF = (112, 148, 96)

N_FRAMES = 8


# ------------------------------------------------------------------ helpers
def key(t: float, pts) -> float:
    """Smooth keyframe curve: pts = [(t0, v0), (t1, v1), ...]."""
    if t <= pts[0][0]:
        return float(pts[0][1])
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t <= t1:
            k = (t - t0) / (t1 - t0 + 1e-12)
            k = k * k * (3.0 - 2.0 * k)
            return float(v0 + (v1 - v0) * k)
    return float(pts[-1][1])


def _deg(n):
    return np.tile(np.array([[256.0, 256.0]]), (n, 1))


def _moon(cx, cy, R):
    return circle((cx, cy), R, 24), circle((cx, cy), R, 24)


def _cloud(cx, cy, w, h):
    a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    r = 1.0 + 0.16 * np.sin(3 * a + 0.7) + 0.08 * np.sin(5 * a)
    pts = np.stack([cx + w / 2 * r * np.cos(a), cy + h / 2 * r * np.sin(a)], 1)
    return resample(pts, 20, closed=True)


def _leaf(cx, cy, ang, s=1.0):
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    px = 10.0 * s * np.cos(a)
    py = 4.5 * s * np.sin(a)
    c, sn = np.cos(ang), np.sin(ang)
    return np.stack([cx + px * c - py * sn, cy + px * sn + py * c], 1)


def _ellipse(cx, cy, rx, ry, n=20):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)


# ------------------------------------------------------------------ shots
# cam values are (value at t=0, value at t=1); pan is ((x0,y0),(x1,y1))
SHOTS = [
    dict(
        name="hero",
        cam=dict(zoom=(1.00, 1.035), pan=((0, 0), (0, -2)), roll=(0.0, 0.0),
                 yaw=(0.0, 0.0), pitch=(0.0, 0.0), f=8.0),
        scene=dict(shadow=(256, 489, 68, 11)),
    ),
    dict(
        name="low_angle",
        cam=dict(zoom=(1.02, 1.08), pan=((0, -66), (0, -72)), roll=(-0.13, -0.16),
                 yaw=(0.16, 0.18), pitch=(-0.32, -0.34), f=1.35),
        scene=dict(
            speed=[(140, 110, 0.0), (238, 90, 0.35), (332, 130, 0.65)],
            dust=[(206, 482), (396, 478), (350, 494)],
            shadow=(302, 490, 80, 13),
        ),
    ),
    dict(
        name="close_up",
        cam=dict(zoom=(2.30, 2.46), pan=((0, 96), (0, 92)), roll=(0.05, 0.04),
                 yaw=(0.24, 0.22), pitch=(0.05, 0.05), f=3.4),
        scene=dict(focus=True),
    ),
    dict(
        name="high_angle",
        cam=dict(zoom=(0.95, 1.00), pan=((0, 18), (0, 22)), roll=(0.11, 0.13),
                 yaw=(-0.18, -0.16), pitch=(0.40, 0.38), f=1.55),
        scene=dict(
            clouds=[(96, 84, 78, 22), (440, 124, 88, 26)],
            speed=[(88, 86, 0.10), (430, 70, 0.45)],
            shadow=(236, 456, 52, 13),
        ),
    ),
    dict(
        name="action_wide",
        cam=dict(zoom=(0.70, 0.76), pan=((-26, 24), (6, 16)), roll=(0.09, 0.12),
                 yaw=(0.20, 0.22), pitch=(-0.04, -0.04), f=1.3),
        scene=dict(
            moon=(398, 112, 50),
            speed=[(38, 70, 0.0), (212, 96, 0.25), (300, 84, 0.5), (392, 110, 0.75)],
            kunai=2,
            dust=[(176, 456), (300, 452), (244, 470)],
            shadow=(242, 466, 44, 9),
            leaves=2,
        ),
    ),
    dict(
        name="moon_night",
        cam=dict(zoom=(0.95, 1.00), pan=((0, 4), (0, 0)), roll=(-0.05, -0.03),
                 yaw=(-0.10, -0.08), pitch=(0.02, 0.02), f=2.6),
        scene=dict(
            moon=(256, 150, 84),
            clouds=[(110, 108, 92, 26), (420, 210, 96, 26)],
            leaves=2,
            shadow=(256, 486, 60, 10),
        ),
    ),
]

SHOT_NAMES = [s["name"] for s in SHOTS]


def cam_at(shot_idx: int, t: float) -> dict:
    d = SHOTS[shot_idx]["cam"]
    out = {}
    for k, v in d.items():
        if k == "pan":
            out[k] = (v[0][0] + (v[1][0] - v[0][0]) * t, v[0][1] + (v[1][1] - v[0][1]) * t)
        elif isinstance(v, (tuple, list)):
            out[k] = v[0] + (v[1] - v[0]) * t
        else:
            out[k] = float(v)
    return out


def cam_apply(pts, cam) -> np.ndarray:
    """Project design-space points (512) through the anime camera rig."""
    P = (np.asarray(pts, float) - 256.0) / 256.0
    x, y = P[..., 0], P[..., 1]
    z = np.zeros_like(x)

    cy, sy = np.cos(cam["yaw"]), np.sin(cam["yaw"])
    x1 = x * cy + z * sy
    z1 = -x * sy + z * cy

    cp, sp = np.cos(cam["pitch"]), np.sin(cam["pitch"])
    y2 = y * cp - z1 * sp
    z2 = y * sp + z1 * cp

    s = cam["f"] / (cam["f"] + z2)
    x3, y3 = x1 * s, y2 * s

    cr, sr = np.cos(cam["roll"]), np.sin(cam["roll"])
    x4 = x3 * cr - y3 * sr
    y4 = x3 * sr + y3 * cr

    return np.stack(
        [256.0 + cam["zoom"] * 256.0 * x4 + cam["pan"][0],
         256.0 + cam["zoom"] * 256.0 * y4 + cam["pan"][1]],
        -1,
    )


# ------------------------------------------------------------------ choreography
def controls_v2(z, t: float) -> dict:
    """8-frame choreography + style latent -> controls dict for gen.build()."""
    z = np.asarray(z, float).reshape(-1)
    tau = np.tanh(z)

    c = {}
    c["wind"] = 0.55 + 0.35 * tau[0]
    c["scarf_len"] = 1.0 + 0.30 * tau[1]
    c["spike"] = 1.0 + 0.28 * tau[2]
    c["tilt"] = 0.09 * tau[3]
    c["brow"] = 0.55 + 0.35 * tau[4]
    c["eye"] = 1.0 + 0.12 * tau[5]
    c["stance"] = 1.0 + 0.22 * tau[6]
    c["emblem"] = 0.45 * tau[7]

    seal = key(t, [(0.0, 0.0), (0.48, 0.0), (0.70, 1.0), (1.0, 1.0)])
    ku = key(t, [(0.0, 0.0), (0.13, 0.0), (0.30, 1.0), (0.44, 1.0), (0.58, 0.0), (1.0, 0.0)])
    app = key(t, [(0.0, 0.0), (0.72, 0.0), (0.88, 1.0), (1.0, 1.0)])
    body_dy = key(
        t,
        [(0.0, 0.0), (0.14, 5.0), (0.30, -2.0), (0.44, -1.5), (0.58, 0.0),
         (0.71, 2.0), (0.86, 0.0), (1.0, 0.0)],
    )

    c["seal"] = seal
    c["kunai"] = ku
    c["appear"] = app
    c["rot"] = 0.6 + 6.2831 * t
    c["phase"] = 0.7 + 6.4 * t + 0.4 * tau[0]
    c["bob"] = -body_dy
    c["wind_t"] = c["wind"] * (0.8 + 0.45 * t)
    c["head_tilt"] = c["tilt"] - 0.06 * seal
    c["eye_t"] = c["eye"] * (1.0 - 0.15 * seal)
    c["brow_t"] = c["brow"] * (0.8 + 0.4 * seal)
    return c


# ------------------------------------------------------------------ scene bank
# BG slots (7): moon_fill, moon_line, cloud1_fill, cloud1_line, cloud2_fill,
#               cloud2_line, shadow_fill
# FG slots (27): speed1..4 (line), focus1..12 (line),
#                kunai1(fill,line,trail), kunai2(fill,line,trail),
#                dust1..3 (fill), leaf1, leaf2 (fill)
BG_SLOTS = 7
FG_SLOTS = 27
N_SCENE = BG_SLOTS + FG_SLOTS  # 34


def _mk(kind, color, pts, n, w=0.0, alpha=255):
    return dict(kind=kind, color=tuple(int(c) for c in color), alpha=int(alpha),
                w=float(w), pts=resample(pts, n, closed=True))


def scene_bg(shot_idx: int, t: float) -> list:
    sc = SHOTS[shot_idx]["scene"]
    out = []

    # moon
    if sc.get("moon"):
        cx, cy, R = sc["moon"]
        f, l = _moon(cx, cy, R)
        out.append(_mk("fill", MOON, f, 24))
        out.append(_mk("line", INK, l, 24, w=3.2))
    else:
        out.append(_mk("fill", MOON, _deg(24), 24))
        out.append(_mk("line", INK, _deg(24), 24, w=3.2))

    # clouds (drift slowly to the left)
    clouds = sc.get("clouds") or [None, None]
    for i in range(2):
        if i < len(clouds) and clouds[i]:
            cx, cy, w, h = clouds[i]
            cx = cx - 26.0 * t * (1 if i == 0 else 0.7)
            poly = _cloud(cx, cy, w, h)
            out.append(_mk("fill", CLOUD, poly, 20))
            out.append(_mk("line", INK, poly, 20, w=2.8))
        else:
            out.append(_mk("fill", CLOUD, _deg(20), 20))
            out.append(_mk("line", INK, _deg(20), 20, w=2.8))

    # ground shadow
    if sc.get("shadow"):
        cx, cy, rx, ry = sc["shadow"]
        out.append(_mk("fill", SHADOW, _ellipse(cx, cy, rx, ry, 20), 20, alpha=120))
    else:
        out.append(_mk("fill", SHADOW, _deg(20), 20, alpha=120))
    return out


def scene_fg(shot_idx: int, t: float) -> list:
    sc = SHOTS[shot_idx]["scene"]
    out = []

    # ---- 4 speed lines
    speed = sc.get("speed") or []
    for j in range(4):
        if j < len(speed):
            y, ln, ph = speed[j]
            xe = 540.0 - 190.0 * ((t * 1.05 + ph) % 1.0)
            xs = xe - ln
            line = np.array([[xs, y], [xe, y]])
            out.append(_mk("line", INK, line, 8, w=3.0))
        else:
            out.append(_mk("line", INK, _deg(8), 8, w=3.0))

    # ---- 12 manga focus lines
    if sc.get("focus"):
        cx, cy = 256.0, 250.0
        for j in range(12):
            a = np.deg2rad(j * 30 + 15)
            r0 = 122.0 + 14.0 * np.sin(j * 1.7) + 9.0 * np.sin(2 * np.pi * 2.0 * t + j * 0.8)
            r1 = 560.0
            p0 = (cx + r0 * np.cos(a), cy + r0 * np.sin(a))
            p1 = (cx + r1 * np.cos(a), cy + r1 * np.sin(a))
            out.append(_mk("line", INK, np.stack([p0, p1]), 6, w=3.2))
    else:
        for j in range(12):
            out.append(_mk("line", INK, _deg(6), 6, w=3.2))

    # ---- 2 flying kunai (only in action_wide), launched at t~0.44
    nk = sc.get("kunai", 0)
    for k in range(2):
        if k < nk:
            start = 0.44 + 0.05 * k
            u = float(np.clip((t - start) / 0.42, 0.0, 1.0))
            active = t >= start
            if active:
                x0, y0 = 150.0 + 8 * k, 304.0 + 26 * k
                x1, y1 = 26.0, 150.0 - 30.0 * k
                px = x0 + (x1 - x0) * u
                py = y0 + (y1 - y0) * u - 26.0 * np.sin(np.pi * u)
                dx, dy = x1 - x0, (y1 - y0) - 26.0 * np.pi * np.cos(np.pi * u)
                d = np.array([dx, dy])
                d = d / (np.linalg.norm(d) + 1e-9)
                prp = np.array([-d[1], d[0]])
                s = 0.8
                tip = (px + d[0] * 30 * s, py + d[1] * 30 * s)
                base = (px - d[0] * 6 * s, py - d[1] * 6 * s)
                blade = np.array([tip, (base[0] + prp[0] * 5.5 * s, base[1] + prp[1] * 5.5 * s), base,
                                  (base[0] - prp[0] * 5.5 * s, base[1] - prp[1] * 5.5 * s)])
                trail_a = (px - d[0] * 8 * s, py - d[1] * 8 * s)
                trail_b = (px - d[0] * 54 * s, py - d[1] * 54 * s)
                out.append(_mk("fill", METAL, blade, 12))
                out.append(_mk("line", INK, blade, 12, w=2.6))
                out.append(_mk("line", INK, np.stack([trail_a, trail_b]), 8, w=2.4))
            else:
                out.append(_mk("fill", METAL, _deg(12), 12))
                out.append(_mk("line", INK, _deg(12), 12, w=2.6))
                out.append(_mk("line", INK, _deg(8), 8, w=2.4))
        else:
            out.append(_mk("fill", METAL, _deg(12), 12))
            out.append(_mk("line", INK, _deg(12), 12, w=2.6))
            out.append(_mk("line", INK, _deg(8), 8, w=2.4))

    # ---- 3 dust puffs near the feet
    dust = sc.get("dust") or []
    puff = 0.0
    if dust:
        puff = float(np.sin(np.pi * np.clip((t - 0.02) / 0.42, 0.0, 1.0)) ** 0.7)
    for j in range(3):
        if j < len(dust) and puff > 0.02:
            cx, cy = dust[j]
            out.append(_mk("fill", DUST, _cloud(cx, cy, 46 * puff, 26 * puff), 10, alpha=210))
        else:
            out.append(_mk("fill", DUST, _deg(10), 10, alpha=210))

    # ---- 2 leaves drifting
    nl = sc.get("leaves", 0)
    if nl >= 1:
        out.append(_mk("fill", LEAF, _leaf(392 - 64 * t, 228 - 26 * t + 12 * np.sin(6 * t), 0.5 + 2.4 * t), 8))
    else:
        out.append(_mk("fill", LEAF, _deg(8), 8))
    if nl >= 2:
        out.append(_mk("fill", LEAF, _leaf(132 - 42 * t, 330 - 34 * t + 10 * np.sin(5 * t + 1), -0.4 + 2.0 * t), 8))
    else:
        out.append(_mk("fill", LEAF, _deg(8), 8))
    return out


# ------------------------------------------------------------------ builder
def build_v2(z, t: float, shot_idx: int, cam: dict | None = None) -> list:
    """Full v0.2 stroke list: 7 BG scene slots + 88 character slots + 27 FG slots.

    cam: optional camera override dict (zoom, pan, roll, yaw, pitch, f);
    when None the shot preset's camera trajectory is used.
    """
    c = controls_v2(z, t)
    char_slots = build_v1(c)
    if cam is None:
        cam = cam_at(shot_idx, t)

    out = []
    out.extend(scene_bg(shot_idx, t))
    for s in char_slots:
        out.append(
            dict(kind=s["kind"], color=s["color"], alpha=s["alpha"], w=s["w"],
                 pts=cam_apply(s["pts"], cam))
        )
    out.extend(scene_fg(shot_idx, t))
    return out


def cond_vec(z, t: float, shot_idx: int, cam: dict | None = None) -> np.ndarray:
    """22-dim conditioning vector fed to the network: z(8) + t + cam(7) + shot one-hot(6)."""
    if cam is None:
        cam = cam_at(shot_idx, t)
    onehot = np.zeros(6)
    onehot[shot_idx] = 1.0
    return np.concatenate(
        [
            np.asarray(z, float).reshape(8),
            [float(t)],
            [cam["zoom"], cam["pan"][0] / 256.0, cam["pan"][1] / 256.0, cam["roll"], cam["yaw"],
             cam["pitch"], cam["f"] / 4.0],
            onehot,
        ]
    ).astype(np.float32)