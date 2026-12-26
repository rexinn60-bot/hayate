"""Hayate (疾风) — procedural ninja stroke grammar.

This module is the *data recipe* behind Hayate v0.1: a tiny parametric
"drawing grammar" that turns a style latent code z (8 dims) + a frame time
t in [0, 1] into a fixed-length list of vector stroke slots (polylines &
filled polygons) for a chibi ninja anime character.

The neural model never sees the code below at inference time — it only
learns to reproduce the stroke coordinates directly (see model.py).
"""

from __future__ import annotations

import numpy as np

S = 512.0

# ----------------------------------------------------------------- palette
INK = (32, 32, 40)
SKIN = (255, 228, 205)
HAIR = (40, 49, 80)
BAND = (47, 93, 158)
METAL = (208, 215, 226)
SCARF = (235, 100, 45)
VEST = (56, 66, 92)
PANTS = (43, 52, 74)
SANDAL = (109, 76, 55)
WRAP = (238, 231, 216)
EYE_WHITE = (255, 255, 255)
IRIS = (37, 49, 80)
MASK = (92, 106, 131)
HILT = (76, 52, 48)
BELT = (176, 186, 204)


# ------------------------------------------------------------------ helpers
def smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, k):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * k


def rot(points, angle: float, pivot):
    p = np.asarray(points, float) - np.asarray(pivot, float)
    c, s = np.cos(angle), np.sin(angle)
    x = p[..., 0] * c - p[..., 1] * s
    y = p[..., 0] * s + p[..., 1] * c
    return np.stack([x, y], -1) + np.asarray(pivot, float)


def catmull(points, closed: bool = False, per: int = 10):
    P = np.asarray(points, float)
    if closed:
        P = np.vstack([P[-1], P, P[0], P[1]])
    else:
        P = np.vstack([P[0], P, P[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t = np.linspace(0, 1, per, endpoint=False)[:, None]
        out.append(
            0.5
            * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
        )
    out.append(P[-2][None, :])
    return np.vstack(out)


def resample(pts, n: int, closed: bool = False):
    P = np.asarray(pts, float)
    if closed:
        P = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-9:
        return np.repeat(P[:1], n, axis=0).copy()
    t = np.linspace(0, total, n, endpoint=not closed)
    x = np.interp(t, s, P[:, 0])
    y = np.interp(t, s, P[:, 1])
    return np.stack([x, y], 1)


def bez3(p0, p1, p2, n: int = 20):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.asarray(p, float) for p in (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def circle(c, r: float, n: int = 16, ry: float | None = None, phase: float = 0.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + phase
    rr = r if ry is None else ry
    return np.stack(
        [c[0] + r * np.cos(a), c[1] + rr * np.sin(a)], 1
    )


def roundrect(x0, y0, x1, y1, r: float, n: int = 24):
    pts = []
    for cx, cy, a0 in (
        (x1 - r, y0 + r, -90),
        (x1 - r, y1 - r, 0),
        (x0 + r, y1 - r, 90),
        (x0 + r, y0 + r, 180),
    ):
        for k in range(5):
            a = np.deg2rad(a0 + 90.0 * k / 4.0)
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return resample(np.asarray(pts), n, closed=True)


def ribbon(center, w0: float, w1: float, n: int = 28):
    C = np.asarray(center, float)
    d = np.gradient(C, axis=0)
    L = np.linalg.norm(d, axis=1, keepdims=True)
    L[L < 1e-9] = 1.0
    T = d / L
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    w = np.linspace(w0, w1, len(C))[:, None] * 0.5
    poly = np.vstack([C + N * w, (C - N * w)[::-1]])
    return resample(poly, n, closed=True)


# ------------------------------------------------------------------- canvas
class Canvas:
    """Collects stroke slots in painter's order."""

    def __init__(self):
        self.slots = []

    def fill(self, color, pts, n: int, alpha: int = 255):
        self.slots.append(
            {
                "kind": "fill",
                "color": color,
                "alpha": alpha,
                "w": 0.0,
                "pts": resample(pts, n, closed=True),
            }
        )

    def line(self, pts, w: float = 3.2, n: int = 16, color=INK, closed: bool = False):
        self.slots.append(
            {
                "kind": "line",
                "color": color,
                "alpha": 255,
                "w": float(w),
                "pts": resample(pts, n, closed=closed),
            }
        )


# ----------------------------------------------------------- style controls
def controls_from_latent(z, t: float) -> dict:
    """z: 8-dim latent code. t: frame time in [0, 1] (0, 0.5, 1 = 3 frames)."""
    z = np.asarray(z, float).reshape(-1)
    tau = np.tanh(z)

    c = {}
    c["wind"] = 0.55 + 0.35 * tau[0]
    c["scarf_len"] = 1.0 + 0.30 * tau[1]
    c["spike"] = 1.0 + 0.28 * tau[2]
    c["tilt"] = 0.11 * tau[3]
    c["brow"] = 0.55 + 0.35 * tau[4]
    c["eye"] = 1.0 + 0.12 * tau[5]
    c["stance"] = 1.0 + 0.25 * tau[6]
    c["emblem"] = 0.45 * tau[7]

    s = smoothstep(0.25, 1.0, t)  # hand-seal raise
    c["seal"] = s
    c["kunai"] = smoothstep(0.55, 1.0, t)  # kunai comes out on last frame
    c["appear"] = smoothstep(0.45, 0.95, t)  # shuriken pops in
    c["rot"] = 0.6 + 6.2831 * t
    c["phase"] = 0.7 + 5.0 * t + 0.4 * tau[0]
    c["bob"] = 3.2 * float(np.sin(np.pi * t))
    c["wind_t"] = c["wind"] * (0.8 + 0.4 * t)
    c["head_tilt"] = c["tilt"] - 0.06 * s
    c["eye_t"] = c["eye"] * (1.0 - 0.15 * s)
    c["brow_t"] = c["brow"] * (0.8 + 0.4 * s)
    return c


# ------------------------------------------------------------------- builder
def build(c: dict) -> list:
    """Turn a controls dict into the ordered list of stroke slots."""
    cv = Canvas()

    wind = float(c["wind_t"])
    ph = float(c["phase"])
    sl = float(c["scarf_len"])
    sp = float(c["spike"])
    st = float(c["stance"])
    seal = float(c["seal"])
    ku = float(c["kunai"])
    app = float(c["appear"])
    rot_ = float(c["rot"])
    bob = float(c["bob"])

    pivot = np.array([256.0, 262.0])

    def H(p):
        q = rot(p, float(c["head_tilt"]), pivot)
        return q + np.array([0.0, -bob])

    def B(p):
        return np.asarray(p, float) + np.array([0.0, -bob])

    # ---------------------------------------------------- 1. scarf tail
    u = np.linspace(0, 1, 30)[:, None]
    L = 62 + 96 * sl
    amp = 16 + 30 * wind
    cl = np.concatenate(
        [
            300 + L * u * (0.55 + 0.45 * wind),
            288 - 10 * u + amp * u * np.sin(ph + 4.4 * u),
        ],
        axis=1,
    )
    cl = catmull(cl[::3], per=6)
    tail_poly = ribbon(cl, 23, 6.5, n=28)
    cv.fill(SCARF, tail_poly, 28)
    cv.line(tail_poly, 3.0, 28, closed=True)

    # ---------------------------------------------------- 2. sword hilt
    h0 = B((208, 302))
    h1 = B((176, 246))
    hv = h1 - h0
    hn = hv / (np.linalg.norm(hv) + 1e-9)
    perp = np.array([-hn[1], hn[0]])
    hilt_cl = catmull(np.stack([h0, h0 + hv * 0.5, h1]), per=8)
    cv.fill(HILT, ribbon(hilt_cl, 12, 11, n=12), 12)
    cv.line(ribbon(hilt_cl, 12, 11, n=12), 2.8, 12, closed=True)
    cv.fill(HILT, circle(h1, 7.0, 10), 10)
    cv.line(circle(h1, 7.0, 10), 2.6, 10, closed=True)
    g0 = h0 + perp * 13
    g1 = h0 - perp * 13
    cv.line(np.stack([g0, g0 * 0.5 + g1 * 0.5, g1]), 5.0, 8, color=INK)

    # ---------------------------------------------------- 3-5. legs / sandals / bandages
    spread = (st - 1.0) * 26.0
    leg_l = np.array([[236, 366], [226 - 0.5 * spread, 420], [222 - spread, 466]])
    leg_r = np.array([[276, 366], [286 + 0.5 * spread, 420], [290 + spread, 466]])

    for leg in (leg_l, leg_r):
        cl_leg = catmull(B(leg), per=8)
        poly = ribbon(cl_leg, 34, 22, n=20)
        cv.fill(PANTS, poly, 20)
        cv.line(poly, 3.2, 20, closed=True)

    for leg, sgn in ((leg_l, -1), (leg_r, 1)):
        ankle = B(leg[2])
        cx0 = ankle[0]
        cy0 = ankle[1] + 6
        sand = roundrect(cx0 - 20, cy0, cx0 + 20, cy0 + 23, 8, n=16)
        cv.fill(SANDAL, sand, 16)
        cv.line(sand, 3.0, 16, closed=True)
        # sandal strap
        strap = np.stack([(cx0 - 14, cy0 + 10), (cx0 + 14, cy0 + 10)])
        cv.line(strap, 2.2, 6)

    for leg in (leg_l, leg_r):
        cl_dense = catmull(B(leg), per=16)
        i0 = int(len(cl_dense) * 0.62)
        i1 = int(len(cl_dense) * 0.82)
        sub = cl_dense[i0:i1]
        d = sub[-1] - sub[0]
        d = d / (np.linalg.norm(d) + 1e-9)
        nrm = np.array([-d[1], d[0]])
        w0, w1 = 25.0, 23.5
        band = np.vstack(
            [sub + nrm * w0 / 2, (sub - nrm * w1 / 2)[::-1]]
        )
        band = resample(band, 14, closed=True)
        cv.fill(WRAP, band, 14)
        cv.line(band, 2.3, 14, closed=True)

    # ---------------------------------------------------- 6. torso
    torso = catmull(
        B(np.array([[206, 300], [306, 300], [300, 336], [291, 350], [221, 350], [212, 336]])),
        closed=True,
        per=8,
    )
    cv.fill(VEST, torso, 28)
    cv.line(torso, 3.4, 28, closed=True)
    zip_l = B(np.array([[256, 304], [256, 348]]))
    cv.line(zip_l, 2.4, 10)
    # shoulder seam hints
    cv.line(B(np.array([[214, 310], [244, 306]])), 2.0, 8)
    cv.line(B(np.array([[298, 310], [268, 306]])), 2.0, 8)

    # ---------------------------------------------------- 7. belt
    belt = roundrect(220, 349 - bob, 292, 363 - bob, 4, n=16)
    cv.fill(BELT, belt, 16)
    cv.line(belt, 2.6, 16, closed=True)
    buckle = roundrect(250, 351 - bob, 262, 361 - bob, 2, n=8)
    cv.fill(METAL, buckle, 8)
    cv.line(buckle, 2.0, 8, closed=True)

    # ---------------------------------------------------- 8. arm R (hand seal)
    S_R = np.array([304.0, 306.0])
    kk = seal * seal * (3 - 2 * seal)
    eR = lerp((328, 346), (362, 326), kk)
    wR = lerp((324, 386), (354, 276), kk)
    hR = lerp((326, 402), (352, 262), kk)
    arm_r = catmull(B(np.stack([S_R, eR, wR])), per=8)
    armr_poly = ribbon(arm_r, 26, 18, n=20)
    cv.fill(VEST, armr_poly, 20)
    cv.line(armr_poly, 3.0, 20, closed=True)
    f1a = B(hR) + np.array([-4.0, -4.0])
    f1b = B(hR) + lerp(np.array([0.0, 0.0]), np.array([-8.0, -32.0]), kk)
    f2a = B(hR) + np.array([3.0, -4.0])
    f2b = B(hR) + lerp(np.array([0.0, 0.0]), np.array([4.0, -34.0]), kk)
    cv.line(np.stack([f1a, f1b]), 4.0, 8, color=INK)
    cv.line(np.stack([f2a, f2b]), 4.0, 8, color=INK)
    handR = circle(B(hR), 11.5, 14)
    cv.fill(SKIN, handR, 14)
    cv.line(handR, 2.8, 14, closed=True)

    # ---------------------------------------------------- 9-10. arm L + kunai
    S_L = np.array([208.0, 306.0])
    kk2 = ku * ku * (3 - 2 * ku)
    eL = lerp((184, 344), (168, 332), kk2)
    wL = lerp((190, 386), (128, 310), kk2)
    hL = lerp((192, 402), (116, 302), kk2)
    arm_l = catmull(B(np.stack([S_L, eL, wL])), per=8)
    arml_poly = ribbon(arm_l, 26, 18, n=20)
    cv.fill(VEST, arml_poly, 20)
    cv.line(arml_poly, 3.0, 20, closed=True)
    handL = circle(B(hL), 11.5, 14)
    cv.fill(SKIN, handL, 14)
    cv.line(handL, 2.8, 14, closed=True)

    d = np.array([-0.52, -0.854])
    d = d / np.linalg.norm(d)
    prp = np.array([-d[1], d[0]])
    tip = B(hL) + d * (64 * ku)
    base = B(hL) + d * (10 * ku)
    blade = np.array([tip, base + prp * 7 * ku, base, base - prp * 7 * ku])
    cv.fill(METAL, blade, 12)
    cv.line(blade, 2.6, 12, closed=True)
    cv.line(np.stack([B(hL), B(hL) - d * (16 * ku)]), 6.0, 8, color=HILT)
    ring_c = B(hL) - d * (20 * ku)
    ring = circle(ring_c, max(0.01, 5.0 * ku), 10)
    cv.line(ring, 2.6, 10, closed=True)

    # ---------------------------------------------------- 11. shuriken
    sc = np.array([390.0, 124.0]) + np.array([0.0, -bob * 0.5])
    star = []
    for i in range(8):
        a = rot_ + i * np.pi / 4
        r = 24 * app if i % 2 == 0 else 8.5 * app
        star.append((sc[0] + r * np.cos(a), sc[1] + r * np.sin(a)))
    star = resample(np.asarray(star), 16, closed=True)
    cv.fill(METAL, star, 16)
    cv.line(star, 2.8, 16, closed=True)
    cv.fill(INK, circle(sc, max(0.01, 3.0 * app), 8), 8)

    # ---------------------------------------------------- 12. head
    face = np.array(
        [[190, 132], [256, 102], [322, 132], [338, 168], [332, 212], [300, 250],
         [256, 272], [212, 250], [180, 212], [174, 168]]
    )
    face_poly = resample(catmull(H(face), closed=True, per=8), 28, closed=True)
    cv.fill(SKIN, face_poly, 28)
    cv.line(face_poly, 3.4, 28, closed=True)

    eyeT = float(c["eye_t"])

    def eye(side: int):
        cx = 256 + side * 35.0
        cy = 212.0
        rx, ry = 16.5, 20.5 * eyeT
        white = H(circle((cx, cy), rx, 16, ry=ry))
        cv.fill(EYE_WHITE, white, 16)
        # upper lash arc (outer corner flick)
        angs = np.deg2rad(np.linspace(165, 15, 14))
        lash = np.stack([cx + rx * np.cos(angs), cy - ry * np.sin(angs)], 1)
        flick = lash[0] + np.array([side * 6.0, -3.0])
        lash = np.vstack([flick[None, :], lash])
        cv.line(H(lash), 4.8, 14)
        # iris + highlight
        ic = (cx + 1.5, cy + 2.0)
        cv.fill(IRIS, H(circle(ic, 8.4, 12)), 12)
        cv.fill(EYE_WHITE, H(circle((cx - 1.8, cy - 3.4), 3.0, 8)), 8)

    eye(-1)
    eye(1)

    # eyebrows
    bt = float(c["brow_t"])
    brow_l = np.array([[200, 177], [220, 179], [240, 183 + 2.5 * bt]])
    brow_r = np.array([[312, 177], [292, 179], [272, 183 + 2.5 * bt]])
    cv.line(H(catmull(brow_l, per=6)), 4.4, 10)
    cv.line(H(catmull(brow_r, per=6)), 4.4, 10)

    # cheek whisker marks (3 per side)
    wl = [
        np.array([[186, 219], [206, 222]]),
        np.array([[184, 227], [206, 229]]),
        np.array([[188, 235], [205, 237]]),
    ]
    for wline in wl:
        cv.line(H(wline), 2.8, 6)
        cv.line(H(np.stack([512 - wline[:, 0], wline[:, 1]], 1)), 2.8, 6)

    # mask
    mask_top = bez3((198, 236), (256, 226), (314, 236), 14)
    mask_side = np.array([[314, 236], [306, 252], [290, 264], [268, 272], [256, 274],
                          [244, 272], [222, 264], [206, 252]])
    mask_poly = resample(H(np.vstack([mask_top, mask_side])), 28, closed=True)
    cv.fill(MASK, mask_poly, 28)
    cv.line(H(mask_top), 3.0, 16)
    cv.line(H(catmull(np.array([[240, 246], [245, 254], [250, 260]]), per=6)), 2.2, 6)
    cv.line(H(catmull(np.array([[272, 246], [267, 254], [262, 260]]), per=6)), 2.2, 6)

    # hair (spiky anime crown)
    hc = (256.0, 186.0)
    spike_pts = []
    n_spikes = 8
    for i in range(n_spikes):
        th0 = 192.0 - i * (204.0 / n_spikes)
        # valley
        ar = np.deg2rad(th0)
        spike_pts.append((hc[0] + 84 * np.cos(ar), hc[1] - 84 * np.sin(ar)))
        # tip
        tht = np.deg2rad(th0 - 11.5)
        var = 0.72 + 0.28 * np.sin(i * 1.9 + 0.6)
        rtip = 84 + 34 * sp * var
        tipx = hc[0] + rtip * np.cos(tht) + wind * 9 * np.sin(ph * 0.8 + i * 0.55)
        tipy = hc[1] - rtip * np.sin(tht) - wind * 2.5 * np.cos(ph * 0.8 + i * 0.55)
        spike_pts.append((tipx, tipy))
    hair_top = np.vstack([np.array([[172, 202]]), np.asarray(spike_pts), np.array([[340, 202]])])
    hair_bottom = np.array([[338, 180], [256, 150], [174, 180]])
    hair_poly = resample(H(np.vstack([hair_top, hair_bottom])), 32, closed=True)
    cv.fill(HAIR, hair_poly, 32)
    cv.line(H(hair_top), 3.2, 32)

    # headband
    band_top = bez3((168, 158), (256, 140), (344, 158), 16)
    band_bot = bez3((168, 182), (256, 164), (344, 182), 16)
    band_poly = resample(H(np.vstack([band_top, band_bot[::-1]])), 24, closed=True)
    cv.fill(BAND, band_poly, 24)
    cv.line(band_poly, 3.2, 24, closed=True)

    # metal plate + emblem
    plate = roundrect(204, 140, 308, 172, 7, n=24)
    cv.fill(METAL, H(plate), 24)
    cv.line(H(plate), 3.0, 24, closed=True)
    inner = roundrect(209, 145, 303, 167, 5, n=20)
    cv.line(H(inner), 1.8, 20, closed=True)
    for rx in (222.0, 256.0, 290.0):
        cv.fill(INK, H(circle((rx, 156), 2.6, 8)), 8)
    tt = np.linspace(0, 1, 20)
    ang = float(c["emblem"]) + tt * 2 * np.pi * 1.75
    rr = 1.3 + 9.0 * tt
    spiral = np.stack([256 + rr * np.cos(ang), 156 + rr * np.sin(ang)], 1)
    cv.line(H(spiral), 2.8, 16)

    # headband tails
    def tail(phase_off, y_off, len_scale):
        uu = np.linspace(0, 1, 18)[:, None]
        Lt = (46 + 34 * sl) * len_scale
        cxy = np.concatenate(
            [
                342 + Lt * uu,
                176 + y_off - (18 + 14 * wind) * uu + (9 + 10 * wind) * uu * np.sin(ph + phase_off + uu * 3.6),
            ],
            1,
        )
        poly = ribbon(catmull(cxy[::3], per=6), 12, 3.5, n=16)
        cv.fill(BAND, H(poly), 16)
        cv.line(H(poly), 2.6, 16, closed=True)

    tail(0.0, -5.0, 1.0)
    tail(1.15, 6.0, 0.85)

    # ---------------------------------------------------- 13. scarf neck wrap
    wrap = np.array(
        [[188, 282], [200, 268], [232, 262], [256, 264], [280, 262],
         [312, 268], [324, 282], [318, 302], [292, 312], [256, 312],
         [220, 312], [194, 302]]
    )
    wrap_poly = resample(catmull(B(wrap), closed=True, per=8), 24, closed=True)
    cv.fill(SCARF, wrap_poly, 24)
    cv.line(wrap_poly, 3.2, 24, closed=True)
    cv.line(B(catmull(np.array([[212, 284], [238, 292], [262, 292]]), per=6)), 2.4, 10)
    cv.line(B(catmull(np.array([[262, 292], [288, 290], [308, 280]]), per=6)), 2.4, 10)

    return cv.slots

# ------------------------------------------------------- vector (de)serialize
def flatten(slots):
    """Flatten the ordered slots into the 1-D vector the model learns."""
    return np.concatenate([np.asarray(s["pts"], np.float32).reshape(-1) for s in slots])


def slot_meta(slots):
    """Static description of every slot (order, kind, colour, width, point count)."""
    return [
        {
            "kind": s["kind"],
            "color": [int(c) for c in s["color"]],
            "alpha": int(s.get("alpha", 255)),
            "w": float(s["w"]),
            "n": int(np.asarray(s["pts"]).shape[0]),
        }
        for s in slots
    ]


def unflatten(vec, meta):
    """Turn a flat vector (+ slot meta) back into renderable slot dicts."""
    out, i = [], 0
    for m in meta:
        n = m["n"]
        pts = np.asarray(vec[i : i + 2 * n], float).reshape(n, 2)
        i += 2 * n
        out.append(
            {
                "kind": m["kind"],
                "color": tuple(m["color"]),
                "alpha": m["alpha"],
                "w": m["w"],
                "pts": pts,
            }
        )
    assert i == len(vec), (i, len(vec))
    return out
