#!/usr/bin/env python3
"""
generate_data.py - balanced synthetic eccentric-photorefraction dataset, built on the simulator in
"Eccentric photorefraction simulator.html" (same gradient model, zoom, glint pad, pupil margin) and on the real base
pupil images in simulation/.

Every simulated "instance" (one virtual eye) = K consecutive frames (default 5) whose pupil size, exposure, gradient
strength, pupil position and glint position all move SMOOTHLY (drift + gentle curvature, never frame-to-frame random
jumps). Per-frame values are MEASURED on the finished images and aggregated to the same columns as GROUNDED_DATA.csv.

    python generate_data.py --per-class 2000

    simulation_output/
        myopia/  near-emmetropic/  hyperopia/      <instance>_f1.png ... _f5.png
        data.csv                                   one row per instance (GROUNDED_DATA.csv columns + labels)
        frames.csv                                 one row per image (per-frame measurements, movement, controls)

--per-class N = N INSTANCES per category (each with K frames), so the total is 3 x N x K images.

python generate_data.py --per-class 2000 --se-skew 2.2 --color-lut color_lut.npy --overwrite
"""
import argparse, csv, glob, math, os, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

# ================= simulator constants (identical to the HTML) =================
OS, OC, B, MG = 320, 160, 20, 14                 # canvas, centre, vignette, pupil margin to the canvas edge (px)
CLASSES = [("myopia", "MYO"), ("near-emmetropic", "EMM"), ("hyperopia", "HYP")]
NOISE_STD = 0.9                                  # sensor noise of the simulator (canvas view)
# ================= units of GROUNDED_DATA.csv =================================
MM_PER_PX_SOURCE = 2 * 225.0 * math.tan(math.radians(41.0) / 2) / 720.0    # pipeline: 225 mm, VFOV 41 deg, 720p
MM_PER_PX_CANVAS = 1.0 / 13.44                   # canvas scale: the simulator's default 4.5 mm <-> median 12.5 mm of the real data
WORKING_DISTANCE_MM = 225.0
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_RADIUS = 140.0                              # base images are shrunk so the pupil radius is this many px


# ====================================================================== image core (port of the HTML)
def box_blur(a, r):
    r = max(1, int(math.floor(r + 0.5)))
    k = 2 * r + 1
    for _ in range(3):                           # three box passes ~ Gaussian, edge pixels replicated (as in the JS)
        a = cv2.boxFilter(a, -1, (k, k), normalize=True, borderType=cv2.BORDER_REPLICATE)
    return a


def prep(g):
    """Splits a real pupil image into mask, texture layer and glint layer (glint + its streaks). The image's own slow
    gradient is thrown away. g: float32 gray, pupil on black."""
    h, w = g.shape
    m = (g > 8).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    mk = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))) if n > 1 else np.zeros_like(m, bool)
    nb, lb = cv2.connectedComponents((~mk).astype(np.uint8), connectivity=4)        # holes = background not reaching the border
    border = np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]])
    out = np.isin(lb, border) & ~mk
    mf = (~out).astype(np.float32)
    ys, xs = np.nonzero(mf)
    if len(xs) == 0 or len(xs) > 0.8 * h * w:                                       # no black background: assume a centred disc
        yy, xx = np.mgrid[:h, :w]
        mf = (np.hypot(xx - w / 2, yy - h / 2) < 0.45 * min(h, w)).astype(np.float32)
        ys, xs = np.nonzero(mf)
    cx, cy, R = xs.mean(), ys.mean(), math.sqrt(len(xs) / math.pi)
    sat = (g >= 235) & (mf > 0)
    if sat.any():
        gy, gx = np.nonzero(sat)
        gx, gy = gx.mean(), gy.mean()
    else:
        bb = box_blur(g * mf, 3)
        gy, gx = np.unravel_index(np.argmax(bb), bb.shape)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    dx, dy = xx - gx, yy - gy
    zone = ((np.hypot(dx, dy) < .2 * R) | ((abs(dy) < .12 * R) & (abs(dx) < .85 * R)) |
            ((abs(dx) < .1 * R) & (dy < 0) & (dy > -.7 * R))) & (mf > 0)
    zone = zone.astype(np.float32)
    wg = (mf > 0) * (1 - zone)
    num, den, zs = box_blur(g * wg, .25 * R), box_blur(wg, .25 * R), box_blur(zone, .03 * R)
    d = g - num / np.maximum(den, 1e-3)
    tex = np.where(mf > 0, d * (1 - zs), 0).astype(np.float32)
    gli = np.where(mf > 0, d * zs, 0).astype(np.float32)
    return dict(w=w, h=h, g=g, mf=box_blur(mf, 1), tex=tex, gli=gli, cx=cx, cy=cy, R=R, gx=gx, gy=gy,
                ex=float(np.abs(xs - cx).max()) + 2, ey=float(np.abs(ys - cy).max()) + 2)


def flip_source(S):
    """Mirror image of a base (used for the other eye)."""
    T = dict(S)
    for k in ("g", "mf", "tex", "gli"):
        T[k] = np.ascontiguousarray(S[k][:, ::-1])
    T["cx"], T["gx"] = S["w"] - 1 - S["cx"], S["w"] - 1 - S["gx"]
    return T


def clamp_glint(u, v):
    """The glint pad of the simulator: unit circle upwards, only 40 % of it downwards."""
    n = math.hypot(u, v / (0.4 if v > 0 else 1.0))
    return (u / n, v / n) if n > 1 else (u, v)


def _remap(a, mx, my):
    return cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def geometry(S, dia, ox, oy, gu, gv, gr, gfix=False):
    """Everything about one frame that does not depend on gradient strength / exposure (the expensive part)."""
    s = (56 + (dia - 3) / 4.5 * 84) / S["R"]
    s = min(s, (OC - MG) / max(S["ex"], S["ey"]))                               # zoom is capped so the margin always stays
    Rd = s * S["R"]
    sg = (56 + 1.5 / 4.5 * 84) / S["R"] if gfix else s
    lx, ly = OC - MG - S["ex"] * s, OC - MG - S["ey"] * s
    ox, oy = max(-lx, min(lx, ox)), max(-ly, min(ly, oy))                       # keep the pupil off the canvas edge
    Cx, Cy = OC + ox, OC + oy
    Pgx, Pgy = Cx + (S["gx"] - S["cx"]) * s + gu * gr * Rd, Cy + (S["gy"] - S["cy"]) * s + gv * gr * Rd
    yy, xx = np.mgrid[:OS, :OS].astype(np.float32)
    mx, my = (S["cx"] + (xx - Cx) / s).astype(np.float32), (S["cy"] + (yy - Cy) / s).astype(np.float32)
    a = np.clip(_remap(S["mf"], mx, my), 0, 1)
    gmx, gmy = (S["gx"] + (xx - Pgx) / sg).astype(np.float32), (S["gy"] + (yy - Pgy) / sg).astype(np.float32)
    detail = _remap(S["tex"], mx, my) + _remap(S["gli"], gmx, gmy)
    dy = yy - Cy
    t = np.clip((dy / Rd + 1) / 2, 0, 1)
    u2 = B * (2 * t - 1) ** 2
    vign = B * ((xx - Cx) ** 2 + dy ** 2) / (Rd * Rd)
    m = a > 0.5
    rows = np.nonzero(m.any(1))[0]
    return dict(a=a, detail=detail, t=t, u2=u2, vign=vign, m=m, rows=rows, cnt=m.sum(1)[rows].astype(np.float32),
                n=int(m.sum()), s=s, Rd=Rd, ox=ox, oy=oy, Cx=Cx, Cy=Cy, Pgx=Pgx, Pgy=Pgy)


def shade(G, a_signed, gam, gain=1.0, opp=1.0, noise=None, bb=None):
    """The simulator's gradient. a_signed > 0: bright crescent at the bottom, < 0: at the top (|a| = crescent strength)."""
    amp = abs(a_signed)
    bright_bottom = (a_signed >= 0) if bb is None else bb
    top = 124 - .26 * opp * amp
    q = G["t"] if bright_bottom else 1 - G["t"]
    lum = np.maximum(0, top + amp * q ** gam - G["u2"])                          # = lum(t, c) of the JS
    v = gain * (lum + G["u2"] - G["vign"] + G["detail"])
    if noise is not None:
        v = v + noise
    return np.clip(v, 0, 255) * G["a"]


def measure(v, G):
    """(pupil diameter px, mean brightness, gradient slope) of a rendered frame. v: image (float or uint8).
    slope = straight-line fit of the row-averaged brightness over the pupil height, in gray levels per pupil radius
    (positive = brighter at the bottom) - the definition that reproduces the values of GROUNDED_DATA.csv."""
    v = v.astype(np.float32)
    m = G["m"]
    rows = G["rows"]
    r = (v * m).sum(1)[rows] / G["cnt"]
    y = np.linspace(-1, 1, len(rows))
    slope = float(((y - y.mean()) * (r - r.mean())).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))
    return 2 * math.sqrt(G["n"] / math.pi), float((v * m).sum() / max(G["n"], 1)), slope


def render_state(S, st, noise=None):
    """Same call as render() of the HTML: st = {D, dia, opp, myo, gu, gv, ox, oy, gr, gfix}. Used to test the port."""
    a = min(12 + 24 * abs(st["D"]), 170)
    gam = min(1.4 + .35 * abs(st["D"]), 3.6)
    bb = (st["D"] < 0) == (st["myo"] == "bottom")
    G = geometry(S, st["dia"], st["ox"], st["oy"], st["gu"], st["gv"], st["gr"], st.get("gfix", False))
    return shade(G, a if bb else -a, gam, 1.0, st["opp"], noise, bb=bb), G


# ====================================================================== bases and real statistics
def list_images(folder):
    found = {}
    for e in ("*.png", "*.jpg", "*.jpeg"):
        for p in glob.glob(os.path.join(folder, e)):
            found[os.path.normcase(p)] = p
    return sorted(found.values())


def resolve_bases(arg):
    """--bases folder if given; otherwise look in ./simulation, <script folder>/simulation, the script folder, the current folder."""
    if arg:
        paths = list_images(arg)
        if not paths:
            raise SystemExit(f"No images found in --bases '{os.path.abspath(arg)}'")
        return paths
    tried = []
    for folder, only_numbered in [("simulation", False), (os.path.join(HERE, "simulation"), False), (HERE, True), (os.getcwd(), True)]:
        paths = list_images(folder)
        if only_numbered:                                   # plain folders may hold other pictures: only 1.png, 2.png, ...
            paths = [p for p in paths if os.path.splitext(os.path.basename(p))[0].isdigit()]
        tried.append(os.path.abspath(folder))
        if paths:
            print(f"  base images: {len(paths)} files in {os.path.abspath(folder)}")
            return paths
    raise SystemExit("Could not find the base pupil images. Looked in:\n  " + "\n  ".join(dict.fromkeys(tried)) +
                     "\nPut them in a folder and pass it with --bases <folder>.")


def find_file(name):
    """The file as given, or next to the script / current folder, or one folder up from either."""
    cands = [name, os.path.join(HERE, name), os.path.join(os.path.dirname(HERE), name),
             os.path.join(os.getcwd(), name), os.path.join(os.path.dirname(os.getcwd()), name)]
    for c in cands:
        if os.path.isfile(c):
            return c
    raise SystemExit(f"Could not find {name}. Looked in:\n  " + "\n  ".join(dict.fromkeys(os.path.abspath(c) for c in cands)) +
                     "\nGive its path with --grounded <file>.")


def load_bases(paths, exclude):
    out = []
    for p in paths:
        name = os.path.basename(p)
        if os.path.splitext(name)[0] in exclude or name in exclude:
            continue
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        ys, xs = np.nonzero(g > 8)
        if len(xs) < 100:
            continue
        R = math.sqrt(len(xs) / math.pi)
        cx, cy, hh = int(xs.mean()), int(ys.mean()), int(1.15 * R)
        y0, x0 = max(cy - hh, 0), max(cx - hh, 0)
        crop = g[y0:cy + hh, x0:cx + hh]
        k = BASE_RADIUS / R
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
        S = prep(crop)
        out.append(dict(name=name, OD=S, OS=flip_source(S)))
        print(f"  base {name}: pupil radius {S['R']:.0f} px")
    if not out:
        raise SystemExit("None of the base images could be used (all excluded or unreadable).")
    return out


class RealStats:
    """Bootstraps realistic per-instance targets from GROUNDED_DATA.csv (a whole real row at a time per signal, so the
    mean/variance relation of the real data is kept), with a little jitter so values are not simply copied."""
    def __init__(self, path):
        rows = list(csv.DictReader(open(path, newline="")))
        f = lambda c: np.array([float(r[c]) if r[c] not in ("", "nan", "NaN") else np.nan for r in rows])
        self.cols = {c: f(c) for c in ["pupil_diameter_mm_mean", "pupil_diameter_mm_var", "brightness_mean", "brightness_var",
                                       "gradient_slope_mean", "gradient_slope_var"]}
        self.pupil = self._pairs("pupil_diameter_mm_mean", "pupil_diameter_mm_var")
        self.bright = self._pairs("brightness_mean", "brightness_var")
        self.slopev = self.cols["gradient_slope_var"][~np.isnan(self.cols["gradient_slope_var"])]

    def _pairs(self, a, b):
        x, y = self.cols[a], self.cols[b]
        k = ~np.isnan(x) & ~np.isnan(y)
        return np.column_stack([x[k], y[k]])

    def draw(self, rng):
        jm, jv = lambda: math.exp(rng.normal(0, 0.05)), lambda: math.exp(rng.normal(0, 0.25))
        d = self.pupil[rng.integers(len(self.pupil))]
        b = self.bright[rng.integers(len(self.bright))]
        return dict(d_mean=float(np.clip(d[0] * jm(), 7.0, 16.5)), d_var=float(d[1] * jv()),
                    b_mean=float(np.clip(b[0] * jm(), 60, 190)), b_var=float(b[1] * jv()),
                    s_var=float(self.slopev[rng.integers(len(self.slopev))] * jv()))


# ====================================================================== smooth motion and the frame controller
def smooth_path(rng, K):
    """Zero-mean path with unit sample variance: a steady drift + gentle curvature + a little persistent wobble.
    (Not independent random values per frame.)"""
    u = np.linspace(-1, 1, K)
    a, b = rng.normal(size=2)
    z = a * u + 0.5 * b * (u ** 2 - (u ** 2).mean()) + 0.12 * np.cumsum(rng.normal(size=K))
    z = z - z.mean()
    sd = z.std(ddof=1)
    return z / sd if sd > 1e-9 else z


def solve_frame(G, gam, opp, s_target, b_target):
    """Finds crescent strength a (signed) and exposure gain so that the frame's measured slope and brightness hit the
    targets (a few secant steps on the noise-free image)."""
    gain, a = 1.0, 20.0 * np.sign(s_target if s_target != 0 else 1.0)
    f = lambda a_, g_: measure(shade(G, a_, gam, g_, opp), G)
    for _ in range(3):
        a0, a1 = a, a + 8.0
        s0, s1 = f(a0, gain)[2], f(a1, gain)[2]
        for _ in range(3):
            if abs(s1 - s0) < 1e-6:
                break
            a2 = float(np.clip(a1 + (s_target - s1) * (a1 - a0) / (s1 - s0), -250, 250))
            a0, s0, a1 = a1, s1, a2
            s1 = f(a1, gain)[2]
            if abs(s1 - s_target) < 0.05:
                break
        a = a1
        gain = float(np.clip(gain * b_target / max(f(a, gain)[1], 1.0), 0.35, 3.0))
    return a, gain


# ====================================================================== one instance
_CTX = {}


def _init(ctx):
    _CTX.update(ctx)


def to_tight(img, alpha, rng):
    """Pipeline-like crop: shrink to the pipeline's pixel scale, square tight crop around the pupil (4 px margin)."""
    f = MM_PER_PX_CANVAS / MM_PER_PX_SOURCE
    sm = cv2.resize(img.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    am = cv2.resize(alpha, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(am > 0.5)
    cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
    side = int(math.ceil(2 * np.hypot(xs - cx, ys - cy).max())) + 1 + 8
    side = max(32, side) + (1 - max(32, side) % 2)
    x0, y0 = int(round(cx)) - side // 2, int(round(cy)) - side // 2
    pad = side
    sm, am = np.pad(sm, pad), np.pad(am, pad)
    sm, am = sm[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side], am[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    sm = np.clip(sm + rng.normal(0, 1.2, sm.shape) * am, 0, 255)
    return sm, am


def make_instance(task):
    ci, i = task
    a = _CTX["args"]
    rng = np.random.default_rng(np.random.SeedSequence([a["seed"], ci, i]))
    name, code = CLASSES[ci]
    lo, hi = a["ranges"][ci]
    K = a["frames"]
    
    # 1. Determine the static limit (max combinations before moving pupil)
    static_limit = a.get("static_limit")
    if static_limit is None:
        # Automatically calculate all unique (base x eye x D_steps) combinations
        n_D_steps = int(round((hi - lo) / 0.25)) + 1
        static_limit = len(_CTX["bases"]) * 2 * n_D_steps
        
    is_static = i < static_limit

    # 2. Generate parameters based on whether we are static or moving
    if is_static:
        n_bases = len(_CTX["bases"])
        
        # Deterministically cycle through base images and eyes
        base_idx = i % n_bases
        eye = "OD" if (i // n_bases) % 2 == 0 else "OS"
        base = _CTX["bases"][base_idx]
        S = base[eye]
        
        # Deterministically cycle through Diopter steps (e.g., -6.0, -5.75, -5.5...)
        n_D_steps = int(round((hi - lo) / 0.25)) + 1
        D_idx = (i // (n_bases * 2)) % n_D_steps
        D = lo + D_idx * 0.25
        
        # NO PUPIL OR GLINT MOVEMENT
        ox0, oy0 = 0.0, 0.0
        move_px = 0.0
        glint_move = 0.0
        
    else:
        # Standard random sampling for the remaining instances
        if ci == 1 or a["se_skew"] == 1.0:
            D = float(rng.uniform(lo, hi))                                           
        else:                                                                        
            near, far = sorted((abs(lo), abs(hi)))
            D = math.copysign(near + (far - near) * float(rng.uniform()) ** a["se_skew"], lo + hi)
            
        base = _CTX["bases"][int(rng.integers(len(_CTX["bases"])))]
        eye = "OD" if rng.random() < 0.5 else "OS"
        S = base[eye]
        
        # RANDOM PUPIL AND GLINT MOVEMENT
        ox0, oy0 = rng.uniform(-6, 6, 2)
        move_px = a["move_px"]
        glint_move = a["glint_move"]

    # 3. Continue with the rest of the random draws (zooming, brightness, glint)
    tgt = _CTX["real"].draw(rng)
    opp = float(rng.uniform(0.8, 1.2))                                           
    gam = float(np.clip(min(1.4 + .35 * abs(D), 3.6) + rng.normal(0, 0.2), 1.0, 4.0))
    amp_b = min(12 + 24 * abs(D), 170) * float(rng.uniform(0.9, 1.1))
    bb0 = (D < 0) == (a["myopia_side"] == "bottom")
    
    # ---- smooth paths (one per moving quantity)
    z_d, z_b, z_s, z_x, z_y, z_gu, z_gv = (smooth_path(rng, K) for _ in range(7))
    
    # (REMOVED THE ROGUE ox0, oy0 = rng.uniform(-6, 6, 2) HERE)
    
    ang, rad = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0, 0.5))
    gu0, gv0 = clamp_glint(rad * math.cos(ang), rad * math.sin(ang))
    sd_d = min(math.sqrt(tgt["d_var"]), 0.15 * tgt["d_mean"])
    sd_b = min(math.sqrt(tgt["b_var"]), 0.20 * tgt["b_mean"])
    
    # steady-state slope of this eye (class signal from the simulator's own diopter -> gradient map)
    G0 = geometry(S, 0.36 * tgt["d_mean"], ox0, oy0, gu0, gv0, a["glint_range"])
    s_mean = measure(shade(G0, amp_b if bb0 else -amp_b, gam, 1.0, opp), G0)[2]
    sd_s = min(math.sqrt(tgt["s_var"]), max(0.5 * abs(s_mean), 4.0))
    
    inst = f"SIM_{code}_{i + 1:06d}"
    os.makedirs(os.path.join(a["out"], name), exist_ok=True)
    frames, files = [], []
    for k in range(K):
        mm_t = tgt["d_mean"] + sd_d * z_d[k]
        
        # USE THE LOCAL move_px AND glint_move VARIABLES HERE
        G = geometry(S, 0.36 * mm_t, ox0 + move_px * z_x[k], oy0 + move_px * z_y[k],
                     *clamp_glint(gu0 + glint_move * z_gu[k], gv0 + glint_move * z_gv[k]),
                     a["glint_range"])
                     
        s_t, b_t = s_mean + sd_s * z_s[k], tgt["b_mean"] + sd_b * z_b[k]
        a_sig, gain = solve_frame(G, gam, opp, s_t, b_t)
        
        if a["view"] == "canvas":
            img = shade(G, a_sig, gam, gain, opp, rng.normal(0, NOISE_STD, (OS, OS)).astype(np.float32))
            img8 = np.rint(img).astype(np.uint8)
            dpx, br, sl = measure(img8, G)
            mm_px = MM_PER_PX_CANVAS
        else:
            img = shade(G, a_sig, gam, gain, opp, None)
            sm, am = to_tight(img, G["a"], rng)
            img8 = np.rint(sm).astype(np.uint8)
            Gt = dict(m=am > 0.5, rows=np.nonzero((am > 0.5).any(1))[0])
            Gt["cnt"], Gt["n"] = (am > 0.5).sum(1)[Gt["rows"]].astype(np.float32), int((am > 0.5).sum())
            dpx, br, sl = measure(img8, Gt)
            mm_px = MM_PER_PX_SOURCE
            
        fn = f"{inst}_f{k + 1}.png"
        
        # Apply the real prototype color profile if available
        if _CTX.get("color_lut") is not None:
            lut_flat = _CTX["color_lut"].reshape(256, 3)
            img_to_save = lut_flat[img8]
        else:
            img_to_save = img8
            
        cv2.imwrite(os.path.join(a["out"], name, fn), img_to_save)
        files.append(f"{name}/{fn}")
        frames.append(dict(instance_id=inst, frame=k + 1, file=f"{name}/{fn}", pupil_diameter_mm=dpx * mm_px, brightness=br,
                           gradient_slope=sl, pupil_x_px=G["Cx"], pupil_y_px=G["Cy"], glint_x_px=G["Pgx"], glint_y_px=G["Pgy"],
                           zoom=G["s"], crescent_strength=a_sig, exposure_gain=gain))
                           
    col = lambda c: np.array([f[c] for f in frames], float)
    var = lambda x: float(np.var(x, ddof=1)) if len(x) > 1 else float("nan")
    d, b, s = col("pupil_diameter_mm"), col("brightness"), col("gradient_slope")
    row = dict(participant_id=f"SIM{code}{i + 1:06d}", eye=eye, instance_id=inst, n_frames=K,
               working_distance_mm_mean=WORKING_DISTANCE_MM, pupil_diameter_mm_mean=d.mean(), pupil_diameter_mm_var=var(d),
               brightness_mean=b.mean(), brightness_var=var(b), gradient_slope_mean=s.mean(), gradient_slope_var=var(s),se_diopters=round(D, 3), 
               category=name, base_image=base["name"], frame_files=";".join(files))
    return row, frames


# ====================================================================== report
def ks(a, b):
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    allv = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, allv, "right") / len(a) - np.searchsorted(b, allv, "right") / len(b)).max())


def report(rows, real):
    print("\nSimulated vs real (GROUNDED_DATA.csv) instance statistics   [KS = distance between the two distributions, 0 = identical]")
    print(f"{'column':26s} {'real median (IQR)':>24s} {'simulated median (IQR)':>26s} {'KS':>6s}")
    for c in real.cols:
        x = np.array([r[c] for r in rows], float)
        q = lambda v: np.nanpercentile(v, [25, 50, 75])
        qr, qs = q(real.cols[c]), q(x)
        print(f"{c:26s} {qr[1]:9.2f} ({qr[0]:6.2f}-{qr[2]:6.2f}) {qs[1]:11.2f} ({qs[0]:6.2f}-{qs[2]:6.2f}) {ks(real.cols[c], x):6.2f}")
    print("\nper category:  mean SE    mean slope    share of instances with slope > 0")
    for name, _ in CLASSES:
        rr = [r for r in rows if r["category"] == name]
        print(f"  {name:16s} {np.mean([r['se_diopters'] for r in rr]):7.2f} {np.mean([r['gradient_slope_mean'] for r in rr]):10.1f} {np.mean([r['gradient_slope_mean'] > 0 for r in rr]):10.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--total", type=int, default=5000, help="Total number of instances to generate (e.g., 5000)")
    ap.add_argument("--split", nargs=3, type=float, default=[0.50, 0.30, 0.20],help="Proportions for [Myopia, Emmetropia, Hyperopia]. Default: 0.50 0.30 0.20")
    ap.add_argument("--static-limit", type=int, default=None, help="Number of instances per class to generate without pupil movement (Default: auto-calculates all base x eye x D combinations)")
    ap.add_argument("--frames", type=int, default=5, help="frames per instance (aggregated like the real instances)")
    ap.add_argument("--out", default="simulation_output")
    ap.add_argument("--bases", default=None, help="folder with the real base pupil images (default: found automatically)")
    ap.add_argument("--exclude-bases", nargs="*", default=[], help="base names without extension, e.g. 12")
    ap.add_argument("--grounded", default="GROUNDED_DATA.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--view", choices=["canvas", "tight"], default="canvas",
                    help="canvas = the simulator's 320x320 view (pupil movement visible); tight = pipeline-like tight pupil crops")
    ap.add_argument("--color-lut", default="color_lut.npy",help="Path to the .npy color LUT extracted from real images")
    ap.add_argument("--myopia-bright-side", choices=["bottom", "top"], default="top",
                    help="side of the pupil where the crescent appears for myopia (hyperopia = the other side)")
    ap.add_argument("--myopia-range", nargs=2, type=float, default=[-6.0, -0.5])
    ap.add_argument("--emmetropic-range", nargs=2, type=float, default=[-0.5, 0.5])
    ap.add_argument("--hyperopia-range", nargs=2, type=float, default=[0.5, 6.0])
    ap.add_argument("--se-skew", type=float, default=1.0,
                    help="1 = SE uniform inside myopia/hyperopia; >1 = milder errors more common (e.g. 1.7 matches the slope scale of the real data)")
    ap.add_argument("--move-px", type=float, default=2.0, help="std of the pupil movement over the frames (canvas px)")
    ap.add_argument("--glint-range", type=float, default=0.12, help="glint travel as a fraction of the pupil radius (simulator slider)")
    ap.add_argument("--glint-move", type=float, default=0.10, help="std of the glint movement over the frames (pad units, 0-1)")
    ap.add_argument("--no-frame-csv", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if os.path.exists(a.out) and os.listdir(a.out):
        if not a.overwrite:
            raise SystemExit(f"{a.out}/ already has files. Use --overwrite to replace it.")
        shutil.rmtree(a.out)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print("Reading base images ...")
    bases = load_bases(resolve_bases(a.bases), set(a.exclude_bases))
    real = RealStats(find_file(a.grounded))
    color_lut = np.load(a.color_lut) if os.path.exists(a.color_lut) else None
    if color_lut is not None:
        print(f"Applying prototype color profile from {a.color_lut}")
    args = dict(seed=a.seed, frames=a.frames,static_limit=a.static_limit, out=a.out, view=a.view, myopia_side=a.myopia_bright_side, move_px=a.move_px,
                glint_range=a.glint_range, glint_move=a.glint_move, se_skew=a.se_skew,
                ranges=[a.myopia_range, a.emmetropic_range, a.hyperopia_range])
    # Calculate how many instances per class based on the split
    n_myo = int(a.total * a.split[0])
    n_emm = int(a.total * a.split[1])
    n_hyp = a.total - n_myo - n_emm  # Ensure it adds up exactly to total
    
    counts = [n_myo, n_emm, n_hyp]
    
    tasks = []
    for ci in range(3):
        for i in range(counts[ci]):
            tasks.append((ci, i))            # interleaved so progress is balanced
    total = len(tasks)
    print(f"{n_myo} Myopia + {n_emm} Emmetropia + {n_hyp} Hyperopia = {total} instances x {a.frames} frames = {total * a.frames} images "
          f"({len(bases)} base images, {a.workers} workers) ...")
    rows, frames = [], []
    ctx = dict(args=args, bases=bases, real=real, color_lut=color_lut)
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(ctx,)) as ex:
            for n, (r, f) in enumerate(ex.map(make_instance, tasks, chunksize=8), 1):
                rows.append(r); frames += f
                if n % 200 == 0 or n == total:
                    print(f"\r  {n}/{total} instances", end="", flush=True)
    else:
        _init(ctx)
        for n, t in enumerate(tasks, 1):
            r, f = make_instance(t)
            rows.append(r); frames += f
            if n % 50 == 0 or n == total:
                print(f"\r  {n}/{total} instances", end="", flush=True)
    print()
    order = {c[0]: k for k, c in enumerate(CLASSES)}
    rows.sort(key=lambda r: (order[r["category"]], r["instance_id"]))
    rnd = lambda r: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
    with open(os.path.join(a.out, "data.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rnd(r) for r in rows)
    if not a.no_frame_csv:
        frames.sort(key=lambda r: (r["instance_id"], r["frame"]))
        with open(os.path.join(a.out, "frames.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(frames[0])); w.writeheader(); w.writerows(rnd(r) for r in frames)
    print(f"Done in {time.time() - t0:.0f} s -> {a.out}/  ({len(rows)} rows in data.csv)")
    report(rows, real)


if __name__ == "__main__":
    main()