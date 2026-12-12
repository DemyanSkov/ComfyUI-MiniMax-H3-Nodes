"""COLOUR LOCK (pack 2.2.2) — keeps the person's skin colour and the frame's brightness consistent down the chain.

Measured on a real 28 s render (6 segments): every segment starts from the previous one's last 22 frames (Motion
Context), so a small bias of each render is handed on and grows — the skin got redder (ln R/G +0.34), more magenta
and blotchier (spread +60 %) segment by segment, and where Video 3 itself brightens (the baby close to the camera:
face x1.9, wall x1.3) the render stayed at its old brightness. Clothes and walls kept their colour. The drift is
gradual and SEAM MATCH only removes a whole-frame step at a join — it cannot see it (nor the skin-only jump of
~0.1 in ln R/G a new segment can make right after its replay head).

COLOUR LOCK compares every frame with the same frame of Video 3 and keeps that relation where segment 0 had it:
  * skin (found by colour, so face, hands and feet move together; the face found by YuNet is only used to measure):
    the centre and spread of its colour return to segment 0's, its brightness follows Video 3 like segment 0's did;
  * the rest of the frame: a per-channel gain that keeps its brightness relation to Video 3 (follows Video 3's
    light, as segment 0 did).
Everything is smoothed over time (no flicker; the render is smoothed piecewise around a segment's cut, so a jump
there is removed instead of smeared). Segment 0 is the reference and stays untouched, every later segment is
locked from its first frame; the render stores its fit and finish runs / SEGMENT REVIEW takes reuse its targets.
The STITCH can apply the same lock to a whole finished video (renders made before 2.2.2).

Face detector: YuNet (OpenCV Zoo, MIT licence), models/face_detection_yunet_2023mar.onnx, run by OpenCV >= 4.8.
"""
import json
import math
import os
import time

import numpy as np
import torch

from .h3rd_common import chain_dir, read_json, sanitize_project, write_json, shot_of, starts_shot

LOCK_MODES = ["skin + rest of the frame (recommended)", "skin only (background changes)", "off"]
FIT_MODES = ["fit now (render)", "reuse the render's fit (finish)"]
WORK_W = 384                      # measurement width (the face detector and all statistics run at this size)
LUMA = np.array([0.2126, 0.7152, 0.0722])
ALPHA = 0.5                       # skin colour centre follows half of Video 3's own skin-colour change
CAP_SKIN_Y = math.log(1.8)        # skin brightness change at most x1.8 / x0.56
CAP_REST = math.log(1.3)          # rest of the frame at most x1.3 / x0.77 per channel
MIN_SPREAD = 0.65                 # blotch contrast is reduced at most to 65 % (never increased)
JOIN_FADE = 48                    # a segment moves from the previous segment's end state to the target over 2 s
MIN_MEASURED = 6                  # 2.2.7: frames with a measurement before a part of the frame is locked (the smoothing's minimum)
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_detection_yunet_2023mar.onnx")


# ----------------------------------------------------------------------------------------------
# 2.2.7: never a non-finite number in a plan, a state or a frame
# ----------------------------------------------------------------------------------------------
# 2.2.2-2.2.6: a segment where the background was measurable in only 1-5 frames (a close-up) got an empty smoothed
# curve, so its "rest of the frame" gain became NaN: every frame of the segment came out black, and the NaN was handed
# on as the segment's end state, so every later segment came out black too.
def _finite(x):
    """True when x (a number, list or array) holds only finite numbers."""
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return False
    return a.size > 0 and bool(np.isfinite(a).all())


def _numbers_finite(d):
    return all(_finite(v) for v in d.values() if v is not None and not isinstance(v, (str, bool)))


def _clean_end(end):
    """A segment's end state with every non-finite part dropped (old projects can still carry one on disk)."""
    if not isinstance(end, dict):
        return None
    out = {}
    for k, v in end.items():
        if isinstance(v, dict):
            out[k] = v if _numbers_finite(v) else None
        elif isinstance(v, (list, tuple, float, int, np.ndarray)) and not isinstance(v, bool):
            out[k] = v if _finite(v) else None
        else:
            out[k] = v
    return out


def _clean_plan(P):
    """A per-frame plan without non-finite parts: such a part is dropped, i.e. that zone is left as rendered."""
    if not isinstance(P, dict):
        return {"r": [0.0]}
    P = dict(P)
    if P.get("skin") and not _numbers_finite(P["skin"]):
        P.pop("skin")
    if P.get("skin_hold") and not _numbers_finite(P["skin_hold"]):
        P.pop("skin_hold")
    if P.get("rest") is not None and not _finite(P["rest"]):
        P.pop("rest")
        P.pop("rest_held", None)
    if not _finite(P.get("r") or [0.0]):
        P["r"] = [0.0] * len(P.get("r") or [0.0])
    return P


def guard_frames(images, out):
    """Frames the lock would blank (a non-finite pixel, or black where the rendered frame is not) are taken as
    rendered. Returns (frames, how many were taken as rendered)."""
    n = int(out.shape[0])
    bad = ~torch.isfinite(out.reshape(n, -1)).all(1)
    dark = torch.nan_to_num(out.reshape(n, -1), nan=0.0).amax(1) < 0.02
    lit = images.reshape(n, -1).amax(1) > 0.1
    keep = bad | (dark & lit)
    k = int(keep.sum())
    if k:
        out = out.clone()
        out[keep] = images[keep]
    return out, k


# ----------------------------------------------------------------------------------------------
# colour helpers
# ----------------------------------------------------------------------------------------------
def _lin_t(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb_t(x):
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _smoothstep(a, b, x):
    t = ((x - a) / (b - a)).clip(0.0, 1.0) if isinstance(x, np.ndarray) else ((x - a) / (b - a)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _uv(p):
    """log-chroma of linear RGB: u = ln(R/G) (redness), v = ln(B/G)."""
    if isinstance(p, np.ndarray):
        q = np.maximum(p, 1e-4)
        return np.log(q[..., 0] / q[..., 1]), np.log(q[..., 2] / q[..., 1])
    q = p.clamp_min(1e-4)
    return torch.log(q[..., 0] / q[..., 1]), torch.log(q[..., 2] / q[..., 1])


def skin_weight(p):
    """Soft skin membership of linear-RGB pixels (numpy or torch, [...,3]): warm hue (R clearly above G), not the
    orange-brown of hair, not black, not clipped. Clothes, walls and floors in measured renders score ~0."""
    u, v = _uv(p)
    if isinstance(p, np.ndarray):
        y = p @ LUMA
        mx = p.max(-1)
    else:
        y = p[..., 0] * LUMA[0] + p[..., 1] * LUMA[1] + p[..., 2] * LUMA[2]
        mx = p.max(-1).values
    return (_smoothstep(0.40, 0.80, u) * _smoothstep(-0.55, -0.32, v) * _smoothstep(0.004, 0.015, y)
            * (1.0 - _smoothstep(0.85, 0.97, mx)))


def _source_skin(p):
    u, v = _uv(p)
    return (u > 0.15) & (u < 2.2) & (v > -0.9) & (v < 0.25) & (p.max(-1) < 0.95) & ((p @ LUMA) > 0.004)


def _work(img, width=WORK_W, height=None):
    """[H,W,3] sRGB 0..1 (torch or numpy, float or uint8) -> (uint8 RGB numpy [h,width,3] for the detector,
    blurred linear float64 numpy [h,width,3] for the statistics). height=None keeps the aspect."""
    t = img if torch.is_tensor(img) else torch.from_numpy(np.asarray(img))
    t = t.float()
    if t.max() > 1.5:
        t = t / 255.0
    h = int(height) if height else max(int(round(t.shape[0] * width / t.shape[1])), 8)
    x = torch.nn.functional.interpolate(t.permute(2, 0, 1).unsqueeze(0), size=(h, width), mode="area")[0]
    u8 = (x.permute(1, 2, 0).clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).numpy()
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    xb = torch.nn.functional.pad(x.unsqueeze(0), (2, 2, 2, 2), mode="replicate")
    xb = torch.nn.functional.conv2d(xb, k.view(1, 1, 1, 5).repeat(3, 1, 1, 1), groups=3)
    xb = torch.nn.functional.conv2d(xb, k.view(1, 1, 5, 1).repeat(3, 1, 1, 1), groups=3)
    lin = _lin_t(xb[0].permute(1, 2, 0).clamp(0, 1)).double().numpy()
    return u8, lin


# ----------------------------------------------------------------------------------------------
# face detector (measurement only)
# ----------------------------------------------------------------------------------------------
_DET = {"det": None, "error": None}


def detector():
    """(YuNet detector or None, reason)."""
    if _DET["det"] is not None or _DET["error"] is not None:
        return _DET["det"], _DET["error"]
    try:
        import cv2
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(f"OpenCV {cv2.__version__} has no FaceDetectorYN (needs 4.8 or newer)")
        if not os.path.isfile(MODEL_FILE):
            raise RuntimeError(f"model file missing: {MODEL_FILE}")
        _DET["det"] = cv2.FaceDetectorYN.create(MODEL_FILE, "", (WORK_W, WORK_W), 0.6, 0.3, 20)
    except Exception as e:
        _DET["error"] = f"{type(e).__name__}: {e}"
    return _DET["det"], _DET["error"]


MIN_SCORE = 0.8                   # YuNet: real faces scored 0.90-0.95 in the measured renders, false hits 0.60-0.77


def _skinlike(px):
    """Pixels that are skin of any tone or redness (pale skin ln R/G >= 0.45; cream, white, grey and blue <= 0.35)."""
    u, v = _uv(px)
    return (u > 0.40) & (u < 2.5) & (v > -0.7) & (v < 0.4) & ((px @ LUMA) > 0.004) & (px.max(-1) < 0.97)


def face_box(det, rgb_u8, lin=None):
    """The most certain face (x, y, w, h) in pixels of the given image, or None. A hit on a printed garment or a
    hand is rejected: it must score >= MIN_SCORE and (when `lin` is given) be mostly skin inside."""
    if det is None:
        return None
    h, w = rgb_u8.shape[:2]
    try:
        det.setInputSize((int(w), int(h)))
        _, faces = det.detect(np.ascontiguousarray(rgb_u8[..., ::-1]))
    except Exception:
        return None
    if faces is None or len(faces) == 0:
        return None
    best = None
    for r in faces:
        x, y, bw, bh, score = float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[14])
        if bw < 8 or bh < 8 or score < MIN_SCORE:
            continue
        if lin is not None:
            px = _inner(lin, (x, y, bw, bh))
            if px is None or float(_skinlike(px).mean()) < 0.35:
                continue
        if best is None or score > best[0]:
            best = (score, (x, y, bw, bh))
    return best[1] if best else None


def _inner(lin, box):
    x, y, w, h = box
    H, W = lin.shape[:2]
    x0, x1 = int(max(x + 0.18 * w, 0)), int(min(x + 0.82 * w, W))
    y0, y1 = int(max(y + 0.22 * h, 0)), int(min(y + 0.92 * h, H))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    return lin[y0:y1, x0:x1].reshape(-1, 3)


def _tmean(x, lo=10, hi=90):
    a, b = np.percentile(x, [lo, hi])
    m = (x >= a) & (x <= b)
    return float(x[m].mean()) if m.any() else float(np.nan)


# ----------------------------------------------------------------------------------------------
# per-frame measurement: 11 numbers, NaN where something is not visible
#   0 render skin ln(R/G) median   1 its spread   2 render skin ln(B/G) median   3 its spread   4 render skin ln(luma)
#   5 source skin ln(R/G) median   6 source skin ln(B/G) median   7 source skin ln(luma)
#   8-10 rest of the frame: ln(render / source) per channel (outside the person)
# ----------------------------------------------------------------------------------------------
NCOL = 11


def measure_frame(det, r_u8, r_lin, s_u8=None, s_lin=None):
    m = np.full(NCOL, np.nan)
    br = face_box(det, r_u8, r_lin)
    bs = face_box(det, s_u8, s_lin) if s_u8 is not None else None
    box_r = br or bs          # the edit keeps the framing: the face is where the source face is
    if box_r is not None:
        px = _inner(r_lin, box_r)
        if px is not None:
            px = px[skin_weight(px) > 0.5]
            if len(px) >= 40:
                u, v = _uv(px)
                q = np.percentile
                m[0], m[1] = q(u, 50), (q(u, 84) - q(u, 16)) / 2
                m[2], m[3] = q(v, 50), (q(v, 84) - q(v, 16)) / 2
                m[4] = math.log(max(_tmean(px @ LUMA), 1e-5))
    if s_lin is None:
        return m
    box_s = bs or br
    if box_s is not None:
        px = _inner(s_lin, box_s)
        if px is not None:
            px = px[_source_skin(px)]
            if len(px) >= 40:
                u, v = _uv(px)
                m[5], m[6] = np.percentile(u, 50), np.percentile(v, 50)
                m[7] = math.log(max(_tmean(px @ LUMA), 1e-5))
    boxes = [b for b in (br, bs) if b is not None]
    if boxes and s_lin.shape == r_lin.shape:
        H, W = r_lin.shape[:2]
        keep = np.ones((H, W), bool)
        for x, y, w, h in boxes:
            cx = x + w / 2
            keep[int(max(y - 0.6 * h, 0)):, int(max(cx - 1.7 * w, 0)):int(min(cx + 1.7 * w, W))] = False
        if keep.mean() >= 0.06:
            fp, sp = r_lin[keep], s_lin[keep]
            ok = (sp[:, 1] > 0.02) & (sp.max(1) < 0.95) & (fp[:, 1] > 0.01) & (skin_weight(fp) < 0.2)
            if ok.sum() >= 200:
                m[8:11] = np.log(np.median(fp[ok] / sp[ok], axis=0))
    return m


def measure(images, source=None):
    """images / source: [N,H,W,3] float 0..1. Returns (M [N,11], faces found, detector error or None)."""
    det, err = detector()
    n = int(images.shape[0])
    M = np.full((n, NCOL), np.nan)
    if det is None:
        return M, 0, err
    found = 0
    for k in range(n):
        r_u8, r_lin = _work(images[k])
        s_u8 = s_lin = None
        if source is not None and k < int(source.shape[0]):
            # Video 3 is cut to the render's canvas: the same picture at the same working size
            s_u8, s_lin = _work(source[k], WORK_W, r_lin.shape[0])
        M[k] = measure_frame(det, r_u8, r_lin, s_u8, s_lin)
        found += int(not np.isnan(M[k, 0]))
    return M, found, None


# ----------------------------------------------------------------------------------------------
# smoothing over time (robust: a running median through gaps, then a gaussian)
# ----------------------------------------------------------------------------------------------
def _rolling_nanmedian(x, win):
    out = np.full_like(x, np.nan)
    h = win // 2
    need = max(3, win // 6)
    for i in range(len(x)):
        seg = x[max(0, i - h):i + h + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= need:
            out[i] = np.median(seg)
    return out


def _gauss(x, sigma):
    r = int(3 * sigma)
    if r < 1 or len(x) < 2:
        return x
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


SOURCE_COLS = (5, 6, 7)   # Video 3 has no cuts: smoothed across the whole range


def _smooth_1d(x, win, sigma):
    r = _rolling_nanmedian(x, win)
    ok = ~np.isnan(r)
    if ok.sum() == 0:
        return np.full_like(x, np.nan)
    idx = np.arange(len(x))
    return _gauss(np.interp(idx, idx[ok], r[ok]), sigma)


def smooth(M, breaks=(), win=37, sigma=20.0):
    """Robust smoothing over time. `breaks` = frame indices where the RENDER can jump (a segment's first delivered
    frame after the replay head, the joins of a finished video): render columns are smoothed piecewise, so a jump
    is measured where it happens and removed instead of being smeared over the neighbouring frames."""
    n = M.shape[0]
    cuts = [0] + sorted(int(b) for b in breaks if 0 < int(b) < n) + [n]
    S = np.full_like(M, np.nan)
    for c in range(M.shape[1]):
        if c in SOURCE_COLS or len(cuts) == 2:
            S[:, c] = _smooth_1d(M[:, c], win, sigma)
            continue
        for a, b in zip(cuts[:-1], cuts[1:]):
            S[a:b, c] = _smooth_1d(M[a:b, c], win, sigma)
        bad = np.isnan(S[:, c])        # a piece without any measurement: hold its neighbours
        if bad.any() and (~bad).any():
            idx = np.arange(n)
            S[bad, c] = np.interp(idx[bad], idx[~bad], S[~bad, c])
    return S


# ----------------------------------------------------------------------------------------------
# reference (segment 0) and the per-frame plan
# ----------------------------------------------------------------------------------------------
def reference(M, S, a, b):
    """Medians of the smoothed curves over frames a..b-1 where the raw measurement exists. None parts = not seen."""
    ref = {"skin": None, "rest": None}
    sk = [k for k in range(a, b) if not np.isnan(M[k, 0]) and not np.isnan(M[k, 5])]
    if len(sk) >= 12:
        v = np.median(S[sk][:, :8], axis=0)
        if np.isfinite(v).all():   # 2.2.7
            ref["skin"] = {"u": v[0], "su": v[1], "v": v[2], "sv": v[3], "logY": v[4], "src_u": v[5], "src_v": v[6], "src_logY": v[7],
                           "frames": len(sk)}
    rk = [k for k in range(a, b) if not np.isnan(M[k, 8])]
    if len(rk) >= 12:
        g = np.median(S[rk][:, 8:11], axis=0)
        if np.isfinite(g).all():   # 2.2.7
            ref["rest"] = {"log_gain": g.tolist(), "frames": len(rk)}
    return _jsonable(ref)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(round(float(o), 6))
    if isinstance(o, np.integer):
        return int(o)
    return o


def _lst(a):
    return [float(round(float(x), 5)) for x in np.asarray(a).ravel()]


def _near(M, col, t, a, b, reach=24):
    """A raw measurement of column `col` within `reach` frames of t, inside [a, b)."""
    lo, hi = max(a, t - reach), min(b, t + reach + 1)
    return lo < hi and bool(np.any(~np.isnan(M[lo:hi, col])))


def plan_segment(M, S, ref, prev, t0, mode, strength, role, skin_off=None, rest_off=None):
    """Per-frame parameters for one segment.

    M / S = raw / smoothed measurement of the segment's frames (replay head first), t0 = its first delivered frame,
    prev = the previous segment's end state (or None). The target is segment 0's relation to Video 3.
    skin_off = (u, v, lnY) and rest_off = (ln gain R, G, B) = the step measured at the join on the real frames
    (join_match: the previous segment's real last frame against this segment's first locked frame); they fade out
    over JOIN_FADE frames, so the frame continues the previous segment exactly at the cut and then follows the
    target — a jump the render makes at the cut is removed, the lock never adds one. The rest of the frame starts
    from the previous segment's correction. A part of the frame that is not visible in the whole segment (no face /
    no background) keeps the previous correction. Returns (P, end)."""
    n = int(M.shape[0])
    last = n - 1
    t0 = min(max(int(t0), 0), last)
    prev = _clean_end(prev)                                   # 2.2.7: a NaN state from an older segment is not handed on
    skin_off = skin_off if skin_off is None or _finite(skin_off) else None
    rest_off = rest_off if rest_off is None or _finite(rest_off) else None
    r = 0.0 if role == "reference" else float(strength)
    P = {"r": [r] * n}
    end = {}
    d = np.arange(n) - t0
    fade = np.where(d < 0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(d / float(JOIN_FADE), 0.0, 1.0))))
    sk = (ref or {}).get("skin")
    face_here = bool(np.any(~np.isnan(M[t0:, 0])))
    # ---------------- skin
    if role == "reference":
        if face_here:
            end["skin_s"] = [1.0, 1.0]
            end["skin_hold"] = None
    elif (sk and face_here and np.any(~np.isnan(M[:, 5])) and int(np.isfinite(M[t0:, 0]).sum()) >= MIN_MEASURED
          and bool(np.isfinite(S[:, :8]).all())
          and _finite([sk.get(k) for k in ("u", "su", "v", "sv", "logY", "src_u", "src_v", "src_logY")])):   # 2.2.7: measured enough
        T = np.stack([sk["u"] + ALPHA * (S[:, 5] - sk["src_u"]), sk["v"] + ALPHA * (S[:, 6] - sk["src_v"]),
                      S[:, 7] + (sk["logY"] - sk["src_logY"])], 1)
        now = S[:, [0, 2, 4]]
        st_u = np.clip(sk["su"] / np.maximum(S[:, 1], 1e-3), MIN_SPREAD, 1.0)
        st_v = np.clip(sk["sv"] / np.maximum(S[:, 3], 1e-3), MIN_SPREAD, 1.0)
        prev = prev or {}
        off = np.zeros(3) if skin_off is None else np.asarray(skin_off, float)
        out = T.copy()
        out[:, :2] += off[None, :2] * fade[:, None]
        join_y = off[2] * fade          # the join's brightness step is kept apart: it may go past the cap while it fades
        s0 = np.asarray(prev.get("skin_s") or [st_u[t0], st_v[t0]], float)
        s_u = st_u + (s0[0] - st_u[t0]) * fade
        s_v = st_v + (s0[1] - st_v[t0]) * fade
        P["skin"] = {"out_u": _lst(out[:, 0]), "out_v": _lst(out[:, 1]), "out_logY": _lst(out[:, 2]), "join_logY": _lst(join_y),
                     "s_u": _lst(s_u), "s_v": _lst(s_v), "now_u": _lst(now[:, 0]), "now_v": _lst(now[:, 1]), "now_logY": _lst(now[:, 2])}
        dl = float(np.clip(out[last, 2] - now[last, 2], -CAP_SKIN_Y, CAP_SKIN_Y) + join_y[last])
        end["skin_s"] = _lst([s_u[last], s_v[last]])
        end["skin_hold"] = _jsonable({"now_u": now[last, 0], "now_v": now[last, 1], "du": out[last, 0] - now[last, 0],
                                      "dv": out[last, 1] - now[last, 1], "dlogY": dl, "s_u": s_u[last], "s_v": s_v[last]})
    elif prev and prev.get("skin_hold"):          # no face in this whole segment: keep the previous correction
        P["skin_hold"] = prev["skin_hold"]
        end["skin_s"] = prev.get("skin_s")
        end["skin_hold"] = prev["skin_hold"]
    # ---------------- rest of the frame
    rs = (ref or {}).get("rest") if mode == LOCK_MODES[0] else None
    if rs and not _finite(rs.get("log_gain")):
        rs = None
    # 2.2.7: the background counts as seen only with enough measurements for the smoothed curve — before, a close-up
    # with background in 1-5 frames left the curve empty and every frame of the segment came out black
    bg_here = int(np.isfinite(M[t0:, 8]).sum()) >= MIN_MEASURED and bool(np.isfinite(S[:, 8:11]).all())
    if role == "reference":
        end["rest_c"] = [0.0, 0.0, 0.0]
        end["rest_out"] = _lst(S[last, 8:11]) if bg_here and _near(M, 8, last, t0, n) else None
    elif rs:
        prev = prev or {}
        R0 = np.asarray(rs["log_gain"], float)
        ct = np.clip(R0[None, :] - S[:, 8:11], -CAP_REST, CAP_REST) if bg_here else None
        if prev.get("rest_c") is not None:          # continue the previous segment's correction ...
            c0 = np.asarray(prev["rest_c"], float)
        else:
            c0 = ct[t0] if bg_here else np.zeros(3)
        if rest_off is not None:                    # ... plus the step measured on the real frames at the cut
            c0 = c0 + np.asarray(rest_off, float)
        c0 = np.clip(c0, -CAP_REST, CAP_REST)
        if bg_here:
            c = ct + (c0 - ct[t0])[None, :] * fade[:, None]
        else:                                       # no background in this segment: keep the previous correction
            hold = np.clip(np.asarray(prev.get("rest_c") or [0.0, 0.0, 0.0], float), -CAP_REST, CAP_REST)
            c = hold[None, :] + (c0 - hold)[None, :] * fade[:, None]
            P["rest_held"] = True
        P["rest"] = [_lst(row) for row in c]
        end["rest_c"] = _lst(c[last])
    return _clean_plan(P), (_clean_end(end) or {})


def frame_params(P, k):
    """Scalars for frame k (None for a zone that is not locked)."""
    r = P["r"][min(k, len(P["r"]) - 1)]
    out = {"r": float(r), "skin": None, "rest": None}
    if P.get("skin"):
        s = P["skin"]
        kk = min(k, len(s["out_u"]) - 1)
        out["skin"] = {
            "now_u": s["now_u"][kk], "now_v": s["now_v"][kk],
            "du": s["out_u"][kk] - s["now_u"][kk], "dv": s["out_v"][kk] - s["now_v"][kk],
            "s_u": float(s["s_u"][kk]), "s_v": float(s["s_v"][kk]),
            "dlogY": float(np.clip(s["out_logY"][kk] - s["now_logY"][kk], -CAP_SKIN_Y, CAP_SKIN_Y)
                           + (s["join_logY"][kk] if "join_logY" in s else 0.0)),
        }
    elif P.get("skin_hold"):
        h = P["skin_hold"]
        out["skin"] = {"now_u": h["now_u"], "now_v": h["now_v"], "du": h["du"], "dv": h["dv"], "s_u": h["s_u"], "s_v": h["s_v"],
                       "dlogY": h["dlogY"]}
    if P.get("rest"):
        out["rest"] = P["rest"][min(k, len(P["rest"]) - 1)]
    return out


# ----------------------------------------------------------------------------------------------
# applying the lock to one frame (full resolution, torch)
# ----------------------------------------------------------------------------------------------
_K5 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def _membership(lin):
    """Smooth skin weight map [H,W] from a half-resolution blurred copy (no pixel noise, no halo)."""
    H, W = lin.shape[:2]
    x = lin.permute(2, 0, 1).unsqueeze(0)
    h2, w2 = max(H // 2, 8), max(W // 2, 8)
    x = torch.nn.functional.interpolate(x, size=(h2, w2), mode="area")
    for _ in range(2):
        x = torch.nn.functional.pad(x, (2, 2, 2, 2), mode="replicate")
        x = torch.nn.functional.conv2d(x, _K5.view(1, 1, 1, 5).repeat(3, 1, 1, 1), groups=3)
        x = torch.nn.functional.conv2d(x, _K5.view(1, 1, 5, 1).repeat(3, 1, 1, 1), groups=3)
    w = skin_weight(x[0].permute(1, 2, 0))
    return torch.nn.functional.interpolate(w[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]


def map_frame(img, fp):
    """img [H,W,3] sRGB float 0..1 -> locked frame (same dtype). 2.2.7: a parameter that is not finite is ignored, and
    a frame that would get a non-finite pixel is returned as rendered — the lock can never blank a frame."""
    r = float(fp["r"]) if _finite(fp.get("r")) else 0.0
    if fp.get("rest") is not None and not _finite(fp["rest"]):
        fp = dict(fp, rest=None)
    if fp.get("skin") is not None and not _numbers_finite(fp["skin"]):
        fp = dict(fp, skin=None)
    if r <= 1e-4 or (fp["skin"] is None and fp["rest"] is None):
        return img
    lin = _lin_t(img.float().clamp(0, 1))
    if fp["rest"] is not None:
        rest = lin * torch.exp(r * torch.tensor(fp["rest"], dtype=torch.float32))
    else:
        rest = lin
    if fp["skin"] is None:
        res = _srgb_t(rest).to(img.dtype)
        return res if bool(torch.isfinite(res).all()) else img
    s = fp["skin"]
    w = _membership(lin).unsqueeze(-1)
    u, v = _uv(lin)
    Y = (lin[..., 0] * LUMA[0] + lin[..., 1] * LUMA[1] + lin[..., 2] * LUMA[2]).clamp_min(1e-6)
    u2 = (u + r * (s["du"] + (s["s_u"] - 1.0) * (u - s["now_u"]))).clamp(-4.0, 4.0)
    v2 = (v + r * (s["dv"] + (s["s_v"] - 1.0) * (v - s["now_v"]))).clamp(-4.0, 4.0)
    Y2 = Y * math.exp(r * s["dlogY"])
    Y2 = torch.where(Y2 > 0.75, 0.75 + 0.25 * torch.tanh((Y2 - 0.75) / 0.25), Y2)   # soft highlight knee
    eu, ev = torch.exp(u2), torch.exp(v2)
    G = Y2 / (LUMA[0] * eu + LUMA[1] + LUMA[2] * ev)
    skin = torch.stack([G * eu, G, G * ev], -1)
    mx = skin.max(-1, keepdim=True).values
    skin = torch.where(mx > 1.0, skin / mx, skin)
    skin = torch.nan_to_num(skin, nan=0.0, posinf=1.0, neginf=0.0)
    out = w * skin + (1.0 - w) * rest
    res = _srgb_t(out).to(img.dtype)
    return res if bool(torch.isfinite(res).all()) else img


def apply_plan(images, P, start=0):
    out = images.clone()
    for k in range(start, int(images.shape[0])):
        out[k] = map_frame(images[k], frame_params(P, k))
    return out


# ----------------------------------------------------------------------------------------------
# the join: the skin of the previous segment's real last frame against this segment's first locked frame
# ----------------------------------------------------------------------------------------------
JOIN_CLAMP = np.array([0.25, 0.25, math.log(1.5)])


def _face_skin_broad(px):
    """Face-box pixels that are skin at ANY redness (the join compares two corrected frames: a mask that shrinks
    when the redness is corrected would keep reporting the reddest pixels and push the correction too far)."""
    return px[_skinlike(px)]


def skin_frame_stats(img):
    """(ln R/G median, ln B/G median, ln luma) of the face skin of one frame [H,W,3] float 0..1, or None."""
    det, _ = detector()
    if det is None:
        return None
    u8, lin = _work(img)
    box = face_box(det, u8, lin)
    if box is None:
        return None
    px = _inner(lin, box)
    if px is None:
        return None
    px = _face_skin_broad(px)
    if len(px) < 40:
        return None
    u, v = _uv(px)
    return np.array([np.median(u), np.median(v), math.log(max(_tmean(px @ LUMA), 1e-5))])


REST_JOIN_CLAMP = math.log(1.18)


def rest_step(prev_last, first):
    """ln gain per channel that maps `first` onto `prev_last` outside the skin (low-pass, robust median of ratios;
    a pure gain, so the blacks are never lifted), or None when too little of the frame is comparable."""
    from .h3rd_quality import _small
    a, b = _small(prev_last), _small(first)
    if a.shape != b.shape:
        return None
    ok = ((skin_weight(a) < 0.2) & (skin_weight(b) < 0.2) & (a[..., 1] > 0.02) & (b[..., 1] > 0.02)
          & (a.max(-1) < 0.95) & (b.max(-1) < 0.95))
    if ok.mean() < 0.05:
        return None
    return np.log(np.median(a[ok] / b[ok], axis=0))


def join_match(prev_last, first_raw, plan_fn, t0, iters=3):
    """Offsets that make the first delivered frame, once locked, continue the previous segment's real last frame —
    skin (u, v, lnY, on the face) and the rest of the frame (per-channel gain) — measured on the real frames
    (smoothed estimates at a cut are unreliable when a hand crosses the face). plan_fn(skin_off, rest_off) ->
    (P, end). Returns dict(skin_off, rest_off, P, end, skin_residual, rest_residual) — the best of the iterations —
    or None when nothing could be compared."""
    sp = skin_frame_stats(prev_last)
    off_s, off_r = np.zeros(3), np.zeros(3)
    P, end = plan_fn(off_s, off_r)
    best = None
    for _ in range(iters + 1):
        fm = map_frame(first_raw, frame_params(P, t0))
        ds = dr = None
        if sp is not None and P.get("skin"):
            sf = skin_frame_stats(fm)
            ds = (sp - sf) if sf is not None else None
        if P.get("rest"):
            dr = rest_step(prev_last, fm)
        if ds is None and dr is None:
            break
        err = max(float(np.max(np.abs(ds))) if ds is not None else 0.0, float(np.max(np.abs(dr))) if dr is not None else 0.0)
        if best is None or err < best[0]:
            best = (err, off_s.copy(), off_r.copy(), P, end, ds, dr)
        if err < 0.008:
            break
        if ds is not None:
            off_s = np.clip(off_s + ds, -JOIN_CLAMP, JOIN_CLAMP)
        if dr is not None:
            off_r = np.clip(off_r + dr, -REST_JOIN_CLAMP, REST_JOIN_CLAMP)
        P, end = plan_fn(off_s, off_r)
    if best is None:
        return None
    _, s_, r_, P, end, ds, dr = best
    return {"skin_off": s_, "rest_off": r_, "P": P, "end": end, "skin_residual": ds, "rest_residual": dr}


# ----------------------------------------------------------------------------------------------
# per-segment state
# ----------------------------------------------------------------------------------------------
def ref_path(project, shot=None):
    """The colour reference. 2.4.0 CUT SCENES: every shot has its own (shot 0 keeps the project's file), so nothing of
    one shot's person or light is carried into another shot."""
    return os.path.join(chain_dir(project), "colour_ref.json" if not shot else f"colour_ref_shot{int(shot):02d}.json")


def seg_path(project, index):
    return os.path.join(chain_dir(project), f"colour_{int(index):02d}.json")


def summary(P, head, n):
    """Median correction over the delivered frames, in plain numbers."""
    ks = range(int(head), n)
    if not P or not len(ks):
        return {}
    fps_ = [frame_params(P, k) for k in ks]
    out = {"strength": round(float(np.median([f["r"] for f in fps_])), 3)}
    sk = [f for f in fps_ if f["skin"] is not None]
    if sk:
        out["skin_brightness"] = round(float(np.exp(np.median([f["r"] * f["skin"]["dlogY"] for f in sk]))), 3)
        out["skin_redness"] = round(float(np.exp(np.median([f["r"] * f["skin"]["du"] for f in sk]))), 3)
        out["skin_blotch"] = round(float(np.median([1 + f["r"] * (f["skin"]["s_u"] - 1) for f in sk])), 3)
    rs = [f for f in fps_ if f["rest"] is not None]
    if rs:
        g = np.exp(np.median([np.asarray(f["rest"]) * f["r"] for f in rs], axis=0))
        out["rest_gain"] = [round(float(x), 3) for x in g]
    return out


def describe(sm, idx):
    if not sm:
        return f"segment {idx}: nothing to correct"
    parts = []
    if "skin_brightness" in sm:
        red = (sm["skin_redness"] - 1) * 100
        parts.append(f"skin brightness x{sm['skin_brightness']:.2f}, redness {red:+.0f} %, blotch contrast x{sm['skin_blotch']:.2f}")
    if "rest_gain" in sm:
        parts.append("rest of the frame x" + "/".join(f"{g:.2f}" for g in sm["rest_gain"]) + " (R/G/B)")
    return f"segment {idx}: " + ("; ".join(parts) if parts else "nothing to correct") + " (median over the delivered frames)"


def _reference_from_segment0(project, head0=0):
    """Projects rendered before 2.2.2: build the reference from segment 0's saved video and Video 3."""
    from .h3rd_quality import newest_segment_file
    plan_ = read_json(os.path.join(chain_dir(project), "plan.json"), {}) or {}
    st = read_json(os.path.join(chain_dir(project), "gate_render.json"), {}) or {}
    src = st.get("source_video")
    f0 = newest_segment_file(project, 0)
    if not (plan_.get("segments") and src and os.path.isfile(src) and f0):
        return None
    frames = read_video_frames(f0)
    seg0 = plan_["segments"][0]
    n = min(int(frames.shape[0]), int(seg0["deliver"]))
    from .h3rd_source import decode_slice
    W = WORK_W
    H = int(round(frames.shape[1] * W / frames.shape[2] / 2.0)) * 2
    srcf, _ = decode_slice(src, int(plan_.get("source_start_frame", 0)) + int(seg0["start"]), n, W, H)
    M, found, err = measure(frames[:n], srcf)
    if err or found < 12:
        return None
    S = smooth(M)
    ref = reference(M, S, 0, n)
    ref.update({"segment": 0, "from": os.path.basename(f0), "time": time.time(), "built": "from segment 0's video (render before 2.2.2)"})
    return ref


def read_video_frames(path, width=None):
    """All frames of a video as [N,H,W,3] float 0..1 (optionally resized to `width`)."""
    import av
    frames = []
    with av.open(path) as c:
        for f in c.decode(c.streams.video[0]):
            a = f.to_ndarray(format="rgb24")
            frames.append(torch.from_numpy(a))
    if not frames:
        raise ValueError(f"{os.path.basename(path)} has no frames")
    x = torch.stack(frames).float() / 255.0
    if width:
        h = int(round(x.shape[1] * width / x.shape[2]))
        x = torch.nn.functional.interpolate(x.permute(0, 3, 1, 2), size=(h, width), mode="area").permute(0, 2, 3, 1)
    return x


def _prev_end(project, idx, ref):
    """End state of segment idx-1 if it was locked against the same reference."""
    if idx <= 0:
        return None
    st = read_json(seg_path(project, idx - 1))
    if not st or "end" not in st or st.get("ref_time") != ref.get("time"):
        return None
    return _clean_end(st["end"])


def lock_segment(images, source, head, project, index, mode=LOCK_MODES[0], strength=1.0, fresh=True, label="colour lock",
                 keep_reference=False):
    """images = every sampled frame (replay head first); source = the same frames of Video 3 (render only).
    Returns (images, info)."""
    project = sanitize_project(project)
    idx, head, n = int(index), int(head), int(images.shape[0])
    def passed(why):
        # the render left this segment as it is: finish runs and SEGMENT REVIEW takes must not reuse an older fit
        if fresh:
            try:
                write_json(seg_path(project, idx), {"version": 1, "segment": idx, "role": "off", "why": why, "time": time.time()})
            except Exception:
                pass
        return images, f"{label}: {why}"

    if mode == LOCK_MODES[2] or float(strength) <= 0:
        return passed("OFF")
    if fresh:
        if source is None:
            return passed("no Video 3 frames connected — skipped")
        M, found, err = measure(images, source)
        if err:
            return passed(f"skipped — the face detector is not available ({err})")
        S = smooth(M, breaks=[head])
        # 2.4.0 CUT SCENES: the first segment of every shot is that shot's reference, exactly like segment 0 of a project
        shot = shot_of(project, idx)
        new_shot = starts_shot(project, idx)       # nothing carried over from the segment before
        first = idx == 0 or new_shot
        rp = ref_path(project, shot)
        ref = read_json(rp) if (not first or keep_reference) else None
        role, note = "lock", ""
        if first and keep_reference and ref and (ref.get("skin") or ref.get("rest")):
            note = (" (2.2.4 re-render of segment 0: locked to the existing reference, so the later segments still match)" if idx == 0
                    else f" (re-render of the first segment of shot {shot + 1}: locked to the shot's existing reference, so its later "
                         f"segments still match)")
        elif first:
            ref = reference(M, S, head, n)
            ref.update({"segment": idx, "time": time.time()})
            if shot:
                ref["shot"] = shot
            write_json(rp, ref)
            role = "reference"
        elif not ref or (not ref.get("skin") and not ref.get("rest")):
            try:   # projects rendered before 2.2.2 (segment 0 has no fit): measure segment 0's video; never across a cut
                ref = _reference_from_segment0(project) if not shot else None
            except Exception as e:
                print(f"[H3RD ColourLock] could not build the reference from segment 0: {type(e).__name__}: {e}")
                ref = None
            if ref:
                write_json(rp, ref)
                note = " (reference built from segment 0's video)"
            else:  # no usable segment-0 reference: this segment becomes the reference from here on
                ref = reference(M, S, head, n)
                ref.update({"segment": idx, "time": time.time(),
                            "built": "no segment-0 reference: this segment is the reference" if not shot
                            else f"no reference in shot {shot + 1} yet: this segment is the reference"})
                if shot:
                    ref["shot"] = shot
                write_json(rp, ref)
                role = "reference"
        prev = None if new_shot else _prev_end(project, idx, ref)

        def plan_fn(off_s=None, off_r=None):
            return plan_segment(M, S, ref, prev, head, mode, strength, role, skin_off=off_s, rest_off=off_r)

        P, end = plan_fn()
        joined = None
        if role == "lock" and (P.get("skin") or P.get("rest")) and head < n and not new_shot:
            from .h3rd_quality import last_frame, newest_segment_file
            pf = newest_segment_file(project, idx - 1)
            if pf:
                try:
                    jm = join_match(last_frame(pf), images[head], plan_fn, head)
                    if jm is not None:
                        P, end = jm["P"], jm["end"]
                        joined = {"against": os.path.basename(pf), "skin_offset": _lst(jm["skin_off"]), "rest_offset": _lst(jm["rest_off"]),
                                  "skin_residual": None if jm["skin_residual"] is None else _lst(jm["skin_residual"]),
                                  "rest_residual": None if jm["rest_residual"] is None else _lst(jm["rest_residual"])}
                except Exception as e:
                    print(f"[H3RD ColourLock] join check skipped: {type(e).__name__}: {e}")
        st = {"version": 1, "segment": idx, "head": head, "frames": n, "role": role, "mode": mode, "strength": float(strength),
              "ref_segment": int(ref.get("segment", 0)), "ref_time": ref.get("time"), "faces": int(found), "plan": P, "end": end,
              "join": joined, "time": time.time(),
              # the render's own per-frame skin measurement (raw, NaN = no face): a finish run measures its frames again
              # and falls back to these where its own face finder misses (the render could also use Video 3's face box)
              "render_skin": [[None if np.isnan(v) else float(round(v, 5)) for v in row] for row in M[:, 0:5].tolist()]}
        if joined:
            note += f" · join: continues {joined['against']}"
        elif new_shot:
            note += f" · starts shot {shot + 1} (CUT SCENES): the cut stays a cut"
        st["summary"] = summary(P, head, n)
        write_json(seg_path(project, idx), st)
        if role == "reference":
            sk, rs = ref.get("skin") or {}, ref.get("rest") or {}
            of = f" of shot {shot + 1} (CUT SCENES)" if shot is not None else ""
            if not sk and not rs:
                return images, (f"{label}: no face found in segment {idx} — left as rendered (the first segment with a face "
                                f"becomes the colour reference{of})")
            return images, (f"{label}: segment {idx} is the colour reference{of} ({sk.get('frames', 0)} frames with a face, "
                            f"{rs.get('frames', 0)} with background) — left as rendered")
        out, kept = guard_frames(images, apply_plan(images, P))
        if P.get("rest_held"):
            note += " · too little background in this segment: the rest of the frame keeps the previous segment's correction"
        if kept:
            note += f" · {kept} frame(s) could not be corrected and stay as rendered"
        return out, f"{label}: " + describe(st["summary"], idx) + f" · faces measured in {found}/{n} frames{note}"
    # finish runs / SEGMENT REVIEW takes: the render's targets, the skin measured again on these frames
    st = read_json(seg_path(project, idx))
    if st and st.get("role") == "off":
        return images, f"{label}: the render left segment {idx} as it was ({st.get('why', 'OFF')}) — left as is"
    if not st or "plan" not in st:
        return images, (f"{label}: segment {idx} has no colour fit (rendered before 2.2.2) — left as is; "
                        f"the STITCH colour_lock can lock the finished video")
    if st.get("role") == "reference":
        return images, f"{label}: segment {idx} is the colour reference — left as is"
    P = _clean_plan(st["plan"])
    if P.get("skin"):
        M, found, err = measure(images)
        if not err and st.get("render_skin"):
            R_ = np.array([[np.nan if v is None else v for v in row] for row in st["render_skin"]], dtype=float)
            m_ = min(n, R_.shape[0])
            miss = np.isnan(M[:m_, 0]) & ~np.isnan(R_[:m_, 0])
            M[:m_][miss, 0:5] = R_[:m_][miss]
            found = int((~np.isnan(M[:, 0])).sum())
        if not err and found >= max(12, n // 4):
            S = smooth(M, breaks=[head])
            P = json.loads(json.dumps(P))
            m = min(n, len(P["skin"]["now_u"]))
            for key, col in (("now_u", 0), ("now_v", 2), ("now_logY", 4)):
                P["skin"][key] = [float(S[k, col]) for k in range(m)] + P["skin"][key][m:]
    if n != len(P["r"]):
        print(f"[H3RD ColourLock] segment {idx}: {n} frames here, {len(P['r'])} at the render — parameters are held at the ends")
    out, kept = guard_frames(images, apply_plan(images, P))
    return out, (f"{label}: " + describe(summary(P, min(head, n - 1), n), idx) + " (the render's targets)"
                 + (f" · {kept} frame(s) could not be corrected and stay as rendered" if kept else ""))


class H3RDColourLock:
    """Keeps the person's skin colour and the frame's brightness where segment 0 had them, relative to Video 3.
    Each segment starts from the previous one's last frames, so a small colour bias is handed on and grows (in a
    measured 28 s render the skin got redder and blotchier every segment and stopped following Video 3's light).
    This node measures, frame by frame, how the render relates to the same frame of Video 3 — the skin (found by
    colour; the face is located with YuNet only to measure it) and the rest of the frame — and moves it back to
    segment 0's relation, smoothly over time. Segment 0 is the reference and stays as rendered. Wire the UNTRIMMED
    decoded frames, before SEAM MATCH."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The decoded segment, every sampled frame (replay head included)."}),
                "head_frames": ("INT", {"default": 22, "min": 0, "max": 512, "forceInput": True}),
                "project": ("STRING", {"forceInput": True}),
                "segment_index": ("INT", {"forceInput": True}),
                "lock": (LOCK_MODES, {"default": LOCK_MODES[0], "tooltip": "skin + rest = person swaps, outfit and product edits. "
                                      "skin only = background changes (the new background has no counterpart in Video 3). off = pass through."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "1 = segment 0's look exactly; 0.5 = half way."}),
                "fit": (FIT_MODES, {"default": FIT_MODES[0], "tooltip": "Set by the workflow: the render measures against Video 3; finish runs reuse the render's targets."}),
            },
            "optional": {
                "source_frames": ("IMAGE", {"tooltip": "SEGMENT FRAMES: this segment's slice of Video 3 (render only)."}),
                "rerender": ("STRING", {"forceInput": True, "tooltip": "From FINISH CONTROL (2.2.4): 'single' when SEGMENT REVIEW re-renders one "
                                                                     "segment — segment 0 then keeps the existing colour reference."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"

    def run(self, images, head_frames, project, segment_index, lock, strength, fit=FIT_MODES[0], source_frames=None, rerender=""):
        try:
            out, info = lock_segment(images, source_frames, head_frames, project, segment_index, lock, strength,
                                     fresh=str(fit).startswith("fit now"), keep_reference=str(rerender or "") == "single")
        except Exception as e:  # never stop a 25-minute render for a colour correction
            out, info = images, f"colour lock: skipped ({type(e).__name__}: {e})"
        print("[H3RD ColourLock] " + info)
        return (out, info)


# ----------------------------------------------------------------------------------------------
# the whole video at once (STITCH colour_lock, renders before 2.2.2)
# ----------------------------------------------------------------------------------------------
class TimelineLock:
    """The whole finished video at once (STITCH colour_lock, renders before 2.2.2): measured in one pass, then
    planned segment by segment with exactly the chain's rules while it is re-encoded (plan_for needs the previous
    segment's locked last frame and this segment's first frame for the join)."""

    def __init__(self, M, S, ref, ref_seg, seg_bounds, mode, strength):
        self.M, self.S, self.ref, self.ref_seg = M, S, ref, ref_seg
        self.bounds, self.mode, self.strength = seg_bounds, mode, strength
        self.prev_end = None
        self.lines = []

    def plan_for(self, i, prev_last=None, first=None):
        a, b = self.bounds[i]
        role = "reference" if i <= self.ref_seg else "lock"

        def plan_fn(off_s=None, off_r=None):
            return plan_segment(self.M[a:b], self.S[a:b], self.ref, self.prev_end, 0, self.mode, self.strength, role,
                                skin_off=off_s, rest_off=off_r)

        P, end = plan_fn()
        joined = ""
        if role == "lock" and (P.get("skin") or P.get("rest")) and prev_last is not None and first is not None:
            jm = join_match(prev_last, first, plan_fn, 0)
            if jm is not None:
                P, end = jm["P"], jm["end"]
                joined = " · join: continues segment %d" % (i - 1)
        self.prev_end = end
        if i > self.ref_seg:
            self.lines.append("  " + describe(summary(P, 0, b - a), i) + joined)
        return P


def lock_timeline(measure_iter, n_frames, seg_bounds, mode=LOCK_MODES[0], strength=1.0):
    """measure_iter yields (render_frame, source_frame) [H,W,3] float in timeline order; seg_bounds = [(start, end)].
    Returns (TimelineLock or None, report lines). The first segment with a visible face is the reference and stays
    untouched."""
    det, err = detector()
    if det is None:
        return None, [f"colour lock skipped: the face detector is not available ({err})"]
    M = np.full((n_frames, NCOL), np.nan)
    for k, (fr, sf) in enumerate(measure_iter):
        if k >= n_frames:
            break
        r_u8, r_lin = _work(fr)
        s_u8, s_lin = _work(sf, WORK_W, r_lin.shape[0]) if sf is not None else (None, None)
        M[k] = measure_frame(det, r_u8, r_lin, s_u8, s_lin)
    S = smooth(M, breaks=[a for a, _ in seg_bounds[1:]])
    ref, ref_seg = None, None
    any_face = bool(np.any(~np.isnan(M[:, 0])))
    for i, (a, b) in enumerate(seg_bounds):
        cand = reference(M, S, a, b)
        if cand.get("skin") or (not any_face and cand.get("rest")):
            ref, ref_seg = cand, i
            break
    if ref is None:
        return None, ["colour lock: no face and no background measured — nothing locked"]
    ref["time"] = 0.0
    rep = [f"colour lock: reference = segment {ref_seg} ({(ref.get('skin') or {}).get('frames', 0)} frames with a face, kept as "
           f"rendered); faces measured in {int((~np.isnan(M[:, 0])).sum())}/{n_frames} frames"]
    return TimelineLock(M, S, ref, ref_seg, seg_bounds, mode, strength), rep


NODE_CLASS_MAPPINGS = {"H3RDColourLock": H3RDColourLock}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDColourLock": "H3RD Colour Lock (skin colour + brightness stay like segment 0)"}
