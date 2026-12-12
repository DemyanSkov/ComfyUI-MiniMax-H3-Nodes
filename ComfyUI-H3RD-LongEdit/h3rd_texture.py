"""2.3: TEXTURE LOCK — optional, OFF by default. Keeps the skin texture of later segments at segment 0's level.

Every segment starts from the previous one's last frames (Motion Context), so skin texture that one render makes a
little too strong is handed on and builds up along the chain ("texture burn": crunchy, etched, mottled skin). Measured
on the 28 s baby render (6 segments): from segment 2 on, the skin's texture contrast was 1.5-2x segment 0's; against
Video 3 at the same moments (the baby came closer to the camera, which shows more detail anyway) 1.2-1.5x.
Like COLOUR LOCK, this node works on the decoded frames and never touches the chain latent.

Measured on the biggest face, frame by frame (YuNet finds it; skin is weighted by colour; eyes, brows, nostrils, lips
and the jaw line are left out), as robust contrast of the log-brightness in two scales relative to the face width:
    fine   — up to 1/80 of the face width (pores, grain, crunch)
    medium — 1/80 to 1/20 of the face width (mottling, blotches, etched patches)
each divided by the same measurement on the same frame of Video 3 (focus, motion blur, distance and light of the camera
cancel out), then the median over the segment. Segment 0 sets the reference. A later segment more than 8 % above it is
brought back to segment 0's level + 8 %: the fine and medium texture of the skin of every face (face, ears, neck) is
turned down by one gain per scale for the whole segment (never below 45 %, never up), faded in from the previous
segment's gain over the first second after the join. The split into fine / medium / coarse follows the edges of the
face (guided filter), so eyes, brows, lips and the outline stay sharp and nothing gets a halo; brightness, colour and
the shape of the face (coarser than 1/20 of its width) are not touched.

Files: h3_chain/<project>/texture_ref.json (segment 0's levels)
       h3_chain/<project>/texture_NN.json  (this segment's levels and gains; finish passes and review takes reuse them)
"""
import math
import os
import time

import numpy as np
import torch

from .h3rd_common import chain_dir, read_json, sanitize_project, write_json, shot_of, starts_shot

TEX_MODES = ["off", "on — skin texture stays at segment 0's level"]
FIT_MODES = ["fit now (render)", "reuse the render's fit (finish)"]
G_MIN = 0.45          # a scale is turned down to 45 % at most (the edge-aware split keeps part of the texture anyway)
TOL = 0.08            # up to 8 % above segment 0's level is left alone (measurement noise of one segment)
JOIN_FADE = 24        # frames over which a segment moves from the previous segment's last gains to its own
MIN_VALID = 8         # frames with a measurement before anything is changed
REACH = 8             # a face that is not found holds its box this many frames (blinks, motion blur)
RAMP = 6              # the correction fades in / out over this many frames where a face appears / disappears
EPS = 0.004           # log offset (sRGB) of the correction
GF_EPS = (0.15 ** 2, 0.25 ** 2)   # guided filter: log-brightness variance below which a window counts as texture
VERSION = 1


def ref_path(project, shot=None):
    """The texture reference. 2.4.0 CUT SCENES: every shot has its own (shot 0 keeps the project's file)."""
    return os.path.join(chain_dir(project), "texture_ref.json" if not shot else f"texture_ref_shot{int(shot):02d}.json")


def seg_path(project, index):
    return os.path.join(chain_dir(project), f"texture_{int(index):02d}.json")


# ----------------------------------------------------------------------------------------------
# blurs (torch, CPU)
# ----------------------------------------------------------------------------------------------
def _blur(x, sigma):
    """x [C,H,W] float -> Gaussian-blurred [C,H,W] (separable, reflected edges)."""
    sigma = float(sigma)
    r = max(1, int(3.0 * sigma + 0.5))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=torch.float32) ** 2) / (2.0 * sigma * sigma))
    c = x.shape[0]
    y = x.unsqueeze(0)
    pw, ph = min(r, x.shape[2] - 1), min(r, x.shape[1] - 1)
    if pw > 0:
        y = torch.nn.functional.pad(y, (pw, pw, 0, 0), mode="reflect")
        kw = k[r - pw: r + pw + 1]
        y = torch.nn.functional.conv2d(y, (kw / kw.sum()).view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    if ph > 0:
        y = torch.nn.functional.pad(y, (0, 0, ph, ph), mode="reflect")
        kh = k[r - ph: r + ph + 1]
        y = torch.nn.functional.conv2d(y, (kh / kh.sum()).view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return y[0]


def _sigmas(face_w):
    """(fine / medium boundary, medium / coarse boundary) in pixels for a face this wide."""
    return max(0.8, float(face_w) / 80.0), max(2.5, float(face_w) / 20.0)


def _bands(x, sf, sm):
    """x [C,H,W] -> (blurred at the fine boundary, blurred at the medium boundary). A wide blur runs at half
    resolution (the part it splits off is smooth). Measurement and correction both use this."""
    b1 = _blur(x, sf)
    if sm >= 3.0 and x.shape[1] >= 32 and x.shape[2] >= 32:
        size = (int(x.shape[1]), int(x.shape[2]))
        d = torch.nn.functional.interpolate(x.unsqueeze(0), size=((size[0] + 1) // 2, (size[1] + 1) // 2), mode="area")[0]
        d = _blur(d, math.sqrt(max(sm * sm - 0.6, 1.0)) / 2.0)
        b2 = torch.nn.functional.interpolate(d.unsqueeze(0), size=size, mode="bilinear", align_corners=False)[0]
    else:
        b2 = _blur(x, sm)
    return b1, b2


def _gauss1(x, sigma):
    r = int(3 * sigma)
    if r < 1 or len(x) < 2:
        return np.asarray(x, dtype=float)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(np.asarray(x, dtype=float), r, mode="edge"), k, mode="valid")


# ----------------------------------------------------------------------------------------------
# faces: every face of every frame, followed over time
# ----------------------------------------------------------------------------------------------
def _faces_in(det, u8, lin):
    """Every real face (x, y, w, h) in pixels of the working image (COLOUR LOCK's rules: score, skin inside)."""
    from .h3rd_colour import MIN_SCORE, _inner, _skinlike
    h, w = u8.shape[:2]
    try:
        det.setInputSize((int(w), int(h)))
        _, faces = det.detect(np.ascontiguousarray(u8[..., ::-1]))
    except Exception:
        return []
    out = []
    for r in (faces if faces is not None else []):
        x, y, bw, bh, score = float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[14])
        if bw < 8 or bh < 8 or score < MIN_SCORE:
            continue
        px = _inner(lin, (x, y, bw, bh))
        if px is None or float(_skinlike(px).mean()) < 0.35:
            continue
        out.append((x, y, bw, bh))
    return out


def detect(images):
    """Per frame: every face (x, y, w, h) in full-resolution pixels. Returns (list, error or None)."""
    from .h3rd_colour import WORK_W, _work, detector
    det, why = detector()
    n = int(images.shape[0])
    if det is None:
        return [[] for _ in range(n)], why
    s = int(images.shape[2]) / float(WORK_W)
    out = []
    for i in range(n):
        u8, lin = _work(images[i])
        out.append([(f[0] * s, f[1] * s, f[2] * s, f[3] * s) for f in _faces_in(det, u8, lin)])
    return out, None


def _iou(a, b):
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def _runs(mask):
    out, t, n = [], 0, len(mask)
    while t < n:
        if mask[t]:
            s = t
            while t < n and mask[t]:
                t += 1
            out.append((s, t))
        else:
            t += 1
    return out


def tracks(dets, min_len=6):
    """Faces followed from frame to frame, the biggest first. Each track: boxes [n,4] (NaN where absent, smoothed),
    weight [n] (fades in / out where the face appears / leaves), found [n] (detected within 2 frames)."""
    n = len(dets)
    raw = []
    for t, faces in enumerate(dets):
        pairs = sorted(((_iou(f, tr["b"][-1]), i, j) for j, tr in enumerate(raw) if t - tr["t"][-1] <= REACH
                        for i, f in enumerate(faces)), reverse=True)
        used_f, used_t = set(), set()
        for iou, i, j in pairs:
            if iou < 0.2 or i in used_f or j in used_t:
                continue
            raw[j]["t"].append(t)
            raw[j]["b"].append(faces[i])
            used_f.add(i)
            used_t.add(j)
        for i, f in enumerate(faces):
            if i not in used_f:
                raw.append({"t": [t], "b": [f]})
    out = []
    idx = np.arange(n)
    for tr in raw:
        if len(tr["t"]) < min_len:
            continue
        ts, B = np.asarray(tr["t"]), np.asarray(tr["b"], dtype=float)
        present = np.zeros(n, bool)
        present[max(ts[0] - REACH, 0): min(ts[-1] + REACH, n - 1) + 1] = True
        for a, b in zip(ts[:-1], ts[1:]):
            if b - a > 2 * REACH:                       # a long gap: the face was away
                present[a + REACH + 1: b - REACH] = False
        boxes = np.stack([np.interp(idx, ts, B[:, c]) for c in range(4)], 1)
        weight = np.zeros(n)
        for s, e in _runs(present):
            for c in range(4):
                boxes[s:e, c] = _gauss1(boxes[s:e, c], 2.0)
            t_ = np.arange(s, e)
            fade_in = np.clip((t_ - s + 1) / float(RAMP), 0, 1) if s > 0 else np.ones(e - s)
            fade_out = np.clip((e - t_) / float(RAMP), 0, 1) if e < n else np.ones(e - s)
            weight[s:e] = np.minimum(fade_in, fade_out)
        boxes[~present] = np.nan
        found = np.zeros(n, bool)
        for t_ in ts:
            found[max(t_ - 2, 0): t_ + 3] = True
        out.append({"boxes": boxes, "weight": weight, "found": found & present, "area": float(np.sum(B[:, 2] * B[:, 3]))})
    out.sort(key=lambda tr: -tr["area"])
    return out


# ----------------------------------------------------------------------------------------------
# measurement
# ----------------------------------------------------------------------------------------------
def spread(img, box):
    """(fine, medium) robust texture contrast of the face's skin in log-brightness, or None.
    img [H,W,3] sRGB 0..1; box (x, y, w, h) in its pixels."""
    from .h3rd_colour import _lin_t, skin_weight
    x, y, w, h = box
    H, W = int(img.shape[0]), int(img.shape[1])
    sf, sm = _sigmas(w)
    m = int(3 * sm) + 2
    x0, x1 = int(max(x - m, 0)), int(min(x + w + m, W))
    y0, y1 = int(max(y - m, 0)), int(min(y + h + m, H))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    c = img[y0:y1, x0:x1].float().clamp(0, 1)
    lin = _lin_t(c)
    L = torch.log((lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722).clamp_min(1e-4)).unsqueeze(0)
    P = _blur(L, 0.7)
    b1, b2 = _bands(L, sf, sm)
    fine, med = (P - b1)[0], (b1 - b2)[0]
    yy = torch.arange(y0, y1, dtype=torch.float32)[:, None] + 0.5
    xx = torch.arange(x0, x1, dtype=torch.float32)[None, :] + 0.5
    ell = ((xx - (x + 0.5 * w)) / (0.42 * w)) ** 2 + ((yy - (y + 0.58 * h)) / (0.42 * h)) ** 2 < 1.0
    keep = (skin_weight(lin) > 0.5) & ell
    if int(keep.sum()) < 150:
        return None
    g = _blur(L, max(1.0, w / 60.0))[0]
    gy, gx = torch.zeros_like(g), torch.zeros_like(g)
    gy[1:-1] = (g[2:] - g[:-2]) * 0.5
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) * 0.5
    gm = torch.sqrt(gx * gx + gy * gy)
    vals = gm[keep]
    if vals.numel() > 200_000:
        vals = vals[torch.randperm(vals.numel())[:200_000]]
    keep = keep & (gm <= torch.quantile(vals, 0.7))       # eyes, brows, nostrils, lips and the jaw line left out
    if int(keep.sum()) < 100:
        return None
    ef = float(fine[keep].abs().median()) / 0.6745
    em = float(med[keep].abs().median()) / 0.6745
    if not (math.isfinite(ef) and math.isfinite(em)) or ef <= 1e-6 or em <= 1e-6:
        return None
    return ef, em


def measure(images, source, trks, frames=None):
    """The main (biggest) face: render spread [n,2] and Video 3 spread [n,2] per frame (NaN = not measured)."""
    n = int(images.shape[0])
    a = np.full((n, 2), np.nan)
    s = np.full((n, 2), np.nan)
    if not trks:
        return a, s
    tr = trks[0]
    todo = range(n) if frames is None else frames
    sdets = None
    for i in todo:
        if not tr["found"][i] or not np.isfinite(tr["boxes"][i]).all():
            continue
        box = tuple(float(v) for v in tr["boxes"][i])
        r = spread(images[i], box)
        if r is None:
            continue
        a[i] = r
        if source is None:
            continue
        j = min(i, int(source.shape[0]) - 1)
        sb = box                                     # the edit keeps the framing: the face is where the source face is
        if sdets is None:
            sdets = detect(source)[0]
        if sdets[j]:
            best = max(sdets[j], key=lambda f: _iou(f, box))
            if _iou(best, box) > 0.1:
                sb = best
        v = spread(source[j], sb)
        if v is not None:
            s[i] = v
    return a, s


def _level(x, head):
    """Median over the delivered frames (all frames if the head is everything), or None."""
    n = x.shape[0]
    v = x[head:] if n > head else x
    ok = np.isfinite(v).all(1)
    if int(ok.sum()) < MIN_VALID:
        return None
    return np.median(v[ok], axis=0)


# ----------------------------------------------------------------------------------------------
# the correction: edge-aware split of the skin into fine / medium / coarse, fine and medium turned down
# ----------------------------------------------------------------------------------------------
def _box(x, r):
    """Mean over a (2r+1) x (2r+1) window of x [C,H,W] (float64; running sums; edges replicated)."""
    if r < 1:
        return x
    k = 2 * r + 1
    y = torch.nn.functional.pad(x.unsqueeze(0), (r, r, r, r), mode="replicate")[0]
    c = torch.nn.functional.pad(torch.cumsum(y, dim=2), (1, 0))
    y = (c[:, :, k:] - c[:, :, :-k]) / k
    c = torch.nn.functional.pad(torch.cumsum(y, dim=1), (0, 0, 1, 0))
    return (c[:, k:, :] - c[:, :-k, :]) / k


def _guided(I, p, r, eps):
    """Guided filter (He et al.): p [C,H,W] smoothed where the guide I [1,H,W] is flat, edges of I kept (no halos)."""
    mI, mp = _box(I, r), _box(p, r)
    vI = _box(I * I, r) - mI * mI
    a = (_box(I * p, r) - mI * mp) / (vI.clamp_min(0) + eps)
    b = mp - a * mI
    return _box(a, r) * I + _box(b, r)


def decompose(crop, face_w):
    """crop [H,W,3] sRGB -> (X, base_fine, base_medium) in log-sRGB [3,H,W] float64: X - base_fine = fine texture,
    base_fine - base_medium = medium texture. Eyes, brows, lips and the face's outline are edges of the guide, so they
    stay in the bases and are not touched."""
    X = torch.log(crop.permute(2, 0, 1).double() + EPS)
    I = torch.log((crop[..., 0] * 0.2126 + crop[..., 1] * 0.7152 + crop[..., 2] * 0.0722).double() + EPS).unsqueeze(0)
    sf, sm = _sigmas(face_w)
    b1 = _guided(I, X, max(1, int(round(1.2 * sf))), GF_EPS[0])
    b2 = _guided(I, X, max(2, int(round(1.2 * sm))), GF_EPS[1])
    return X, b1, b2


def _ellipse(box, H, W):
    """Face, ears and neck: (y0, y1, x0, x1, weight) — a feathered ellipse."""
    x, y, w, h = box
    cx, cy = x + 0.5 * w, y + 0.62 * h
    rx, ry = 0.95 * w, 1.25 * h
    x0, x1 = int(max(cx - rx, 0)), int(min(cx + rx, W))
    y0, y1 = int(max(cy - ry, 0)), int(min(cy + ry, H))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    yy = (torch.arange(y0, y1, dtype=torch.float32) + 0.5 - cy) / ry
    xx = (torch.arange(x0, x1, dtype=torch.float32) + 0.5 - cx) / rx
    d = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    t = ((1.0 - d) / 0.35).clamp(0, 1)
    return y0, y1, x0, x1, t * t * (3 - 2 * t)


def apply_frame(img, faces, gf, gm):
    """img [H,W,3] sRGB 0..1; faces [(box, weight)]. The fine / medium texture of the skin around each face is scaled by
    gf / gm, in the log of every channel alike (brightness and colour stay)."""
    from .h3rd_colour import _lin_t, _membership
    H, W = int(img.shape[0]), int(img.shape[1])
    out, done = None, None
    for box, wt in faces:
        f_eff, m_eff = 1.0 - wt * (1.0 - gf), 1.0 - wt * (1.0 - gm)
        if f_eff >= 0.999 and m_eff >= 0.999:
            continue
        reg = _ellipse(box, H, W)
        if reg is None:
            continue
        y0, y1, x0, x1, ell = reg
        if out is None:
            out, done = img.clone(), torch.zeros((H, W), dtype=torch.float32)
        crop = out[y0:y1, x0:x1].float().clamp(0, 1)
        X, b1, b2 = decompose(crop, box[2])
        new = (torch.exp(b2 + m_eff * (b1 - b2) + f_eff * (X - b1)) - EPS).float().clamp(0, 1)
        mem = _membership(_lin_t(crop))
        t = ((mem - 0.12) / 0.38).clamp(0, 1)                 # full strength on clear skin, none off the skin
        msk = t * t * (3 - 2 * t) * ell * (1.0 - done[y0:y1, x0:x1])
        cur = crop.permute(2, 0, 1)
        res = cur + msk.unsqueeze(0) * (new - cur)
        if not bool(torch.isfinite(res).all()):
            continue
        out[y0:y1, x0:x1] = res.permute(1, 2, 0).to(img.dtype)
        done[y0:y1, x0:x1] = torch.maximum(done[y0:y1, x0:x1], ell)
    return img if out is None else out


def _faces_at(trks, i):
    return [(tuple(float(v) for v in tr["boxes"][i]), float(tr["weight"][i])) for tr in trks
            if tr["weight"][i] > 0 and np.isfinite(tr["boxes"][i]).all()]


def apply(images, g, trks, frames=None):
    """Every frame (or only `frames`) corrected with its gains g [n,2]; frames the correction would blank stay as they are."""
    from .h3rd_colour import guard_frames
    out = images.clone()
    for i in (range(int(images.shape[0])) if frames is None else frames):
        faces = _faces_at(trks, i)
        if faces and (g[i] < 0.999).any():
            out[i] = apply_frame(images[i], faces, float(g[i, 0]), float(g[i, 1]))
    return guard_frames(images, out)


def frame_gains(n, head, g_seg, prev_end):
    """The replay head keeps the previous segment's last gains; the segment fades from them to its own over JOIN_FADE."""
    g = np.tile(np.clip(np.asarray(g_seg, dtype=float), G_MIN, 1.0), (n, 1))
    pe = np.clip(np.asarray(prev_end if prev_end is not None else [1.0, 1.0], dtype=float), G_MIN, 1.0)
    h = min(max(int(head), 0), n)
    g[:h] = pe
    for t in range(h, min(h + JOIN_FADE, n)):
        a = (t - h + 1) / float(JOIN_FADE)
        g[t] = pe + (g[t] - pe) * a
    return g


def fit(images, source, trks, head, ref, strength):
    """This segment's gains (fine, medium) and its levels. Level = median render / Video 3 texture over the delivered
    frames; a band more than TOL above segment 0's is brought back to segment 0's level x (1 + TOL). The correction
    is applied once to every 3rd frame and measured again, so the gains land on the target (one secant step)."""
    a, s = measure(images, source, trks)
    q = a / s
    L0 = _level(q, head)
    if L0 is None:
        return None
    r0 = np.array([ref["fine"], ref["medium"]], dtype=float)
    target = L0 - float(strength) * np.maximum(L0 - r0 * (1.0 + TOL), 0.0)
    g1 = np.where(L0 > target + 1e-9, np.clip(target / L0, G_MIN, 1.0), 1.0)
    res = {"L0": L0, "target": target, "g": g1, "A0": _level(a, head), "A1": None, "refined": False, "faces": int(np.isfinite(q).all(1).sum())}
    if (g1 >= 0.999).all():
        res["A1"] = res["A0"]
        return res
    n = int(images.shape[0])
    lo = head + JOIN_FADE if n - (head + JOIN_FADE) >= 3 * MIN_VALID else head
    sub = [i for i in range(min(lo, n - 1), n, 3) if np.isfinite(q[i]).all()]
    if len(sub) >= MIN_VALID:
        a1 = np.full((n, 2), np.nan)
        main = trks[0]
        for i in sub:                       # the trial: only these frames, corrected one at a time (no copy of the segment)
            faces = _faces_at(trks, i)
            if faces and np.isfinite(main["boxes"][i]).all():
                v = spread(apply_frame(images[i], faces, float(g1[0]), float(g1[1])), tuple(float(x) for x in main["boxes"][i]))
                if v is not None:
                    a1[i] = v
        ok = [i for i in sub if np.isfinite(a1[i]).all()]
        if len(ok) >= MIN_VALID:
            q1 = np.median(a1[ok] / s[ok], axis=0)
            q0 = np.median(q[ok], axis=0)
            g = g1.copy()
            for b in range(2):
                # the level falls linearly with (1 - g): g* reaches the target. A trial that hardly moved the level
                # (the face mostly off the skin mask) keeps the first estimate instead of running to the floor.
                if g1[b] < 0.999 and (q0[b] - q1[b]) > 0.2 * q0[b] * (1.0 - g1[b]):
                    g[b] = 1.0 - (q0[b] - target[b] * q0[b] / L0[b]) * (1.0 - g1[b]) / (q0[b] - q1[b])
            g = np.clip(g, G_MIN, 1.0)
            A1_trial = np.median(a1[ok], axis=0)
            A0_sub = np.median(a[ok], axis=0)
            # the render's level once corrected with g (same linear model), for finish passes and review takes
            frac = np.where(g1 < 0.999, (1.0 - g) / np.maximum(1.0 - g1, 1e-6), 0.0)
            res.update({"g": g, "A1": A0_sub - (A0_sub - A1_trial) * frac, "A0": A0_sub, "refined": True,
                        "trial": {"g": g1.tolist(), "level": (q1 / r0).tolist(), "before": (q0 / r0).tolist()}})
            return res
    res["A1"] = res["A0"] * g1 if res["A0"] is not None else None
    return res


# ----------------------------------------------------------------------------------------------
# reference (segment 0) and one segment
# ----------------------------------------------------------------------------------------------
def _reference(images, source, trks, head, label):
    a, s = measure(images, source, trks)
    L = _level(a / s, head)
    if L is None:
        return None
    return {"version": VERSION, "fine": float(L[0]), "medium": float(L[1]), "frames": int(np.isfinite(a / s).all(1).sum()),
            "from": label, "time": time.time()}


def _reference_from_segment0(project):
    """The lock was switched on after segment 0 was rendered: segment 0's levels from its saved video and Video 3."""
    from .h3rd_colour import read_video_frames
    from .h3rd_quality import newest_segment_file
    from .h3rd_source import decode_slice
    plan_ = read_json(os.path.join(chain_dir(project), "plan.json"), {}) or {}
    st = read_json(os.path.join(chain_dir(project), "gate_render.json"), {}) or {}
    src = st.get("source_video")
    f0 = newest_segment_file(project, 0)
    if not (plan_.get("segments") and src and os.path.isfile(src) and f0):
        return None
    frames = read_video_frames(f0)
    seg0 = plan_["segments"][0]
    n = min(int(frames.shape[0]), int(seg0["deliver"]))
    srcf, _ = decode_slice(src, int(plan_.get("source_start_frame", 0)) + int(seg0["start"]), n,
                           int(frames.shape[2]), int(frames.shape[1]))
    trks = tracks(detect(frames[:n])[0])
    return _reference(frames[:n], srcf, trks, 0, f"segment 0's video ({os.path.basename(f0)})")


def _off_record(project, k, why):
    """The render left this segment as it is: finish passes and review takes must not reuse an older fit."""
    p = seg_path(project, k)
    try:
        if why != "off" or os.path.isfile(p):
            write_json(p, {"version": VERSION, "segment": k, "applied": False, "why": why, "end": [1.0, 1.0], "time": time.time()})
    except Exception:
        pass


def _f(v):
    return None if v is None else [round(float(x), 6) for x in v]


def lock_segment(images, source, head, project, index, mode, strength=1.0, fresh=True, keep_reference=False):
    """images = every sampled frame (replay head first); source = the same frames of Video 3 (render only).
    fresh = the render (measure); else a finish pass / review take (the render's level). Returns (frames, info)."""
    project = sanitize_project(project)
    k, head, n = int(index), max(int(head or 0), 0), int(images.shape[0])
    if not fresh:
        return _reuse(images, head, project, k)
    if not (str(mode).startswith("on") and float(strength) > 0):
        _off_record(project, k, "off")
        return images, "texture lock: off"
    if source is None:
        _off_record(project, k, "no Video 3 frames")
        return images, "texture lock: no Video 3 frames connected — skipped"
    dets, why = detect(images)
    if why:
        _off_record(project, k, "no face detector")
        return images, f"texture lock: skipped — the face detector is not available ({why})"
    trks = tracks(dets)
    # 2.4.0 CUT SCENES: the first segment of every shot is that shot's reference, exactly like segment 0 of a project
    shot = shot_of(project, k)
    first = k == 0 or starts_shot(project, k)
    rp = ref_path(project, shot)
    ref = read_json(rp) if (not first or keep_reference) else None
    note = ""
    if first and keep_reference and ref:
        note = (" (segment 0 rendered again: the reference the later segments use is kept)" if k == 0
                else f" (the first segment of shot {shot + 1} rendered again: the reference its later segments use is kept)")
    elif not first and not ref and not shot:
        try:
            ref = _reference_from_segment0(project)
        except Exception as e:
            print(f"[H3RD TextureLock] segment 0's levels could not be measured from its video: {type(e).__name__}: {e}")
            ref = None
        if ref:
            ref["segment"] = 0
            write_json(rp, ref)
            note = " (reference measured from segment 0's video)"
    if not ref:
        ref = _reference(images, source, trks, head, f"segment {k}")
        of = f" of shot {shot + 1} (CUT SCENES)" if shot is not None else ""
        if ref is None:
            _off_record(project, k, "no face measured")
            return images, (f"texture lock: segment {k} has too few frames with a measurable face — left as rendered; "
                            f"the next segment with a face becomes the reference{of}")
        ref["segment"] = k
        if shot:
            ref["shot"] = shot
        write_json(rp, ref)
        write_json(seg_path(project, k), {"version": VERSION, "segment": k, "applied": False, "role": "reference",
                                          "end": [1.0, 1.0], "ref_time": ref["time"], "time": time.time()})
        return images, (f"texture lock: segment {k} is the reference{of} (skin texture fine {ref['fine']:.2f}x, medium "
                        f"{ref['medium']:.2f}x Video 3's, {ref['frames']} frames) — left as rendered")
    r = fit(images, source, trks, head, ref, strength)
    if r is None:
        _off_record(project, k, "no face measured")
        return images, f"texture lock: too few frames with a measurable face — segment {k} left as rendered"
    # 2.4.0 CUT SCENES: a segment that starts a new shot does not fade from the previous segment's gains
    prev = read_json(seg_path(project, k - 1)) if k > 0 and not starts_shot(project, k) else None
    prev_end = prev.get("end") if prev and prev.get("ref_time") == ref.get("time") else None
    g_seg = np.asarray(r["g"], dtype=float)
    g = frame_gains(n, head, g_seg, prev_end)
    applied = bool((g < 0.999).any())
    out, kept = apply(images, g, trks) if applied else (images, 0)
    rel = r["L0"] / np.array([ref["fine"], ref["medium"]])
    write_json(seg_path(project, k), {
        "version": VERSION, "segment": k, "applied": applied, "role": "lock", "strength": float(strength), "frames": n,
        "head": head, "ref_time": ref.get("time"), "levels": _f(rel), "gain": _f(g_seg), "gains": np.round(g, 4).tolist(),
        "abs_before": _f(r["A0"]), "abs_after": _f(r["A1"]), "refined": r["refined"], "trial": r.get("trial"),
        "end": [float(g[-1, 0]), float(g[-1, 1])], "faces": r["faces"], "time": time.time()})
    base = "segment 0's" if not shot else f"segment {int(ref.get('segment', k))}'s (shot {shot + 1})"
    if not applied:
        return images, (f"texture lock: segment {k}'s skin texture is at {base} level (fine {rel[0]:.2f}x, medium "
                        f"{rel[1]:.2f}x) — nothing changed{note}")
    if (g_seg >= 0.999).all():
        return out, (f"texture lock: segment {k}'s skin texture is at {base} level (fine {rel[0]:.2f}x, medium {rel[1]:.2f}x); "
                     f"only the join fades out the previous segment's correction{note}")
    return out, (f"texture lock: segment {k} had {rel[0]:.2f}x (fine) / {rel[1]:.2f}x (medium) {base} skin texture — "
                 f"turned down to {g_seg[0]:.2f} / {g_seg[1]:.2f} on the skin of the face{note}"
                 + (f" · {kept} frame(s) stay as rendered" if kept else ""))


def _reuse(images, head, project, k):
    """Finish passes and review takes: the render's correction, scaled to how much of the render's excess texture these
    frames still have (a pass that re-rendered the skin smoother gets less, one that made it crunchier more)."""
    rec = read_json(seg_path(project, k))
    if not rec or not rec.get("applied"):
        return images, "texture lock: the render did not change this segment — left as is"
    g_r = np.asarray(rec.get("gains") or [], dtype=float)
    if g_r.ndim != 2 or g_r.shape[0] == 0 or g_r.shape[1] != 2 or not np.isfinite(g_r).all():
        return images, "texture lock: no gains saved for this segment — left as is"
    n = int(images.shape[0])
    g = np.clip(g_r[np.clip(np.arange(n), 0, g_r.shape[0] - 1)], G_MIN, 1.0)   # frames line up from the start
    dets, why = detect(images)
    if why:
        return images, f"texture lock: skipped — the face detector is not available ({why})"
    trks = tracks(dets)
    note = "the render's correction"
    A0, A1 = rec.get("abs_before"), rec.get("abs_after")
    if A0 and A1:
        a, _ = measure(images, None, trks, frames=range(min(head, n - 1), n, 2))
        P0 = _level(a, 0)
        if P0 is not None:
            A0, A1 = np.asarray(A0, dtype=float), np.asarray(A1, dtype=float)
            span = A0 - A1
            kf = np.where(span > 1e-6, np.clip((P0 - A1) / np.where(span > 1e-6, span, 1.0), 0.0, 1.5), 0.0)
            g = np.clip(1.0 - (1.0 - g) * kf, G_MIN, 1.0)
            note = f"the render's correction x{kf[0]:.2f} / x{kf[1]:.2f} (texture of these frames measured again)"
    out, kept = apply(images, g, trks)
    lo = g[min(head, n - 1):].min(0)
    return out, (f"texture lock: {note} — fine down to {lo[0]:.2f}, medium down to {lo[1]:.2f}"
                 + (f" · {kept} frame(s) stay as they are" if kept else ""))


class H3RDTextureLock:
    """2.3, OFF by default. Keeps the skin texture of later segments at segment 0's level ('texture burn': skin that
    gets crunchy, etched or mottled down a long chain). Works on the decoded frames like COLOUR LOCK; the chain latent
    is never touched. Brightness, colour and the shape of the face stay; only skin texture finer than 1/20 of the face
    width is turned down, and only where it rose above segment 0's."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The decoded segment, every sampled frame (replay head included)."}),
                "head_frames": ("INT", {"default": 22, "min": 0, "max": 512, "forceInput": True}),
                "project": ("STRING", {"forceInput": True}),
                "segment_index": ("INT", {"forceInput": True}),
                "lock": (TEX_MODES, {"default": TEX_MODES[0], "tooltip": "off = pass through, nothing measured. on = later segments "
                                     "whose skin texture rose above segment 0's are calmed back to it. Best switched on before "
                                     "segment 0 (switched on later, segment 0 is measured from its saved video)."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "1 = back to segment 0's level + 8 % (the texture is never turned down below 45 %); 0.5 = half way."}),
                "fit": (FIT_MODES, {"default": FIT_MODES[0], "tooltip": "Set by the workflow: the render measures against Video 3; finish "
                                                                       "runs reuse the render's level."}),
            },
            "optional": {
                "source_frames": ("IMAGE", {"tooltip": "This segment's slice of Video 3 (render only)."}),
                "rerender": ("STRING", {"forceInput": True, "tooltip": "From FINISH CONTROL: 'single' when SEGMENT REVIEW renders one segment "
                                                                     "— segment 0 then keeps its reference."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Optional: keeps later segments' skin texture at segment 0's level (texture burn)."

    def run(self, images, head_frames, project, segment_index, lock, strength, fit=FIT_MODES[0], source_frames=None, rerender=""):
        try:
            out, info = lock_segment(images, source_frames, head_frames, project, segment_index, lock, strength,
                                     fresh=str(fit).startswith("fit now"), keep_reference=str(rerender or "") == "single")
        except Exception as e:  # never stop a render for a texture correction
            out, info = images, f"texture lock: skipped ({type(e).__name__}: {e})"
        print("[H3RD TextureLock] " + info)
        return (out, info)


NODE_CLASS_MAPPINGS = {"H3RDTextureLock": H3RDTextureLock}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDTextureLock": "H3RD Texture Lock (skin texture stays at segment 0's level · optional)"}
