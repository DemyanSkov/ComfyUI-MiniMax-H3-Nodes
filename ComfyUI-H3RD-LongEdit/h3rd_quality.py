"""Quality fixes of pack 2.2.1, measured on a real 28 s Native-768p render (6 segments, 5 joins).

1. SEAM MATCH (replaces SEAM RAMP in A). At every join the old SEAM RAMP matched the first 48 frames of the new
   segment to the new render's own replay head and did it with an additive offset in linear light. The cut in the
   delivered video then showed a uniform per-channel `gain * x + offset` step (offsets +0.004 ... +0.020 at four
   joins = lifted blacks = the white flash, -0.005 at one = the darkening), fading over 2 s; inside a segment the
   frame-to-frame transform was identity. SEAM MATCH fits that transform between the PREVIOUS segment's real last
   frame (the file the viewer sees right before the cut) and this segment's first delivered frame (robust, low-pass,
   per channel) and undoes it with a fade. A render that already matches is left alone.
2. FOLLOW CHECK (2.2.1 - 2.2.7) is removed in 2.2.8: no automatic re-render and no warning for how closely a segment
   follows Video 3. The node class stays, inert, so older workflows still load.
3. JOIN REPAIR for videos rendered before 2.2.1 (STITCH): the same fit at every join, undone over the old ramp's
   48 frames, while re-encoding.
"""
import glob
import json
import math
import os
import time

import numpy as np
import torch

from .h3rd_common import FPS, chain_dir, read_json, sanitize_project, video_dir, write_json

# the old FOLLOW CHECK's options: kept so that a 2.2.1 - 2.2.7 workflow's saved value is still valid (the node is inert)
FOLLOW_MODES = ["on — re-render a segment that does not follow Video 3", "off — for background changes / no fixed source framing"]


# ----------------------------------------------------------------------------------------------
# colour helpers
# ----------------------------------------------------------------------------------------------
def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _small(img, width=96):
    """[H,W,3] float 0..1 (torch or numpy) -> low-pass linear-light float64 numpy [h, width, 3]."""
    t = img if torch.is_tensor(img) else torch.from_numpy(np.asarray(img))
    t = t.float()
    if t.max() > 1.5:
        t = t / 255.0
    h = max(int(round(t.shape[0] * width / t.shape[1])), 8)
    x = t.permute(2, 0, 1).unsqueeze(0)
    x = torch.nn.functional.interpolate(x, size=(h, width), mode="area")
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    x = torch.nn.functional.pad(x, (2, 2, 2, 2), mode="replicate")
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, 5).repeat(3, 1, 1, 1), groups=3)
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 5, 1).repeat(3, 1, 1, 1), groups=3)
    return srgb_to_linear(x[0].permute(1, 2, 0).clamp(0, 1)).double().numpy()


def fit_tone(src, dst, iters=4, keep=0.8, mask=None):
    """Per-channel robust fit dst ~ gain * src + offset (linear light) -> (gain[3], offset[3]).
    mask = optional boolean [h,w]: fit only those pixels (2.2.2: the frame outside the skin)."""
    g_, o_ = np.ones(3), np.zeros(3)
    sel = None if mask is None else np.asarray(mask, bool).ravel()
    for c in range(3):
        x, y = src[..., c].ravel(), dst[..., c].ravel()
        if sel is not None:
            x, y = x[sel], y[sel]
        if x.std() < 0.003 or y.std() < 0.003:  # a flat frame: only an exposure gain is defined
            g_[c] = float(np.clip(y.mean() / max(x.mean(), 1e-4), 0.85, 1.18))
            continue
        m = np.ones_like(x, bool)
        g, o = 1.0, 0.0
        for _ in range(iters):
            if m.sum() < 16:
                break
            A = np.vstack([x[m], np.ones(int(m.sum()))]).T
            g, o = np.linalg.lstsq(A, y[m], rcond=None)[0]
            r = np.abs(y - (g * x + o))
            m = r <= np.quantile(r, keep)
        g_[c], o_[c] = g, o
    return g_, o_


def apply_tone(images, start, gain, offset, fade, inverse=False, skin_aware=False):
    """Map frames[start:] with x -> (x - o)/g (inverse) or g*x + o, the full step on `start`, fading to nothing over
    `fade` frames (cosine). Frames before `start` are untouched. images [N,H,W,3] float 0..1.
    skin_aware (2.2.2): the skin keeps COLOUR LOCK's colours — the step is removed from the rest of the frame only."""
    n = int(images.shape[0])
    out = images.clone()
    g = torch.tensor(gain, dtype=torch.float32)
    o = torch.tensor(offset, dtype=torch.float32)
    if skin_aware:
        from .h3rd_colour import _membership
    for k in range(max(int(start), 0), n):
        d = k - int(start)
        if d >= fade:
            break
        w = 0.5 * (1.0 + math.cos(math.pi * d / float(fade)))
        gk = 1.0 + (g - 1.0) * w
        ok = o * w
        src = srgb_to_linear(images[k].float().clamp(0, 1))
        lin = (src - ok) / gk if inverse else src * gk + ok
        if skin_aware:
            m = _membership(src).unsqueeze(-1)
            lin = m * src + (1.0 - m) * lin
        res = linear_to_srgb(lin).to(images.dtype)
        out[k] = res if bool(torch.isfinite(res).all()) else images[k]   # 2.2.7: never a non-finite frame
    return out


def is_identity(gain, offset, tol_g=0.006, tol_o=0.0015):
    return float(np.max(np.abs(np.asarray(gain) - 1.0))) < tol_g and float(np.max(np.abs(offset))) < tol_o


def clamp_tone(gain, offset):
    return np.clip(np.asarray(gain), 0.85, 1.18), np.clip(np.asarray(offset), -0.03, 0.03)


# ----------------------------------------------------------------------------------------------
# the previous segment's real last frame
# ----------------------------------------------------------------------------------------------
def newest_segment_file(project, index):
    hits = glob.glob(os.path.join(glob.escape(video_dir(project)), f"seg_{int(index):02d}_*.mp4"))
    return max(hits, key=os.path.getmtime) if hits else None


def last_frame(path):
    """The last decodable frame of a video as [H,W,3] float 0..1 (seeks close to the end first)."""
    import av
    last = None
    with av.open(path) as c:
        vs = c.streams.video[0]
        try:
            dur = float(c.duration or 0) / 1_000_000.0
            if dur > 1.0:
                c.seek(int((dur - 0.6) * 1_000_000), any_frame=False, backward=True)
        except Exception:
            pass
        for f in c.decode(vs):
            last = f
        if last is None:  # seeking failed: read it from the start
            c.seek(0)
            for f in c.decode(vs):
                last = f
    if last is None:
        raise ValueError(f"{os.path.basename(path)} has no frames")
    return torch.from_numpy(last.to_ndarray(format="rgb24")).float() / 255.0


def seam_path(project, index):
    return os.path.join(chain_dir(project), f"seam_{int(index):02d}.json")


def colour_locked(project, index):
    """2.2.2: COLOUR LOCK handled this segment's skin (and its join) — the seam then leaves the skin alone."""
    try:
        from .h3rd_colour import seg_path as colour_path
        st = read_json(colour_path(project, index)) or {}
        return st.get("role") == "lock" and bool((st.get("plan") or {}).get("skin") or (st.get("plan") or {}).get("skin_hold"))
    except Exception:
        return False


def seam_transform(project, index, first_frame, fresh=False, skin_aware=False):
    """(gain, offset, report, skin_aware) that maps this segment's first delivered frame onto the previous segment's
    last frame. fresh=True (the render) fits and stores it; otherwise the stored fit of this segment's render is
    reused, and fitted again only when it is missing (renders made before 2.2.1). skin_aware (2.2.2, COLOUR LOCK on):
    the fit uses the frame outside the skin only."""
    project = sanitize_project(project)
    idx = int(index)
    if idx <= 0:
        return None, None, "segment 0: nothing before it", False
    path = seam_path(project, idx)
    if not fresh:
        st = read_json(path)
        if st and "gain" in st:
            g_, o_ = np.array(st["gain"], dtype=float), np.array(st["offset"], dtype=float)
            if not (np.isfinite(g_).all() and np.isfinite(o_).all()):   # 2.2.7
                return np.ones(3), np.zeros(3), "the render's seam fit is not usable", False
            return (g_, o_, f"the render's seam fit (vs {st.get('target', 'the previous segment')})", bool(st.get("skin_aware", False)))
    prev = newest_segment_file(project, idx - 1)
    if not prev:
        return None, None, f"segment {idx - 1} has no video file — nothing to match", False
    target = last_frame(prev)
    a, b = _small(first_frame), _small(target)
    mask = None
    if skin_aware:
        from .h3rd_colour import skin_weight
        mask = (skin_weight(a) < 0.2) & (skin_weight(b) < 0.2)
        if mask.mean() < 0.10:      # almost all skin (an extreme close-up): COLOUR LOCK's join covers the frame
            mask = None
            g, o = np.ones(3), np.zeros(3)
        else:
            g, o = fit_tone(a, b, mask=mask)
    else:
        g, o = fit_tone(a, b)
    g, o = clamp_tone(g, o)
    if not (np.isfinite(g).all() and np.isfinite(o).all()):   # 2.2.7: a degenerate fit is no fit
        g, o = np.ones(3), np.zeros(3)
    try:
        write_json(path, {"gain": g.tolist(), "offset": o.tolist(), "target": os.path.basename(prev), "skin_aware": bool(skin_aware),
                          "time": time.time()})
    except Exception:
        pass
    return g, o, f"fit against the last frame of {os.path.basename(prev)}" + (" outside the skin" if skin_aware else ""), bool(skin_aware)


def seam_match(images, head, project, index, fade=36, fresh=False, label="seam match"):
    """images = every sampled frame (the replay head first). Returns (images, info)."""
    head = int(head)
    n = int(images.shape[0])
    if int(index) <= 0 or head <= 0 or n <= head:
        if int(index) > 0 and head <= 0:   # 2.4.0 CUT SCENES: a new shot — the cut stays a cut
            return images, f"{label}: segment {int(index)} starts a new shot (CUT SCENES) — the cut stays a cut, nothing to match"
        return images, f"{label}: segment {int(index)} starts the video — nothing to match"
    try:
        g, o, how, skin_aware = seam_transform(project, index, images[head], fresh=fresh,
                                               skin_aware=colour_locked(sanitize_project(project), index))
    except Exception as e:
        return images, f"{label}: skipped ({type(e).__name__}: {e})"
    if g is None:
        return images, f"{label}: {how}"
    if is_identity(g, o):
        return images, f"{label}: segment {int(index)} already continues the previous one ({how}) — no change"
    # fit maps first -> previous: apply it directly (the full step on the first delivered frame, fading out)
    out = apply_tone(images, head, g, o, int(fade), skin_aware=skin_aware)
    info = (f"{label}: segment {int(index)} matched to the end of segment {int(index) - 1} ({how}): gain "
            f"{['%.3f' % v for v in g]} offset {['%+.4f' % v for v in o]} on the first frame, fading over {int(fade)} frames"
            + (" — the skin keeps COLOUR LOCK's colours" if skin_aware else ""))
    return out, info


class H3RDSeamMatch:
    """Makes the first frames of a segment continue the previous segment's look: fits the per-channel tone step
    between the previous segment's real last frame (its saved video) and this segment's first delivered frame, and
    removes it, fading out over `fade_frames`. Replaces SEAM RAMP, whose head-based offset lifted the blacks at every
    join (the white flash). Wire the UNTRIMMED frames; the replay head passes through and is trimmed afterwards."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "head_frames": ("INT", {"default": 22, "min": 0, "max": 512, "forceInput": True}),
                "project": ("STRING", {"forceInput": True}),
                "segment_index": ("INT", {"forceInput": True}),
                "match": ("BOOLEAN", {"default": True, "tooltip": "ON: the first frames continue the previous segment's look (no flash at the join). OFF: pass through."}),
                "fade_frames": ("INT", {"default": 36, "min": 1, "max": 240, "tooltip": "Frames over which the correction fades out (36 = 1.5 s)."}),
                "fit": (["fit now (render)", "reuse the render's fit (finish)"], {"default": "fit now (render)",
                        "tooltip": "Set by the workflow: the render fits against the previous segment's file; finish runs reuse that fit."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"

    def run(self, images, head_frames, project, segment_index, match, fade_frames, fit="fit now (render)"):
        if not match:
            return (images, "seam match OFF")
        out, info = seam_match(images, head_frames, project, segment_index, fade_frames, fresh=fit.startswith("fit now"))
        print("[H3RD SeamMatch] " + info)
        return (out, info)


# ----------------------------------------------------------------------------------------------
# FOLLOW CHECK — removed in 2.2.8
# ----------------------------------------------------------------------------------------------
class H3RDFollowCheck:
    """Removed in 2.2.8: the render gate no longer judges how closely a segment follows Video 3, never re-renders a
    segment for it and shows no warning about it (re-render a segment you do not like by hand: SEGMENT REVIEW ->
    RE-RENDER). This node is kept only so that workflows saved with 2.2.1 - 2.2.7 still load and run: it measures
    nothing, writes nothing and prints nothing. Delete it from an old workflow whenever you like."""

    DEPRECATED = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Not used since 2.2.8."}),
                "source_frames": ("IMAGE", {"tooltip": "Not used since 2.2.8."}),
                "head_frames": ("INT", {"default": 22, "min": 0, "max": 512, "forceInput": True}),
                "project": ("STRING", {"forceInput": True}),
                "segment_index": ("INT", {"forceInput": True}),
                "check": (FOLLOW_MODES, {"default": FOLLOW_MODES[0], "tooltip": "Not used since 2.2.8."}),
            },
            "optional": {"reroll": ("INT", {"forceInput": True})},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("verdict", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Not used since 2.2.8 (kept so older workflows load). Measures nothing."

    def run(self, images, source_frames, head_frames, project, segment_index, check, reroll=0):
        return ("", "")

# ----------------------------------------------------------------------------------------------
# 2.2.7: an EMPTY segment (black / blank frames where Video 3 has a picture) is never built on
# ----------------------------------------------------------------------------------------------
def _grey_frames(path, width=64):
    """Every frame of a video as [N, h, width] float 0..1 grey (PyAV scales in C)."""
    import av
    out = []
    with av.open(path) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        for f in c.decode(vs):
            h = max(int(round(f.height * width / max(f.width, 1) / 2.0)) * 2, 8)
            out.append(f.reformat(width=width, height=h, format="gray").to_ndarray().astype(np.float32) / 255.0)
    return np.stack(out) if out else np.zeros((0, 8, width), np.float32)


def segment_broken(project, index, seg_file, source_video=None):
    """Does the saved segment have empty frames — black, white or flat — where Video 3 has a picture?
    Returns None (fine) or {"dead": frames, "frames": total, "first": first empty frame}."""
    fr = _grey_frames(seg_file)
    n = int(fr.shape[0])
    if n == 0:
        return {"dead": 0, "frames": 0, "first": 0}
    flat = fr.reshape(n, -1)
    dead = (flat.std(1) < 0.004) | (flat.max(1) < 0.03)
    if not dead.any():
        return None
    alive = np.ones(n, bool)                # without Video 3 to compare with, every empty frame counts
    try:
        plan = read_json(os.path.join(chain_dir(project), "plan.json"), {}) or {}
        seg = (plan.get("segments") or [])[int(index)]
        if source_video and os.path.isfile(source_video):
            from .h3rd_source import decode_slice
            sf, _ = decode_slice(source_video, int(plan.get("source_start_frame", 0)) + int(seg["start"]), n, 64, fr.shape[1])
            g = sf.numpy().mean(-1).reshape(n, -1)
            alive = (g.std(1) > 0.02) & (g.max(1) > 0.1)   # a fade to black in Video 3 itself is not an error
    except Exception as e:
        print(f"[H3RD Gate] empty-frame check: Video 3 not compared ({type(e).__name__}: {e})")
    bad = dead & alive
    k = int(bad.sum())
    if k < max(3, int(0.02 * n)):
        return None
    return {"dead": k, "frames": n, "first": int(np.argmax(bad))}


# ----------------------------------------------------------------------------------------------
# join repair (videos rendered before 2.2.1)
# ----------------------------------------------------------------------------------------------
def repair_joins(frames_by_segment, fade=48):
    """frames_by_segment: list of [N,H,W,3] float tensors (delivered frames, in order). At every join the step
    last-frame -> first-frame is fitted and undone over `fade` frames. Returns (list, report lines)."""
    out, rep = [frames_by_segment[0]], []
    for k in range(1, len(frames_by_segment)):
        cur = frames_by_segment[k]
        g, o = fit_tone(_small(out[-1][-1]), _small(cur[0]))     # first ~ g * previous + o
        g, o = clamp_tone(g, o)
        if is_identity(g, o):
            out.append(cur)
            rep.append(f"join {k - 1}->{k}: no step")
            continue
        out.append(apply_tone(cur, 0, g, o, fade, inverse=True))
        rep.append(f"join {k - 1}->{k}: removed gain {['%.3f' % v for v in g]} offset {['%+.4f' % v for v in o]} over {fade} frames")
    return out, rep


NODE_CLASS_MAPPINGS = {"H3RDSeamMatch": H3RDSeamMatch, "H3RDFollowCheck": H3RDFollowCheck}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDSeamMatch": "H3RD Seam Match (continue the previous segment's look)",
                              "H3RDFollowCheck": "H3RD Follow Check (not used since 2.2.8)"}
