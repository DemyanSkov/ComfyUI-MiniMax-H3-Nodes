"""2.3.3: seamless joins after the finish passes (motion refine, face refine).

Every segment's refine is a re-render of its own (motion refine: 0.5 strength). Up to 2.3.2 the two sides of a join
were two different re-renders, cut in one frame: hands, face, hair colour and skin texture changed at once, and the
colour fits the finish reused (measured on the render) no longer fitted the refined frames. The render's own joins are
seamless because Motion Context pins the previous segment's last 22 frames. 2.3.3 keeps the refine per segment (a
whole-video refine does not fit in 24 GB) and closes its joins in three steps, at no extra render time:

H3RD Carry In       motion refine, before the stretch. A segment repeats the previous segment's last 22 frames (its
                    replay head); the refine re-renders them and they are trimmed afterwards. They now start from the
                    previous segment's REFINED last frames instead of the render, so the refine continues from what
                    the viewer sees at the end of the previous segment. This is how the motion nodes' own window driver
                    joins re-rendered windows (MAINodes H3 Window Loop: "crop from the running world - that is the
                    pin", pin-and-trim). SAVE PASS keeps every motion refine's last 22 delivered frames for it
                    (h3_chain/<project>/carry/seg_NN.mkv).
H3RD Match Render   after the motion refine. Every refined frame goes back to the render's colours for the same
                    moment (a per-frame tone fit against the decoded render, smoothed over time). The render's COLOUR
                    LOCK, TEXTURE LOCK and SEAM MATCH fits then fit again, so the joins keep the render's colours.
morph_blend         stitch. Each join into a refined segment is blended over the frames before its first delivered
                    frame (the same moments, rendered in both segments) along a smooth curve; the two versions are
                    aligned by optical flow first, so a moving hand passes from one to the other without doubling.
                    A raw segment after a refined one: the refined end blends back into the render's own end, which
                    the raw segment continues seamlessly.
"""
import math
import os
import time

import numpy as np
import torch

from .h3rd_common import chain_dir, read_json, sanitize_project, write_json

CARRY_FRAMES = 22          # the replay head (Motion Context's 22 frames)
BLEND_FRAMES = 22          # frames a join is blended over (0.92 s)
MATCH_SIGMA = 6.0          # frames: the per-frame colour fit is smoothed over time with this Gaussian
FLOW_LONG_SIDE = 480       # optical flow is measured at this size (long side, px)
FLOW_MAX = 0.08            # a displacement above this share of the long side is not trusted (plain dissolve there)


# ----------------------------------------------------------------------------------------------
# carry: the motion refine of segment k continues from the refined end of segment k-1
# ----------------------------------------------------------------------------------------------
def carry_paths(project, index):
    base = os.path.join(chain_dir(sanitize_project(project)), "carry", f"seg_{int(index):02d}")
    return base + ".mkv", base + ".json"


def write_carry(images, aligned_index, delivery_frames, project, index, frames=CARRY_FRAMES):
    """Keeps the last `frames` delivered frames of this segment's motion refine (images = every sampled frame, replay
    head first, in the render's colours: after MATCH RENDER, before the colour lock) for the next segment. -> info."""
    from .h3rd_review import _render_ref, write_frames
    project = sanitize_project(project)
    n = int(images.shape[0])
    a = max(min(int(aligned_index), n - 1), 0)
    d = max(min(int(delivery_frames), n - a), 1)
    P = max(min(int(frames), d), 0)
    if P <= 0:
        return "carry: nothing to keep"
    mkv, js = carry_paths(project, index)
    tail = images[a + d - P: a + d]
    write_frames(tail, mkv)
    rname, rmtime = _render_ref(project, int(index))
    write_json(js, {"version": 1, "segment": int(index), "frames": P, "width": int(tail.shape[2]), "height": int(tail.shape[1]),
                    "time": time.time(), "render_file": rname, "render_mtime": rmtime})
    return f"carry: kept segment {int(index)}'s last {P} refined frames — the next segment's motion refine continues from them"


def carry_in(images, project, segment_index, aligned_index):
    """images = the decoded segment, every sampled frame (replay head first). -> (images, info): the replay head
    replaced by the previous segment's refined end when that belongs to the previous segment's current render."""
    from .h3rd_review import _render_ref, read_frames
    project = sanitize_project(project)
    k = int(segment_index)
    n = int(images.shape[0])
    a = max(min(int(aligned_index), n), 0)
    if k <= 0 or a <= 0:
        if k > 0:   # 2.4.0 CUT SCENES: a new shot repeats nothing from the segment before
            return images, f"carry in: segment {k} starts a new shot (CUT SCENES) — refined from the render, the cut stays a cut"
        return images, f"carry in: segment {k} starts the video — refined from the render"
    mkv, js = carry_paths(project, k - 1)
    meta = read_json(js)
    if not meta or not os.path.isfile(mkv):
        return images, (f"carry in: segment {k - 1} has no motion refine yet — segment {k}'s replay frames start from the render "
                        f"(the join is still blended in the FINAL videos)")
    rname, rmtime = _render_ref(project, k - 1)
    if rname is not None:
        try:
            same = meta.get("render_file") == rname and abs(float(meta.get("render_mtime") or 0.0) - float(rmtime)) <= 1.0
        except Exception:
            same = False
        if not same:
            return images, (f"carry in: segment {k - 1}'s motion refine belongs to an older render of it — segment {k}'s replay "
                            f"frames start from the render")
    try:
        tail = read_frames(mkv)
    except Exception as e:
        return images, f"carry in: segment {k - 1}'s refined end is not readable ({type(e).__name__}) — the replay frames start from the render"
    if tuple(tail.shape[1:3]) != tuple(images.shape[1:3]):
        return images, (f"carry in: segment {k - 1}'s refined end is {int(tail.shape[2])}x{int(tail.shape[1])}, this segment is "
                        f"{int(images.shape[2])}x{int(images.shape[1])} — the replay frames start from the render")
    P = min(int(tail.shape[0]), a)
    out = images.clone()
    out[a - P: a] = tail[int(tail.shape[0]) - P:].to(dtype=images.dtype, device=images.device)
    return out, (f"carry in: segment {k}'s {P} replay frames start from segment {k - 1}'s refined end — this refine continues "
                 f"from it, so the join stays seamless")


class H3RDCarryIn:
    """MOTION REFINE, before the stretch: the frames this segment repeats from the previous one (its replay head, re-rendered
    and trimmed afterwards) start from the previous segment's refined end, so the refine continues from what the viewer
    sees there. Nothing to set; without a refined previous segment the frames pass through unchanged."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The decoded segment, every sampled frame (replay head first)."}),
            "project": ("STRING", {"forceInput": True}),
            "segment_index": ("INT", {"forceInput": True}),
            "aligned_index": ("INT", {"forceInput": True, "tooltip": "The first delivered frame = the length of the replay head."}),
        }, "optional": {
            "enable": ("BOOLEAN", {"forceInput": True, "tooltip": "From FINISH CONTROL: motion_refine is on. Off = frames pass through, nothing is read."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Motion refine continues from the previous segment's refined end (seamless joins after motion refine)."

    def run(self, images, project, segment_index, aligned_index, enable=True):
        if not enable:
            return (images, "carry in: motion refine is off")
        try:
            out, info = carry_in(images, project, segment_index, aligned_index)
        except Exception as e:   # never stop a refine for this
            out, info = images, f"carry in: skipped ({type(e).__name__}: {e})"
        print("[H3RD Seamless] " + info)
        return (out, info)


# ----------------------------------------------------------------------------------------------
# match render: the refined frames back to the render's colours, frame by frame
# ----------------------------------------------------------------------------------------------
def _gauss_smooth(x, sigma, valid):
    """x [n, c] smoothed over n with a Gaussian (sigma frames), rows where valid is False ignored."""
    n = int(x.shape[0])
    if n == 0 or sigma <= 0:
        return x
    r = int(math.ceil(3.0 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / float(sigma)) ** 2)
    w = valid.astype(np.float64)
    out = x.copy()
    for i in range(n):
        lo, hi = max(0, i - r), min(n, i + r + 1)
        kk = k[lo - i + r: hi - i + r] * w[lo:hi]
        s = float(kk.sum())
        if s > 1e-9:
            out[i] = (kk[:, None] * x[lo:hi]).sum(0) / s
    return out


def _same_moment_tone(a, b, agree=0.6, keep=0.8, iters=4):
    """b ~ gain * a + offset per channel (linear light, low-pass frames of the same moment). The refine changed some of
    the content (a hand redrawn, motion blur), so the fit starts from the pixels where both versions agree best and keeps
    the best-fitting 80 % of those in every round: a changed part never pulls the colours. -> (gain[3], offset[3]) or
    None when the frame has too little to measure."""
    d = np.abs(a - b).sum(-1).ravel()
    sel0 = d <= np.quantile(d, agree)
    if int(sel0.sum()) < 64:
        return None
    G, O = np.ones(3), np.zeros(3)
    for c in range(3):
        x, y = a[..., c].ravel(), b[..., c].ravel()
        if x[sel0].std() < 0.003 or y[sel0].std() < 0.003:      # a flat frame: only an exposure gain is defined
            G[c] = float(np.clip(np.median(y[sel0]) / max(float(np.median(x[sel0])), 1e-4), 0.85, 1.18))
            continue
        msk, g, o = sel0.copy(), 1.0, 0.0
        for _ in range(iters):
            if int(msk.sum()) < 32:
                break
            A = np.vstack([x[msk], np.ones(int(msk.sum()))]).T
            g, o = np.linalg.lstsq(A, y[msk], rcond=None)[0]
            r = np.abs(y - (g * x + o))
            msk = sel0 & (r <= np.quantile(r[sel0], keep))
        G[c], O[c] = g, o
    if not (np.isfinite(G).all() and np.isfinite(O).all()):
        return None
    # never worse than leaving the frame as it is, where the two versions agree
    before = float(np.abs(a - b).reshape(-1, 3)[sel0].mean())
    after = float(np.abs(a * G + O - b).reshape(-1, 3)[sel0].mean())
    return (G, O) if after <= before + 1e-6 else None


def match_render(images, render, sigma=MATCH_SIGMA, label="match render"):
    """images = refined frames, render = the decoded render (same frames, same moments). Per frame a robust tone fit
    render ~ gain * refined + offset (linear light, low-pass), smoothed over time and applied. -> (images, info)."""
    from .h3rd_quality import _small, clamp_tone, is_identity, linear_to_srgb, srgb_to_linear
    if render is None or images is None:
        return images, f"{label}: no render frames — left as is"
    n, m = int(images.shape[0]), int(render.shape[0])
    if n == 0 or m == 0:
        return images, f"{label}: no frames — left as is"
    G, O = np.ones((n, 3)), np.zeros((n, 3))
    ok = np.zeros(n, bool)
    for k in range(n):
        a = _small(images[k])
        b = _small(render[min(k, m - 1)])
        if a.shape != b.shape:
            continue
        fit = _same_moment_tone(a, b)
        if fit is not None:
            G[k], O[k] = fit
            ok[k] = True
    if not ok.any():
        return images, f"{label}: could not compare the frames with the render — left as is"
    G, O = _gauss_smooth(G, sigma, ok), _gauss_smooth(O, sigma, ok)
    out = images.clone()
    changed, big = 0, (0.0, 0)
    for k in range(n):
        g, o = clamp_tone(G[k], O[k])
        if is_identity(g, o):
            continue
        src = srgb_to_linear(images[k].float().clamp(0, 1))
        res = linear_to_srgb(src * torch.tensor(g, dtype=torch.float32) + torch.tensor(o, dtype=torch.float32)).to(images.dtype)
        if bool(torch.isfinite(res).all()):
            out[k] = res
            changed += 1
            step = float(np.max(np.abs(np.asarray(g) - 1.0)) + 4.0 * np.max(np.abs(o)))
            if step > big[0]:
                big = (step, k)
    if changed == 0:
        return images, f"{label}: the refined frames already have the render's colours — no change"
    g, o = clamp_tone(G[big[1]], O[big[1]])
    return out, (f"{label}: {changed} of {n} refined frames back to the render's colours (largest change on frame {big[1]}: gain "
                 f"{['%.3f' % v for v in g]} offset {['%+.4f' % v for v in o]}) — the render's colour fits apply again")


class H3RDMatchRender:
    """MOTION REFINE, after the refine: every refined frame back to the render's colours for the same moment (each re-render
    shifts the colours a little; the render's colour lock and seam fits are measured on the render). Nothing to set."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The refined frames, every sampled frame (replay head first)."}),
            "render": ("IMAGE", {"tooltip": "The decoded render of the same segment (the frames the refine started from)."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "The refined frames back to the render's colours, frame by frame (seamless joins after motion refine)."

    def run(self, images, render):
        try:
            out, info = match_render(images, render)
        except Exception as e:   # never stop a refine for a colour correction
            out, info = images, f"match render: skipped ({type(e).__name__}: {e})"
        print("[H3RD Seamless] " + info)
        return (out, info)


# ----------------------------------------------------------------------------------------------
# morph blend: two versions of the same moments, one into the other
# ----------------------------------------------------------------------------------------------
_CV2 = {"mod": None, "err": None}


def _cv2():
    if _CV2["mod"] is None and _CV2["err"] is None:
        try:
            import cv2
            if not hasattr(cv2, "DISOpticalFlow_create"):
                raise ImportError(f"OpenCV {cv2.__version__} has no DIS optical flow")
            _CV2["mod"] = cv2
        except Exception as e:
            _CV2["err"] = f"{type(e).__name__}: {e}"
    return _CV2["mod"]


def blend_weights(P):
    """Share of the later version on each of P frames: a smoothstep from ~0 to ~1 (no visible start or end)."""
    x = (np.arange(int(P), dtype=np.float64) + 1.0) / (int(P) + 1.0)
    return x * x * (3.0 - 2.0 * x)


def _mix(a, b, w):
    return (a.astype(np.float32) * (1.0 - w) + b.astype(np.float32) * w + 0.5).clip(0, 255).astype(np.uint8)


def morph_blend(tail, head, use_flow=True):
    """tail, head: lists of uint8 RGB frames [H,W,3] showing the same moments (tail = the version the video shows so
    far, head = the version the next part continues from). Frame j moves from tail[j] to head[j] along blend_weights;
    the two are aligned by optical flow first (each warped part of the way towards the other), so moving parts pass
    over without doubling. Where the flow is not trusted (the versions disagree, occlusions, very large moves) it is a
    plain dissolve. -> (frames, how)."""
    P = min(len(tail), len(head))
    if P <= 0:
        return list(tail), "nothing to blend"
    tail, head = list(tail[len(tail) - P:]), list(head[len(head) - P:])
    w = blend_weights(P)
    cv2 = _cv2() if use_flow else None
    if cv2 is None or tail[0].shape != head[0].shape:
        why = "plain dissolve" + (f" (optical flow not available: {_CV2['err']})" if use_flow and _CV2["err"] else "")
        return [_mix(tail[j], head[j], w[j]) for j in range(P)], why
    H, W = tail[0].shape[:2]
    s = min(1.0, FLOW_LONG_SIDE / float(max(H, W)))
    fw, fh = max(int(round(W * s)), 16), max(int(round(H * s)), 16)
    sx, sy = W / float(fw), H / float(fh)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def grey(img):
        return cv2.cvtColor(cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    F_ab, F_ba = [], []
    for j in range(P):
        ga, gb = grey(tail[j]), grey(head[j])
        F_ab.append(dis.calc(ga, gb, None))     # tail(x) ~ head(x + F_ab(x))
        F_ba.append(dis.calc(gb, ga, None))     # head(x) ~ tail(x + F_ba(x))
    # the two versions move together, so their offset changes slowly: 3-tap smoothing removes flicker of the warp
    F_ab = [np.mean(F_ab[max(j - 1, 0): min(j + 2, P)], axis=0) for j in range(P)]
    F_ba = [np.mean(F_ba[max(j - 1, 0): min(j + 2, P)], axis=0) for j in range(P)]
    gx, gy = np.meshgrid(np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32))
    GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    lim = FLOW_MAX * max(fw, fh)

    def consistency(f, g):
        # f on its own grid, g the reverse flow: f(x) + g(x + f(x)) ~ 0 where the match holds (else occluded / unsure)
        bx = cv2.remap(g[..., 0], gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        by = cv2.remap(g[..., 1], gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mag = np.hypot(f[..., 0], f[..., 1])
        return ((np.hypot(f[..., 0] + bx, f[..., 1] + by) <= 1.0 + 0.15 * mag) & (mag <= lim)).astype(np.float32)

    def flow_at(t, fab, fba, cab, cba):
        """The tail->head flow at the in-between moment t (each match moved t of the way): both flows splatted to
        their position at t, weighted by how sure each match is; small holes filled from around them."""
        acc = np.zeros((fh, fw, 2), np.float64)
        wt = np.zeros((fh, fw), np.float64)
        for f, val, c, tt in ((fab, fab, cab, t), (fba, -fba, cba, 1.0 - t)):
            px = np.rint(gx + tt * f[..., 0]).astype(np.int64)
            py = np.rint(gy + tt * f[..., 1]).astype(np.int64)
            m = (px >= 0) & (px < fw) & (py >= 0) & (py < fh)
            wgt = (0.05 + c)[m]
            np.add.at(wt, (py[m], px[m]), wgt)
            np.add.at(acc, (py[m], px[m]), val[m] * wgt[:, None])
        num = cv2.GaussianBlur(acc.astype(np.float32), (0, 0), 1.5)
        den = cv2.GaussianBlur(wt.astype(np.float32), (0, 0), 1.5)
        hit = wt > 0
        ft = np.where(hit[..., None], acc / np.maximum(wt, 1e-9)[..., None], num / np.maximum(den, 1e-6)[..., None])
        return ft.astype(np.float32), (den > 0.05).astype(np.float32)

    def sample(img, mx, my):
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    out, trusted = [], []
    for j in range(P):
        fab, fba = F_ab[j].astype(np.float32), F_ba[j].astype(np.float32)
        cab, cba = consistency(fab, fba), consistency(fba, fab)
        wj = float(w[j])
        ft, covered = flow_at(wj, fab, fba, cab, cba)
        # where each version can be read at the in-between moment: its own match there moves the same way (a part that
        # one version covers and the other shows is taken from the version that shows it)
        ax, ay = gx - wj * ft[..., 0], gy - wj * ft[..., 1]
        bx, by = gx + (1.0 - wj) * ft[..., 0], gy + (1.0 - wj) * ft[..., 1]
        tau = 1.0 + 0.15 * np.hypot(ft[..., 0], ft[..., 1])
        da = np.hypot(sample(fab[..., 0], ax, ay) - ft[..., 0], sample(fab[..., 1], ax, ay) - ft[..., 1])
        db = np.hypot(-sample(fba[..., 0], bx, by) - ft[..., 0], -sample(fba[..., 1], bx, by) - ft[..., 1])
        va = np.exp(-(da / tau) ** 2) * covered
        vb = np.exp(-(db / tau) ** 2) * covered
        conf = cv2.GaussianBlur(np.maximum(va, vb).astype(np.float32), (0, 0), 1.5)
        va = cv2.GaussianBlur(va.astype(np.float32), (0, 0), 1.0)
        vb = cv2.GaussianBlur(vb.astype(np.float32), (0, 0), 1.0)
        trusted.append(float(conf.mean()))
        up = cv2.resize(ft, (W, H), interpolation=cv2.INTER_LINEAR)
        ux, uy = up[..., 0] * sx, up[..., 1] * sy
        rs = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]   # noqa: E731
        c, wa, wb = rs(conf), rs(va) * (1.0 - wj), rs(vb) * wj
        # a point at p in tail and p + d in head sits at p + w*d in the in-between frame, in both warped versions
        A = sample(tail[j], GX - wj * ux, GY - wj * uy).astype(np.float32)
        B = sample(head[j], GX + (1.0 - wj) * ux, GY + (1.0 - wj) * uy).astype(np.float32)
        morph = (A * wa + B * wb) / np.maximum(wa + wb, 1e-6)
        plain = tail[j].astype(np.float32) * (1.0 - wj) + head[j].astype(np.float32) * wj
        res = c * morph + (1.0 - c) * plain
        out.append((res + 0.5).clip(0, 255).astype(np.uint8))
    return out, f"aligned by optical flow on {100.0 * float(np.mean(trusted)):.0f} % of the picture, dissolved elsewhere"


NODE_CLASS_MAPPINGS = {"H3RDCarryIn": H3RDCarryIn, "H3RDMatchRender": H3RDMatchRender}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDCarryIn": "H3RD Carry In (motion refine continues from the previous refined segment)",
                              "H3RDMatchRender": "H3RD Match Render (refined frames back to the render's colours)"}
