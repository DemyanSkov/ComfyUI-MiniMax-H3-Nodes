"""2.3.1: MOTION REFINE budget — how much longer the motion pass may make a segment.

Motion refine (MAINodes' de-rope) slows the fast parts of a segment down by holding frames (the JERK ORACLE's hold map),
renders that longer clip again at half strength, then drops the held frames. The oracle's own notes: a 5 s action clip
regenerates as 11-13 s of frames, and per-step cost grows as tokens^1.7, so 2.5x the frames is about 4.9x the time per
step — and at Native 768p that clip no longer fits a 24 GB card, which then spills out of VRAM and crawls.

Default: no cap — the motion pass is workflow 01's (about two to three renders of the segment, the oracle's own note).
For longer segments (max_segment_seconds above 6) or when the pass runs out of VRAM, `max_stretch` caps the stretched
length at that many times the segment's frames. Within the cap it keeps the oracle's shape: the hottest bursts keep
their full hold (4), the edges of each burst are trimmed first (a running minimum over the hold curve, so the ramps keep
their slope and nothing steps hard), and only if a burst alone is longer than the budget is its plateau lowered. At 1.5x
the pass costs about one render of the segment.
"""
import json
import math

import numpy as np


STRETCH_CHOICES = ["no cap — the oracle's own, as workflow 01 (default)",
                   "2x — a little lighter",
                   "1.5x — about one render per segment (long segments, or when VRAM runs out)",
                   "1.25x — lightest: only the hottest moments"]
STRETCH_VALUE = {STRETCH_CHOICES[0]: 0.0, STRETCH_CHOICES[1]: 2.0, STRETCH_CHOICES[2]: 1.5, STRETCH_CHOICES[3]: 1.25}


def _min_filter(h, k):
    if k <= 0:
        return np.asarray(h, dtype=np.int64)
    a = np.asarray(h, dtype=np.int64)
    n = len(a)
    pad = np.concatenate([np.full(k, 1, dtype=np.int64), a, np.full(k, 1, dtype=np.int64)])
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = pad[i: i + 2 * k + 1].min()
    return np.maximum(out, 1)


def cap_holds(holds, budget):
    """holds (ints >= 1) -> holds whose sum is <= budget, keeping the shape: at the full peak hold the burst edges are
    trimmed first (a running minimum: ramps keep their slope); only when a burst alone is too long is the plateau
    lowered. Returns (holds, how)."""
    h = np.maximum(np.asarray(holds, dtype=np.int64), 1)
    n = len(h)
    if n == 0 or h.sum() <= budget:
        return h.tolist(), "within the budget"
    if budget <= n:
        return [1] * n, "no stretch fits the budget"
    peak = int(h.max())
    for cap in range(peak, 1, -1):
        hc = np.minimum(h, cap)
        if hc.sum() <= budget:
            return hc.tolist(), f"peak hold lowered to {cap}"
        lo, hi, best = 1, n, None                 # smallest trim that fits
        while lo <= hi:
            k = (lo + hi) // 2
            hk = _min_filter(hc, k)
            if hk.sum() <= budget:
                best, hi = (k, hk), k - 1
            else:
                lo = k + 1
        if best is not None and int(best[1].max()) >= cap and best[1].sum() > n:
            k, hk = best
            return hk.tolist(), f"burst edges trimmed by {k} frame(s)" + (f", peak hold {cap}" if cap < peak else "")
    return [1] * n, "no stretch fits the budget"


def tail_growth(holds):
    """Frames MOTION 3 — STRETCH adds by itself: 'expand_to_end' runs a burst through a short rate-1 tail (<= 17 frames)."""
    h = list(holds)
    t = 0
    while t < len(h) and h[len(h) - 1 - t] == 1:
        t += 1
    if 0 < t <= 17 and t < len(h):
        return (max(h) - 1) * t
    return 0


class H3RDMotionBudget:
    """Between MOTION 2 — ORACLE and MOTION 3 — STRETCH: caps how much longer the motion pass makes the segment, which is
    what sets its time and VRAM. Keeps the hottest moments at the oracle's full hold."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "hold_map": ("STRING", {"forceInput": True, "tooltip": "From MOTION 2 — ORACLE."}),
                "max_stretch": (STRETCH_CHOICES, {"default": STRETCH_CHOICES[0],
                                                  "tooltip": "How much longer the motion pass may make each segment. no cap = workflow 01. This sets "
                                                             "the pass's time and VRAM: per-step cost grows as (frames)^1.7; 1.5x = about one render per segment."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("hold_map", "info")
    FUNCTION = "cap"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Caps the motion pass's stretched length (its time and VRAM), keeping the hottest moments at full hold."

    def cap(self, hold_map, max_stretch):
        try:
            hm = json.loads(hold_map) if str(hold_map or "").strip() else None
        except Exception:
            hm = None
        if not hm or not isinstance(hm.get("holds"), list) or not hm["holds"]:
            info = "motion budget: no hold map from the oracle — passed through"
            print("[H3RD MotionBudget] " + info)
            return (hold_map, info)
        holds = [max(int(round(float(x))), 1) for x in hm["holds"]]
        n, total = len(holds), sum(holds)
        factor = STRETCH_VALUE.get(max_stretch, 0.0)
        if factor <= 0:
            info = f"motion budget: no cap — the oracle's {total} frames for {n} ({total / n:.2f}x)"
            print("[H3RD MotionBudget] " + info)
            return (hold_map, info)
        limit = int(math.floor(factor * n))
        budget = limit - 16                              # MOTION 3 snaps the length up to the 17k+5 grid (<= 16 frames)
        new, how = list(holds), "within the budget"
        b = budget
        while sum(new) + tail_growth(new) > budget and b > n:   # MOTION 3's expand_to_end adds a short tail by itself
            new, how = cap_holds(holds, b)
            b -= max(tail_growth(new), 2) if sum(new) + tail_growth(new) > budget else 0
            if sum(new) + tail_growth(new) <= budget:
                break
        if sum(new) + tail_growth(new) > budget:
            new, how = [1] * n, "no stretch fits the budget"
        if sum(new) == total:
            info = f"motion budget: {total} frames for {n} ({total / n:.2f}x) — within {factor:g}x, unchanged"
        else:
            held_before = sum(1 for x in holds if x > 1)
            held_after = sum(1 for x in new if x > 1)
            info = (f"motion budget: the oracle asked for {total} frames ({total / n:.2f}x the segment's {n}); capped at {factor:g}x -> "
                    f"{sum(new)} frames ({sum(new) / n:.2f}x): {how}; {held_after} of {held_before} held frames kept, peak hold {max(new)}. "
                    f"Time per step about {(sum(new) / n) ** 1.7:.1f}x a render step instead of {(total / n) ** 1.7:.1f}x")
        out = dict(hm, holds=[int(x) for x in new])
        out["h3rd_budget"] = {"factor": factor, "before": total, "after": int(sum(new))}
        print("[H3RD MotionBudget] " + info)
        return (json.dumps(out), info)


NODE_CLASS_MAPPINGS = {"H3RDMotionBudget": H3RDMotionBudget}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDMotionBudget": "H3RD Motion Budget (how much longer the motion pass may make a segment)"}
