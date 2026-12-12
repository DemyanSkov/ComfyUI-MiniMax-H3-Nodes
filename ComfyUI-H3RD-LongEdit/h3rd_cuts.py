"""2.4.0 — CUT SCENES: finds the cuts of Video 3 (hard cuts and clear jump cuts) for the SEGMENT PLANNER.

Why: H3 renders a cut inside one segment as movement (a slide, a zoom or a morph), and a chain carries the previous
shot into the next segment. With CUT SCENES on (VIDEO 3), the planner puts a segment boundary on every cut and starts
each shot fresh, so H3 only ever renders one continuous shot at a time.

How a cut is found (PyAV + numpy, nothing to install), on the video's own frames (not the 24 fps timeline, whose dropped
or repeated frames would look like jolts): every frame is reduced to a small brightness picture (contrast-normalised,
so exposure changes count little) and 4 x 4 colour cells. The step from one frame to the next is the smallest
difference over small whole-frame shifts (a camera move is a shift, a cut is not) plus the colour change. A frame starts
a new shot when its step stands out — far above the steps of the half second around it, or a lone spike well above its
neighbours — and the picture does not come back within 5 frames (a flash, or something passing the lens, does).
Dissolves and fades are gradual: not cuts. Tested on clips cut from the user's videos: every hard cut and every clear
jump cut found, nothing found in their continuous videos; a very small jump cut in fast-moving footage (0.2 s skipped
while the person gestures) looks like movement and can be missed — type it in cut_times (+4.2 adds it to the found ones).

The cut frame is then mapped to the first frame of the 24 fps timeline that shows the new shot (H3RD Load Segment's
nearest-frame rule).

2.4.1 — three things 2.4.0 took for cuts, and cuts that are not worth a shot. Measured on 196 + 112 test clips and on
the five videos the pack had searched: those five keep exactly their cuts, and of the 196 clips no cut that 2.4.0 had
right is lost by the first three. What the other 112 clips show to be lost is named with each point.
- repeated frames (slow motion made by showing every frame 3 or 4 times, animation, a 10 fps source in a 30 fps file).
  The steps go x, 0, 0, x, 0, 0: next to the zeros every picture change looked like a lone spike — 17 to 38 "cuts" in
  4 seconds. A frame whose four nearest steps are repeats is now compared with the picture changes around it, when the
  picture changes again within a quarter second on both sides. Every picture twice, and a picture that stands still
  (a photo, a black gap, a freeze), are judged as before: 2.4.0 was right there, the next picture change is another
  cut. Lost: a small jump cut in calm footage of that kind (it is judged like any footage now), and the cuts between
  photos that change 5 times a second or faster (read as slow footage).
- a change of the light (a lamp, the exposure or the white balance changes for good inside one shot). The colour part
  of the step is not contrast-normalised, so in calm footage 15 % more light was a cut. Not a cut any more when most of
  the step is colour, one gain per colour channel explains it and the layout of the colour cells stays as it was.
  Lost: a small jump cut in calm footage when the light changes by 30 % in the same frame.
- the end of a flash of 4 frames: the "comes back" test looked 4 frames back, which there are the flash itself. Now 5.
- slivers: a shot shorter than MIN_SHOT_FRAMES (6 frames, 0.25 s) between two shots of normal length (black frames, a
  long flash, a cut 3 frames before the end) was a segment of its own: 22 sampled frames for 2-5 delivered ones. It now
  stays with the shot before it (at the very start: with the shot after it). A run of short shots is left alone.
cut_times: +4.2 / -9.75 correct the found cuts (a plain list still replaces the search, exactly as in 2.4.0).
"""
import hashlib
import json
import math
import os
import re
import time
from collections import deque

import numpy as np

try:
    import av
except Exception:  # pragma: no cover
    av = None

try:
    import folder_paths
except Exception:  # pragma: no cover - standalone tests
    folder_paths = None

FPS = 24
VERSION = 3                   # 2.4.1: the search decides differently, so what 2.4.0 cached is searched again
W_SMALL = 64                  # measurement width (the height follows the video's aspect)
SHIFT = 2                     # +-2 px at 64 px = +-3 % of the width: camera moves and pans are shifts, not cuts
MIN_STEP = 0.12               # smaller steps are never cuts
FLOOR = 0.03                  # the smallest "usual step" a step is compared with (still footage)
EDGE = 2                      # a cut in the first or last 2 timeline frames would leave a sliver: ignored
MIN_SHOT_FRAMES = 6           # 2.4.1: a found shot shorter than this (0.25 s) is not rendered on its own (drop_slivers)
REPEAT = 0.01                 # 2.4.1: a step below this is the same picture again (encoding changes a repeated frame a little)
NEAR_SECONDS = 0.25           # 2.4.1: cut_times "-9.75" takes out the found cut nearest to 9.75 s when it is this close
DETECTION = ["normal", "sensitive — also very small jump cuts in calm footage", "strict — only clear cuts"]
# a step is a cut when: x the median step of the half second around >= A, or (>= B1 and x the 4 nearest steps >= B2),
# or (the step itself >= C1 and x the 4 nearest steps >= C2)
RULES = {"normal": (8.0, 4.5, 3.0, 0.75, 1.8),
         "sensitive": (6.0, 3.5, 1.9, 0.60, 1.6),
         "strict": (14.0, 7.0, 5.0, 0.90, 4.0)}
_MEM = {}


def level_of(detection):
    key = str(detection or "normal").split()[0].strip().lower()
    return key if key in RULES else "normal"


# ----------------------------------------------------------------------------------------------
# per-frame measurement
# ----------------------------------------------------------------------------------------------
def _small_rgb(frame, w, h):
    try:
        rgb = frame.reformat(width=w, height=h, format="rgb24", interpolation="AREA").to_ndarray()
    except Exception:
        from PIL import Image
        rgb = np.asarray(Image.fromarray(frame.to_ndarray(format="rgb24")).resize((w, h), Image.BOX))
    return rgb.astype(np.float32) / 255.0


def feature(rgb):
    """[h,w,3] float 0..1 -> (normalised brightness [h,w], colour cells [48])."""
    y = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    z = (y - float(y.mean())) / (float(y.std()) + 0.04)
    h, w = y.shape
    h4, w4 = h - h % 4, w - w % 4
    cells = rgb[:h4, :w4].reshape(4, h4 // 4, 4, w4 // 4, 3).mean(axis=(1, 3)).ravel()
    return z.astype(np.float32), cells.astype(np.float32)


def _pan(za, zb):
    """The whole-frame shift (dy, dx) that best lines zb up with za (phase correlation), at most a quarter of the frame."""
    h, w = za.shape
    F = np.fft.rfft2(za) * np.conj(np.fft.rfft2(zb))
    r = np.fft.irfft2(F / (np.abs(F) + 1e-6), s=(h, w))
    dy, dx = np.unravel_index(int(np.argmax(r)), r.shape)
    dy = dy - h if dy > h // 2 else dy
    dx = dx - w if dx > w // 2 else dx
    if abs(dy) > h // 4 or abs(dx) > w // 4:
        return 0, 0
    return int(dy), int(dx)


def _diff(za, zb, dy, dx):
    h, w = za.shape
    A = za[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
    B = zb[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return float(np.abs(A - B).mean()) if A.size >= 0.4 * za.size else math.inf


def step(a, b, shift=SHIFT):
    """Difference between two frames: the best whole-frame shift of the brightness picture (small shifts, and the pan
    found by phase correlation) + 2 x the colour change."""
    za, ca = a
    zb, cb = b
    best = math.inf
    py, px = _pan(za, zb)
    centres = {(0, 0), (py, px), (-py, -px)}
    for cy, cx in centres:
        r = shift if (cy, cx) == (0, 0) else 1
        for dy in range(cy - r, cy + r + 1):
            for dx in range(cx - r, cx + r + 1):
                d = _diff(za, zb, dy, dx)
                if d < best:
                    best = d
    return best + 2.0 * float(np.abs(ca - cb).mean())


def _slow_footage(steps, j, win):
    """2.4.1 — repeated frames are not neighbours: (around, near) for a frame inside footage made of repeated pictures
    (slow motion made by showing every frame 3 or 4 times, animation, a 10 fps source in a 30 fps file), else None.
    Inside such footage: the four steps next to j are repeats, so 2.4.0 had nothing to compare j with, and on BOTH
    sides the picture changes again within a quarter second (the nearest picture change is that close, and it or the
    one after it is a real step: FLOOR or more). j is then compared with those two on each side, and its level with
    the picture changes of the half second around (without the nearest on each side). A side on which the video
    starts or ends within that quarter second has nothing to ask.
    None = 2.4.0's own neighbours, on purpose:
    - every picture shown twice: the steps at j - 2 and j + 2 are picture changes, 2.4.0 sees them;
    - a picture that stands still on a side (a photo, a black gap, a freeze, a tripod shot): the next picture change
      there is another cut, or a flash — not what a cut is measured against. Two cuts close together, or both edges
      of a black gap, would cancel each other."""
    n = len(steps)

    def repeat(i):
        return 1 <= i < n and math.isfinite(steps[i]) and steps[i] < REPEAT

    if not (repeat(j - 2) and repeat(j - 1) and repeat(j + 1) and repeat(j + 2)):
        return None
    left = [i for i in range(j - 1, max(1, j - win) - 1, -1) if math.isfinite(steps[i]) and steps[i] >= REPEAT]
    right = [i for i in range(j + 1, min(n, j + win + 1)) if math.isfinite(steps[i]) and steps[i] >= REPEAT]
    near = []
    for side, to_end in ((left, j - 1), (right, n - 1 - j)):
        if side and abs(side[0] - j) <= win // 2 and max(steps[i] for i in side[:2]) >= FLOOR:
            near += [steps[i] for i in side[:2]]
        elif side or to_end > win // 2:
            return None
    return ([steps[i] for i in left[1:] + right[1:]], near) if near else None


def judge(steps, j, win, rule):
    """(is a candidate, x the half-second level, x the nearest steps) for frame j from the steps alone."""
    x = steps[j]
    if not math.isfinite(x) or x < MIN_STEP:
        return False, 0.0, 0.0
    n = len(steps)
    around = [steps[i] for i in range(max(1, j - win), min(n, j + win + 1)) if abs(i - j) > 1 and math.isfinite(steps[i])]
    near = [steps[i] for i in (j - 2, j - 1, j + 1, j + 2) if 1 <= i < n and math.isfinite(steps[i])]
    slow = _slow_footage(steps, j, win)
    if slow:
        # 2.4.1: with every picture shown 3 or 4 times the steps go x, 0, 0, x, 0, 0, and next to the zeros every picture
        # change was a lone spike far above its half second. It is compared with the picture changes instead
        around, near = slow
    level = x / max(float(np.median(around)) if around else 0.0, FLOOR)
    spike = x / max(max(near) if near else 0.0, FLOOR)
    a, b1, b2, c1, c2 = rule
    # a lone spike: a burst of fast movement makes several big steps in a row (x the nearest steps stays near 1)
    ok = (level >= a and spike >= 1.6) or (level >= b1 and spike >= b2) or (x >= c1 and spike >= c2)
    if ok and any(math.isfinite(steps[i]) and steps[i] > x for i in range(max(1, j - 2), min(n, j + 3)) if i != j):
        ok = False                                   # not the peak of its neighbourhood
    return ok, level, spike


def comes_back(feats, j, x):
    """True when a frame shortly after j looks like a frame shortly before it (a flash, a hand passing the lens)."""
    # 2.4.1: 5 frames back (was 4). At the end of a flash of 4 frames the 4 frames before are the flash itself, so nothing
    # from before it was compared and its end was a cut
    before = [feats[i] for i in range(j - 5, j) if i in feats]
    after = [feats[i] for i in range(j, j + 5) if i in feats]
    if not before or not after:
        return False
    return min(step(a, b) for a in before for b in after) < 0.5 * x


def light_change(a, b, x):
    """2.4.1: True when the step x from frame a to frame b is the light, not the picture — a lamp, the exposure or the
    white balance that changes for good inside one shot. More than half of the step is its colour part, one gain per
    colour channel explains at least 60 % of that, and the 4 x 4 colour cells keep their layout (correlation >= 0.9 in
    every channel). A flat frame (black, white) has no layout: never a light change. It can only take a candidate away."""
    ca = a[1].reshape(-1, 3).astype(np.float64)
    cb = b[1].reshape(-1, 3).astype(np.float64)
    colour = 2.0 * float(np.abs(a[1] - b[1]).mean())                       # the colour part of step()
    gain = np.clip((ca * cb).sum(0) / np.maximum((cb * cb).sum(0), 1e-9), 0.4, 2.5)
    left = min(colour, 2.0 * float(np.abs(ca - gain[None, :] * cb).mean()))   # what is left of it after the best gain
    if not (colour > 0.5 * x and left < 0.4 * colour):
        return False
    for ch in range(3):
        if ca[:, ch].std() < 0.01 or cb[:, ch].std() < 0.01:
            return False
        if float(np.corrcoef(ca[:, ch], cb[:, ch])[0, 1]) < 0.9:
            return False
    return True


def scan(path, t_from, t_to, width, height, detection="normal"):
    """Cuts of the video between t_from and t_to (seconds from its first frame): [(cut time, step, level, spike,
    time of the last frame before it)]. Streams the frames: memory stays small for any length."""
    rule = RULES[level_of(detection)]
    w = W_SMALL
    h = max(int(round(W_SMALL * float(height) / float(width))), 8)
    times, steps, feats, found = [], [], {}, []
    with av.open(path) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        tb = float(vs.time_base)
        start_pts = vs.start_time if vs.start_time is not None else 0
        rate = float(vs.average_rate) if vs.average_rate else 30.0
        win = max(int(round(0.5 * (rate if 1.0 < rate < 1000.0 else 30.0))), 6)
        lo, hi = t_from - 0.6, t_to + 0.6
        if lo > 1.0:
            c.seek(int((lo - 1.0) / tb) + start_pts, stream=vs, backward=True, any_frame=False)
        prev = None

        def decide(j):
            ok, level, spike = judge(steps, j, win, rule)
            if ok and not comes_back(feats, j, steps[j]) and not light_change(feats[j - 1], feats[j], steps[j]):
                found.append((times[j], steps[j], level, spike, times[j - 1]))

        for frame in c.decode(vs):
            if frame.pts is None:
                continue
            t = (frame.pts - start_pts) * tb
            if t < lo:
                continue
            if t > hi:
                break
            j = len(times)
            f = feature(_small_rgb(frame, w, h))
            times.append(t)
            steps.append(math.nan if prev is None else step(prev, f))
            feats[j] = f
            prev = f
            jd = j - win - 2
            if jd >= 2:
                decide(jd)
            feats.pop(j - win - 8, None)
        n = len(times)
        for jd in range(max(n - win - 2, 2), n - 2):
            decide(jd)
    return found


def to_timeline(found, first, count):
    """Cut times -> the first timeline frame (relative to `first`) showing the new shot: a timeline frame shows the
    source frame nearest in time, exact ties the later one (H3RD Load Segment)."""
    out = []
    for t_cut, x, level, spike, t_prev in found:
        mid = (t_prev + t_cut) / 2.0
        k = int(math.ceil(FPS * mid - 1e-6)) - int(first)
        if EDGE <= k < int(count) - EDGE and (not out or k - out[-1][0] >= 2):
            out.append((k, round(float(x), 3), round(float(level), 1), round(float(spike), 1)))
    return out


def drop_slivers(cuts, count, min_shot=MIN_SHOT_FRAMES):
    """2.4.1 no slivers: to_timeline()'s cuts -> (the cuts that are used, the cuts that are left out). A shot shorter
    than min_shot frames between two shots of normal length (black frames, a long flash, a picture shown for 0.2 s) is
    not rendered on its own: the cut that starts it is left out, so it stays at the end of the shot before it. A sliver
    at the very start joins the shot after it (the first cut is left out), one at the very end the shot before it.
    A run of short shots (a fast montage) is left alone: every one of them is a shot.
    Why: each shot is a segment of its own, and the planner renders at least 22 frames — 2.4.0 rendered 22 frames (up
    to 20 of them a frozen picture) to deliver the 2-5 frames of a sliver, with the whole fixed cost of a segment."""
    cuts = sorted(cuts, key=lambda c: int(c[0]))
    ks = [int(c[0]) for c in cuts]
    bounds = [0] + ks + [int(count)]
    lens = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
    out = set()
    for i, n in enumerate(lens):
        if n >= min_shot:
            continue
        before_ok = i == 0 or lens[i - 1] >= min_shot
        after_ok = i == len(lens) - 1 or lens[i + 1] >= min_shot
        if before_ok and after_ok and ks:         # not next to another short shot
            out.add(ks[0] if i == 0 else ks[i - 1])
    return [c for c in cuts if int(c[0]) not in out], [c for c in cuts if int(c[0]) in out]


# ----------------------------------------------------------------------------------------------
# the node's entry points
# ----------------------------------------------------------------------------------------------
def _cache_dir():
    base = folder_paths.get_output_directory() if folder_paths else os.path.abspath("output")
    return os.path.join(base, "h3_chain", "_cut_cache")


def detect_cuts(path, first, count, width, height, detection="normal"):
    """Cuts of Video 3 in timeline frames [first, first+count), as (k relative to `first`, step, level, spike).
    Returns (cuts, seconds it took or 0.0 from the cache, the found cuts that drop_slivers left out)."""
    if av is None:
        raise RuntimeError("CUT SCENES needs PyAV (the 'av' package that ComfyUI installs)")
    st = os.stat(path)
    key = hashlib.sha1(f"{VERSION}|{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{first}|{count}|"
                       f"{level_of(detection)}".encode()).hexdigest()[:20]
    if key in _MEM:
        return _MEM[key][0], 0.0, _MEM[key][1]
    cp = os.path.join(_cache_dir(), key + ".json")
    try:
        with open(cp) as f:
            data = json.load(f)
        cuts, left_out = [tuple(c) for c in data["cuts"]], [tuple(c) for c in data.get("left_out") or []]
        _MEM[key] = (cuts, left_out)
        return cuts, 0.0, left_out
    except Exception:
        pass
    t0 = time.time()
    found = scan(path, int(first) / FPS, (int(first) + int(count)) / FPS, int(width), int(height), detection)
    cuts, left_out = drop_slivers(to_timeline(found, first, count), count)
    took = time.time() - t0
    _MEM[key] = (cuts, left_out)
    try:
        os.makedirs(_cache_dir(), exist_ok=True)
        with open(cp, "w") as f:
            json.dump({"video": os.path.basename(path), "first": int(first), "count": int(count), "detection": level_of(detection),
                       "cuts": cuts, "left_out": left_out, "seconds": round(took, 2), "time": time.time()}, f)
    except Exception:
        pass
    return cuts, took, left_out


def typed_times(text):
    """cut_times as typed -> [(sign, seconds, the entry)], sign '+', '-' or '' (none). Entries are separated by commas,
    semicolons or spaces; an 's' after the number is fine. A typo stops the run with a clear message."""
    s = re.sub("[\u2212\u2013]", "-", str(text or "").strip())      # a pasted typographic minus or dash is a minus
    s = re.sub(r"([+-])\s+(?=[\d.])", r"\1", s)                      # '+ 4.2' is '+4.2'
    out = []
    for part in re.split(r"[,;\s]+", s):
        if not part:
            continue
        sign = part[0] if part[0] in "+-" else ""
        try:
            t = float(part[len(sign):].lower().rstrip("s"))
            if not math.isfinite(t) or (sign and part[1:2] in ("+", "-")):
                raise ValueError(part)
        except ValueError:
            raise ValueError(f"cut_times: cannot read '{part}' — type the cut times in seconds of Video 3, e.g. 4.2, 9.75 "
                             f"(or +4.2 to add a cut to the found ones, -9.75 to take the found cut at 9.75 s out)")
        out.append((sign, t, part))
    return out


def _unusable(k, count):
    """Why a typed cut at timeline frame k (relative to the first rendered frame) cannot be used, or '' when it can."""
    if k < 0:
        return "before the part of Video 3 that is rendered"
    if k >= int(count):
        return "past the end of the rendered part"
    if k < EDGE:
        return f"in the first {EDGE} frames"
    if k >= int(count) - EDGE:
        return f"in the last {EDGE} frames"
    return ""


def parse_times(text, first, count, ignored=None):
    """Cut times typed by the user (seconds of Video 3: '4.2, 9.75') -> sorted frame indices relative to `first`.
    The plain list: exactly these cuts are used, as in 2.4.0. 2.4.1: a typed time that cannot be used is named in
    `ignored` (a list, optional) with the reason — until now it was dropped without a word."""
    out = set()
    for sign, t, part in typed_times(text):
        k = int(round((-t if sign == "-" else t) * FPS)) - int(first)
        if EDGE <= k < int(count) - EDGE:
            out.add(k)
        elif ignored is not None:
            ignored.append(f"{part} ({_unusable(k, count)})")
    return sorted(out)


def is_correction(text):
    """2.4.1: True when cut_times corrects the found cuts (an entry with + or - in front) instead of replacing them."""
    return any(sign for sign, _t, _part in typed_times(text))


def correct_cuts(text, found, first, count, left_out=()):
    """2.4.1 — cut_times with a + or - in front of an entry corrects the cuts the search found, so one missed or one
    wrong cut no longer means typing all of them: '+4.2' adds a cut at 4.2 s, '-9.75' takes out the found cut nearest
    to 9.75 s (at most NEAR_SECONDS away), a time without a sign in such a list is added like '+'. Seconds of Video 3.
    `found` = the found cut frames (relative to `first`), `left_out` = the ones drop_slivers left out (a '-' on one of
    those has nothing to do and needs no word). -> (sorted frames, cuts added, cuts taken out, [what was not used and
    why]). What is taken out goes first, so '-9.75 +9.79' moves a cut. A '+' time one frame beside a found cut is that
    cut read off a player: it is not added (the pair would be a shot of one frame)."""
    kept = sorted({int(k) for k in found})
    entries = typed_times(text)
    taken, added, notes = set(), set(), {}

    def away(k, t):                                  # seconds between the cut at frame k and the typed time
        return abs((int(first) + int(k)) / FPS - t)

    for i, (sign, t, part) in enumerate(entries):
        if sign != "-":
            continue
        near = [k for k in kept if away(k, t) <= NEAR_SECONDS + 1e-9]
        if near:
            taken.add(min(near, key=lambda k: (away(k, t), k)))
        elif not any(away(k, t) <= NEAR_SECONDS + 1e-9 for k in left_out):
            notes[i] = f"{part} (no cut was found within {NEAR_SECONDS} s of it)"
    kept = [k for k in kept if k not in taken]
    for i, (sign, t, part) in enumerate(entries):
        if sign == "-":
            continue
        k = int(round(t * FPS)) - int(first)
        beside = [f for f in kept if abs(f - k) == 1]
        if _unusable(k, count):
            notes[i] = f"{part} ({_unusable(k, count)})"
        elif beside:
            at = (int(first) + beside[0]) / FPS
            notes[i] = f"{part} (one frame beside the cut found at {at:.2f} s: to move that cut type -{at:.2f} {part})"
        elif k not in kept:
            added.add(k)
    return sorted(set(kept) | added), len(added), len(taken), [notes[i] for i in sorted(notes)]


def encode(on, frames):
    """What VIDEO 3 hands to the planner: 'on:120,233' (CUT SCENES on) or 'off:120,233' (found, switch off)."""
    return ("on:" if on else "off:") + ",".join(str(int(k)) for k in frames)


def decode(text):
    """-> (on, [frames]) from encode(); anything else (nothing wired: an older workflow) = (False, [])."""
    s = str(text or "").strip()
    m = re.fullmatch(r"(on|off):([\d,]*)", s)
    if not m:
        return False, []
    return m.group(1) == "on", sorted({int(x) for x in m.group(2).split(",") if x.strip().isdigit()})
