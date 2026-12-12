"""ComfyUI-H3RD-LongEdit core nodes (planner, seam ramp, anchors, colour anchor, ref prep, seam report).

These nodes contain NO MiniMax-H3 internals. They only do segment arithmetic, clip-level
colour anchoring, reference-video pre-processing and final stitching, so they cannot break
when ComfyUI's H3 implementation changes.

Nodes
-----
H3RDSegmentPlanner      -> all per-segment numbers (slice offsets, chain indices, seed, names)
H3RDChainColorAnchor    -> clip-level colour/exposure lock of every segment to segment 0 (motion transfer)
H3RDRefVideoPrep        -> desaturate / soften a motion reference video to limit appearance leak
H3RDChainStitch         -> joins the saved segment files losslessly and muxes the original audio
H3RDSeamReport          -> measures luma / chroma steps at the join between two frame batches

Drop this folder into ComfyUI/custom_nodes/ and restart.
"""
import glob
import json
import time
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile

import torch

try:
    import folder_paths
except Exception:  # pragma: no cover - lets the file import outside ComfyUI for tests
    folder_paths = None

try:
    from comfy_execution.graph_utils import ExecutionBlocker
except Exception:  # pragma: no cover
    class ExecutionBlocker:  # type: ignore
        def __init__(self, message=None):
            self.message = message

FPS = 24
GRID_LENGTHS = [str(5 + 17 * k) for k in range(7, 12)]  # 124 ... 192 (8.0 s): longer costs more per second and gains nothing in a chain
HEAD_CHOICES = ["22", "5", "39", "56"]  # must match the Motion Context node's context_length
# 2.3: max segment length in seconds (0 = the fixed segment_frames of 2.2). H3 is trained on ~5-15 s clips (124-362 frames)
MAX_SEGMENT_SECONDS = 15.1
MIN_SEGMENT_SECONDS = 3.0


def _grid(n):
    """Snap a frame count UP to MiniMax-H3's 17k+5 grid."""
    if n <= 5:
        return 5
    k = math.ceil((n - 5) / 17)
    return 17 * k + 5


def _grid_down(n):
    """Largest 17k+5 frame count <= n (5 at minimum)."""
    if n <= 5:
        return 5
    return 17 * ((n - 5) // 17) + 5


def _out_dir():
    return folder_paths.get_output_directory() if folder_paths else os.path.abspath("output")


# --------------------------------------------------------------------------------------
# 1. Segment planner
# --------------------------------------------------------------------------------------
def parse_segment_list(spec, count):
    """'all' | '0,3,5' | '2-4' | '0, 3-5, 7'  ->  (sorted unique indices < count, indices >= count)."""
    spec = (spec or "").strip().lower()
    if spec in ("", "all", "*"):
        return list(range(count)), []
    picked = set()
    for part in re.split(r"[,\s;]+", spec):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            picked.update(range(a, b + 1))
        elif part.isdigit():
            picked.add(int(part))
        else:
            raise ValueError(f"cannot read '{part}' in the segment list '{spec}' — use all, 0,3,5 or 2-4")
    return sorted(i for i in picked if i < count), sorted(i for i in picked if i >= count)


def segment_rendered(project, index):
    """2.3: segment `index` is rendered when its chain latent (clip_{index+1}) and its video file both exist."""
    if chain_clip_path(project, int(index) + 1) is None:
        return False
    d = os.path.join(_out_dir(), "video", "H3_LongEdit", project)
    return bool(glob.glob(os.path.join(glob.escape(d), f"seg_{int(index):02d}_*.mp4")))


def chain_clip_path(project, clip_index):
    """output/h3_chain/<project>/clip_0000N.safetensors as written by Motion Context Save Latent."""
    hits = glob.glob(os.path.join(glob.escape(os.path.join(_out_dir(), "h3_chain", project)), f"*_{int(clip_index):05d}.safetensors"))
    return hits[0] if hits else None


class H3RDSegmentPlanner:
    """One node that turns (segment_index, source length, segment length) into every number the
    rest of the sub-workflow needs. Segment 0 is sampled full length; every later segment is
    sampled `segment_frames` long but its first `head_frames` are the Motion Context replay of
    the previous segment's tail, so the source/motion slice for segment i starts `head_frames`
    BEFORE the timeline position where its delivered frames begin.

    timeline (frames)      0 ........ L ............ 2L-H ........... 3L-2H
    segment 0 delivers     [0, L)
    segment 1 slices       [L-H, 2L-H)      delivers [L, 2L-H)
    segment 2 slices       [2L-2H, 3L-2H)   delivers [2L-H, 3L-2H)

    2.0: source_seconds / source_start_seconds come from H3RD Source Video (read from the file);
    the REVIEW GATE re-queues the next segment itself (segment_index / reroll are set by it);
    with the FINISH control ON the planner walks the finish list instead of the chain.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enable": ("BOOLEAN", {"default": True, "tooltip": "OFF blocks everything downstream of this node."}),
                "project": ("STRING", {"default": "EDIT_01", "tooltip": "Folder name for this chain under output/h3_chain/<project> and output/video/H3_LongEdit/<project>. Use a new name for every new video."}),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 999, "control_after_generate": "fixed",
                                           "tooltip": "Where Run starts. 0 = a new chain. The REVIEW GATE moves on by itself (automatic) or when you press APPROVE (manual), so leave this at 0 and 'fixed'. Type another number only to resume a chain from that segment."}),
                "source_seconds": ("FLOAT", {"default": 30.0, "min": 0.04, "max": 36000.0, "step": 0.001,
                                              "tooltip": "Wired from H3RD Source Video (read from the file). Length of the part of the video to render."}),
                "source_start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.001,
                                                    "tooltip": "Wired from H3RD Source Video. Where in the video the chain starts."}),
                "segment_frames": (GRID_LENGTHS, {"default": "141", "tooltip": "Frames sampled per segment (17k+5 grid, capped at 192 = 8.0 s). 141 (5.9 s) is the measured sweet spot on a 24 GB card at 544x960. The last segment is shortened automatically."}),
                "head_frames": (HEAD_CHOICES, {"default": "22", "tooltip": "Replay frames pinned by H3 Motion Context. MUST equal the context_length on the Motion Context node (22)."}),
                "seed_base": ("INT", {"default": 123456789, "min": 0, "max": 0xffffffffffffffff}),
                "seed_mode": (["vary per segment", "fixed"], {"default": "vary per segment", "tooltip": "'vary' = seed_base + segment_index (one seed shared across a chain drifts face and voice). 'fixed' keeps one seed."}),
            },
            "optional": {
                # 2.4.6: not used any more (the Anti-Burn LoRA left the workflow). Hidden by web/h3rd_longedit.js; they
                # stay declared, in this place, so that a workflow file keeps every widget value where it was
                "extra_lora_from_segment": ("INT", {"default": 1, "min": 0, "max": 999, "tooltip": "Not used (2.4.6): the Anti-Burn LoRA is no longer part of the workflow. Hidden; it stays in the file, so older workflows load with every value in its place."}),
                "extra_lora_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Not used (2.4.6): the Anti-Burn LoRA is no longer part of the workflow. Hidden; it stays in the file, so older workflows load with every value in its place."}),
                "reroll": ("INT", {"default": 0, "min": 0, "max": 9999,
                                   "tooltip": "Set by the REVIEW GATE's RE-ROLL button (a new seed for the same segment). Leave 0."}),
                "finish_on": ("BOOLEAN", {"forceInput": True, "tooltip": "From FINISH CONTROL: ON = this Run finishes listed segments instead of rendering the chain."}),
                "finish_segments": ("STRING", {"forceInput": True}),
                "finish_cursor": ("INT", {"forceInput": True}),
                "finish_passes": ("STRING", {"forceInput": True}),
                "max_segment_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": MAX_SEGMENT_SECONDS, "step": 0.1, "round": 0.1,
                                                  "tooltip": "2.3: the longest a segment may be, in seconds (what your GPU can render at once). The video is "
                                                             "split into as few segments as that allows, all about the same length. 5.9 = the tested "
                                                             "default on a 24 GB card. H3 is trained on 5-15 s clips; longer segments need more VRAM, "
                                                             "and fewer segments mean fewer joins (less colour and texture drift). 0 = 2.2's fixed "
                                                             "segment_frames. A project keeps the split it was rendered with."}),
                # 2.4.0: CUT SCENES (VIDEO 3) — the cuts it found, 'on:120,233' / 'off:...' (off = only an info line)
                "cuts": ("STRING", {"forceInput": True, "tooltip": "From VIDEO 3 (CUT SCENES). ON: every cut of Video 3 becomes a "
                                                                    "segment boundary and each shot starts fresh. Not wired (older "
                                                                    "workflows) = one continuous shot, as before."}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "FLOAT", "FLOAT", "INT", "INT", "INT", "STRING", "STRING", "STRING", "INT", "INT", "BOOLEAN", "FLOAT", "STRING", "INT", "INT", "STRING", "FLOAT", "FLOAT", "INT", "INT", "FLOAT", "FLOAT",
                    "BOOLEAN", "STRING", "STRING", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("skip_first_frames", "frame_load_cap", "sample_length", "start_seconds", "duration_seconds",
                    "delivery_frames", "load_clip_index", "save_clip_index", "latent_folder", "latent_prefix",
                    "segment_prefix", "seed", "segment_count", "is_first", "unused", "info",
                    "head_frames_out", "guide_frames", "project_out", "guide_audio_start", "guide_audio_duration",
                    "delivery_offset", "aligned_index", "delivery_offset_seconds", "delivery_seconds",
                    "is_last", "finish_list", "finish_prefix", "delivered_skip", "segment_index_out",
                    "context_clip_index", "slice_real_frames")
    FUNCTION = "plan"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Per-segment arithmetic for chained MiniMax-H3 renders (Motion Context 22-frame replay, 17k+5 grid)."

    @classmethod
    def IS_CHANGED(cls, project="", **kwargs):
        """2.3: the plan depends on what is already rendered (Run continues an unfinished project). Without this, a Run
        with unchanged settings — after a STOP, or after SEGMENT REVIEW rendered a segment — would reuse ComfyUI's cached
        plan of the earlier Run and render segment 0 again."""
        try:
            proj = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(project or "").strip()) or "H3_PROJECT"
            files = (glob.glob(os.path.join(glob.escape(os.path.join(_out_dir(), "h3_chain", proj)), "*.safetensors"))
                     + glob.glob(os.path.join(glob.escape(os.path.join(_out_dir(), "video", "H3_LongEdit", proj)), "seg_*.mp4")))
            return "|".join(sorted(f"{os.path.basename(p)}:{os.stat(p).st_mtime_ns}" for p in files)) or "nothing rendered"
        except Exception:
            return float("nan")

    @staticmethod
    def plan_table(total_frames, L, H):
        """Return list of dicts (one per segment)."""
        segs = []
        pos = 0  # timeline frame where this segment's DELIVERED frames begin
        i = 0
        while True:
            head = 0 if i == 0 else H
            skip = max(pos - head, 0)
            remaining = total_frames - pos
            if i > 0 and remaining < 12:  # nothing meaningful left (half a second)
                break
            # The slice must start exactly `head` frames before the delivered frames (the pinned replay
            # and the source must show the same moment). When the source ends before a full L, the last
            # segment is sampled at the smallest grid length that still holds head + remaining frames, and
            # the segment loader repeats the source's last frame up to that length.
            sample = L
            if skip + L > total_frames:
                sample = min(L, _grid(head + remaining))
            deliver = max(min(sample - head, remaining), 1)
            available = max(min(total_frames - skip, sample), 0)  # real source frames in the slice
            segs.append({"index": i, "skip": skip, "sample": sample, "head": head, "offset": 0,
                         "deliver": deliver, "start": pos, "pad": sample - available})
            pos += deliver
            i += 1
            if pos >= total_frames or i > 998:
                break
        return segs

    @staticmethod
    def plan_table_balanced(total_frames, max_frames, H):
        """2.3: as few segments as `max_frames` allows (every sample on the 17k+5 grid and <= max_frames), their lengths
        spread evenly: the samples are g or g - 17 frames, the last one holds what is left (never a sliver). Segment 0
        delivers its whole sample; every later one replays H frames of the one before."""
        H = int(H)
        floor = _grid(H + 17)                       # head + at least one 17-frame block
        g_max = max(_grid_down(int(max_frames)), floor)
        if total_frames <= g_max:
            s = _grid(total_frames)
            return [{"index": 0, "skip": 0, "sample": s, "head": 0, "offset": 0, "deliver": int(total_frames), "start": 0,
                     "pad": s - int(total_frames)}]
        n = 1 + math.ceil((total_frames - g_max) / (g_max - H))
        need = total_frames + (n - 1) * H         # sampled frames needed in all
        g_hi = min(_grid(math.ceil(need / n)), g_max)
        g_lo = max(g_hi - 17, floor)
        m = n if g_hi == g_lo else min(max(math.ceil((need - n * g_lo) / (g_hi - g_lo)), 0), n)
        sizes = [g_hi] * m + [g_lo] * (n - m)
        segs, pos = [], 0
        for i in range(n):
            head = 0 if i == 0 else H
            skip = max(pos - head, 0)
            remaining = total_frames - pos
            if i == n - 1:
                sample = min(_grid(head + remaining), max(sizes[i], _grid(head + remaining)))
                deliver = remaining
            else:
                sample = sizes[i]
                deliver = sample - head
            available = max(min(total_frames - skip, sample), 0)
            segs.append({"index": i, "skip": skip, "sample": sample, "head": head, "offset": 0, "deliver": int(deliver),
                         "start": pos, "pad": sample - available})
            pos += deliver
        return segs

    @staticmethod
    def plan_table_shots(total_frames, cuts, H, max_frames=None, L=141):
        """2.4.0 CUT SCENES: every cut (timeline frame where a new shot starts) is a segment boundary. Each shot is split
        on its own exactly as a whole video is (balanced, at most max_frames or else segment_frames L), so a shot's first segment
        replays nothing (head 0, a fresh start like segment 0) and its later segments replay H frames of that shot only.
        A segment never sees another shot: `real` = its sampled frames inside the shot; the rest (`pad`, at most 16, or up
        to H3's smallest useful render of 22 frames for a very short shot) repeat the shot's last frame and are cut off.
        Without cuts the table is the plain one."""
        total = int(total_frames)
        bounds = [0] + sorted({int(c) for c in cuts if 0 < int(c) < total}) + [total]
        segs = []
        for shot, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            n = b - a
            # always the balanced split (2.2's fixed split drops the last < 12 frames, harmless at the end of a video but
            # not at the end of a shot); with max_segment_seconds 0 its longest segment is segment_frames
            sub = H3RDSegmentPlanner.plan_table_balanced(n, int(max_frames or L), H)
            for s in sub:
                s = dict(s)
                if s["head"] == 0:
                    s["sample"] = max(int(s["sample"]), 22)  # a shot of a few frames: H3 renders at least 22 (0.9 s)
                s["index"] = len(segs)
                s["skip"] += a
                s["start"] += a
                s["shot"] = shot
                s["shot_start"] = s["head"] == 0
                s["real"] = max(min(int(s["sample"]), b - s["skip"]), 1)
                s["pad"] = int(s["sample"]) - s["real"]
                segs.append(s)
        return segs

    @staticmethod
    def describe_table(table):
        from collections import Counter
        c = Counter(s["sample"] for s in table[:-1]) if len(table) > 1 else Counter()
        parts = [f"{k} × {v} frames ({v / FPS:.1f} s)" for v, k in sorted(((v, k) for v, k in c.items()), reverse=True)]
        last = table[-1]
        parts.append(f"last {last['sample']} frames ({last['deliver'] / FPS:.1f} s new)" if len(table) > 1 else
                     f"{last['sample']} frames ({last['deliver'] / FPS:.1f} s)")
        return f"{len(table)} segment{'s' if len(table) != 1 else ''}: " + " + ".join(parts)

    def plan(self, enable, project, segment_index, source_seconds, source_start_seconds, segment_frames, head_frames, seed_base, seed_mode,
             extra_lora_from_segment=1, extra_lora_strength=0.0, reroll=0, finish_on=False, finish_segments="all", finish_cursor=0, finish_passes="none",
             max_segment_seconds=0.0, cuts=""):
        n_out = len(self.RETURN_TYPES)

        def block(msg):
            # a message stops the run with ONE clear error (a blocker with a message would report it once per
            # consuming node: ~30 identical dialogs); no message = enable OFF = skip everything silently
            if msg:
                print(msg)
                raise ValueError(msg.replace("[H3RD Planner] ", ""))
            return tuple(ExecutionBlocker(None) for _ in range(n_out))

        if not enable:
            return block(None)
        try:
            from .h3rd_payload import ensure_audio_rows_fix
            ensure_audio_rows_fix()
        except Exception as e:  # never stop a render for this
            print(f"[H3RD Planner] audio-rows fix not active: {e}")
        L = int(segment_frames)
        H = int(head_frames)
        total = int(round(float(source_seconds) * FPS))
        project = re.sub(r"[^A-Za-z0-9_\-]+", "_", project.strip()) or "H3_PROJECT"
        latent_folder = f"h3_chain/{project}"
        chain_dir = os.path.join(_out_dir(), latent_folder)
        base_skip = int(round(float(source_start_seconds) * FPS))
        max_s = float(max_segment_seconds or 0.0)
        if max_s > 0:
            max_s = min(max(max_s, MIN_SEGMENT_SECONDS), MAX_SEGMENT_SECONDS)
            Lmax = _grid_down(int(round(max_s * FPS)))
            table, split = self.plan_table_balanced(total, Lmax, H), f"max {max_s:.1f} s per segment"
        else:
            table, split = self.plan_table(total, L, H), f"segment_frames {L} (2.2 split)"
        # 2.4.0 CUT SCENES: every cut of Video 3 is a segment boundary, each shot starts fresh
        from .h3rd_cuts import decode as _decode_cuts
        cut_on, cut_frames = _decode_cuts(cuts)
        cut_frames = [k for k in cut_frames if 0 < k < total]
        plan_cuts = cut_frames if cut_on else []
        if plan_cuts:
            table = self.plan_table_shots(total, plan_cuts, H, Lmax if max_s > 0 else None, L)
            split += f" · CUT SCENES: {len(plan_cuts)} cut{'s' if len(plan_cuts) != 1 else ''}, {len(plan_cuts) + 1} shots"
        # 2.3: a project keeps the plan it was rendered with (its saved latents and files follow those boundaries)
        stored = None
        try:
            with open(os.path.join(chain_dir, "plan.json")) as f:
                stored = json.load(f)
        except Exception:
            stored = None
        plan_note = ""
        if (stored and stored.get("segments") and chain_clip_path(project, 1) is not None
                and int(stored.get("total_frames", -1)) == total and int(stored.get("source_start_frame", 0)) == base_skip
                and int(stored.get("head_frames", H)) == H):
            old_table = stored["segments"]
            old_cuts = [int(k) for k in stored.get("cuts") or []]
            if ([(s["sample"], s["deliver"]) for s in old_table] != [(s["sample"], s["deliver"]) for s in table]
                    or old_cuts != plan_cuts):
                plan_note = (f"project '{project}' keeps the split it was rendered with ({self.describe_table(old_table)}"
                             + (f", {len(old_cuts) + 1} shots" if old_cuts else "") + "); the length setting and CUT SCENES "
                             f"apply to new projects")
                print(f"[H3RD Planner] note: {plan_note}")
            table = [dict(s) for s in old_table]
            split = stored.get("split") or split
            plan_cuts = old_cuts
        elif stored and stored.get("segments") and chain_clip_path(project, 1) is not None:
            print(f"[H3RD Planner] note: project '{project}' was planned for a different video length or start "
                  f"({stored.get('total_frames')} frames from frame {stored.get('source_start_frame', 0)}; now {total} from {base_skip}) — "
                  f"planning it again. Use a new project name for a new video.")
        count = len(table)
        finish_on = bool(finish_on)
        finish_list = ""
        passes = re.sub(r"[^A-Za-z0-9_+\-]+", "_", (finish_passes or "none").strip()) or "none"
        if finish_on:
            # FINISH job: walk the listed segments; each one must already be rendered (its own chain latent).
            try:
                picked, beyond = parse_segment_list(finish_segments, count)
            except ValueError as e:
                return block(f"[H3RD Planner] FINISH: {e}")
            if beyond:
                print(f"[H3RD Planner] FINISH: ignoring {beyond} — project '{project}' has segments 0-{count - 1}")
            if not picked:
                return block(f"[H3RD Planner] FINISH: the segment list '{finish_segments}' names no segment of 0-{count - 1}.")
            cursor = int(finish_cursor or 0)
            if cursor >= len(picked):
                return block(f"[H3RD Planner] FINISH: the list {picked} is done (position {cursor}). Set FINISH CONTROL cursor to 0 to run it again.")
            segment_index = picked[cursor]
            finish_list = ",".join(str(i) for i in picked)
            if chain_clip_path(project, segment_index + 1) is None:
                return block(f"[H3RD Planner] FINISH CONTROL is ON, so this Run only finishes segments that are already "
                             f"rendered — and segment {segment_index} of project '{project}' is not rendered yet (no "
                             f"clip_{segment_index + 1:05d}.safetensors in output/{latent_folder}). To render the video: FINISH CONTROL "
                             f"-> finish = 'OFF — Run renders the chain', then Run. Or take segment {segment_index} out of the finish list.")
        else:
            if segment_index >= count:
                return block(f"[H3RD Planner] segment_index {segment_index} is past the last segment ({count - 1}). "
                             f"Chain '{project}' is complete — set segment_index to 0 for a new chain (new project name).")
            # a segment >= 1 continues from the previous segment's saved latent (Motion Context) — 2.4.0: unless it starts
            # a new shot (CUT SCENES), which carries nothing over
            if (segment_index >= 1 and chain_clip_path(project, segment_index) is None
                    and not table[segment_index].get("shot_start")):
                done = glob.glob(os.path.join(glob.escape(chain_dir), "*_?????.safetensors"))
                nums = [int(m.group(1)) for m in (re.search(r"_(\d{5})\.safetensors$", os.path.basename(p)) for p in done) if m]
                last_ok = max(nums) - 1 if nums else -1  # clip_0000N is written by segment N-1
                return block(f"[H3RD Planner] segment_index is {segment_index}, but segment {segment_index - 1} has not been rendered "
                             f"for project '{project}' (no clip_{segment_index:05d}.safetensors in output/{latent_folder}). "
                             f"Segments must be rendered in order: set segment_index to {last_ok + 1}"
                             + (" (nothing rendered yet: start at 0)." if last_ok < 0 else
                                (" (segment 0 is done)." if last_ok == 0 else f" (segments 0-{last_ok} are done)."))
                             + " Or press RESUME on the REVIEW GATE.")
            if segment_index == 0 and int(reroll or 0) == 0 and segment_rendered(project, 0):
                # 2.3: Run on a project that is already (partly) rendered continues where it stopped
                missing = [i for i in range(count) if not segment_rendered(project, i)]
                if not missing:
                    return block(f"[H3RD Planner] Project '{project}' is complete: all {count} segments are rendered and FINAL.mp4 "
                                 f"is in output/video/H3_LongEdit/{project}. Nothing to render. For a new video use a new project "
                                 f"name; to render a segment again use SEGMENT REVIEW -> ⟲ RE-RENDER.")
                if missing[0] >= 1 and (chain_clip_path(project, missing[0]) is not None or table[missing[0]].get("shot_start")):
                    segment_index = missing[0]
                    print(f"[H3RD Planner] project '{project}': segments 0-{segment_index - 1} are rendered — continuing at "
                          f"segment {segment_index} of {count}.")
        s = dict(table[segment_index])
        s["skip"] += base_skip  # the whole timeline is shifted into the source by source_start_seconds
        rr = int(reroll or 0)
        seed = (seed_base if seed_mode == "fixed" else seed_base + segment_index) + 1000003 * rr
        seed %= 2 ** 63
        # 2.4.6: the Anti-Burn LoRA is no longer part of the workflow (tested on three full videos: it does not stop a
        # long shot getting darker and it softens fine detail). extra_lora_from_segment / extra_lora_strength are not
        # used; output 14 (`unused`) always gives 0.0, so the ANTI-BURN LORA node of an older workflow file stays off
        lora_strength = 0.0
        try:
            if float(extra_lora_strength or 0.0) > 0.0:
                print(f"[H3RD Planner] Anti-Burn is no longer part of the workflow (2.4.6): extra_lora_strength "
                      f"{float(extra_lora_strength):g} of this workflow file is ignored.")
        except (TypeError, ValueError):
            pass
        latent_prefix = f"{latent_folder}/clip"
        segment_prefix = f"video/H3_LongEdit/{project}/seg_{segment_index:02d}"
        finish_prefix = f"video/H3_LongEdit/{project}/finish/seg_{segment_index:02d}_{passes}"
        L_seg = s["sample"]
        start_seconds = s["skip"] / FPS
        duration_seconds = L_seg / FPS
        job = (f"FINISH {passes} · list [{finish_list}] position {int(finish_cursor or 0) + 1}/{len(finish_list.split(','))} · "
               if finish_on else "")
        info_lines = [
            f"{job}project {project} · segment {segment_index + 1}/{count} · source {total} frames ({total / FPS:.2f} s)"
            + (f" starting at source frame {base_skip} ({base_skip / FPS:.3f} s)" if base_skip else ""),
            f"split: {self.describe_table(table)} · {split}" + (f" · {plan_note}" if plan_note else ""),
            f"slice source frames [{s['skip']}, {s['skip'] + L_seg}) = {start_seconds:.3f} s + {duration_seconds:.3f} s"
            + (f" · last {s['pad']} frames padded ({'the shot ends: they repeat its last frame' if s.get('real') else 'source ends'})"
               if s["pad"] else ""),
            f"sample {L_seg} frames · replay head {s['head']} · deliver {s['deliver']} frames -> timeline [{s['start']}, {s['start'] + s['deliver']})",
            f"Motion Context: Load clip_index {segment_index} / Save clip_index {segment_index + 1} · seed {seed}"
            + (f" (re-roll {rr})" if rr else ""),
        ]
        if plan_cuts:
            shot = int(s.get("shot", 0))
            in_shot = [t for t in table if int(t.get("shot", 0)) == shot]
            info_lines.append(
                f"CUT SCENES: cuts at {', '.join(f'{(base_skip + k) / FPS:.2f}' for k in plan_cuts)} s of Video 3 · this is shot "
                f"{shot + 1}/{len(plan_cuts) + 1}, segment {in_shot.index(next(t for t in in_shot if t['index'] == s['index'])) + 1}/{len(in_shot)} of it"
                + (" · starts the shot fresh: nothing is carried over from the segment before" if s.get("shot_start") and segment_index > 0 else ""))
        elif cut_frames and not cut_on:
            info_lines.append(f"NOTE: Video 3 seems to have {len(cut_frames)} cut{'s' if len(cut_frames) != 1 else ''} (at "
                              f"{', '.join(f'{(base_skip + k) / FPS:.2f}' for k in cut_frames)} s). For a video with cuts switch "
                              f"CUT SCENES on (VIDEO 3) and use a new project name.")
        if segment_index == count - 1 and not finish_on:
            info_lines.append("LAST SEGMENT — the REVIEW GATE stitches FINAL.mp4 after it.")
        info = "\n".join(info_lines)
        print("[H3RD Planner] " + info.replace("\n", " | "))
        try:  # persist the plan so the stitcher can verify the chain
            os.makedirs(chain_dir, exist_ok=True)
            with open(os.path.join(chain_dir, "plan.json"), "w") as f:
                json.dump({"project": project, "fps": FPS, "total_frames": total, "source_start_frame": base_skip,
                           "segment_frames": L, "head_frames": H, "split": split, "cut_mode": bool(plan_cuts),
                           "cuts": plan_cuts, "segments": table}, f, indent=1)
        except Exception as e:  # never fail a render because of bookkeeping
            print(f"[H3RD Planner] could not write plan.json: {e}")
        guide_frames = _grid_down(L_seg - s["head"])
        # audio guide = the source sound of the frames AFTER the replay head (frame-aligned keyframe audio)
        guide_audio_start = (s["skip"] + s["head"]) / FPS
        guide_audio_duration = (L_seg - s["head"]) / FPS
        aligned_index = s["head"]  # first delivered frame inside the sampled / sliced clip
        return (s["skip"], L_seg, L_seg, start_seconds, duration_seconds, s["deliver"], segment_index, segment_index + 1,
                latent_folder, latent_prefix, segment_prefix, seed, count, segment_index == 0, lora_strength, info,
                s["head"], guide_frames, project, guide_audio_start, guide_audio_duration,
                0, aligned_index, 0.0, s["deliver"] / FPS,
                segment_index == count - 1, finish_list, finish_prefix, s["skip"] + s["head"], segment_index,
                0 if (segment_index > 0 and s.get("shot_start")) else segment_index, int(s.get("real") or L_seg))


# --------------------------------------------------------------------------------------
# 1b. Pad frames (last segment of a chain)
# --------------------------------------------------------------------------------------
class H3RDPadFrames:
    """Repeats the last frame until the batch is `length` frames long (never truncates). The planner's
    last segment can reach past the end of the source; every consumer (inject, mask, ControlNet,
    reference) needs the full sampled length, and the padded frames are discarded by the trims."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "length": ("INT", {"default": 141, "min": 1, "max": 4096, "forceInput": True})}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "pad"
    CATEGORY = "H3RD/long edit"

    def pad(self, images, length):
        n = int(images.shape[0])
        if n >= length:
            print(f"[H3RD PadFrames] {n} frames, no padding")
            return (images, f"{n} frames, no padding")
        if n == 0:
            raise ValueError("H3RD Pad Frames: the video loader returned 0 frames — check skip_first_frames / the file")
        pad = images[-1:].expand(length - n, -1, -1, -1)
        out = torch.cat([images, pad], dim=0)
        info = f"{n} frames + {length - n} repeated last frames = {length}"
        print("[H3RD PadFrames] " + info)
        return (out, info)


# --------------------------------------------------------------------------------------
# 1c. Seam ramp (start-of-segment exposure transient after the pinned head)
# --------------------------------------------------------------------------------------
def _frame_stats(images, coarse_px):
    """Per-frame per-channel mean/std of the low-frequency content in linear light. [N,3] each."""
    lin = _srgb_to_linear(images.float().clamp(0, 1))
    x = lin.permute(0, 3, 1, 2)
    k = max(int(coarse_px), 1)
    low = torch.nn.functional.avg_pool2d(x, kernel_size=k, stride=k, ceil_mode=True)
    return low.mean(dim=(2, 3)), low.std(dim=(2, 3)) + 1e-6


class H3RDSeamRamp:
    """Removes the exposure / colour transient a segment shows right after the pinned replay head
    (measured in the first test round: luma 0.538 at the join settling to 0.489 over ~30 frames,
    a visible brightness pop). Wire the UNTRIMMED decoded frames. The last `window` replay frames
    (which are the previous segment's own tail) define the target; every frame after the head is
    matched to it with a per-frame low-frequency gain/offset whose weight falls linearly to 0 over
    `ramp_frames`. Replay frames are passed through untouched; trim them afterwards as usual."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "head_frames": ("INT", {"default": 22, "min": 0, "max": 512, "forceInput": True, "tooltip": "The planner's head_frames_out (0 on segment 0 = nothing to match, passes through)."}),
                "window": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Replay frames before the join used as the target (8 = the last third of a second)."}),
                "ramp_frames": ("INT", {"default": 48, "min": 1, "max": 240, "tooltip": "Frames after the join over which the correction fades to zero. 48 = 2 s comfortably covers the measured ~30-frame transient."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "coarse_px": ("INT", {"default": 32, "min": 4, "max": 256, "step": 4}),
                "smooth_frames": ("INT", {"default": 5, "min": 1, "max": 31, "step": 2, "tooltip": "Box smoothing of the per-frame statistics so the correction cannot flicker."}),
                "max_gain": ("FLOAT", {"default": 1.25, "min": 1.0, "max": 2.0, "step": 0.01}),
                "max_offset": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.005}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "ramp"
    CATEGORY = "H3RD/long edit"

    def ramp(self, images, head_frames, window, ramp_frames, strength, coarse_px, smooth_frames, max_gain, max_offset):
        N = int(images.shape[0])
        H = int(head_frames)
        if H <= 0 or strength <= 0 or N <= H + 1:
            print("[H3RD SeamRamp] seam ramp: nothing to do (segment 0 or no frames after the head)")
            return (images, "seam ramp: nothing to do (segment 0 or no frames after the head)")
        mean, std = _frame_stats(images, coarse_px)  # [N,3]
        w0 = max(H - int(window), 0)
        t_mean = mean[w0:H].mean(dim=0)
        t_std = std[w0:H].mean(dim=0)
        # smooth the per-frame stats of the generated part
        k = int(smooth_frames) | 1
        pad = k // 2
        gm = mean[H:].t().unsqueeze(0)  # [1,3,M]
        gs = std[H:].t().unsqueeze(0)
        gm = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(gm, (pad, pad), mode="replicate"), k, stride=1)[0].t()
        gs = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(gs, (pad, pad), mode="replicate"), k, stride=1)[0].t()
        M = N - H
        weights = torch.clamp(1.0 - torch.arange(M, dtype=torch.float32) / float(ramp_frames), min=0.0) * float(strength)
        gain = (t_std.unsqueeze(0) / gs).clamp(1.0 / max_gain, max_gain)  # [M,3]
        offset = (t_mean.unsqueeze(0) - gm * gain).clamp(-max_offset, max_offset)
        gain = 1.0 + (gain - 1.0) * weights.unsqueeze(1)
        offset = offset * weights.unsqueeze(1)
        lin = _srgb_to_linear(images[H:].float().clamp(0, 1))
        corrected = _linear_to_srgb(lin * gain.view(M, 1, 1, 3) + offset.view(M, 1, 1, 3)).to(images.dtype)
        out = torch.cat([images[:H], corrected], dim=0)
        luma_t = (t_mean * torch.tensor([0.2126, 0.7152, 0.0722])).sum().item()
        luma_0 = (mean[H] * torch.tensor([0.2126, 0.7152, 0.0722])).sum().item()
        info = (f"seam ramp: target luma {luma_t:.4f} (replay frames {w0}-{H - 1}), first generated frame {luma_0:.4f} "
                f"-> gain {['%.3f' % g for g in gain[0].tolist()]} offset {['%.4f' % o for o in offset[0].tolist()]} at the join, fading over {ramp_frames} frames")
        print("[H3RD SeamRamp] " + info)
        return (out, info)


# --------------------------------------------------------------------------------------
# 1c2. Silence (audio guide = nothing to say)
# --------------------------------------------------------------------------------------
class H3RDSilence:
    """A silent stereo AUDIO clip of the given length. Fed to an Add Guide (audio only) it pins the
    generated soundtrack to silence, so no hallucinated voice can condition the face; the real
    soundtrack is muxed at the end anyway."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seconds": ("FLOAT", {"default": 5.875, "min": 0.05, "max": 600.0, "step": 0.001, "forceInput": True}),
            "sample_rate": ("INT", {"default": 48000, "min": 8000, "max": 192000}),
        }}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "make"
    CATEGORY = "H3RD/long edit"

    def make(self, seconds, sample_rate):
        n = max(int(round(float(seconds) * sample_rate)), 1)
        return ({"waveform": torch.zeros(1, 2, n), "sample_rate": int(sample_rate)},)


# --------------------------------------------------------------------------------------
# 1d. Identity anchor frame: segment 0's rendered character becomes <Picture N> for every later segment
# --------------------------------------------------------------------------------------
def _plan_entry(project, index):
    """2.4.0: the planner's entry for segment `index` (plan.json), or None."""
    project = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(project or "").strip()) or "H3_PROJECT"
    try:
        with open(os.path.join(_out_dir(), "h3_chain", project, "plan.json")) as f:
            segs = json.load(f).get("segments") or []
        i = int(index)
        return segs[i] if 0 <= i < len(segs) else None
    except Exception:
        return None


def _anchor_path(project, shot=None):
    """The identity anchor of a project. 2.4.0 CUT SCENES: every shot has its own (shot 0 keeps anchor_seg00.png)."""
    project = re.sub(r"[^A-Za-z0-9_\-]+", "_", project.strip()) or "H3_PROJECT"
    d = os.path.join(_out_dir(), "h3_chain", project)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "anchor_seg00.png" if not shot else f"anchor_shot{int(shot):02d}.png")


def _save_png(img, path):
    """img: [H,W,3] 0..1 tensor -> PNG (PIL if present, else a minimal zlib writer)."""
    arr = (img.detach().cpu().float().clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
    try:
        from PIL import Image
        Image.fromarray(arr, "RGB").save(path, compress_level=1)
        return
    except Exception:
        pass
    import zlib
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def _load_png(path):
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(path).convert("RGB")
        return torch.from_numpy(np.asarray(im).astype("float32") / 255.0).unsqueeze(0)
    except Exception as e:
        raise RuntimeError(f"H3RD Anchor: cannot read {path}: {e}")


ANCHOR_CHOICES = ["frame_index", "clearest face (auto)"]
NO_FACE = "no face found in the segment"   # _clearest_face_frame looked at the frames and none shows a face
ANCHOR_SETTLE = 12                         # 2.4.1 CUT SCENES: a fresh shot's first half second is not where its anchor comes from


def _clearest_face_frame(images, step=3, detector="face_yolov8m.pt"):
    """(index, reason) of the frame with the largest, sharpest confident face, or (None, reason)."""
    try:
        import numpy as np
        from ultralytics import YOLO
    except Exception as e:  # FaceRefine needs ultralytics, so it is normally there
        return None, f"no face detector: {e.__class__.__name__}"
    path = None
    if folder_paths is not None:
        for key in ("ultralytics_bbox", "ultralytics"):
            try:
                path = folder_paths.get_full_path(key, detector)
            except Exception:
                path = None
            if path:
                break
        if path is None:
            base = getattr(folder_paths, "models_dir", "models")
            for sub in (("ultralytics", "bbox"), ("ultralytics",)):
                cand = os.path.join(base, *sub, detector)
                if os.path.isfile(cand):
                    path = cand
                    break
    if path is None:
        return None, f"{detector} not found in models/ultralytics/bbox"
    try:
        model = YOLO(path)
        best, best_score, best_txt = None, -1.0, ""
        for i in range(0, int(images.shape[0]), step):
            frame = images[i, ..., :3].clamp(0, 1)
            bgr = (frame.cpu().numpy() * 255.0).astype(np.uint8)[..., ::-1].copy()
            res = model.predict(bgr, conf=0.5, verbose=False)[0]
            if not len(res.boxes):
                continue
            xyxy = res.boxes.xyxy.tolist()
            confs = res.boxes.conf.tolist()
            k = max(range(len(xyxy)), key=lambda j: (xyxy[j][2] - xyxy[j][0]) * (xyxy[j][3] - xyxy[j][1]))
            x0, y0, x1, y1 = [int(round(v)) for v in xyxy[k]]
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            g = frame[max(y0, 0):y1, max(x0, 0):x1].mean(-1)[None, None]
            lap = torch.nn.functional.conv2d(g.float(), torch.tensor([[[[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]]]))
            sharp = float(lap.var())
            score = confs[k] * math.sqrt((x1 - x0) * (y1 - y0)) * max(sharp, 1e-8) ** 0.25
            if score > best_score:
                best, best_score = i, score
                best_txt = f"clearest face: {x1 - x0}x{y1 - y0} px, confidence {confs[k]:.2f}"
        if best is None:
            return None, NO_FACE
        return best, best_txt
    except Exception as e:
        return None, f"face detection failed: {e}"


class H3RDAnchorSave:
    """Saves one delivered frame of segment 0 as output/h3_chain/<project>/anchor_seg00.png. Later
    segments load it (H3RD Anchor Load) as an extra <Picture N>: the character exactly as this
    chain renders her (hair colour, skin, the sheen of the clothes), so the model continues that
    look instead of re-deriving it from the sheet at every join."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "project": ("STRING", {"default": "EDIT_01", "forceInput": True}),
            "segment_index": ("INT", {"default": 0, "min": 0, "max": 999, "forceInput": True}),
            "frame_index": ("INT", {"default": -1, "min": -4096, "max": 4096, "tooltip": "Which delivered frame of segment 0 to keep (-1 = the last one, nearest to the first join). Pick a frontal, well-lit frame; a profile anchors badly."}),
            "overwrite": ("BOOLEAN", {"default": True, "tooltip": "OFF keeps an anchor you placed by hand (e.g. exported with ffmpeg from a previous render)."}),
            "choose": (ANCHOR_CHOICES, {"default": ANCHOR_CHOICES[0], "tooltip": "clearest face = the frame of segment 0 where face_yolov8m sees the largest, sharpest face (falls back to frame_index). frame_index = exactly that frame. CUT SCENES: every shot picks its own in its first segment — clearest face not from the first 12 frames of the shot (when it delivers 36 or more), and a shot in which no face is found keeps no anchor: its later segments carry the face picture."}),
        }, "optional": {
            "rerender": ("STRING", {"forceInput": True, "tooltip": "From FINISH CONTROL (2.2.4): a single-segment re-render of segment 0 keeps the anchor the later segments were rendered with."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    FUNCTION = "save"
    CATEGORY = "H3RD/long edit"
    OUTPUT_NODE = True

    def save(self, images, project, segment_index, frame_index, overwrite, choose=None, rerender=""):
        entry = _plan_entry(project, segment_index)
        if entry is not None and entry.get("shot") is not None:   # 2.4.0: a project rendered with CUT SCENES
            info = self._save_cut_mode(images, project, int(segment_index), entry, frame_index, overwrite, choose, rerender)
            print("[H3RD AnchorSave] " + info)
            return {"ui": {"text": [info]}, "result": (info,)}
        path = _anchor_path(project)
        if int(segment_index) == 0 and str(rerender or "") == "single" and os.path.isfile(path):
            info = "segment 0 rendered again (SEGMENT REVIEW): the anchor the later segments were rendered with is kept"
            print("[H3RD AnchorSave] " + info)
            return {"ui": {"text": [info]}, "result": (info,)}
        if int(segment_index) != 0:
            info = f"segment {segment_index}: anchor untouched ({'exists' if os.path.isfile(path) else 'MISSING — render segment 0 first'})"
            print("[H3RD AnchorSave] " + info)
            return {"ui": {"text": [info]}, "result": (info,)}
        if os.path.isfile(path) and not overwrite:
            info = f"kept existing {path}"
            print("[H3RD AnchorSave] " + info)
            return {"ui": {"text": [info]}, "result": (info,)}
        n = int(images.shape[0])
        idx = frame_index if frame_index >= 0 else n + frame_index
        idx = max(min(idx, n - 1), 0)
        how = "frame_index"
        if choose == ANCHOR_CHOICES[1]:
            best, why = _clearest_face_frame(images)
            if best is not None:
                idx, how = best, why
            else:
                how = f"frame_index ({why})"
        _save_png(images[idx], path)
        info = f"saved delivered frame {idx}/{n - 1} of segment 0 [{how}] -> {path}"
        print("[H3RD AnchorSave] " + info)
        return {"ui": {"text": [info]}, "result": (info,)}

    @staticmethod
    def _save_cut_mode(images, project, k, entry, frame_index, overwrite, choose, rerender):
        """2.4.0 CUT SCENES: every shot keeps its own anchor, chosen exactly like segment 0's in a project without cuts:
        the first segment of a shot saves its clearest face frame (or frame_index), and only that shot's later segments
        use it. Nothing of one shot (its person, room or light) is carried into another shot — in a video with several
        people, the next shot may show someone else.
        2.4.1, clearest face only: the frame is not taken from the first ANCHOR_SETTLE frames of the shot when the segment
        delivers 3 x that or more, and a shot in which no face is found keeps no anchor at all."""
        shot = int(entry.get("shot") or 0)
        path = _anchor_path(project, shot)
        if not (k == 0 or entry.get("shot_start")):
            missing = "is not there (the first segment of the shot is not rendered, or shows no face)"
            return f"segment {k}: anchor untouched — shot {shot + 1}'s anchor {'exists' if os.path.isfile(path) else missing}"
        if str(rerender or "") == "single" and os.path.isfile(path):
            return (f"segment {k} rendered again (SEGMENT REVIEW): the anchor the later segments of shot {shot + 1} were rendered "
                    f"with is kept")
        if os.path.isfile(path) and not overwrite:
            return f"kept existing {path}"
        n = int(images.shape[0])
        idx = frame_index if frame_index >= 0 else n + frame_index
        idx = max(min(idx, n - 1), 0)
        how = "frame_index"
        if choose == ANCHOR_CHOICES[1]:
            # 2.4.1: a shot starts from nothing (no replay frames, a new seed) and its first frames can still be settling —
            # the colour anchor leaves the start of a fresh render out for the same reason — yet the user's run kept frame 0
            # of shot 2 as its anchor. With enough frames to choose from, the anchor comes from after the first half second
            skip = ANCHOR_SETTLE if n >= 3 * ANCHOR_SETTLE else 0
            best, why = _clearest_face_frame(images[skip:])
            if best is not None:
                idx, how = best + skip, why + (f", not from the first {skip} frames" if skip else "")
            elif why == NO_FACE:
                # 2.4.1: a shot without a face (B-roll, a product close-up) keeps no anchor. 2.4.0 saved its last frame, and
                # the shot's later segments were given that picture as the person's look. Without the file ANCHOR LOAD hands
                # them the face picture, as it does to the shot's first segment
                try:
                    os.remove(path)   # an anchor left by an earlier render of this segment (a re-roll) is not this render's
                except OSError:
                    pass
                return (f"segment {k}: no face found in its delivered frames{f' after the first {skip}' if skip else ''} — shot "
                        f"{shot + 1} keeps no anchor (a frame without the person is no identity anchor); its later segments "
                        f"carry the fallback image")
            else:
                how = f"frame_index ({why})"
        _save_png(images[idx], path)
        return (f"saved delivered frame {idx}/{n - 1} of segment {k} [{how}] -> {path} (CUT SCENES: the anchor of shot "
                f"{shot + 1}, for its later segments)")


class H3RDAnchorLoad:
    """Outputs the chain's identity anchor (anchor_seg00.png) for segments >= 1, and `fallback`
    (wire the face crop) on segment 0 or when the anchor does not exist yet, so the <Picture N>
    slot is never empty. `enable` OFF always outputs the fallback."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "fallback": ("IMAGE",),
            "project": ("STRING", {"default": "EDIT_01", "forceInput": True}),
            "segment_index": ("INT", {"default": 0, "min": 0, "max": 999, "forceInput": True}),
            "enable": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "load"
    CATEGORY = "H3RD/long edit"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # ComfyUI 0.43 passes None for wired inputs (project / segment_index come from the planner), so the
        # fingerprint covers every project's anchor file: it changes when any anchor is (re)written.
        try:
            files = sorted(glob.glob(os.path.join(glob.escape(os.path.join(_out_dir(), "h3_chain")), "*", "anchor_*.png")))
            return "|".join(f"{p}:{os.stat(p).st_mtime_ns}" for p in files) + f"|{kwargs.get('enable')}"
        except Exception:
            return float("nan")

    def load(self, fallback, project, segment_index, enable):
        entry = _plan_entry(project, segment_index)
        if entry is not None and entry.get("shot") is not None:   # 2.4.0 CUT SCENES: the anchor of this segment's own shot
            shot = int(entry.get("shot") or 0)
            path = _anchor_path(project, shot)
            first = int(segment_index) == 0 or bool(entry.get("shot_start"))
            if not enable or first or not os.path.isfile(path):
                why = ("disabled" if not enable else
                       f"segment {segment_index} starts shot {shot + 1} (CUT SCENES)" if first else
                       f"shot {shot + 1} has no anchor (its first segment is not rendered yet, or shows no face)")
                info = f"{why}: <Picture> slot carries the fallback image"
                print("[H3RD AnchorLoad] " + info)
                return (fallback, info)
            img = _load_png(path)
            info = (f"segment {segment_index}: <Picture> slot carries shot {shot + 1}'s rendered anchor {os.path.basename(path)} "
                    f"({img.shape[2]}x{img.shape[1]})")
            print("[H3RD AnchorLoad] " + info)
            return (img, info)
        path = _anchor_path(project)
        if not enable or int(segment_index) == 0 or not os.path.isfile(path):
            why = "disabled" if not enable else ("segment 0" if int(segment_index) == 0 else "no anchor file yet")
            info = f"{why}: <Picture> slot carries the fallback image"
            print("[H3RD AnchorLoad] " + info)
            return (fallback, info)
        img = _load_png(path)
        info = f"segment {segment_index}: <Picture> slot carries the rendered anchor {os.path.basename(path)} ({img.shape[2]}x{img.shape[1]})"
        print("[H3RD AnchorLoad] " + info)
        return (img, info)


# --------------------------------------------------------------------------------------
# 2. Clip-level colour anchor (motion transfer chains)
# --------------------------------------------------------------------------------------
def _srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x):
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _clip_stats(images, coarse_px, stats_mask=None):
    """Per-channel mean/std of the low-frequency content of a whole clip, in linear light.
    images: [N,H,W,3] in 0..1 (sRGB). stats_mask: optional [M,H,W] (M = 1 or N), 1 = measure here."""
    lin = _srgb_to_linear(images.float().clamp(0, 1))
    x = lin.permute(0, 3, 1, 2)  # N,3,H,W
    k = max(int(coarse_px), 1)
    low = torch.nn.functional.avg_pool2d(x, kernel_size=k, stride=k, ceil_mode=True)
    if stats_mask is None:
        mean = low.mean(dim=(0, 2, 3))
        std = low.std(dim=(0, 2, 3)) + 1e-6
        return mean, std
    m = stats_mask.float()
    if m.dim() == 2:
        m = m.unsqueeze(0)
    if m.shape[-2:] != images.shape[1:3]:
        m = torch.nn.functional.interpolate(m.unsqueeze(1), size=images.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
    if m.shape[0] == 1 and images.shape[0] > 1:
        m = m.expand(images.shape[0], -1, -1)
    m = m[:images.shape[0]]
    mw = torch.nn.functional.avg_pool2d(m.unsqueeze(1), kernel_size=k, stride=k, ceil_mode=True)  # N,1,h,w
    mw = (mw > 0.5).float()
    w = mw.expand(-1, 3, -1, -1)
    tot = w.sum(dim=(0, 2, 3)).clamp(min=1.0)
    mean = (low * w).sum(dim=(0, 2, 3)) / tot
    var = (((low - mean.view(1, 3, 1, 1)) ** 2) * w).sum(dim=(0, 2, 3)) / tot
    return mean, var.sqrt() + 1e-6


class H3RDChainColorAnchor:
    """Locks every segment's colour / exposure to segment 0 with ONE gain + offset per channel per
    segment (linear light, low-frequency statistics). Clip-level statistics cannot flicker and
    cannot invent texture; anchoring to segment 0 (never to the previous segment) stops drift
    from accumulating down the chain. Segment 0 writes the anchor file and passes through."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "project": ("STRING", {"default": "MOTION_01", "forceInput": True}),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 999, "forceInput": True}),
                "mode": (["anchor to segment 0", "anchor to anchor_images", "off"], {"default": "anchor to segment 0"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "coarse_px": ("INT", {"default": 32, "min": 4, "max": 256, "step": 4, "tooltip": "Statistics are taken on a copy averaged in blocks of this many pixels: only large-scale colour and exposure move, texture never does."}),
                "skip_seconds": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 10.0, "step": 0.5, "tooltip": "Frames at the start of segment 0 excluded from the anchor statistics (the first shot settles)."}),
                "max_gain": ("FLOAT", {"default": 1.06, "min": 1.0, "max": 2.0, "step": 0.01, "tooltip": "Cap on the per-channel gain (and 1/gain). Clip statistics are only comparable when the framing is similar; a tight cap keeps a wrong anchor from doing damage (the first test round hit a 1.12 cap and flattened a whole segment)."}),
                "max_offset": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "Cap on the per-channel offset in linear light."}),
            },
            "optional": {
                "anchor_images": ("IMAGE", {"tooltip": "Mode 'anchor to anchor_images': match this segment's clip statistics to these frames (e.g. the aligned source frames of the same segment) instead of to segment 0. One global gain/offset per channel: nothing is painted pixel by pixel."}),
                "stats_mask": ("MASK", {"tooltip": "Measure the statistics only where this mask is 1 (same frames as `images`). For a masked edit wire the INVERTED edit mask: the plate is measured (where generated and source must agree), the correction is applied to the whole frame. Without it a swapped person with brighter/darker clothes than the original skews the match and darkens or lifts the whole segment."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "apply"
    CATEGORY = "H3RD/long edit"

    def _match(self, images, a_mean, a_std, coarse_px, strength, max_gain, max_offset, stats_mask=None):
        mean, std = _clip_stats(images, coarse_px, stats_mask)
        gain = (a_std / std).clamp(1.0 / max_gain, max_gain)
        offset = (a_mean - mean * gain).clamp(-max_offset, max_offset)
        gain = 1.0 + (gain - 1.0) * strength
        offset = offset * strength
        lin = _srgb_to_linear(images.float().clamp(0, 1))
        corrected = _linear_to_srgb(lin * gain.view(1, 1, 1, 3) + offset.view(1, 1, 1, 3))
        return corrected.to(images.dtype), gain, offset

    def apply(self, images, project, segment_index, mode, strength, coarse_px, skip_seconds, max_gain, max_offset, anchor_images=None, stats_mask=None):
        if mode == "off" or strength <= 0:
            return (images, "colour anchor off")
        if mode == "anchor to anchor_images":
            if anchor_images is None:
                info = "mode 'anchor to anchor_images' but nothing is connected to anchor_images — passing through"
                print("[H3RD ColorAnchor] " + info)
                return (images, info)
            if stats_mask is not None and stats_mask.shape[0] not in (1, images.shape[0], anchor_images.shape[0]):
                print(f"[H3RD ColorAnchor] stats_mask has {stats_mask.shape[0]} frames, images {images.shape[0]} — ignoring the mask")
                stats_mask = None
            a_mean, a_std = _clip_stats(anchor_images, coarse_px, stats_mask)
            corrected, gain, offset = self._match(images, a_mean, a_std, coarse_px, strength, max_gain, max_offset, stats_mask)
            info = (f"segment {segment_index} matched to its anchor frames{' (plate region only)' if stats_mask is not None else ''}: "
                    f"gain {['%.3f' % g for g in gain.tolist()]} offset {['%.4f' % o for o in offset.tolist()]}")
            print("[H3RD ColorAnchor] " + info)
            return (corrected, info)
        project = re.sub(r"[^A-Za-z0-9_\-]+", "_", project.strip()) or "H3_PROJECT"
        d = os.path.join(_out_dir(), "h3_chain", project)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "color_anchor.json")
        if segment_index == 0:
            skip = min(int(round(skip_seconds * FPS)), max(images.shape[0] - 24, 0))
            mean, std = _clip_stats(images[skip:], coarse_px)
            with open(path, "w") as f:
                json.dump({"mean": mean.tolist(), "std": std.tolist(), "coarse_px": int(coarse_px)}, f)
            info = f"anchor written from segment 0 ({images.shape[0] - skip} frames): mean {['%.4f' % m for m in mean.tolist()]}"
            print("[H3RD ColorAnchor] " + info)
            return (images, info)
        if not os.path.isfile(path):
            info = f"no anchor file for project {project} (render segment 0 first) — passing through"
            print("[H3RD ColorAnchor] " + info)
            return (images, info)
        with open(path) as f:
            a = json.load(f)
        a_mean = torch.tensor(a["mean"], dtype=torch.float32)
        a_std = torch.tensor(a["std"], dtype=torch.float32)
        corrected, gain, offset = self._match(images, a_mean, a_std, int(a.get("coarse_px", coarse_px)), strength, max_gain, max_offset)
        info = (f"segment {segment_index} locked to segment 0: gain {['%.3f' % g for g in gain.tolist()]} "
                f"offset {['%.4f' % o for o in offset.tolist()]}")
        print("[H3RD ColorAnchor] " + info)
        return (corrected, info)


# --------------------------------------------------------------------------------------
# 3. Reference-video preparation (motion transfer anti-leak)
# --------------------------------------------------------------------------------------
class H3RDRefVideoPrep:
    """Removes what the model should NOT copy from a motion reference: colour (desaturate) and
    fine detail of wardrobe / set (soften). Motion, timing, silhouette and camera stay readable."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "desaturate": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "soften_px": ("INT", {"default": 3, "min": 0, "max": 31, "step": 1, "tooltip": "Box-blur radius in pixels (0 = off). 2–4 removes fabric texture and logos but keeps limbs sharp enough."}),
                "contrast": ("FLOAT", {"default": 0.85, "min": 0.3, "max": 1.5, "step": 0.05, "tooltip": "<1 flattens lighting so the reference's lighting leaks less."}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "prep"
    CATEGORY = "H3RD/long edit"

    def prep(self, images, desaturate, soften_px, contrast):
        x = images.float()
        if desaturate > 0:
            luma = (x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722).unsqueeze(-1)
            x = x * (1 - desaturate) + luma.expand_as(x) * desaturate
        if soften_px > 0:
            k = 2 * int(soften_px) + 1
            xp = x.permute(0, 3, 1, 2)
            xp = torch.nn.functional.avg_pool2d(xp, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)
            x = xp.permute(0, 2, 3, 1)
        if contrast != 1.0:
            x = (x - 0.5) * contrast + 0.5
        return (x.clamp(0, 1).to(images.dtype),)


# --------------------------------------------------------------------------------------
# 5. Seam report (QC)
# --------------------------------------------------------------------------------------
class H3RDSeamReport:
    """Prints the luma and chroma step between the last frames of A and the first frames of B.
    Wire the previous segment's delivered frames (or the source) into A to check a join."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"frames_a": ("IMAGE",), "frames_b": ("IMAGE",),
                             "window": ("INT", {"default": 4, "min": 1, "max": 48})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "measure"
    CATEGORY = "H3RD/long edit"
    OUTPUT_NODE = True

    def measure(self, frames_a, frames_b, window):
        a = frames_a[-window:].float()
        b = frames_b[:window].float()
        la = (a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722).mean().item()
        lb = (b[..., 0] * 0.2126 + b[..., 1] * 0.7152 + b[..., 2] * 0.0722).mean().item()
        ma = a.mean(dim=(0, 1, 2))
        mb = b.mean(dim=(0, 1, 2))
        # within-clip step for comparison: last window vs previous window of A
        ref = frames_a[-2 * window:-window].float() if frames_a.shape[0] >= 2 * window else a
        lr = (ref[..., 0] * 0.2126 + ref[..., 1] * 0.7152 + ref[..., 2] * 0.0722).mean().item()
        txt = (f"luma A {la:.4f} -> B {lb:.4f} (step {lb - la:+.4f}; A's own last step {la - lr:+.4f})\n"
               f"rgb mean A {['%.4f' % v for v in ma.tolist()]} -> B {['%.4f' % v for v in mb.tolist()]}\n"
               f"verdict: {'OK' if abs(lb - la) < 0.012 else 'VISIBLE STEP — raise colour anchor strength or re-roll the segment'}")
        print("[H3RD Seam] " + txt.replace("\n", " | "))
        return {"ui": {"text": [txt]}, "result": (txt,)}


NODE_CLASS_MAPPINGS = {
    "H3RDSegmentPlanner": H3RDSegmentPlanner,
    "H3RDChainColorAnchor": H3RDChainColorAnchor,
    "H3RDPadFrames": H3RDPadFrames,
    "H3RDSeamRamp": H3RDSeamRamp,
    "H3RDAnchorSave": H3RDAnchorSave,
    "H3RDSilence": H3RDSilence,
    "H3RDAnchorLoad": H3RDAnchorLoad,
    "H3RDRefVideoPrep": H3RDRefVideoPrep,
    "H3RDSeamReport": H3RDSeamReport,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RDSegmentPlanner": "H3RD Segment Planner (long edit)",
    "H3RDChainColorAnchor": "H3RD Chain Colour Anchor",
    "H3RDPadFrames": "H3RD Pad Frames (last segment)",
    "H3RDSeamRamp": "H3RD Seam Ramp (join transient)",
    "H3RDAnchorSave": "H3RD Anchor Save (segment 0 look)",
    "H3RDSilence": "H3RD Silence (audio)",
    "H3RDAnchorLoad": "H3RD Anchor Load (→ Picture slot)",
    "H3RDRefVideoPrep": "H3RD Reference Video Prep",
    "H3RDSeamReport": "H3RD Seam Report",
}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
