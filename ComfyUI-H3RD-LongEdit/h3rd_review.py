"""SEGMENT REVIEW (pack 2.2): every finish pass of every segment kept on its own, a tab per segment to
look at them, and a manual mode that sends one segment through one pass from the node's buttons.

Files (all under ComfyUI's output folder)
    video/H3_LongEdit/<project>/review/<auto|manual>/seg_NN_<pass>_tKK.mp4
        one take of one pass: the delivered frames of the segment (as in FINAL.mp4) with its sound
    h3_chain/<project>/passes/seg_NN_<pass>_tKK.mkv
        manual motion / upscale takes only: every sampled frame, lossless (FFV1), so a later pass
        (upscale from this motion take, face from this upscale take) starts from exactly this result
    h3_chain/<project>/review_<auto|manual>.json
        the takes, where each one came from, which render it belongs to, the picks for FINAL_MANUAL.mp4

H3RD Save Pass sits at the end of each pass group and writes a take whenever its pass runs: in an
automatic FINISH CONTROL run (kind 'auto') or in a run queued by the SEGMENT REVIEW buttons (kind
'manual'). The buttons queue the workflow as it is on screen, as a FINISH job for one segment and one
pass: FINISH CONTROL finish = ON, segments = N, only that pass ON, review_job = manual, review_source =
original | motion:K | upscale:K. H3RD Load Pass Frames then feeds that source into the pass.
"""
import glob
import os
import re
import threading
import time
from fractions import Fraction

import torch

from .h3rd_common import FPS, chain_dir, out_dir, read_json, rel_to_output, sanitize_project, video_dir, write_json, starts_shot
from .h3rd_stitch import WHICH, AUDIO_MODES, probe_file, raw_segment_files, segment_count, stitch_project

PASSES = ["motion", "upscale", "face"]
LABEL = {"original": "original render", "motion": "motion refine", "upscale": "upscale", "face": "face refine"}
KINDS = ["auto", "manual"]
VIEWS = ["manual — run single segments through motion / upscale / face", "automatic — every stage of the FINISH CONTROL runs"]
SOURCES_FOR = {"motion": ["original"], "upscale": ["original", "motion"], "face": ["original", "motion", "upscale"]}
REVIEW_JOB = "manual"
PLANNER = "H3RDSegmentPlanner"
FINISH = "H3RDFinishControl"
_SPEC = re.compile(r"^(original|motion|upscale)(?::(\d+))?$")


# ----------------------------------------------------------------------------------------------
# paths + index
# ----------------------------------------------------------------------------------------------
def review_dir(project, kind):
    return os.path.join(video_dir(project), "review", kind)


def frames_dir(project):
    return os.path.join(chain_dir(project), "passes")


def index_path(project, kind):
    return os.path.join(chain_dir(project), f"review_{kind}.json")


def jobs_path(project):
    return os.path.join(chain_dir(project), "review_jobs.json")


_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def _lock(project):
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(project, threading.RLock())


def load_index(project, kind):
    d = read_json(index_path(project, kind), {}) or {}
    d.setdefault("version", 1)
    d.setdefault("segments", {})
    d.setdefault("picks", {})
    return d


def _rel(path):
    return os.path.relpath(path, out_dir()).replace(os.sep, "/")


def _abs(rel):
    return os.path.join(out_dir(), *str(rel).split("/")) if rel else None


def parse_source(spec):
    """'original' | 'motion:2' | 'upscale:1' -> (stage, take or None). Anything else counts as the original."""
    m = _SPEC.match(str(spec or "original").strip())
    if not m:
        return "original", None
    return m.group(1), (int(m.group(2)) if m.group(2) else None)


def _take(index, segment, stage, take=None):
    rec = index["segments"].get(str(segment), {}).get(stage)
    if not rec or not rec.get("takes"):
        return None
    want = take if take is not None else rec.get("current")
    for t in rec["takes"]:
        if t.get("take") == want:
            return t
    return rec["takes"][-1] if take is None else None


def _render_ref(project, segment):
    """(basename, mtime) of the render a pass is made from: the newest seg_NN_*.mp4 (what FINAL.mp4 uses)."""
    raw = raw_segment_files(project).get(int(segment))
    if not raw:
        return None, None
    return os.path.basename(raw), os.path.getmtime(raw)


def is_outdated(take, render_name, render_mtime):
    """A take belongs to the render it was made from; re-rolling the segment later makes it outdated."""
    if not take or render_name is None:
        return False
    if take.get("render_file") and take["render_file"] != render_name:
        return True
    rm = take.get("render_mtime")
    return rm is not None and abs(float(rm) - float(render_mtime)) > 1.0


# ----------------------------------------------------------------------------------------------
# lossless frames for chaining manual passes
# ----------------------------------------------------------------------------------------------
def write_frames(images, path):
    import av
    import numpy as np
    arr = (images.detach().float().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    n, h, w = arr.shape[0], arr.shape[1], arr.shape[2]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with av.open(tmp, "w", format="matroska") as c:
        s = c.add_stream("ffv1", rate=FPS)
        s.width, s.height, s.pix_fmt = w, h, "bgr0"
        s.options = {"level": "3", "slices": "4", "g": "1"}
        for f in arr:
            for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
    os.replace(tmp, path)
    return n


def read_frames(path):
    import av
    import numpy as np
    out = []
    with av.open(path) as c:
        for fr in c.decode(c.streams.video[0]):
            out.append(fr.to_ndarray(format="rgb24"))
    if not out:
        raise ValueError(f"{os.path.basename(path)} has no frames")
    return torch.from_numpy(np.stack(out)).float() / 255.0


def write_review_mp4(images, audio, path):
    """The delivered frames + the segment's sound, encoded the way ComfyUI's Save Video does (H.264 mp4)."""
    from comfy_api.latest import InputImpl, Types
    h, w = int(images.shape[1]), int(images.shape[2])
    images = images[:, : h // 2 * 2, : w // 2 * 2, :]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".part.mp4"
    InputImpl.VideoFromComponents(Types.VideoComponents(images=images.float().clamp(0, 1).cpu(), audio=audio,
                                                        frame_rate=Fraction(FPS))).save_to(tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------
# H3RD Save Pass
# ----------------------------------------------------------------------------------------------
def _master_on(prompt):
    """2.4.9: is SEGMENT REVIEW's switch highest_quality ON in this workflow? (False for anything unexpected)"""
    try:
        from .h3rd_master import switch_on
        return switch_on(prompt)
    except Exception:
        return False


def _master_note(report):
    """2.4.9: ' · MASTER: …' — the master file's line of a stitch report, for a message ('' when there is none)."""
    try:
        from .h3rd_master import note_of
        line = note_of(report)
        return (" · " + line) if line else ""
    except Exception:
        return ""


def _prompt_id():
    try:
        from server import PromptServer
        return getattr(PromptServer.instance, "last_prompt_id", None)
    except Exception:
        return None


def save_take(project, kind, segment, stage, full_images, delivered, audio, source="original", passes="", seed=None,
              keep_frames=False, prompt_id=None, join_head=None, master=False):
    """Writes one take and records it. Returns the take record. join_head (2.2.9, manual upscale takes): the frames
    before the first delivered one, kept so FINAL_MANUAL.mp4 can blend this take's join from the previous segment.
    master (2.4.9, SEGMENT REVIEW's switch highest_quality): the take's mp4 gets a master twin, from the same frames."""
    project = sanitize_project(project)
    seg = int(segment)
    with _lock(project):
        idx = load_index(project, kind)
        rec = idx["segments"].setdefault(str(seg), {}).setdefault(stage, {"takes": [], "current": None})
        existing = [t.get("take", 0) for t in rec["takes"]]
        on_disk = glob.glob(os.path.join(glob.escape(review_dir(project, kind)), f"seg_{seg:02d}_{stage}_t*.mp4"))
        for p in on_disk:  # never overwrite a take whose record was lost
            m = re.search(r"_t(\d+)\.mp4$", p)
            if m:
                existing.append(int(m.group(1)))
        k = max(existing, default=0) + 1
        mp4 = os.path.join(review_dir(project, kind), f"seg_{seg:02d}_{stage}_t{k:02d}.mp4")
    write_review_mp4(delivered, audio, mp4)
    if master:      # 2.4.9: never in the take's way — a failure is one console line
        try:
            from .h3rd_master import say, write_twin
            try:
                say(write_twin(project, mp4, delivered, audio))
            except Exception as e:
                say(f"the master file of {os.path.basename(mp4)} was not written ({type(e).__name__}: {e})")
        except Exception:
            pass
    frames_file = None
    if keep_frames:
        frames_file = os.path.join(frames_dir(project), f"seg_{seg:02d}_{stage}_t{k:02d}.mkv")
        write_frames(full_images, frames_file)
    join_file = None
    if join_head is not None:
        try:
            join_file = os.path.join(frames_dir(project), f"seg_{seg:02d}_{stage}_t{k:02d}_join.mkv")
            write_frames(join_head, join_file)
        except Exception as e:
            print(f"[H3RD Review] join head of the take not kept: {type(e).__name__}: {e}")
            join_file = None
    rname, rmtime = _render_ref(project, seg)
    src_stage, src_take = parse_source(source)
    with _lock(project):
        idx = load_index(project, kind)
        lineage = []
        if kind == "manual" and src_stage != "original":
            st = _take(idx, seg, src_stage, src_take)
            lineage = list((st or {}).get("lineage") or []) + [[src_stage, (st or {}).get("take", src_take)]]
        elif kind == "auto":
            order = [p for p in PASSES if p in str(passes or "").split("+")]
            lineage = [[p, None] for p in order[: order.index(stage)]] if stage in order else []
        take = {"take": k, "file": _rel(mp4), "frames_file": _rel(frames_file) if frames_file else None,
                "join_head": _rel(join_file) if join_file else None,
                "source": source if kind == "manual" else "original", "lineage": lineage, "passes": passes or stage,
                "frames": int(delivered.shape[0]), "width": int(delivered.shape[2]) // 2 * 2, "height": int(delivered.shape[1]) // 2 * 2,
                "sampled_frames": int(full_images.shape[0]), "seed": seed, "time": time.time(), "prompt_id": prompt_id,
                "render_file": rname, "render_mtime": rmtime}
        rec = idx["segments"].setdefault(str(seg), {}).setdefault(stage, {"takes": [], "current": None})
        rec["takes"] = [t for t in rec["takes"] if t.get("take") != k] + [take]
        rec["current"] = k
        write_json(index_path(project, kind), idx)
    return take


class H3RDSavePass:
    """End of a pass group: keeps this pass's result for SEGMENT REVIEW — the delivered frames (seam match as in the
    finished segment) with the segment's sound as an mp4 take. In a manual run it also keeps every sampled frame
    losslessly, so upscale / face can later start from this take. Nothing to set: the pass is fixed per node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "This pass's frames, every sampled frame (the replay head included)."}),
                "pass_name": (PASSES, {"default": "motion", "tooltip": "Fixed by the workflow: which pass group this node closes."}),
                "project": ("STRING", {"forceInput": True}),
                "segment_index": ("INT", {"forceInput": True}),
                "head_frames": ("INT", {"forceInput": True}),
                "aligned_index": ("INT", {"forceInput": True}),
                "delivery_frames": ("INT", {"forceInput": True}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "run_tag": ("STRING", {"forceInput": True}),
                "source": ("STRING", {"forceInput": True}),
                "passes": ("STRING", {"forceInput": True}),
                "seed": ("INT", {"forceInput": True}),
            },
            # 2.4.9: the running workflow, to read SEGMENT REVIEW's switch highest_quality (no socket, no widget)
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Keeps one finish pass of one segment for the SEGMENT REVIEW node (auto and manual runs)."

    def save(self, images, pass_name, project, segment_index, head_frames, aligned_index, delivery_frames, audio=None,
             run_tag="auto", source="original", passes="", seed=None, prompt=None):
        from .h3rd_colour import lock_segment
        from .h3rd_quality import seam_match
        kind = "manual" if str(run_tag) == REVIEW_JOB else "auto"
        n = int(images.shape[0])
        # 2.2.2: the render's colour lock (skin colour + brightness like segment 0), then 2.2.1's seam correction
        # (continues the previous segment's look; no flash) — the take looks like the finished segment
        try:
            locked, lock_info = lock_segment(images, None, int(head_frames), project, int(segment_index), fresh=False, label="colour lock (take)")
        except Exception as e:
            locked, lock_info = images, f"colour lock (take): skipped ({type(e).__name__}: {e})"
        print("[H3RD Review] " + lock_info)
        # 2.3: the render's TEXTURE LOCK (only where the render used it; nothing to do otherwise)
        try:
            from .h3rd_texture import lock_segment as texture_lock
            locked, tex_info = texture_lock(locked, None, int(head_frames), project, int(segment_index), "on", 1.0, fresh=False)
        except Exception as e:
            tex_info = f"texture lock (take): skipped ({type(e).__name__}: {e})"
        if not tex_info.startswith("texture lock: the render did not change"):
            print("[H3RD Review] " + tex_info)
        ramped, seam_info = seam_match(locked, int(head_frames), project, int(segment_index), 36, fresh=False, label="seam match (take)")
        print("[H3RD Review] " + seam_info)
        a = max(min(int(aligned_index), n - 1), 0)
        d = max(min(int(delivery_frames), n - a), 1)
        delivered = ramped[a: a + d]
        keep = kind == "manual" and pass_name in ("motion", "upscale")
        head = None
        if int(segment_index) > 0 and a > 0:
            # 2.2.9 (manual upscale takes) / 2.3.3 (every take): the frames before the first delivered one — the same moments
            # as the previous segment's end, finished in this run — so FINAL_MOTION / FINAL_FACE / FINAL_MANUAL.mp4 blend
            # the join into this take instead of cutting
            from .h3rd_seamless import BLEND_FRAMES
            from .h3rd_upscale import join_head
            try:
                head, _how = join_head(ramped, a, BLEND_FRAMES, project, int(segment_index), seam_info)
            except Exception as e:
                print(f"[H3RD Review] join head of the take not kept: {type(e).__name__}: {e}")
        if pass_name == "motion":
            # 2.3.3: this refine's last delivered frames (in the render's colours, before the colour lock): the next
            # segment's motion refine continues from them (H3RD Carry In)
            try:
                from .h3rd_seamless import write_carry
                print("[H3RD Review] " + write_carry(images, a, d, project, int(segment_index)))
            except Exception as e:
                print(f"[H3RD Review] carry not kept: {type(e).__name__}: {e}")
        take = save_take(project, kind, segment_index, pass_name, images, delivered, audio, source=source, passes=passes,
                         seed=seed, keep_frames=keep, prompt_id=_prompt_id(), join_head=head, master=_master_on(prompt))
        src = "" if kind == "auto" else f" from {source}"
        info = (f"{kind} {LABEL[pass_name]}{src}: segment {int(segment_index)} take {take['take']} · {take['frames']} frames "
                f"{take['width']}x{take['height']} -> output/{take['file']}" + (f" (+ lossless frames for later passes)" if keep else ""))
        print("[H3RD Review] " + info)
        return {"ui": {"text": [info]}, "result": (info,)}


# ----------------------------------------------------------------------------------------------
# 2.3: the whole video after one finish pass (FINAL_MOTION.mp4 in group 09, FINAL_FACE.mp4 in group 11)
# ----------------------------------------------------------------------------------------------
PASS_VIDEO = {"motion": "FINAL_MOTION", "face": "FINAL_FACE"}


def pass_takes(project, stage):
    """{segment: (time, path, run, take, join head)} — per segment the newest take of `stage` that belongs to the
    segment's current render, from the FINISH CONTROL runs (automatic) and the SEGMENT REVIEW runs (manual) alike.
    join head (2.3.3) = the take's frames before its first delivered one, or None."""
    best = {}
    refs = {}
    for kind in ("auto", "manual"):
        idx = load_index(project, kind)
        for seg, rec in (idx.get("segments") or {}).items():
            try:
                i = int(seg)
            except Exception:
                continue
            for t in ((rec or {}).get(stage) or {}).get("takes") or []:
                p = _abs(t.get("file"))
                if not p or not os.path.isfile(p):
                    continue
                if i not in refs:
                    refs[i] = _render_ref(project, i)
                if is_outdated(t, *refs[i]):
                    continue
                tm = float(t.get("time") or os.path.getmtime(p))
                if i not in best or tm > best[i][0]:
                    jh = _abs(t.get("join_head")) if t.get("join_head") else None
                    best[i] = (tm, p, kind, t.get("take"), jh if jh and os.path.isfile(jh) else None)
    return best


def _ranges_text(nums):
    from .h3rd_chain import _ranges
    return _ranges(nums)


def pass_video_state(project, pass_name, count):
    """2.3.4: where FINAL_MOTION / FINAL_FACE stand — per segment the newest take of the pass that belongs to the
    segment's current render (FINISH CONTROL and SEGMENT REVIEW runs alike), and whether the file holds exactly those."""
    project = sanitize_project(project)
    count = int(count)
    name = PASS_VIDEO.get(pass_name, "FINAL_" + str(pass_name).upper())
    out_path = os.path.join(video_dir(project), name + ".mp4")
    best = pass_takes(project, pass_name)
    missing = [i for i in range(count) if i not in best]
    sig = None if missing else [[i, os.path.basename(best[i][1]), round(os.path.getmtime(best[i][1]), 3)] for i in range(count)]
    state_path = os.path.join(chain_dir(project), f"pass_video_{pass_name}.json")
    old = read_json(state_path, {}) or {}
    up = sig is not None and count > 0 and old.get("files") == sig and os.path.isfile(out_path)
    return {"name": name, "count": count, "have": count - len(missing), "missing": missing, "up_to_date": up, "best": best,
            "sig": sig, "out_path": out_path, "state_path": state_path}


def stitch_pass_video(project, pass_name, count, locked=False, master=False):
    """Stitches FINAL_MOTION / FINAL_FACE from the newest take of every segment (nothing to do when it is up to date).
    -> (stitched or up to date, info). locked = the caller holds the project's stitch lock. master (2.4.9, SEGMENT REVIEW's
    switch highest_quality): also <name>_MASTER.mov; an mp4 that is up to date is stitched again when its master can be
    made and is missing or older."""
    from .h3rd_chain import _stitch_lock
    project = sanitize_project(project)
    st = pass_video_state(project, pass_name, count)
    name, count, label = st["name"], st["count"], LABEL.get(pass_name, pass_name)
    if st["missing"] or count <= 0:
        miss = st["missing"]
        return False, (f"{name}.mp4: {st['have']} of {count} segments have a {label} take — still to do: segment"
                       f"{'s' if len(miss) > 1 else ''} {_ranges_text(miss)}. It is stitched as soon as every segment has one.")
    best = st["best"]
    files = {i: best[i][1] for i in range(count)}
    want_master = False
    if master:
        try:
            from .h3rd_master import wanted
            want_master = wanted(project, name, [files[i] for i in range(count)])
        except Exception:
            want_master = False
    if st["up_to_date"] and not want_master:
        return True, f"{name}.mp4 is up to date: every segment after {label} ({count} segments) · output/video/H3_LongEdit/{project}/{name}.mp4"
    gate = read_json(os.path.join(chain_dir(project), "gate_render.json"), {}) or {}
    heads = {i: best[i][4] for i in range(count) if len(best[i]) > 4 and best[i][4]}

    def go():
        return stitch_project(project, which=WHICH[1], output_name=name, audio_mode=AUDIO_MODES[0],
                              source_video=gate.get("source_video"), source_start_seconds=gate.get("source_start_seconds", 0.0),
                              overrides=files, join_heads=heads, master=bool(master))
    if locked:
        out, _rep = go()
    else:
        with _stitch_lock(project):
            out, _rep = go()
    write_json(st["state_path"], {"files": st["sig"], "time": time.time(), "output": _rel(out)})
    runs = sorted({best[i][2] for i in range(count)})
    return True, (f"{name}.mp4 is written: every segment after {label} ({count} segments, newest takes from the "
                  f"{' and '.join('FINISH CONTROL' if r == 'auto' else 'SEGMENT REVIEW' for r in runs)} runs) · "
                  f"output/video/H3_LongEdit/{project}/{name}.mp4" + _master_note(_rep))


class H3RDPassVideo:
    """2.3: the whole video after one finish pass. As soon as every segment has a take of this pass (from FINISH CONTROL
    runs or from SEGMENT REVIEW ▶ RUN, the newest that belongs to the segment's current render), it stitches them with
    the original soundtrack into FINAL_MOTION.mp4 / FINAL_FACE.mp4 in the project folder and shows it here. Until then it
    says which segments are still missing. Nothing to set."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pass_name": (list(PASS_VIDEO), {"default": "motion", "tooltip": "Fixed by the workflow: which pass this node stitches."}),
                "project": ("STRING", {"forceInput": True}),
                "segment_count": ("INT", {"forceInput": True}),
            },
            "optional": {
                "after": ("STRING", {"forceInput": True, "tooltip": "SAVE PASS's info: this node runs after the take is saved."}),
            },
            # 2.4.9: the running workflow, to read SEGMENT REVIEW's switch highest_quality (no socket, no widget)
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Stitches the whole video after this finish pass once every segment has one (FINAL_MOTION.mp4 / FINAL_FACE.mp4)."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, pass_name, project, segment_count, after="", prompt=None):
        from .h3rd_chain import _ui_file
        project = sanitize_project(project)
        name = PASS_VIDEO.get(pass_name, "FINAL_" + str(pass_name).upper())
        out_path = os.path.join(video_dir(project), name + ".mp4")
        done, info = stitch_pass_video(project, pass_name, int(segment_count), master=_master_on(prompt))
        if not done and os.path.isfile(out_path):
            info += f" (The {name}.mp4 shown is from an earlier complete set.)"
        print("[H3RD PassVideo] " + info)
        ui = {"text": [info]}
        if os.path.isfile(out_path):
            ui.update({"images": [_ui_file(out_path)], "animated": (True,)})
        return {"ui": ui, "result": (info,)}


class H3RDLoadPassFrames:
    """The frames a pass starts from: the decoded render (original), or — in a manual run started from SEGMENT
    REVIEW with 'from motion / upscale' — every sampled frame of that saved take. Only the chosen one is read."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project": ("STRING", {"forceInput": True}),
                "segment_index": ("INT", {"forceInput": True}),
                "source": ("STRING", {"forceInput": True, "tooltip": "From FINISH CONTROL: original, or motion:K / upscale:K (set by the SEGMENT REVIEW buttons)."}),
            },
            "optional": {"original": ("IMAGE", {"lazy": True, "tooltip": "The decoded render of the segment."})},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "load"
    CATEGORY = "H3RD/long edit"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # wired inputs arrive as None here: fingerprint every saved take of every project
        try:
            files = sorted(glob.glob(os.path.join(glob.escape(os.path.join(out_dir(), "h3_chain")), "*", "passes", "*.mkv")))
            return "|".join(f"{p}:{os.stat(p).st_mtime_ns}" for p in files) or "none"
        except Exception:
            return float("nan")

    def check_lazy_status(self, project, segment_index, source, original=None):
        stage, _ = parse_source(source)
        return ["original"] if stage == "original" and original is None else []

    def load(self, project, segment_index, source, original=None):
        stage, take = parse_source(source)
        if stage == "original":
            if original is None:
                raise ValueError("H3RD Load Pass Frames: the segment's frames are not connected")
            return (original,)
        project = sanitize_project(project)
        t = _take(load_index(project, "manual"), int(segment_index), stage, take)
        if not t or not t.get("frames_file") or not os.path.isfile(_abs(t["frames_file"])):
            raise ValueError(f"segment {int(segment_index)} has no saved {LABEL[stage]} take {take or ''} to start from "
                             f"(project '{project}') — run {LABEL[stage]} on it first")
        imgs = read_frames(_abs(t["frames_file"]))
        print(f"[H3RD Review] segment {int(segment_index)}: starting from {LABEL[stage]} take {t['take']} ({imgs.shape[0]} frames)")
        return (imgs,)


class H3RDSegmentReview:
    """A tab per segment: the original render and every finish pass, playable side by side. manual view: RUN sends
    that segment through motion refine / latent upscale / face refine (from the original or a saved take) and the
    result appears in the same tab; pick a version per segment and stitch FINAL_MANUAL.mp4. automatic view: every
    stage that the FINISH CONTROL runs produced. The node itself never runs; it reads the planner's project.
    2.4.9: the switch `highest_quality` (optional, the last widget, OFF = exactly as before). ON: every video the workflow
    writes — every segment, every take, every final — is also saved as a master file (ProRes 4444, .mov; h3rd_master).
    The REVIEW GATE, SAVE PASS and PASS VIDEO read the switch from the running workflow."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"view": (VIEWS, {"default": VIEWS[0], "tooltip": "manual = your own runs from the buttons · automatic = the FINISH CONTROL runs."})},
                # 2.4.9: appended as the last widget, so a workflow file keeps its `view` value in place
                "optional": {"highest_quality": ("BOOLEAN", {
                    "default": False,
                    "label_on": "ON — every video also as a master file (ProRes 4444 .mov, about 1.1 GB per minute)",
                    "label_off": "OFF — MP4 only (small files)",
                    "tooltip": "OFF (default): the workflow saves MP4 files, as always — about 30 to 45 MB per minute at Native 768p. "
                               "ON: every video is saved a second time as a master file for upscalers and editing programs "
                               "(Apple ProRes 4444, 10 bit, uncompressed sound) — every segment and every take in the folder MASTER "
                               "of the project, every final next to its MP4 as FINAL_MASTER.mov, FINAL_MOTION_MASTER.mov ... About "
                               "1.1 GB per minute of video for each of them at Native 768p (0.65 GB at Test size). The MP4 files, the "
                               "previews and everything else stay exactly as they are. Switch it ON BEFORE you render: a final "
                               "master needs the master file of every segment, and a segment rendered while the switch was OFF "
                               "has none."})}}

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Review every segment and every finish pass; run single segments through a pass by hand."

    def noop(self, view, highest_quality=False):
        return ()


# ----------------------------------------------------------------------------------------------
# state for the node
# ----------------------------------------------------------------------------------------------
_PROBES = {}


def _file_info(path):
    if not path or not os.path.isfile(path):
        return None
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _PROBES:
        try:
            _PROBES[key] = probe_file(path)
        except Exception:
            _PROBES[key] = (-1, 0, 0)
    n, w, h = _PROBES[key]
    sub, fn = rel_to_output(path)
    return {"filename": fn, "subfolder": sub, "mtime": st.st_mtime, "frames": n, "width": w, "height": h, "path": _rel(path)}


def view_kind(view):
    return "auto" if str(view or "").startswith(("auto", "automatic")) else "manual"


def default_pick(seg_state):
    """The newest take that belongs to the current render, else the original."""
    best = None
    for stage in PASSES:
        for t in seg_state["stages"][stage]["takes"]:
            if t.get("video") and not t.get("outdated") and (best is None or t["time"] > best[2]):
                best = (stage, t["take"], t["time"])
    return {"version": best[0], "take": best[1]} if best else {"version": "original", "take": None}


def resolve_pick(seg_state, pick):
    """(stage, take record or None, note) of the version to stitch for this segment."""
    pick = pick or default_pick(seg_state)
    stage = pick.get("version", "original")
    if stage == "original" and pick.get("take"):  # 2.2.4: an older render of the segment (its render takes)
        renders = seg_state.get("renders") or []
        r = next((x for x in renders if pick.get("file") and x.get("video") and x["video"]["filename"] == pick["file"]), None)
        r = r or next((x for x in renders if x["take"] == pick["take"] and not pick.get("file")), None)
        if r and r.get("video") and not r.get("current"):
            return "original", {"take": r["take"], "file": r["video"]["path"]}, ""
        return "original", None, "" if r else f"picked render take {pick['take']} is gone — using the newest render"
    if stage == "original" or stage not in PASSES:
        return "original", None, ""
    takes = seg_state["stages"][stage]["takes"]
    want = pick.get("take")
    t = next((x for x in takes if x["take"] == want), None) if want else (takes[-1] if takes else None)
    if not t or not t.get("video"):
        return "original", None, f"picked {LABEL[stage]} has no file — using the original"
    if t.get("outdated"):
        return "original", None, f"picked {LABEL[stage]} take {t['take']} was made from an older render — using the original"
    return stage, t, ""


def _gate_status(project, job):
    st = read_json(os.path.join(chain_dir(project), f"gate_{job}.json"), {}) or {}
    return st.get("status", "")


def _has_master(project, path):
    """2.4.9: does this video file have its master twin (MASTER/<same sub-folder and name>.mov)?"""
    try:
        from .h3rd_master import has_twin
        return has_twin(project, path)
    except Exception:
        return False


def _info_m(project, path):
    """_file_info + (2.4.9) whether the file has its master twin."""
    v = _file_info(path)
    if v:
        v["master"] = _has_master(project, path)
    return v


def _final_master(project, name, files=None):
    """2.4.9: the final's master file for the panel (h3rd_master.final_info), or None."""
    try:
        from .h3rd_master import final_info
        return final_info(project, name, files)
    except Exception:
        return None


def render_takes(project, segment):
    """2.2.4: every render of a segment (seg_NN_*.mp4 in the project folder, oldest first). The newest one is the
    current render: FINAL.mp4 uses it and later re-renders continue from it."""
    files = sorted(glob.glob(os.path.join(glob.escape(video_dir(project)), f"seg_{int(segment):02d}_*.mp4")), key=os.path.getmtime)
    out = []
    for k, p in enumerate(files, 1):
        out.append({"take": k, "video": _info_m(project, p), "time": os.path.getmtime(p), "current": k == len(files)})
    return out


def build_state(project, view):
    project = sanitize_project(project)
    kind = view_kind(view)
    count, expected = segment_count(project)
    raw = raw_segment_files(project)
    n = max([count] + [i + 1 for i in raw])
    idx = load_index(project, kind)
    plan = read_json(os.path.join(chain_dir(project), "plan.json"), {}) or {}
    table = {s["index"]: s for s in (plan.get("segments") or [])}
    segs = []
    for i in range(n):
        orig_path = raw.get(i)
        orig = _info_m(project, orig_path)
        rname, rmtime = (os.path.basename(orig_path), os.path.getmtime(orig_path)) if orig_path else (None, None)
        stages = {}
        for stage in PASSES:
            rec = idx["segments"].get(str(i), {}).get(stage) or {}
            takes = []
            for t in sorted(rec.get("takes") or [], key=lambda x: x.get("take", 0)):
                v = _info_m(project, _abs(t.get("file")))
                takes.append({**t, "video": v, "outdated": is_outdated(t, rname, rmtime),
                              "frames_ok": bool(t.get("frames_file") and os.path.isfile(_abs(t["frames_file"])))})
            stages[stage] = {"takes": takes, "current": rec.get("current")}
        seg = {"index": i, "original": orig, "stages": stages, "renders": render_takes(project, i),
               "rendered": bool(orig) and bool(glob.glob(os.path.join(glob.escape(chain_dir(project)), f"*_{i + 1:05d}.safetensors"))),
               "deliver": (table.get(i) or {}).get("deliver") or expected.get(i), "start": (table.get(i) or {}).get("start")}
        seg["pick"] = idx["picks"].get(str(i)) or default_pick(seg)
        seg["pick_is_default"] = str(i) not in idx["picks"]
        segs.append(seg)
    vd = video_dir(project)
    finals = {name: _file_info(os.path.join(vd, f"{name}.mp4")) for name in ("FINAL", "FINAL_FINISHED", "FINAL_MANUAL")}
    stitch = read_json(os.path.join(chain_dir(project), "review_stitch.json"), {}) or {}
    # 2.2.8: no FOLLOW CHECK verdicts any more (an older project's follow.json is ignored)
    jobs = job_states(project)
    try:
        from .h3rd_chain import _missing_segments, _queued_for
        missing = _missing_segments(project, count) if count else []
        busy = bool(_queued_for(project))
    except Exception:
        missing, busy = [], False
    for name in ("FINAL_MOTION", "FINAL_FACE"):   # 2.3: the whole video after each finish pass
        finals[name] = _file_info(os.path.join(vd, f"{name}.mp4"))
    final_renders = final_renders_state(project, count, raw, missing, finals)
    # 2.4.9 HIGHEST QUALITY: the master files of FINAL_MANUAL / FINAL_FINISHED (the panel's foot), with the segments whose
    # version in that final has no master file
    masters = {}
    try:
        picked = {}
        for s in segs:
            _stage, t, _note = resolve_pick(s, s["pick"])
            picked[s["index"]] = _abs(t["file"]) if t else raw.get(s["index"])
        masters["FINAL_MANUAL"] = _final_master(project, "FINAL_MANUAL", picked)
        from .h3rd_stitch import finished_segment_files
        fin = finished_segment_files(project)
        best = {}
        for i in range(n):
            use_fin = i in fin and (i not in raw or os.path.getmtime(fin[i]) >= os.path.getmtime(raw[i]))
            best[i] = fin[i] if use_fin else raw.get(i)
        masters["FINAL_FINISHED"] = _final_master(project, "FINAL_FINISHED", best)
    except Exception:
        pass
    return {"ok": True, "final_renders": final_renders, "masters": masters,
            "project": project, "view": kind, "planned": count, "segments": segs, "finals": finals,
            "render_status": _gate_status(project, "render"), "finish_status": _gate_status(project, "finish"),
            "stitch": stitch, "jobs": jobs if kind == "manual" else [],
            # 2.3: segments still to render (▶ RENDER buttons), a run of this project in the queue, the render runs' states
            "missing": missing, "busy": busy, "render_jobs": [j for j in jobs if j.get("pass") == "render"],
            "upscale_takes": any(s["stages"]["upscale"]["takes"] for s in segs), "time": time.time()}


def final_renders_state(project, count, raw, missing, finals):
    """2.3.4: the FINAL RENDERS tab — the whole video of the base render, after motion refine and after face refine:
    how many segments are there, whether the file holds the newest of every segment, and its STITCH job."""
    out = {}
    have = [i for i in range(count) if i in raw]
    complete = count > 0 and len(have) == count and not missing
    fpath = os.path.join(video_dir(project), "FINAL.mp4")
    up = False
    if complete and os.path.isfile(fpath):
        try:
            up = os.path.getmtime(fpath) + 1.0 >= max(os.path.getmtime(raw[i]) for i in range(count))
        except Exception:
            up = False
    out["render"] = {"name": "FINAL", "count": count, "have": len(have), "missing": [i for i in range(count) if i not in raw],
                     "complete": complete, "up_to_date": up, "file": finals.get("FINAL"),
                     "master": _final_master(project, "FINAL", {i: raw[i] for i in have}),     # 2.4.9
                     "job": read_json(os.path.join(chain_dir(project), "final_stitch_render.json"), {}) or {}}
    for p in ("motion", "face"):
        try:
            st = pass_video_state(project, p, count)
        except Exception:
            st = {"name": PASS_VIDEO[p], "have": 0, "missing": list(range(count)), "up_to_date": False}
        best = st.get("best") or {}
        out[p] = {"name": st["name"], "count": count, "have": st["have"], "missing": st["missing"],
                  "complete": count > 0 and not st["missing"], "up_to_date": bool(st["up_to_date"]), "file": finals.get(st["name"]),
                  "takes": [[i, best[i][2], best[i][3]] for i in sorted(best)],
                  "master": _final_master(project, st["name"], {i: best[i][1] for i in best}),     # 2.4.9
                  "job": read_json(os.path.join(chain_dir(project), f"final_stitch_{p}.json"), {}) or {}}
    return out


def start_final_stitch(project, which, master=None):
    """2.3.4: ⧉ STITCH in the FINAL RENDERS tab: FINAL.mp4 from every segment's current render, FINAL_MOTION.mp4 /
    FINAL_FACE.mp4 from every segment's newest take of the pass. Runs in the background; the tab shows the result.
    master (2.4.9): SEGMENT REVIEW's switch highest_quality as it is on screen (None = as in the project's last run)."""
    from .h3rd_chain import _do_stitch, _stitch_lock
    project = sanitize_project(project)
    if which not in ("render", "motion", "face"):
        return {"ok": False, "message": f"unknown video '{which}'"}
    count, _ = segment_count(project)
    raw = raw_segment_files(project)
    if which == "render":
        miss = [i for i in range(count) if i not in raw]
        if count <= 0 or miss:
            return {"ok": False, "message": f"FINAL.mp4 needs every segment rendered — still to render: segment(s) {_ranges_text(miss) if miss else 'all'}"}
        gate = read_json(os.path.join(chain_dir(project), "gate_render.json"), {}) or {}
        if not gate:
            return {"ok": False, "message": "no render of this project has finished yet (no render gate state)"}
    else:
        st = pass_video_state(project, which, count)
        if count <= 0 or st["missing"]:
            return {"ok": False, "message": f"{st['name']}.mp4 needs a {LABEL[which]} take of every segment — still to do: segment(s) {_ranges_text(st['missing'])}"}
    if master is None:      # 2.4.9: no word from the panel -> as in the project's last run
        master = (read_json(os.path.join(chain_dir(project), "gate_render.json"), {}) or {}).get("master")
    want = bool(master)
    lock = _stitch_lock(project)
    if not lock.acquire(blocking=False):
        return {"ok": False, "message": "a stitch of this project is already running — the video appears here when it is done"}
    name = "FINAL" if which == "render" else PASS_VIDEO[which]
    path = os.path.join(chain_dir(project), f"final_stitch_{which}.json")
    write_json(path, {"state": "running", "time": time.time(), "message": f"stitching {name}.mp4 …"})

    def work():
        try:
            if which == "render":
                out, _rep = _do_stitch({**gate, "project": project, "job": "render", "master": want})
                msg = f"{os.path.basename(out)} is written from every segment's current render" + _master_note(_rep)
            else:
                _done, msg = stitch_pass_video(project, which, count, locked=True, master=want)
            write_json(path, {"state": "done", "time": time.time(), "message": msg})
        except Exception as e:
            write_json(path, {"state": "error", "time": time.time(), "message": f"stitching failed: {type(e).__name__}: {e}"})
        finally:
            lock.release()

    threading.Thread(target=work, name=f"h3rd-final-stitch-{project}-{which}", daemon=True).start()
    return {"ok": True, "message": f"Stitching {name}.mp4 …"}


# ----------------------------------------------------------------------------------------------
# manual runs: prompt editing, queueing, job status
# ----------------------------------------------------------------------------------------------
def _node_id(prompt, class_type):
    ids = [k for k, v in prompt.items() if isinstance(v, dict) and v.get("class_type") == class_type]
    if len(ids) != 1:
        raise ValueError(f"the workflow must contain exactly one {class_type} (found {len(ids)})")
    return ids[0]


def _literal(prompt, nid, name, value):
    cur = prompt[nid]["inputs"].get(name)
    if isinstance(cur, list):
        raise ValueError(f"{prompt[nid]['class_type']}.{name} is wired to another node — unwire it")
    prompt[nid]["inputs"][name] = value


def build_manual_prompt(prompt, segment, stage, source_spec, reroll):
    """The workflow on screen as a FINISH job for one segment and one pass."""
    from .h3rd_chain import clean_prompt
    p = clean_prompt(prompt)
    fc, pl = _node_id(p, FINISH), _node_id(p, PLANNER)
    p[fc]["inputs"].pop("upscale_1_25x", None)   # 2.2.9: the switch is `upscale` now
    for name, value in (("finish", True), ("segments", str(int(segment))), ("motion_refine", stage == "motion"),
                        ("upscale", stage == "upscale"), ("face_refine", stage == "face"), ("cursor", 0)):
        _literal(p, fc, name, value)
    p[fc]["inputs"]["review_job"] = REVIEW_JOB
    p[fc]["inputs"]["review_source"] = source_spec
    _literal(p, pl, "reroll", int(reroll))
    _literal(p, pl, "enable", True)
    return p


def prompt_project(prompt):
    try:
        v = prompt[_node_id(prompt, PLANNER)]["inputs"].get("project")
        return sanitize_project(v) if isinstance(v, str) else None
    except Exception:
        return None


def manual_job_of(prompt):
    """(project, segment, stage) of a queued manual review prompt, else None."""
    if not isinstance(prompt, dict):
        return None
    fc = [v for v in prompt.values() if isinstance(v, dict) and v.get("class_type") == FINISH]
    if len(fc) != 1:
        return None
    inp = fc[0].get("inputs") or {}
    if inp.get("review_job") != REVIEW_JOB or inp.get("finish") is not True:
        return None
    stage = next((s for s, w in (("motion", "motion_refine"), ("upscale", "upscale"), ("upscale", "upscale_1_25x"), ("face", "face_refine"))
                  if inp.get(w) is True), None)
    try:
        seg = int(str(inp.get("segments", "")).strip())
    except Exception:
        seg = None
    return prompt_project(prompt), seg, stage


def _server():
    try:
        from server import PromptServer
        return PromptServer.instance
    except Exception:
        return None


def _queue_items():
    ps = _server()
    q = getattr(ps, "prompt_queue", None) if ps else None
    if q is None:
        return [], []
    try:
        running, pending = q.get_current_queue_volatile()
    except Exception:
        try:
            running, pending = q.get_current_queue()
        except Exception:
            return [], []
    return running or [], pending or []


def _history(prompt_id):
    ps = _server()
    q = getattr(ps, "prompt_queue", None) if ps else None
    if q is None:
        return None
    try:
        return (q.get_history(prompt_id=prompt_id) or {}).get(prompt_id)
    except Exception:
        return None


def job_states(project):
    jobs = read_json(jobs_path(project), []) or []
    running, pending = _queue_items()
    run_ids = {it[1] for it in running if len(it) > 2}
    pend_ids = {it[1] for it in pending if len(it) > 2}
    out = []
    for j in jobs[-30:]:
        pid = j.get("prompt_id")
        state, msg = "done", ""
        if pid in run_ids:
            state = "running"
        elif pid in pend_ids:
            state = "queued"
        else:
            h = _history(pid)
            if h is None:
                state = "gone" if time.time() - j.get("time", 0) > 30 else "queued"
            else:
                st = h.get("status") or {}
                if st.get("status_str") == "error":
                    state = "error"
                    for m in st.get("messages") or []:
                        if isinstance(m, (list, tuple)) and len(m) > 1 and m[0] == "execution_error":
                            d = m[1] or {}
                            msg = f"{d.get('node_type', '')}: {d.get('exception_message', '')}".strip(": ")
                elif st.get("status_str") == "success" or st.get("completed"):
                    state = "done"
                elif any(isinstance(m, (list, tuple)) and m and m[0] == "execution_interrupted" for m in st.get("messages") or []):
                    state = "cancelled"
        out.append({**j, "state": state, "message": msg[:600]})
    return out


def _log_job(project, job):
    with _lock(project):
        jobs = read_json(jobs_path(project), []) or []
        jobs.append(job)
        write_json(jobs_path(project), jobs[-60:])


def check_manual_request(project, segment, stage, source):
    """(source_spec, reroll, None) or (None, None, message) — what a RUN click needs before it is queued."""
    if stage not in PASSES:
        return None, None, f"unknown pass '{stage}'"
    src_stage, _ = parse_source(source)
    if src_stage not in SOURCES_FOR[stage]:
        return None, None, f"{LABEL[stage]} cannot start from {LABEL.get(src_stage, src_stage)}"
    seg = int(segment)
    rname, rmtime = _render_ref(project, seg)
    if rname is None or not glob.glob(os.path.join(glob.escape(chain_dir(project)), f"*_{seg + 1:05d}.safetensors")):
        return None, None, f"segment {seg} of project '{project}' is not rendered yet"
    idx = load_index(project, "manual")
    spec = "original"
    if src_stage != "original":
        t = _take(idx, seg, src_stage)
        if not t:
            return None, None, f"segment {seg} has no {LABEL[src_stage]} result yet — run that first"
        if is_outdated(t, rname, rmtime):
            return None, None, f"the {LABEL[src_stage]} take {t['take']} of segment {seg} was made from an older render — run {LABEL[src_stage]} again"
        if not t.get("frames_file") or not os.path.isfile(_abs(t["frames_file"])):
            return None, None, f"the {LABEL[src_stage]} take {t['take']} of segment {seg} has no saved frames to start from — run {LABEL[src_stage]} again"
        spec = f"{src_stage}:{t['take']}"
    rec = idx["segments"].get(str(seg), {}).get(stage) or {}
    reroll = max([t.get("take", 0) for t in rec.get("takes") or []], default=0)  # take K+1 -> a new seed
    for j in job_states(project):
        if j.get("segment") == seg and j.get("pass") == stage and j["state"] in ("queued", "running"):
            return None, None, f"segment {seg} · {LABEL[stage]} is already {j['state']}"
    return spec, reroll, None


async def run_manual(body):
    from .h3rd_chain import queue_prompt_async
    prompt = body.get("prompt")
    if not isinstance(prompt, dict) or not prompt:
        return {"ok": False, "message": "no workflow received — reload the page and try again"}
    project = prompt_project(prompt)
    if not project:
        return {"ok": False, "message": "the workflow has no SEGMENT PLANNER with a project name"}
    want = sanitize_project(body.get("project") or project)
    if want != project:
        return {"ok": False, "message": f"the planner's project is now '{project}', the review shows '{want}' — press ↻ and try again"}
    try:
        seg, stage, source = int(body.get("segment")), str(body.get("pass")), str(body.get("source") or "original")
    except Exception:
        return {"ok": False, "message": "bad request"}
    spec, reroll, err = check_manual_request(project, seg, stage, source)
    if err:
        return {"ok": False, "message": err}
    try:
        p = build_manual_prompt(prompt, seg, stage, spec, reroll)
    except ValueError as e:
        return {"ok": False, "message": str(e)}
    wf = body.get("workflow")
    try:
        pid = await queue_prompt_async(p, {"workflow": wf} if wf else None, body.get("client_id"))
    except Exception as e:
        return {"ok": False, "message": f"ComfyUI did not accept the run: {e}"}
    _log_job(project, {"prompt_id": pid, "segment": seg, "pass": stage, "source": spec, "time": time.time()})
    src = "the original render" if spec == "original" else f"{LABEL[parse_source(spec)[0]]} take {parse_source(spec)[1]}"
    return {"ok": True, "prompt_id": pid, "message": f"Queued: segment {seg} · {LABEL[stage]} from {src} (take {reroll + 1})."}


def set_pick(project, view, segment, version, take=None, file=None):
    kind = view_kind(view)
    project = sanitize_project(project)
    if version not in ["original"] + PASSES:
        return {"ok": False, "message": f"unknown version '{version}'"}
    with _lock(project):
        idx = load_index(project, kind)
        if version == "original":
            # 2.2.4: take = an older render of the segment (None = the newest render)
            idx["picks"][str(int(segment))] = ({"version": "original", "take": int(take), "file": file} if take and file
                                               else {"version": "original", "take": None})
        else:
            idx["picks"][str(int(segment))] = {"version": version, "take": int(take) if take else None}
        write_json(index_path(project, kind), idx)
    what = (f"render take {take}" if version == "original" and take and file else LABEL[version] + (f" take {take}" if take and version != "original" else ""))
    return {"ok": True, "message": f"segment {int(segment)}: {what} goes into FINAL_MANUAL"}


# ----------------------------------------------------------------------------------------------
# 2.2.4: ▶ RE-RENDER one segment (or from it to the end) from the SEGMENT REVIEW node
# ----------------------------------------------------------------------------------------------
REROLL_BASE = 100  # re-render seeds never meet the gate's own RE-ROLL / automatic re-roll seeds (reroll 0-99)
RERENDER_MODES = ("single", "to_end")


def rerender_path(project):
    return os.path.join(chain_dir(project), "rerender.json")


def check_rerender_request(project, segment, mode):
    """(reroll, None) or (None, message)."""
    from .h3rd_chain import _queued_for
    if mode not in RERENDER_MODES:
        return None, f"unknown re-render mode '{mode}'"
    seg = int(segment)
    count, _ = segment_count(project)
    if seg < 0 or (count and seg >= count):
        return None, f"segment {seg} is not part of project '{project}'"
    if not raw_segment_files(project).get(seg):
        return None, f"segment {seg} of project '{project}' is not rendered yet — the chain renders it"
    if (seg >= 1 and not starts_shot(project, seg)          # 2.4.0 CUT SCENES: a new shot continues nothing
            and not glob.glob(os.path.join(glob.escape(chain_dir(project)), f"*_{seg:05d}.safetensors"))):
        return None, f"segment {seg - 1} has no saved latent — segment {seg} cannot continue from it"
    busy = _queued_for(project)
    if busy:
        return None, f"project '{project}' has a run rendering or queued — wait until it is done"
    used = (read_json(rerender_path(project), {}) or {}).get(str(seg)) or []
    return REROLL_BASE + len(used), None


def build_rerender_prompt(prompt, segment, mode, reroll):
    """The workflow on screen as a render run of one segment (mode single) or from it to the end (to_end)."""
    from .h3rd_chain import GATE_MODES, clean_prompt
    p = clean_prompt(prompt)
    fc, pl = _node_id(p, FINISH), _node_id(p, PLANNER)
    _literal(p, fc, "finish", False)
    p[fc]["inputs"]["review_job"] = "rerender"
    p[fc]["inputs"]["review_source"] = mode
    _literal(p, pl, "segment_index", int(segment))
    _literal(p, pl, "reroll", int(reroll))
    _literal(p, pl, "enable", True)
    gates = [k for k, v in p.items() if isinstance(v, dict) and v.get("class_type") == "H3RDReviewGate"
             and str((v.get("inputs") or {}).get("job", "render")) == "render"]
    if mode == "single":
        for g in gates:  # one segment, no waiting: the gate stitches FINAL.mp4 again right after it
            if not isinstance(p[g]["inputs"].get("mode"), list):
                p[g]["inputs"]["mode"] = GATE_MODES[0]
    return p


async def run_rerender(body):
    from .h3rd_chain import queue_prompt_async
    prompt = body.get("prompt")
    if not isinstance(prompt, dict) or not prompt:
        return {"ok": False, "message": "no workflow received — reload the page and try again"}
    project = prompt_project(prompt)
    if not project:
        return {"ok": False, "message": "the workflow has no SEGMENT PLANNER with a project name"}
    want = sanitize_project(body.get("project") or project)
    if want != project:
        return {"ok": False, "message": f"the planner's project is now '{project}', the review shows '{want}' — press ↻ and try again"}
    try:
        seg, mode = int(body.get("segment")), str(body.get("mode") or "single")
    except Exception:
        return {"ok": False, "message": "bad request"}
    reroll, err = check_rerender_request(project, seg, mode)
    if err:
        return {"ok": False, "message": err}
    try:
        p = build_rerender_prompt(prompt, seg, mode, reroll)
    except ValueError as e:
        return {"ok": False, "message": str(e)}
    wf = body.get("workflow")
    try:
        pid = await queue_prompt_async(p, {"workflow": wf} if wf else None, body.get("client_id"))
    except Exception as e:
        return {"ok": False, "message": f"ComfyUI did not accept the run: {e}"}
    with _lock(project):
        st = read_json(rerender_path(project), {}) or {}
        st.setdefault(str(seg), []).append({"reroll": reroll, "mode": mode, "prompt_id": pid, "time": time.time()})
        write_json(rerender_path(project), st)
    _log_job(project, {"prompt_id": pid, "segment": seg, "pass": "render", "source": mode, "reroll": reroll, "time": time.time()})
    if mode == "single":
        msg = (f"Queued: segment {seg} renders again with a new seed, from segment {seg - 1}'s motion context"
               if seg >= 1 else f"Queued: segment {seg} renders again with a new seed")
        msg += " — its end is pinned to the current version, so the next join stays seamless. FINAL.mp4 is stitched again after it."
    else:
        msg = f"Queued: segment {seg} and every segment after it render again (new seeds); FINAL.mp4 is stitched at the end."
    return {"ok": True, "prompt_id": pid, "message": msg}


# ----------------------------------------------------------------------------------------------
# 2.3: ▶ RENDER a segment that is not rendered yet, or ▶ RENDER ALL REMAINING (after a crash or a STOP)
# ----------------------------------------------------------------------------------------------
RENDER_MODES = ("one", "rest")


def missing_segments(project):
    """Planned segments that have no video file or no chain latent yet (2.3)."""
    from .h3rd_chain import _missing_segments
    count, _ = segment_count(project)
    return _missing_segments(project, count) if count else []


def check_render_request(project, segment, mode):
    """([(segment, 'single' | 'chain'), …], None) or (None, message)."""
    from .h3rd_chain import _queued_for
    from .h3rd_core import segment_rendered
    if mode not in RENDER_MODES:
        return None, f"unknown render mode '{mode}'"
    count, _ = segment_count(project)
    if not count:
        return None, f"project '{project}' has no plan yet — press Run once (it plans the segments and renders them)"
    missing = missing_segments(project)
    if not missing:
        return None, f"every segment of project '{project}' is rendered — nothing left to render (⟲ RE-RENDER renders one again)"
    if _queued_for(project):
        return None, f"project '{project}' has a run rendering or queued — wait until it is done"
    if mode == "one":
        seg = int(segment)
        if seg < 0 or seg >= count:
            return None, f"segment {seg} is not part of project '{project}'"
        if seg not in missing:
            return None, f"segment {seg} is rendered already — ⟲ RE-RENDER renders it again"
        if seg >= 1 and not segment_rendered(project, seg - 1):
            return None, (f"segment {seg} continues from segment {seg - 1}, which is not rendered yet — render segment {seg - 1} "
                          f"first, or press ▶ RENDER ALL REMAINING")
        return [(seg, "single")], None
    first = missing[0]
    if missing == list(range(first, count)):
        return [(first, "chain")], None                  # the usual case: the chain stopped at `first`
    return [(i, "single") for i in missing], None        # gaps (a file was deleted): each missing one on its own


def build_render_prompt(prompt, segment, kind):
    """The workflow on screen as a render run: one segment ('single': the gate stops after it, no partial FINAL.mp4)
    or the chain from `segment` to the end ('chain': exactly what Run would have done next)."""
    from .h3rd_chain import GATE_MODES, clean_prompt
    p = clean_prompt(prompt)
    fc, pl = _node_id(p, FINISH), _node_id(p, PLANNER)
    _literal(p, fc, "finish", False)
    if kind == "single":
        p[fc]["inputs"]["review_job"] = "rerender"
        p[fc]["inputs"]["review_source"] = "single"
        for g in [k for k, v in p.items() if isinstance(v, dict) and v.get("class_type") == "H3RDReviewGate"
                  and str((v.get("inputs") or {}).get("job", "render")) == "render"]:
            if not isinstance(p[g]["inputs"].get("mode"), list):
                p[g]["inputs"]["mode"] = GATE_MODES[0]
    else:
        for name in ("review_job", "review_source"):
            if not isinstance(p[fc]["inputs"].get(name), list):
                p[fc]["inputs"].pop(name, None)
    _literal(p, pl, "segment_index", int(segment))
    _literal(p, pl, "reroll", 0)            # the segment's own first seed, as Run gives it
    _literal(p, pl, "enable", True)
    return p


async def run_render(body):
    from .h3rd_chain import queue_prompt_async
    prompt = body.get("prompt")
    if not isinstance(prompt, dict) or not prompt:
        return {"ok": False, "message": "no workflow received — reload the page and try again"}
    project = prompt_project(prompt)
    if not project:
        return {"ok": False, "message": "the workflow has no SEGMENT PLANNER with a project name"}
    want = sanitize_project(body.get("project") or project)
    if want != project:
        return {"ok": False, "message": f"the planner's project is now '{project}', the review shows '{want}' — press ↻ and try again"}
    mode = str(body.get("mode") or "one")
    try:
        seg = int(body.get("segment", -1))
    except Exception:
        return {"ok": False, "message": "bad request"}
    todo, err = check_render_request(project, seg, mode)
    if err:
        return {"ok": False, "message": err}
    try:
        prompts = [(i, kind, build_render_prompt(prompt, i, kind)) for i, kind in todo]
    except ValueError as e:
        return {"ok": False, "message": str(e)}
    wf = body.get("workflow")
    ids = []
    for i, kind, p in prompts:
        try:
            pid = await queue_prompt_async(p, {"workflow": wf} if wf else None, body.get("client_id"))
        except Exception as e:
            if not ids:
                return {"ok": False, "message": f"ComfyUI did not accept the run: {e}"}
            break
        ids.append(pid)
        _log_job(project, {"prompt_id": pid, "segment": i, "pass": "render", "source": "first" if kind == "single" else "chain",
                           "reroll": 0, "time": time.time()})
    count, _ = segment_count(project)
    first, kind = todo[0][0], todo[0][1]
    if mode == "one":
        msg = (f"Queued: segment {first} renders" + (f", continuing from segment {first - 1}'s last frames" if first else "")
               + ". FINAL.mp4 is stitched once every segment is there.")
    elif kind == "chain":
        msg = (f"Queued: segments {first}–{count - 1} render one after another, as Run would have continued; FINAL.mp4 is "
               f"stitched after the last one." if first < count - 1 else
               f"Queued: segment {first}, the last one; FINAL.mp4 is stitched after it.")
    else:
        msg = f"Queued: segment{'s' if len(ids) > 1 else ''} {', '.join(str(i) for i, _, _ in prompts[:len(ids)])}, one after another."
    return {"ok": True, "prompt_ids": ids, "message": msg}


def set_current(project, view, segment, stage, take):
    kind = view_kind(view)
    project = sanitize_project(project)
    with _lock(project):
        idx = load_index(project, kind)
        rec = idx["segments"].get(str(int(segment)), {}).get(stage)
        if not rec or not any(t.get("take") == int(take) for t in rec.get("takes") or []):
            return {"ok": False, "message": "no such take"}
        rec["current"] = int(take)
        write_json(index_path(project, kind), idx)
    return {"ok": True, "message": f"segment {int(segment)} · {LABEL[stage]}: showing take {int(take)}"}


def picked_files(project, view="manual"):
    """{segment: path} of the picked passes (originals are left to the stitcher) + report lines + {segment: join head}
    (2.2.9: a picked upscale take made from the original render, after another one: its join is blended; 2.3.3: every
    picked take that kept its join head, whatever comes before it)."""
    state = build_state(project, view)
    files, notes, picks = {}, [], {}
    for seg in state["segments"]:
        stage, t, note = resolve_pick(seg, seg["pick"])
        if note:
            notes.append(f"seg_{seg['index']:02d}: {note}")
        if t:
            files[seg["index"]] = _abs(t["file"])
        picks[seg["index"]] = (stage, t)
    heads = {}
    for i, (stage, t) in picks.items():
        if i <= 0 or not t or not t.get("join_head"):
            continue
        hp = _abs(t["join_head"])
        if hp and os.path.isfile(hp):
            heads[i] = hp
    return files, notes, heads


def start_stitch(project, view="manual", master=None):
    """⧉ STITCH FINAL_MANUAL.mp4. master (2.4.9): SEGMENT REVIEW's switch highest_quality as it is on screen (None = as in
    the project's last run)."""
    from .h3rd_chain import _stitch_lock
    project = sanitize_project(project)
    lock = _stitch_lock(project)
    if not lock.acquire(blocking=False):
        return {"ok": False, "message": "a stitch of this project is already running — the video appears here when it is done"}
    path = os.path.join(chain_dir(project), "review_stitch.json")
    gate = read_json(os.path.join(chain_dir(project), "gate_render.json"), {}) or {}
    want = bool(gate.get("master")) if master is None else bool(master)
    write_json(path, {"state": "running", "time": time.time(), "message": "stitching FINAL_MANUAL.mp4 …"})

    def work():
        try:
            files, notes, heads = picked_files(project, view)
            out, rep = stitch_project(project, which=WHICH[1], output_name="FINAL_MANUAL", audio_mode=AUDIO_MODES[0],
                                      source_video=gate.get("source_video"), source_start_seconds=gate.get("source_start_seconds", 0.0),
                                      overrides=files, join_heads=heads, master=want)
            msg = f"{os.path.basename(out)} is written" + (" · " + " · ".join(notes) if notes else "") + _master_note(rep)
            write_json(path, {"state": "done", "time": time.time(), "message": msg, "report": "\n".join(notes + [rep])})
        except Exception as e:
            write_json(path, {"state": "error", "time": time.time(), "message": f"stitching failed: {e}"})
        finally:
            lock.release()

    threading.Thread(target=work, name=f"h3rd-review-stitch-{project}", daemon=True).start()
    return {"ok": True, "message": "Stitching FINAL_MANUAL.mp4 from your picks …"}


# ----------------------------------------------------------------------------------------------
# routes
# ----------------------------------------------------------------------------------------------
def register_review_routes():
    if getattr(register_review_routes, "_done", False):
        return
    ps = _server()
    if ps is None:
        return
    from aiohttp import web
    from .h3rd_chain import _cross_site

    def guard(request):
        return web.json_response({"ok": False, "message": "cross-site request blocked"}, status=403) if _cross_site(request) else None

    @ps.routes.get("/h3rd/review/state")
    async def _state(request):
        q = request.rel_url.query
        try:
            return web.json_response(build_state(q.get("project", ""), q.get("view", "manual")))
        except Exception as e:
            return web.json_response({"ok": False, "message": f"{type(e).__name__}: {e}"})

    async def _post(request, fn):
        bad = guard(request)
        if bad is not None:
            return bad
        try:
            body = await request.json()
        except Exception:
            body = {}
        try:
            res = fn(body)
            if hasattr(res, "__await__"):
                res = await res
        except Exception as e:
            res = {"ok": False, "message": f"{type(e).__name__}: {e}"}
        return web.json_response(res)

    @ps.routes.post("/h3rd/review/run")
    async def _run(request):
        return await _post(request, run_manual)

    @ps.routes.post("/h3rd/review/pick")
    async def _pick(request):
        return await _post(request, lambda b: set_pick(b.get("project", ""), b.get("view", "manual"), b.get("segment", 0),
                                                       b.get("version", "original"), b.get("take"), b.get("file")))

    @ps.routes.post("/h3rd/review/rerender")
    async def _rerender(request):
        return await _post(request, run_rerender)

    @ps.routes.post("/h3rd/review/render")
    async def _render(request):
        return await _post(request, run_render)

    @ps.routes.post("/h3rd/review/current")
    async def _current(request):
        return await _post(request, lambda b: set_current(b.get("project", ""), b.get("view", "manual"), b.get("segment", 0),
                                                          b.get("pass", ""), b.get("take", 0)))

    @ps.routes.post("/h3rd/review/stitch")
    async def _stitch(request):
        return await _post(request, lambda b: start_stitch(b.get("project", ""), b.get("view", "manual"), b.get("master")))

    @ps.routes.post("/h3rd/review/stitch_final")
    async def _stitch_final(request):
        return await _post(request, lambda b: start_final_stitch(b.get("project", ""), b.get("which", ""), b.get("master")))

    register_review_routes._done = True


NODE_CLASS_MAPPINGS = {
    "H3RDSavePass": H3RDSavePass,
    "H3RDPassVideo": H3RDPassVideo,
    "H3RDLoadPassFrames": H3RDLoadPassFrames,
    "H3RDSegmentReview": H3RDSegmentReview,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RDSavePass": "H3RD Save Pass (for Segment Review)",
    "H3RDPassVideo": "H3RD Pass Video (the whole video after this pass)",
    "H3RDLoadPassFrames": "H3RD Load Pass Frames (original or a saved take)",
    "H3RDSegmentReview": "H3RD Segment Review (a tab per segment)",
}
