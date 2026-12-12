"""Stitching: joins the segment files of a project and puts the original soundtrack on top.

Used three ways: by the REVIEW GATE when the last segment is approved (FINAL.mp4), by the FINISH
gate when the last listed segment is finished (FINAL_FINISHED.mp4, newest version of every
segment), and by the CHAIN STITCH node in the separate STITCH workflow.
"""
import glob
import math
import os
import re
import struct
import subprocess
import tempfile
import shutil

import torch

from .h3rd_common import FPS, chain_dir, ffmpeg_exe, gpath, read_json, rel_to_output, run_ffmpeg, sanitize_project, video_dir, starts_shot
from .h3rd_sound import is_h3_soundtrack, segments_sound_wav

try:
    import av
except Exception:  # pragma: no cover
    av = None

WHICH = ["best: newest finished version of each segment", "raw renders only"]
# 2.2.2: every re-encode writes BT.709 (tv range) with the same colour tags ComfyUI's Save Video gives the segments.
# Before, RGB frames were piped in untagged with ffmpeg's BT.601 default: a player that reads HD as BT.709 showed the
# re-encoded FINAL a little warmer (blue about -2 levels, red +0.7) than the segments.
BT709_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-color_range", "tv"]
RGB_TO_BT709 = ["-vf", "scale=out_color_matrix=bt709:out_range=tv"]
AUDIO_MODES = ["source video audio (auto)", "mux complete_audio", "keep segment audio"]


def _seg_index(path):
    m = re.match(r"seg_(\d+)_", os.path.basename(path))
    return int(m.group(1)) if m else None


def _newest(paths):
    return max(paths, key=os.path.getmtime) if paths else None


def raw_segment_files(project):
    vdir = video_dir(project)
    found = {}
    for p in glob.glob(gpath(vdir, "seg_*_*.mp4")):
        i = _seg_index(p)
        if i is not None:
            found.setdefault(i, []).append(p)
    return {i: _newest(v) for i, v in found.items()}


def finished_segment_files(project):
    vdir = os.path.join(video_dir(project), "finish")
    found = {}
    for p in glob.glob(gpath(vdir, "seg_*_*.mp4")):
        i = _seg_index(p)
        if i is not None:
            found.setdefault(i, []).append(p)
    return {i: _newest(v) for i, v in found.items()}


def segment_count(project):
    plan = read_json(os.path.join(chain_dir(project), "plan.json"))
    if plan and plan.get("segments"):
        return len(plan["segments"]), {s["index"]: s["deliver"] for s in plan["segments"]}
    raw = raw_segment_files(project)
    return (max(raw) + 1 if raw else 0), {}


def probe_file(path):
    """(frames, width, height) of the first video stream."""
    if av is not None:
        try:
            with av.open(path) as c:
                vs = c.streams.video[0]
                w, h = vs.codec_context.width, vs.codec_context.height
                n = vs.frames
                if not n:
                    n = sum(1 for p in c.demux(vs) if p.pts is not None)
                return int(n), int(w), int(h)
        except Exception:
            pass
    ff = ffmpeg_exe()
    r = run_ffmpeg([ff, "-nostats", "-i", path, "-map", "0:v:0", "-f", "null", "-"])
    m = re.findall(r"frame=\s*(\d+)", r.stderr_text)
    size = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", r.stderr_text)
    return (int(m[-1]) if m else -1), (int(size.group(1)) if size else 0), (int(size.group(2)) if size else 0)


def source_audio_offset(source_video):
    """(seconds from the file's start to its first video frame, index of the audio stream to mux or None).

    ffmpeg's input -ss counts from the file's start time, so the container start (non-zero in .ts / .mpg)
    is subtracted. The audio stream is the one H3RD Source Video decodes (the last decodable one)."""
    if av is None or not source_video or not os.path.isfile(source_video):
        return None, None
    try:
        from .h3rd_source import _last_decodable_audio
        with av.open(source_video) as c:
            v0 = 0.0  # a soundtrack file (the AUDIO 1 voiceover WAV, 2.1) has no video: it starts at the timeline's 0
            if c.streams.video:
                vs = c.streams.video[0]
                v0 = float(vs.start_time * vs.time_base) if vs.start_time is not None else 0.0
                v0 -= float(c.start_time or 0) / 1_000_000.0
            a = _last_decodable_audio(c)
            return max(v0, 0.0), (a.index if a is not None else None)
    except Exception:
        return None, None


def _write_wav(audio, path):
    wf = audio["waveform"]
    if wf.dim() == 3:
        wf = wf[0]
    wf = wf.detach().cpu().float().clamp(-1, 1)
    C, S = wf.shape
    sr = int(audio["sample_rate"])
    pcm = (wf.t().contiguous() * 32767.0).round().to(torch.int16).numpy().tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(pcm)))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, C, sr, sr * C * 2, C * 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", len(pcm)))
        f.write(pcm)
    return S / sr


def _run(cmd, what):
    r = run_ffmpeg(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg {what} failed: " + r.stderr_text[-900:])
    return r


def _encode_fade_joins(files, target, crossfade_frames, out_path, ff, cut_joins=()):
    """Re-encode every segment at `target` size. At each join the first N frames of the next segment fade in
    from the previous segment's last frame. No frame is dropped, so the original soundtrack stays in sync
    (an ffmpeg xfade overlaps the segments and makes the video N frames shorter per join)."""
    from PIL import Image
    import numpy as np
    W, H = target[0] // 2 * 2, target[1] // 2 * 2
    N = max(int(crossfade_frames), 0)
    proc = _open_encoder(ff, W, H, out_path)
    prev_last, written = None, 0
    try:
        for si, p in enumerate(files):
            if si in cut_joins:     # 2.4.0 CUT SCENES: a new shot — no fade, the cut stays a cut
                prev_last = None
            last = None
            with av.open(p) as c:
                for i, frame in enumerate(c.decode(c.streams.video[0])):
                    img = frame.to_ndarray(format="rgb24")
                    if img.shape[1] != W or img.shape[0] != H:
                        img = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
                    if prev_last is not None and i < N:
                        w = (i + 1) / float(N + 1)
                        img = (prev_last.astype(np.float32) * (1.0 - w) + img.astype(np.float32) * w).round().astype(np.uint8)
                    proc.stdin.write(np.ascontiguousarray(img).tobytes())
                    written += 1
                    last = img
            if last is not None:
                prev_last = last
        proc.stdin.close()
    except BrokenPipeError:
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait()
        raise RuntimeError("ffmpeg encode failed: " + err[-900:])
    except Exception:
        proc.kill()
        raise
    err = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed: " + err[-900:])
    return written


def _iter_frames(files, target, join_repair=False, fade=48, rep=None, cut_joins=()):
    """Every frame of every segment file in order as (segment, index in segment, uint8 RGB [H,W,3]) at `target`
    size. join_repair (2.2.1, renders before 2.2.1): at each join the tone step between the previous segment's last
    frame and this segment's first frame (the flash / darkening the old SEAM RAMP left) is fitted and undone over
    `fade` frames. Report lines go to `rep`."""
    import numpy as np
    from PIL import Image
    from .h3rd_quality import _small, clamp_tone, fit_tone, is_identity, linear_to_srgb, srgb_to_linear
    W, H = target[0] // 2 * 2, target[1] // 2 * 2
    prev_last = None
    for si, p in enumerate(files):
        last, step, d = None, None, 0
        with av.open(p) as c:
            for frame in c.decode(c.streams.video[0]):
                img = frame.to_ndarray(format="rgb24")
                if img.shape[1] != W or img.shape[0] != H:
                    img = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
                if join_repair and d == 0 and prev_last is not None and si not in cut_joins:
                    g, o = fit_tone(_small(torch.from_numpy(prev_last).float() / 255.0), _small(torch.from_numpy(img).float() / 255.0))
                    g, o = clamp_tone(g, o)
                    if is_identity(g, o):
                        if rep is not None:
                            rep.append(f"join {si - 1}->{si}: no step")
                    else:
                        step = (g, o)
                        if rep is not None:
                            rep.append(f"join {si - 1}->{si}: removed gain {['%.3f' % v for v in g]} offset {['%+.4f' % v for v in o]} over {fade} frames")
                if step is not None and d < fade:
                    t = torch.from_numpy(np.ascontiguousarray(img)).float() / 255.0
                    w = 0.5 * (1.0 + math.cos(math.pi * d / float(fade)))
                    gk = 1.0 + (torch.tensor(step[0], dtype=torch.float32) - 1.0) * w
                    ok = torch.tensor(step[1], dtype=torch.float32) * w
                    lin = (srgb_to_linear(t) - ok) / gk
                    img = (linear_to_srgb(lin) * 255.0 + 0.5).clamp(0, 255).to(torch.uint8).numpy()
                yield si, d, img
                d += 1
                last = img
        if last is not None:
            prev_last = last


def _open_encoder(ff, W, H, out_path):
    return subprocess.Popen([ff, "-y", "-loglevel", "error", "-nostats", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-an"] + RGB_TO_BT709 + ["-c:v", "libx264", "-preset", "slow", "-crf", "14",
                             "-pix_fmt", "yuv420p"] + BT709_TAGS + [out_path],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _finish_encoder(proc):
    try:
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed: " + err[-900:])


def _encode_frames(frames, target, out_path, ff, transform=None):
    """Encode (segment, index, uint8 frame) items; transform(si, d, img) -> img may change each frame."""
    import numpy as np
    W, H = target[0] // 2 * 2, target[1] // 2 * 2
    proc = _open_encoder(ff, W, H, out_path)
    written = 0
    try:
        for si, d, img in frames:
            if transform is not None:
                img = transform(si, d, img)
            proc.stdin.write(np.ascontiguousarray(img).tobytes())
            written += 1
    except BrokenPipeError:
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait()
        raise RuntimeError("ffmpeg encode failed: " + err[-900:])
    except Exception:
        proc.kill()
        raise
    _finish_encoder(proc)
    return written


def _encode_repaired(files, target, out_path, ff, fade=48, cut_joins=()):
    """2.2.1 join repair: re-encode every segment at `target` size; at each join the tone step between the previous
    segment's last frame and this segment's first frame (the flash / darkening the old SEAM RAMP left) is fitted and
    undone over `fade` frames. No frame is dropped. Returns (frames written, report lines)."""
    rep = []
    n = _encode_frames(_iter_frames(files, target, True, fade, rep, cut_joins=cut_joins), target, out_path, ff)
    return n, rep


COLOUR_LOCK = ["off", "skin + rest of the frame (renders before 2.2.2)", "skin only (background changes)"]
V3_AUTO = "auto (the project's Video 3)"


def _has_video(path):
    try:
        with av.open(path) as c:
            return len(c.streams.video) > 0
    except Exception:
        return False


def _encode_colour_locked(files, counts, target, out_path, ff, source_video, source_first, mode, join_repair=False, cut_joins=()):
    """2.2.2 COLOUR LOCK for a finished video (renders before 2.2.2): pass 1 measures every frame against the same
    frame of Video 3, pass 2 locks skin colour + brightness to segment 0 while re-encoding (h3rd_colour, the chain's
    rules: segment 0 kept as rendered, every join continues the previous segment). Returns (frames, report lines)."""
    import numpy as np
    from . import h3rd_colour as HC
    from .h3rd_source import decode_slice
    rep = []
    W, H = target[0] // 2 * 2, target[1] // 2 * 2
    ww = HC.WORK_W
    wh = int(round(H * ww / W / 2.0)) * 2
    bounds, pos = [], 0
    for n in counts:
        bounds.append((pos, pos + n))
        pos += n

    def measure_iter():
        src, cur = None, -1
        for si, d, img in _iter_frames(files, target, join_repair, rep=None, cut_joins=cut_joins):
            if si != cur:
                cur = si
                a, b = bounds[si]
                src, _ = decode_slice(source_video, int(source_first) + a, b - a, ww, wh)
            fr = torch.from_numpy(np.ascontiguousarray(img)).float() / 255.0
            yield fr, (src[min(d, src.shape[0] - 1)] if src is not None else None)

    lock_mode = HC.LOCK_MODES[1] if mode == COLOUR_LOCK[2] else HC.LOCK_MODES[0]
    tl, head = HC.lock_timeline(measure_iter(), pos, bounds, lock_mode, 1.0)
    rep.extend(head)
    if tl is None:
        n = _encode_frames(_iter_frames(files, target, join_repair, rep=rep, cut_joins=cut_joins), target, out_path, ff)
        return n, rep
    state = {"P": None, "prev_last": None, "si": -1}

    def transform(si, d, img):
        fr = torch.from_numpy(np.ascontiguousarray(img)).float() / 255.0
        if si != state["si"]:
            state["si"] = si
            state["P"] = tl.plan_for(si, state["prev_last"], fr)
        out = HC.map_frame(fr, HC.frame_params(state["P"], d))
        u8 = (out.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).numpy()
        state["prev_last"] = torch.from_numpy(u8).float() / 255.0
        return u8

    n = _encode_frames(_iter_frames(files, target, join_repair, rep=rep if join_repair else None, cut_joins=cut_joins), target, out_path, ff, transform)
    rep.extend(tl.lines)
    return n, rep


def _read_join(path, W, H):
    """The frames of a join head file (h3rd_upscale) as uint8 RGB arrays at W x H."""
    import numpy as np
    from PIL import Image
    out = []
    with av.open(path) as c:
        for fr in c.decode(c.streams.video[0]):
            img = fr.to_ndarray(format="rgb24")
            if img.shape[1] != W or img.shape[0] != H:
                img = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
            out.append(img)
    return out


def _read_tail(path, P, W, H):
    """2.3.3: the last P frames of a segment file as uint8 RGB arrays at W x H."""
    import numpy as np
    from collections import deque
    from PIL import Image
    out = deque(maxlen=max(int(P), 1))
    with av.open(path) as c:
        for fr in c.decode(c.streams.video[0]):
            img = fr.to_ndarray(format="rgb24")
            if img.shape[1] != W or img.shape[0] != H:
                img = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
            out.append(img)
    return list(out)


def _blend_joins(frames, heads, rep):
    """(segment, index, frame) items with the last P frames of segment i-1 blended into heads[i] — the same moments as
    segment i rendered them before its first delivered frame (2.2.9: upscaled in segment i's run; 2.3.3: refined in it,
    or the render's own end of segment i-1 when segment i is raw). 2.3.3: along a smooth curve, the two versions aligned
    by optical flow (h3rd_seamless.morph_blend), so the picture moves from one to the other over P frames instead of at
    one cut and a moving hand does not double. No frame is added or dropped (the sound stays in sync)."""
    from collections import deque
    from .h3rd_seamless import morph_blend
    buf, cur, keep = deque(), None, 0
    for si, d, img in frames:
        if si != cur:
            hd = heads.get(si)
            tail = list(buf)
            buf.clear()
            if hd and tail:
                P = min(len(hd), len(tail))
                try:
                    mixed, how = morph_blend([t[2] for t in tail[len(tail) - P:]], hd[len(hd) - P:])
                except Exception as e:   # never lose the stitch over a blend
                    mixed, how = morph_blend([t[2] for t in tail[len(tail) - P:]], hd[len(hd) - P:], use_flow=False)
                    how += f" (optical flow failed: {type(e).__name__})"
                for j in range(P):
                    t = tail[len(tail) - P + j]
                    tail[len(tail) - P + j] = (t[0], t[1], mixed[j])
                rep.append(f"join {si - 1}->{si}: blended over the last {P} frames of segment {si - 1} ({how})")
            for t in tail:
                yield t
            cur = si
            keep = len(heads.get(si + 1) or [])
        if keep:
            buf.append((si, d, img))
            if len(buf) > keep:
                yield buf.popleft()
        else:
            yield si, d, img
    for t in buf:
        yield t


def _encode_blended(files, blends, target, out_path, ff):
    """2.2.9: re-encode every segment at `target` size with the joins in `blends` blended: {segment: join head file}, or
    (2.3.3) {segment: ("tail", render file of the previous segment)} = back into the render's own end before a raw
    segment. Returns (frames written, report lines)."""
    from .h3rd_seamless import BLEND_FRAMES
    W, H = target[0] // 2 * 2, target[1] // 2 * 2
    heads, rep = {}, []
    for i in sorted(blends):
        try:
            b = blends[i]
            if isinstance(b, (tuple, list)) and b and b[0] == "tail":
                heads[i] = _read_tail(b[1], BLEND_FRAMES, W, H)
                rep.append(f"join {i - 1}->{i}: segment {i} is the render — segment {i - 1}'s refined end blends back into "
                           f"the render's own end, which segment {i} continues")
            else:
                heads[i] = _read_join(b, W, H)
        except Exception as e:
            rep.append(f"join {i - 1}->{i}: join head not readable ({type(e).__name__}) — cut")
    n = _encode_frames(_blend_joins(_iter_frames(files, target), heads, rep), target, out_path, ff)
    return n, rep


def stitch_project(project, which=WHICH[1], output_name="FINAL", audio_mode=AUDIO_MODES[0], source_video=None,
                   source_start_seconds=0.0, complete_audio=None, crossfade_frames=0, overrides=None, join_repair=False,
                   colour_lock=COLOUR_LOCK[0], lock_video=None, join_heads=None, master=False):
    """Join all segments of `project` into <video_dir>/<output_name>.mp4. Returns (path, report).
    master (2.4.9, SEGMENT REVIEW's switch highest_quality): after the mp4 is written, the same video once more as
    <output_name>_MASTER.mov (ProRes 4444), joined from the segments' master files (h3rd_master). The mp4 is made exactly
    as without it; the report gets one line starting with 'MASTER:'.
    overrides = {segment: file} (2.2, SEGMENT REVIEW picks) replaces those segments' files.
    colour_lock (2.2.2) = one of COLOUR_LOCK: locks a video rendered before 2.2.2 (re-encodes) against Video 3
    (lock_video, else the project's source file when it is a video — with an AUDIO 1 voiceover it is a WAV).
    2.2.9: joins between two upscale-only finished segments are blended over the join head the later one kept
    (h3rd_upscale); join_heads = {segment: file} gives them for picked SEGMENT REVIEW takes. 2.3.3: every join into a
    finished segment or a picked take is blended (motion / face refine too), and the end of a refined segment before a
    raw one blends back into the render's own end (h3rd_seamless)."""
    if colour_lock is True:
        colour_lock = COLOUR_LOCK[1]
    if not colour_lock or colour_lock not in COLOUR_LOCK:
        colour_lock = COLOUR_LOCK[0]
    project = sanitize_project(project)
    ff = ffmpeg_exe()
    if ff is None:
        raise RuntimeError("ffmpeg not found (put ffmpeg on PATH or pip install imageio-ffmpeg)")
    count, expected = segment_count(project)
    raw = raw_segment_files(project)
    fin = finished_segment_files(project) if which == WHICH[0] else {}
    overrides = {int(k): v for k, v in (overrides or {}).items() if v and os.path.isfile(v)}
    if count == 0:
        raise RuntimeError(f"project '{project}': no segments found in {video_dir(project)}")
    missing = [i for i in range(count) if i not in raw and i not in fin and i not in overrides]
    if missing:
        raise RuntimeError(f"project '{project}': segment(s) {missing} have no video file yet — render them first")
    what = "your picks from SEGMENT REVIEW, the raw render elsewhere" if overrides else (
        "newest finished version where one exists" if fin else "raw renders")
    files, report = [], [f"project {project}: {count} segments ({what})"]
    total = 0
    sizes, counts, tags = [], [], []
    for i in range(count):
        # a finished version counts only while it is newer than the raw render (re-rendering a segment
        # after finishing it makes the old finished file outdated)
        use_fin = i in fin and (i not in raw or os.path.getmtime(fin[i]) >= os.path.getmtime(raw[i]))
        p = overrides[i] if i in overrides else (fin[i] if use_fin else raw[i])
        n, w, h = probe_file(p)
        exp = expected.get(i)
        flag = "" if exp is None or exp == n else f"  <-- expected {exp}"
        tag = "picked" if i in overrides else ("finished" if use_fin else ("raw (finished version is older than this render)" if i in fin else "raw"))
        report.append(f"seg_{i:02d}: {n} frames {w}x{h} {tag}  {os.path.basename(p)}{flag}")
        files.append(p)
        sizes.append((w, h))
        counts.append(max(n, 0))
        tags.append(tag)
        total += max(n, 0)
    seconds = total / float(FPS)
    report.append(f"total {total} frames = {seconds:.3f} s")
    # 2.2.9: joins between upscaled segments (each upscaled on its own) are blended over the later one's join head.
    # 2.3.3: every join into a finished segment or a picked take (motion / face refine re-render each segment on its own),
    # whatever comes before it; a raw segment after a refined one: the refined end blends back into the render's own end
    from .h3rd_upscale import finished_join_head
    blends = {}
    refined = [t in ("finished", "picked") for t in tags]
    # 2.4.0 CUT SCENES: a segment that starts a new shot continues nothing — its join is never blended, faded or repaired
    cut_joins = {i for i in range(1, count) if starts_shot(project, i)}
    if cut_joins:
        report.append(f"CUT SCENES: segment(s) {sorted(cut_joins)} start a new shot — those joins stay clean cuts")
    for i in range(1, count):
        if i in cut_joins:
            continue
        if join_heads and i in join_heads and i in overrides:
            if join_heads[i] and os.path.isfile(join_heads[i]):
                blends[i] = join_heads[i]
        elif tags[i] == "finished":
            mkv, _why = finished_join_head(project, i, files[i])
            if mkv:
                blends[i] = mkv
        if i not in blends and refined[i - 1] and not refined[i] and raw.get(i - 1) and raw[i - 1] != files[i - 1]:
            try:
                if probe_file(raw[i - 1])[0] == counts[i - 1]:
                    blends[i] = ("tail", raw[i - 1])
            except Exception:
                pass
    vdir = video_dir(project)
    os.makedirs(vdir, exist_ok=True)
    out_name = re.sub(r"[^A-Za-z0-9_\-]+", "_", (output_name or "FINAL").strip()) or "FINAL"
    out_path = os.path.join(vdir, f"{out_name}.mp4")
    tmpdir = tempfile.mkdtemp(prefix="h3rd_stitch_")
    try:
        video_only = os.path.join(tmpdir, "video.mp4")
        target = max(sizes, key=lambda s: s[0] * s[1])
        mixed = len(set(sizes)) > 1
        lock_src = None
        if colour_lock != COLOUR_LOCK[0]:
            from .h3rd_colour import seg_path
            done = [i for i in range(1, count) if (read_json(seg_path(project, i)) or {}).get("role") == "lock"]
            if count > 1 and len(done) == count - 1:
                report.append("colour lock: every segment was already locked when it was rendered (2.2.2) — nothing to do")
            elif av is None:
                report.append("colour lock skipped: needs PyAV")
            else:
                v3 = lock_video if (lock_video and os.path.isfile(lock_video)) else source_video
                if not v3 or not os.path.isfile(v3) or not _has_video(v3):
                    report.append("colour lock skipped: Video 3 is unknown for this project (the project's sound is a voiceover "
                                  "or the file moved) — pick it on CHAIN STITCH video_3")
                elif any(c <= 0 for c in counts):
                    report.append("colour lock skipped: a segment file could not be counted")
                else:
                    lock_src = v3
        use_blends = bool(blends) and not lock_src and not join_repair and crossfade_frames <= 0 and av is not None
        if blends and not use_blends:
            report.append("joins of the finished segments not blended: "
                          + ("needs PyAV" if av is None else "colour lock / join repair / crossfade is on for this stitch"))
        if use_blends:
            n, rep_lines = _encode_blended(files, blends, target, video_only, ff)
            report.append(f"finished segments: {len(blends)} join(s) blended (each segment was finished on its own); "
                          f"re-encoded at {target[0] // 2 * 2}x{target[1] // 2 * 2}, {n} frames, nothing dropped")
            report.extend("  " + r for r in rep_lines)
        elif lock_src:
            plan_ = read_json(os.path.join(chain_dir(project), "plan.json"), {}) or {}
            first = plan_.get("source_start_frame")
            if first is None:
                first = int(round(float(source_start_seconds or 0.0) * FPS))
            n, rep_lines = _encode_colour_locked(files, counts, target, video_only, ff, lock_src, int(first), colour_lock, join_repair=join_repair,
                                                  cut_joins=cut_joins)
            report.append(f"colour lock ({colour_lock}): re-encoded at {target[0] // 2 * 2}x{target[1] // 2 * 2}, {n} frames"
                          + (" + join repair" if join_repair else ""))
            report.extend("  " + r for r in rep_lines)
        elif join_repair and len(files) > 1:
            if av is None:
                raise RuntimeError("join_repair needs PyAV")
            n, rep_lines = _encode_repaired(files, target, video_only, ff, cut_joins=cut_joins)
            report.append(f"join repair (renders before 2.2.1): re-encoded at {target[0] // 2 * 2}x{target[1] // 2 * 2}, {n} frames")
            report.extend("  " + r for r in rep_lines)
        elif (crossfade_frames <= 0 or len(files) < 2) and not mixed:
            lst = os.path.join(tmpdir, "list.txt")
            with open(lst, "w", encoding="utf-8") as f:
                for p, nf in zip(files, counts):
                    f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
                    if nf > 0:
                        # 2.3.3: each file lasts exactly its frames: a file whose sound runs a little longer than its picture
                        # no longer leaves a gap in the frame times at the join (a player shows that as a hitch)
                        f.write(f"duration {nf / float(FPS):.6f}\n")
            r = run_ffmpeg([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-map", "0:v:0", "-an", "-c:v", "copy", video_only])
            if r.returncode != 0:
                report.append("lossless concat failed, re-encoding")
                _run([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "slow",
                      "-crf", "14", "-pix_fmt", "yuv420p"] + BT709_TAGS + [video_only], "concat")
            else:
                report.append("joined without re-encoding")
        elif crossfade_frames > 0 and len(files) > 1:
            if av is None:
                raise RuntimeError("crossfade_frames needs PyAV")
            n = _encode_fade_joins(files, target, crossfade_frames, video_only, ff, cut_joins=cut_joins)
            report.append(f"fade-in of {int(crossfade_frames)} frames after every join, from the previous segment's last frame "
                          f"(re-encoded at {target[0] // 2 * 2}x{target[1] // 2 * 2}; {n} frames, nothing dropped, so the sound stays in sync)")
        else:
            W, H = target[0] // 2 * 2, target[1] // 2 * 2
            inputs, filt = [], []
            for k, p in enumerate(files):
                inputs += ["-i", p]
                filt.append(f"[{k}:v]scale={W}:{H}:flags=lanczos:out_color_matrix=bt709:out_range=tv,setsar=1,fps={FPS},format=yuv420p[s{k}]")
            filt.append("".join(f"[s{k}]" for k in range(len(files))) + f"concat=n={len(files)}:v=1:a=0[vout]")
            report.append(f"segments have different sizes {sorted(set(sizes))}: all scaled to {W}x{H} (re-encoded). "
                          "Finish every segment with the same passes for one consistent look.")
            _run([ff, "-y"] + inputs + ["-filter_complex", ";".join(filt), "-map", "[vout]", "-an", "-c:v", "libx264", "-preset", "slow",
                                        "-crf", "14", "-pix_fmt", "yuv420p"] + BT709_TAGS + [video_only], "re-encode")
        # ---- audio
        done = False
        if audio_mode == AUDIO_MODES[1] and complete_audio is not None:
            wav = os.path.join(tmpdir, "audio.wav")
            secs = _write_wav(complete_audio, wav)
            _run([ff, "-y", "-i", video_only, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                  "-t", f"{seconds:.4f}", out_path], "mux")
            report.append(f"muxed complete_audio ({secs:.2f} s, trimmed to the video)")
            done = True
        elif audio_mode == AUDIO_MODES[0] and is_h3_soundtrack(source_video):
            # 2.4.2 (2.3.2's code): AUDIO 1 MODE new voice -> the sound H3 made with every segment's lips (as workflow 01 keeps
            # H3's own sound)
            wav = os.path.join(tmpdir, "h3sound.wav")
            secs, notes = segments_sound_wav(files, counts, ff, wav)
            _run([ff, "-y", "-i", video_only, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                  "-t", f"{seconds:.4f}", out_path], "mux")
            report.append(f"kept the sound H3 made with every segment ({secs:.2f} s; new voice: the lips were made with this sound, "
                          "as in workflow 01)")
            report.extend("  " + t for t in notes)
            done = True
        elif audio_mode == AUDIO_MODES[0]:
            v0, a_idx = source_audio_offset(source_video)
            if a_idx is not None:
                ss = max(float(v0 or 0.0) + float(source_start_seconds or 0.0), 0.0)
                _run([ff, "-y", "-i", video_only, "-ss", f"{ss:.4f}", "-i", source_video, "-map", "0:v:0", "-map", f"1:{a_idx}",
                      "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-t", f"{seconds:.4f}", out_path], "mux")
                what = "the AUDIO 1 voiceover" if os.path.basename(source_video).startswith("voiceover_") else f"the original soundtrack of {os.path.basename(source_video)}"
                report.append(f"muxed {what} from {ss:.3f} s (aligned to the first video frame)")
                done = True
            else:
                report.append("source video has no audio track (or is unknown) — using segment audio")
        if not done:
            lst = os.path.join(tmpdir, "list_a.txt")
            with open(lst, "w", encoding="utf-8") as f:
                for p in files:
                    f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
            aud = os.path.join(tmpdir, "audio.m4a")
            r = run_ffmpeg([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-vn", "-c:a", "aac", "-b:a", "256k", aud])
            if r.returncode == 0 and os.path.isfile(aud) and os.path.getsize(aud) > 0:
                _run([ff, "-y", "-i", video_only, "-i", aud, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-t", f"{seconds:.4f}", out_path], "mux")
                report.append("kept the segments' own audio")
            else:
                shutil.copyfile(video_only, out_path)
                report.append("no audio — video only")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if master:
        # 2.4.9 HIGHEST QUALITY: the mp4 above is finished and is not touched again. The same video once more as a master
        # file, from the segments' master files; whatever happens here is one line of the report.
        try:
            from .h3rd_master import stitch_master
            legacy = ("colour lock" if lock_src else "join repair" if (join_repair and len(files) > 1) else
                      "a fade at the joins" if (crossfade_frames > 0 and len(files) > 1) else
                      "segments of different sizes" if mixed else
                      "joins that could not be blended" if (blends and not use_blends) else "")
            report.extend(stitch_master(project, out_name, files, counts, sizes, blends if use_blends else {}, seconds, ff,
                                        audio_mode, complete_audio, source_video, source_start_seconds, legacy=legacy))
        except Exception as e:
            report.append(f"MASTER: {out_name}_MASTER.mov not written ({type(e).__name__}: {e})")
    report.append(f"-> {out_path}")
    txt = "\n".join(report)
    print("[H3RD Stitch]\n" + txt)
    return out_path, txt


def _stitch_input_videos():
    try:
        from .h3rd_source import _input_videos
        return _input_videos()
    except Exception:
        return []


def _resolve_input(name):
    from .h3rd_source import resolve_input_path
    return resolve_input_path(name)


class H3RDChainStitch:
    """Joins seg_00 ... seg_NN of a project and muxes the original soundtrack. The REVIEW GATE does
    this by itself after the last segment; use this node (in the separate STITCH workflow) to
    re-stitch by hand, e.g. after re-rolling or finishing single segments."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project": ("STRING", {"default": "EDIT_01", "tooltip": "The planner's project name."}),
                "run": ("BOOLEAN", {"default": True}),
                "audio_mode": (AUDIO_MODES, {"default": AUDIO_MODES[0], "tooltip": "auto = the soundtrack of the source video the chain was rendered from (found automatically)."}),
                "crossfade_frames": ("INT", {"default": 0, "min": 0, "max": 24, "tooltip": "0 = lossless join (recommended). N = the first N frames after every join fade in from the previous segment's last frame (re-encoded; no frame is dropped, so the sound stays in sync)."}),
                "output_name": ("STRING", {"default": "FINAL"}),
            },
            "optional": {
                "complete_audio": ("AUDIO", {"tooltip": "Only for audio_mode 'mux complete_audio'."}),
                "which": (WHICH, {"default": WHICH[0], "tooltip": "best = for every segment the newest FINISHED version if there is one, else the raw render."}),
                "join_repair": ("BOOLEAN", {"default": False, "tooltip": "For videos rendered before 2.2.1: removes the white flash / darkening at every join (fits the tone step at each join and fades it out over 2 s; re-encodes)."}),
                "colour_lock": (COLOUR_LOCK, {"default": COLOUR_LOCK[0], "tooltip": "For videos rendered before 2.2.2: keeps the skin colour and the brightness where segment 0 had them (the skin got redder / darker segment by segment). Compares every frame with Video 3; segment 0 stays as rendered; re-encodes. 2.2.2 renders are locked already."}),
                "video_3": ([V3_AUTO] + _stitch_input_videos(), {"default": V3_AUTO, "tooltip": "colour_lock compares with Video 3. auto = the project's source video; pick the file when the project used an AUDIO 1 voiceover."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("file_path", "report")
    FUNCTION = "stitch"
    CATEGORY = "H3RD/long edit"
    OUTPUT_NODE = True

    def stitch(self, project, run, audio_mode, crossfade_frames, output_name, complete_audio=None, which=WHICH[0], join_repair=False,
               colour_lock=COLOUR_LOCK[0], video_3=V3_AUTO):
        if not run:
            return {"ui": {"text": ["Chain Stitch idle (run = OFF)"]}, "result": ("", "idle")}
        project = sanitize_project(project)
        st = read_json(os.path.join(chain_dir(project), "gate_render.json"), {}) or {}
        src = st.get("source_video")
        start = st.get("source_start_seconds", 0.0)
        # older chains (pack 1.x) had no gate state: fall back to the old choices
        if audio_mode == "mux complete_audio" or (audio_mode == AUDIO_MODES[1]):
            audio_mode = AUDIO_MODES[1]
        out, txt = stitch_project(project, which=which, output_name=output_name, audio_mode=audio_mode, source_video=src,
                                  source_start_seconds=start, complete_audio=complete_audio, crossfade_frames=crossfade_frames,
                                  join_repair=bool(join_repair), colour_lock=colour_lock,
                                  lock_video=None if (not video_3 or video_3 == V3_AUTO) else _resolve_input(video_3))
        sub, fn = rel_to_output(out)
        ui = {"images": [{"filename": fn, "subfolder": sub, "type": "output"}], "animated": (True,), "text": [txt]}
        return {"ui": ui, "result": (out, txt)}
