"""2.4.9 HIGHEST QUALITY: every video the workflow writes, once more as a master file (Apple ProRes 4444).

Why. A segment file is ComfyUI's Save Video file: H.264 mp4, 8 bit, colour at half sharpness (4:2:0), quality 18. It is
small and it plays in the browser, which SEGMENT REVIEW needs. Measured on rendered frames, every colour value of such a
file is off by about 2 of 255 steps on average; a final whose joins are blended (motion refine, face refine, picked
takes) is compressed a second time and is off by almost 3. Whoever takes the video into an upscaler or an editing
program should start from more than that.

What. With the switch `highest_quality` on SEGMENT REVIEW (OFF by default) every video file gets a twin:
    video/H3_LongEdit/<project>/MASTER/<same sub-folder and name>.mov     every segment, finished segment and take
    video/H3_LongEdit/<project>/<FINAL...>_MASTER.mov                     every final video, next to its mp4
Apple ProRes 4444: 10 bit, full colour sharpness (4:4:4), BT.709 with the colour tags of the mp4 files, sound
uncompressed (PCM, 16 bit). ProRes 4444 because every editing program opens it (an exact copy such as FFV1 does not
open in Premiere Pro). Measured: off by about 0.3 of 255 steps, about 1.1 GB per minute at Native 768p (an mp4: 30 to
45 MB).

How.
  * A twin is written from the very frames that go to the mp4 encoder (REVIEW GATE: the VIDEO it gets from Save Video;
    SAVE PASS: the delivered frames), at 16 bit precision.
  * A final master is JOINED from the twins, not compressed again: ProRes frames are independent of each other, so
    their packets are copied one by one. Where the mp4 stitch blends a join, only those frames (the last 22 of the
    segment before the join) are mixed anew, from the twins, and compressed once. The sound is the one the mp4 gets,
    uncompressed.
  * A final master needs the twin of every segment it uses. A segment rendered while the switch was off has none: the
    master is then not written and the report names the segments.
  * Nothing here can stop a render or a stitch: the callers wrap every call, a failure is one line in the report.
  * Switch off, or a workflow file from before 2.4.9: nothing in this file runs.
"""
import math
import os
import shutil
import tempfile
from fractions import Fraction

import torch

from .h3rd_common import FPS, run_ffmpeg, sanitize_project, video_dir

REVIEW_NODE = "H3RDSegmentReview"
SWITCH = "highest_quality"
MASTER_DIR = "MASTER"
SUFFIX = "_MASTER"
ENCODER = "prores_ks"
PIX_FMT = "yuv444p10le"
OPTIONS = {"profile": "4444", "vendor": "apl0"}
AUDIO_CODEC = "pcm_s16le"
BT709 = 1                 # the colour matrix number ffmpeg and PyAV share
AUDIO_STEP = 12           # frames of picture between two pieces of sound (0.5 s)
LABEL = "ProRes 4444"


# ----------------------------------------------------------------------------------------------------------------------
# the switch and the paths
# ----------------------------------------------------------------------------------------------------------------------
def switch_on(prompt):
    """True when the queued workflow has a SEGMENT REVIEW node whose `highest_quality` switch is ON."""
    if not isinstance(prompt, dict):
        return False
    for node in prompt.values():
        if isinstance(node, dict) and node.get("class_type") == REVIEW_NODE:
            if (node.get("inputs") or {}).get(SWITCH) is True:
                return True
    return False


def twin_of(project, path):
    """The master twin of a video file of `project`: MASTER/<same sub-folder and name>.mov in the project's folder."""
    vd = os.path.abspath(video_dir(project))
    p = os.path.abspath(path)
    try:
        rel = os.path.relpath(p, vd)
    except ValueError:      # another drive
        rel = os.path.basename(p)
    if rel.startswith(".."):
        rel = os.path.basename(p)
    return os.path.join(vd, MASTER_DIR, os.path.splitext(rel)[0] + ".mov")


def has_twin(project, path):
    return bool(path) and os.path.isfile(twin_of(project, path))


def final_master(project, name):
    return os.path.join(video_dir(project), f"{name}{SUFFIX}.mov")


def size_text(n):
    n = float(n)
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def _ranges(nums):
    from .h3rd_chain import _ranges as r
    return r(nums)


def say(text):
    """A console line that can never fail (a Windows console may not know every character of a path or a message)."""
    try:
        print("[H3RD Master] " + str(text).encode("ascii", "replace").decode("ascii"))
    except Exception:
        pass


def note_of(report):
    """The line about the master in a stitch report ('' when the stitch made none)."""
    for line in str(report or "").split("\n"):
        if line.startswith("MASTER:"):
            return line
    return ""


# ----------------------------------------------------------------------------------------------------------------------
# writing one file
# ----------------------------------------------------------------------------------------------------------------------
def _tag(target):
    """BT.709, sRGB curve, tv range: the tags ComfyUI's Save Video gives the mp4 files."""
    try:
        from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc
        target.color_primaries = ColorPrimaries.BT709
        target.color_trc = ColorTrc.IEC61966_2_1
        target.colorspace = BT709
        target.color_range = ColorRange.MPEG
    except Exception:       # an older PyAV: the picture is converted the same way, only the tags are missing
        pass


def _video_stream(out, width, height):
    vs = out.add_stream(ENCODER, rate=Fraction(FPS))
    vs.width, vs.height, vs.pix_fmt = int(width), int(height), PIX_FMT
    vs.options = dict(OPTIONS)
    try:
        # slices in parallel, never whole frames: every frame handed to the encoder comes back at once, so copied and
        # newly compressed frames can follow each other in one stream
        vs.codec_context.thread_type = "SLICE"
        vs.codec_context.thread_count = 0
    except Exception:
        pass
    _tag(vs.codec_context)
    return vs


# BT.709, tv range. The conversion is done here, not by the video library: its 16 bit RGB route comes out half a step
# of 255 too bright (measured against the plain formula: Y +1.75 of 1023), its 8 bit route would round the frames to
# 8 bit first. Here every value is rounded once, to 10 bit.
KR, KB = 0.2126, 0.0722
KG = 1.0 - KR - KB


def _frame_16(img):
    """A float RGB frame [H,W,3] (0..1) -> a 10 bit 4:4:4 frame (BT.709, tv range), each value rounded once."""
    import av
    import numpy as np
    img = img.detach().to(torch.float32).cpu().clamp(0, 1)
    h, w = int(img.shape[0]), int(img.shape[1])
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = KR * r + KG * g + KB * b
    planes = (16.0 + 219.0 * y, 128.0 + 224.0 * (b - y) / (2.0 * (1.0 - KB)), 128.0 + 224.0 * (r - y) / (2.0 * (1.0 - KR)))
    fr = av.VideoFrame(w, h, PIX_FMT)
    for pl, v in zip(fr.planes, planes):
        a = (v * 4.0 + 0.5).floor().clamp(0, 1023).to(torch.int32).numpy().astype("<u2")
        stride = pl.line_size // 2
        try:
            np.frombuffer(pl, dtype="<u2").reshape(-1, stride)[:h, :w] = a
        except (ValueError, TypeError):     # a plane that cannot be written in place
            full = np.zeros((h, stride), dtype="<u2")
            full[:, :w] = a
            pl.update(full.tobytes())
    _tag(fr)
    return fr


def _frame_8(img):
    """A uint8 RGB frame [H,W,3] -> a 10 bit 4:4:4 frame."""
    import numpy as np
    return _frame_16(torch.from_numpy(np.ascontiguousarray(img)).to(torch.float32) / 255.0)


def _rgb8(frame):
    """A decoded frame of a twin (10 or 12 bit 4:4:4, BT.709, tv range) as uint8 RGB — the same formula backwards."""
    import numpy as np
    name = frame.format.name
    if name not in ("yuv444p10le", "yuv444p12le"):
        return frame.to_ndarray(format="rgb24", src_colorspace=BT709)
    scale = 4.0 if name == "yuv444p10le" else 16.0
    h, w = frame.height, frame.width
    pl = [torch.from_numpy(np.frombuffer(p, dtype="<u2").reshape(-1, p.line_size // 2)[:h, :w].astype(np.float32)) / scale
          for p in frame.planes[:3]]
    y = (pl[0] - 16.0) / 219.0
    cb, cr = (pl[1] - 128.0) / 224.0, (pl[2] - 128.0) / 224.0
    r = y + 2.0 * (1.0 - KR) * cr
    b = y + 2.0 * (1.0 - KB) * cb
    g = (y - KR * r - KB * b) / KG
    return (torch.stack([r, g, b], dim=-1).clamp(0, 1) * 255.0 + 0.5).floor().to(torch.uint8).numpy()


def _pcm(audio, frames):
    """(int16 samples [S, C], rate, layout) of an AUDIO for `frames` frames of picture, as Save Video cuts it; or None."""
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return None
    wf = audio["waveform"]
    if wf.dim() == 3:
        wf = wf[0]
    if wf.dim() == 1:
        wf = wf.unsqueeze(0)
    sr = int(audio["sample_rate"])
    wf = wf[:2, :int(math.ceil(sr / float(FPS) * int(frames)))]
    if sr <= 0 or wf.shape[-1] <= 0:
        return None
    pcm = (wf.detach().float().cpu().clamp(-1, 1).t().contiguous() * 32767.0).round().to(torch.int16).numpy()
    return pcm, sr, ("mono" if pcm.shape[1] == 1 else "stereo")


def _audio_stream(out, sound):
    if sound is None:
        return None
    _pcm_data, sr, layout = sound
    return out.add_stream(AUDIO_CODEC, rate=int(sr), layout=layout)


def _feed(out, a_s, sound, sent, upto_frame, last=False):
    """Mux the sound up to the end of picture frame `upto_frame` (all that is left when `last`). -> samples sent."""
    if a_s is None or sound is None:
        return sent
    import av
    import numpy as np
    pcm, sr, layout = sound
    end = pcm.shape[0] if last else min(pcm.shape[0], int(round(upto_frame / float(FPS) * sr)))
    if end > sent:
        chunk = np.ascontiguousarray(pcm[sent:end]).reshape(1, -1)
        fr = av.AudioFrame.from_ndarray(chunk, format="s16", layout=layout)
        fr.sample_rate = sr
        fr.pts = sent
        fr.time_base = Fraction(1, sr)
        for pk in a_s.encode(fr):
            out.mux(pk)
        sent = end
    if last:
        for pk in a_s.encode(None):
            out.mux(pk)
    return sent


def write_master(images, audio, path):
    """The frames (float [N,H,W,3+], 0..1) and their sound as a master file at `path`. -> (frames, bytes)."""
    import av
    n = int(images.shape[0])
    h, w = int(images.shape[1]) // 2 * 2, int(images.shape[2]) // 2 * 2     # the mp4's size (even numbers)
    if n <= 0 or h <= 0 or w <= 0:
        raise ValueError("no frames")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".part.mov"
    try:
        with av.open(tmp, "w", format="mov") as out:
            vs = _video_stream(out, w, h)
            sound = _pcm(audio, n)
            a_s = _audio_stream(out, sound)
            sent = 0
            for i in range(n):
                for pk in vs.encode(_frame_16(images[i, :h, :w, :3])):
                    out.mux(pk)
                if (i + 1) % AUDIO_STEP == 0:
                    sent = _feed(out, a_s, sound, sent, i + 1)
            for pk in vs.encode(None):
                out.mux(pk)
            _feed(out, a_s, sound, sent, n, last=True)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return n, os.path.getsize(path)


def write_twin(project, mp4_path, images, audio):
    """The master twin of a video file that was just written from `images` / `audio`. -> a line for the console."""
    from .h3rd_stitch import probe_file
    twin = twin_of(project, mp4_path)
    name = os.path.relpath(twin, video_dir(project)).replace(os.sep, "/")
    n, w, h = probe_file(mp4_path)
    if n > 0 and (n != int(images.shape[0]) or w != int(images.shape[2]) // 2 * 2 or h != int(images.shape[1]) // 2 * 2):
        # the frames in hand are not this file's (should not happen): a wrong twin would be worse than none
        raise ValueError(f"{os.path.basename(mp4_path)} has {n} frames {w}x{h}, the frames in hand are "
                         f"{int(images.shape[0])} at {int(images.shape[2])}x{int(images.shape[1])}")
    if os.path.isfile(twin) and os.path.getmtime(twin) >= os.path.getmtime(mp4_path):
        return f"{name} is there already"
    frames, size = write_master(images, audio, twin)
    return f"{name} written ({LABEL}, {frames} frames, {size_text(size)})"


def gate_twin(project, video, seg_file):
    """REVIEW GATE: the twin of the segment file Save Video just wrote, from the VIDEO it handed on. -> console line."""
    if type(video).__name__ == "VideoFromFile":
        # a workflow wired differently: the gate got a saved file, and a twin made from a compressed file would be a fake
        raise ValueError("the gate received a video file instead of the rendered frames")
    comp = video.get_components()
    return write_twin(project, seg_file, comp.images, comp.audio)


# ----------------------------------------------------------------------------------------------------------------------
# joining the twins into a final master
# ----------------------------------------------------------------------------------------------------------------------
def _read_wav(path):
    """A sound file as (int16 samples [S, C], rate, layout), at most two channels; None when it has no sound."""
    import av
    import numpy as np
    parts, sr = [], 0
    with av.open(path) as c:
        if not c.streams.audio:
            return None
        st = c.streams.audio[0]
        sr = int(st.codec_context.sample_rate or 0)
        if sr <= 0:
            return None
        try:
            mono = len(st.codec_context.layout.channels) == 1
        except Exception:
            mono = int(getattr(st.codec_context, "channels", 2) or 2) == 1
        ch = 1 if mono else 2
        rs = av.AudioResampler(format="s16", layout="mono" if mono else "stereo", rate=sr)
        for fr in c.decode(st):
            parts.extend(o.to_ndarray().reshape(-1, ch) for o in rs.resample(fr))
        parts.extend(o.to_ndarray().reshape(-1, ch) for o in rs.resample(None))
    if not parts:
        return None
    pcm = np.concatenate(parts, axis=0).astype("int16", copy=False)
    return pcm, sr, ("mono" if mono else "stereo")


def _final_sound(tmpdir, twins, counts, seconds, ff, audio_mode, complete_audio, source_video, source_start_seconds):
    """The final's sound as a 16 bit WAV, chosen exactly as stitch_project chooses it for the mp4, but never compressed
    on the way. -> (wav path or None, what it is)."""
    from .h3rd_sound import is_h3_soundtrack, segments_sound_wav
    from .h3rd_stitch import AUDIO_MODES, _write_wav, source_audio_offset
    wav = os.path.join(tmpdir, "sound.wav")
    if audio_mode == AUDIO_MODES[1] and complete_audio is not None:
        _write_wav(complete_audio, wav)
        return wav, "complete_audio"
    if audio_mode == AUDIO_MODES[0] and is_h3_soundtrack(source_video):
        # new voice: the sound H3 made with every segment's lips — here from the twins, where it is uncompressed
        segments_sound_wav(twins, counts, ff, wav)
        return wav, "the sound H3 made with every segment"
    if audio_mode == AUDIO_MODES[0]:
        v0, a_idx = source_audio_offset(source_video)
        if a_idx is not None:
            ss = max(float(v0 or 0.0) + float(source_start_seconds or 0.0), 0.0)
            r = run_ffmpeg([ff, "-y", "-ss", f"{ss:.4f}", "-i", source_video, "-map", f"0:{a_idx}", "-vn", "-c:a", "pcm_s16le",
                            "-t", f"{seconds:.4f}", wav])
            if r.returncode == 0 and os.path.isfile(wav) and os.path.getsize(wav) > 44:
                what = "the AUDIO 1 voiceover" if os.path.basename(source_video).startswith("voiceover_") else "the original soundtrack"
                return wav, what
    lst = os.path.join(tmpdir, "list_a.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p in twins:
            f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
    r = run_ffmpeg([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-vn", "-c:a", "pcm_s16le", wav])
    if r.returncode == 0 and os.path.isfile(wav) and os.path.getsize(wav) > 44:
        return wav, "the segments' own sound"
    return None, "no sound"


def _join(twins, counts, heads, width, height, sound, out_path, lines):
    """Writes the final master: every frame of every twin as it is (its packet copied), except the frames a join is
    blended over — those are decoded, mixed with the join head as the mp4 stitch mixes them, and compressed once.
    heads = {segment: [uint8 RGB frames]} as the mp4 stitch built them. -> (frames written, frames compressed anew)."""
    import av
    from .h3rd_seamless import morph_blend
    tb = Fraction(1, FPS)
    pos, sent, fresh = 0, 0, 0
    if sound is not None:       # the sound ends with the last frame, as in the mp4
        sound = (sound[0][:int(round(sum(int(c) for c in counts) / float(FPS) * sound[1]))], sound[1], sound[2])
    with av.open(out_path, "w", format="mov") as out:
        vs = _video_stream(out, width, height)
        a_s = _audio_stream(out, sound)

        def step():
            nonlocal sent
            if pos % AUDIO_STEP == 0:
                sent = _feed(out, a_s, sound, sent, pos)

        for si, tw in enumerate(twins):
            n = int(counts[si])
            hd = heads.get(si + 1) or []
            keep = min(len(hd), n)          # the last frames of this segment that the next join is blended over
            tail, k = [], 0
            with av.open(tw) as c:
                src = c.streams.video[0]
                for pkt in c.demux(src):
                    if pkt.dts is None:     # the end of the file: whatever the decoder still holds
                        if keep:
                            tail.extend(_rgb8(fr) for fr in pkt.decode())
                        continue
                    if k < n - keep:
                        pkt.stream = vs
                        pkt.time_base = tb
                        pkt.pts = pkt.dts = pos
                        pkt.duration = 1
                        out.mux(pkt)
                        pos += 1
                        step()
                    elif k < n:
                        tail.extend(_rgb8(fr) for fr in pkt.decode())
                    k += 1
            if k != n or len(tail) != keep:
                raise RuntimeError(f"{os.path.basename(tw)} holds {k} frames, its mp4 {n}")
            if keep:
                P = min(len(hd), len(tail))
                try:
                    mixed, how = morph_blend(tail[len(tail) - P:], hd[len(hd) - P:])
                except Exception as e:      # never lose the master over a blend
                    mixed, how = morph_blend(tail[len(tail) - P:], hd[len(hd) - P:], use_flow=False)
                    how += f" (optical flow failed: {type(e).__name__})"
                lines.append(f"  join {si}->{si + 1}: blended over the last {P} frames of segment {si} ({how})")
                for img in tail[:len(tail) - P] + list(mixed):
                    fr = _frame_8(img)
                    fr.pts = pos
                    fr.time_base = tb
                    for pk in vs.encode(fr):
                        out.mux(pk)
                    pos += 1
                    fresh += 1
                    step()
        for pk in vs.encode(None):
            out.mux(pk)
        _feed(out, a_s, sound, sent, pos, last=True)
    return pos, fresh


def stitch_master(project, out_name, files, counts, sizes, blends, seconds, ff, audio_mode, complete_audio, source_video,
                  source_start_seconds, legacy=""):
    """Called by stitch_project after <out_name>.mp4 is written, with the very lists it used: `files` (the mp4 of every
    segment), their frame `counts` and `sizes`, and `blends` (the joins the mp4 stitch blended: {segment: join head file}
    or {segment: ("tail", render file)}). Writes <out_name>_MASTER.mov from the files' twins. -> report lines, the first
    one starting with 'MASTER:'."""
    from .h3rd_seamless import BLEND_FRAMES
    from .h3rd_stitch import _read_join, _read_tail, probe_file
    project = sanitize_project(project)
    out_path = final_master(project, out_name)
    name = os.path.basename(out_path)
    old = " The older " + name + " in the folder does not match this video any more." if os.path.isfile(out_path) else ""
    if legacy:
        return [f"MASTER: {name} not written — a master is not made for a stitch with {legacy}.{old}"]
    twins = [twin_of(project, p) for p in files]
    missing = [i for i, t in enumerate(twins) if not os.path.isfile(t)]
    if missing:
        many = len(missing) > 1
        return [f"MASTER: {name} not written — segment{'s' if many else ''} {_ranges(missing)} {'have' if many else 'has'} no "
                f"master file ({'they were' if many else 'it was'} rendered while {SWITCH} was OFF). Render "
                f"{'them' if many else 'it'} again with the switch ON, then stitch again.{old}"]
    target = max(sizes, key=lambda s: s[0] * s[1])
    W, H = target[0] // 2 * 2, target[1] // 2 * 2
    total = 0
    for i, t in enumerate(twins):
        n, w, h = probe_file(t)
        if (w, h) != (W, H):
            return [f"MASTER: {name} not written — the segments have different sizes (segment {i}: {w}x{h}, the video: {W}x{H}).{old}"]
        if n != int(counts[i]):
            return [f"MASTER: {name} not written — the master file of segment {i} has {n} frames, its mp4 {int(counts[i])}.{old}"]
        total += os.path.getsize(t)
    folder = os.path.dirname(out_path)
    free = shutil.disk_usage(folder).free
    if free < total * 1.02 + 64e6:
        return [f"MASTER: {name} not written — it needs about {size_text(total)}, the drive has {size_text(free)} free.{old}"]
    heads, lines = {}, []
    for i in sorted(blends or {}):
        b = blends[i]
        try:
            if isinstance(b, (tuple, list)) and b and b[0] == "tail":
                tw = twin_of(project, b[1])
                heads[i] = _read_tail(tw if os.path.isfile(tw) else b[1], BLEND_FRAMES, W, H)
            else:
                heads[i] = _read_join(b, W, H)
        except Exception as e:
            lines.append(f"  join {i - 1}->{i}: join head not readable ({type(e).__name__}) — cut")
    tmpdir = tempfile.mkdtemp(prefix="h3rd_master_")
    part = out_path[:-4] + ".part.mov"
    try:
        wav, what = _final_sound(tmpdir, twins, counts, seconds, ff, audio_mode, complete_audio, source_video, source_start_seconds)
        sound = _read_wav(wav) if wav else None
        if sound is None:
            what = "no sound"
        n, fresh = _join(twins, counts, heads, W, H, sound, part, lines)
        os.replace(part, out_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        try:
            if os.path.isfile(part):
                os.remove(part)
        except OSError:
            pass
    how = ("joined from the segments' master files without compressing them again" if not fresh else
           f"joined from the segments' master files; only the {fresh} frames of the blended join"
           f"{'s' if len(heads) > 1 else ''} are compressed anew")
    return [f"MASTER: {name} is written ({LABEL}, {n} frames, {size_text(os.path.getsize(out_path))}; {how}; sound: {what}, "
            "uncompressed)"] + lines


def wanted(project, out_name, files):
    """True when a final master can be made from `files` (every twin is there) and is missing or older than its mp4 or a
    twin — the caller then stitches although the mp4 itself is up to date."""
    try:
        twins = [twin_of(project, p) for p in files]
        if not twins or not all(os.path.isfile(t) for t in twins):
            return False
        out = final_master(project, out_name)
        if not os.path.isfile(out):
            return True
        mt = os.path.getmtime(out)
        mp4 = os.path.join(video_dir(project), f"{out_name}.mp4")
        return any(os.path.getmtime(t) > mt + 1.0 for t in twins) or (os.path.isfile(mp4) and os.path.getmtime(mp4) > mt + 1.0)
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------------------------------
# what SEGMENT REVIEW shows
# ----------------------------------------------------------------------------------------------------------------------
def final_info(project, out_name, files=None):
    """For the panel: the final master's file (name, size, time), whether it is as new as its mp4, and the segments of
    `files` (the files that final is made of, when known) that have no twin."""
    out = final_master(project, out_name)
    mp4 = os.path.join(video_dir(project), f"{out_name}.mp4")
    info = {"name": os.path.basename(out), "file": None, "up_to_date": False, "no_twin": []}
    try:
        if os.path.isfile(out):
            st = os.stat(out)
            info["file"] = {"size": st.st_size, "mtime": st.st_mtime, "text": size_text(st.st_size)}
            info["up_to_date"] = (not os.path.isfile(mp4)) or st.st_mtime + 1.0 >= os.path.getmtime(mp4)
        if files:
            info["no_twin"] = [int(i) for i, p in sorted(files.items()) if p and not has_twin(project, p)]
    except Exception:
        pass
    return info
