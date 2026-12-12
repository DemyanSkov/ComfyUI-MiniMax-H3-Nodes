"""H3RD Source Video + H3RD Load Segment (pack 2.0) · Resolution Preset + Video 3 Source Edit + Audio Slice (2.1).

The source node is the one place the video is picked. It reads everything the chain needs from
the file itself — length on the 24 fps timeline, orientation, the render canvas, the soundtrack —
so nothing has to be typed or exported by hand. The segment loader then decodes only the frames of
the current slice, resampled to 24 fps by timestamp and resized to the canvas, and repeats the last
frame when a slice runs past the end of the video (the shortened last segment).
"""
import math
import os

import numpy as np
import torch

try:
    import folder_paths
except Exception:  # pragma: no cover - standalone tests
    folder_paths = None

try:
    import av
except Exception:  # pragma: no cover
    av = None

try:
    import comfy.utils as comfy_utils
except Exception:  # pragma: no cover
    comfy_utils = None

FPS = 24
CANVAS_544 = 544 * 960
CANVAS_768 = 768 * 1344
SIZE_MODES = ["auto · 544 short side (tested on 24 GB)", "auto · 768 short side (native — use the 768p MODE nodes)", "custom size"]
CUT_DETECTION = ["normal", "sensitive — also very small jump cuts in calm footage", "strict — only clear cuts"]   # = h3rd_cuts.DETECTION
H3_SOUND_PREFIX = "h3sound_"   # 2.4.2: = h3rd_sound.SOUND_PREFIX (a soundtrack with this name: the stitch joins the segments' own sound)
_VIDEO_EXT = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".gif", ".ts", ".mts", ".m2ts")


def _input_videos():
    if folder_paths is None:
        return []
    d = folder_paths.get_input_directory()
    try:
        files = [f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))]
    except Exception:
        return []
    try:
        vids = folder_paths.filter_files_content_types(files, ["video"])
    except Exception:
        vids = [f for f in files if f.lower().endswith(_VIDEO_EXT)]
    return sorted(vids)


def resolve_input_path(name):
    if os.path.isabs(name) and os.path.isfile(name):
        return name
    if folder_paths is not None:
        try:
            return folder_paths.get_annotated_filepath(name)
        except Exception:
            pass
        return os.path.join(folder_paths.get_input_directory(), name)
    return os.path.abspath(name)


def _rotation_quadrant(frame):
    try:
        r = frame.rotation
    except Exception:
        return 0
    return int(round(r // 90)) % 4 if r else 0


def _last_decodable_audio(container):
    # ComfyUI core does the same: some tracks (iPhone spatial audio) have no decoder and crash on decode
    streams = [s for s in container.streams.audio if s.codec_context is not None]
    return streams[-1] if streams else None


def probe_video(path):
    """Container facts needed by the chain. Duration comes from a packet scan (no decoding), so it
    does not depend on header metadata that phone/TikTok files often get wrong."""
    if av is None:
        raise RuntimeError("H3RD Source Video needs PyAV (the 'av' package that ComfyUI installs).")
    with av.open(path) as c:
        if not c.streams.video:
            raise ValueError(f"{os.path.basename(path)} has no video stream")
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        start_pts = vs.start_time if vs.start_time is not None else None
        min_pts, max_pts, max_end = None, None, None
        n_packets, n_dur = 0, 0
        for pkt in c.demux(vs):
            if pkt.pts is None:
                continue
            n_packets += 1
            dur = pkt.duration or 0
            n_dur += 1 if dur > 0 else 0
            min_pts = pkt.pts if min_pts is None else min(min_pts, pkt.pts)
            max_pts = pkt.pts if max_pts is None else max(max_pts, pkt.pts)
            end = pkt.pts + dur
            max_end = end if max_end is None else max(max_end, end)
        if start_pts is None:
            start_pts = min_pts or 0
        fps = float(vs.average_rate) if vs.average_rate else (float(vs.guessed_rate) if vs.guessed_rate else 0.0)
        if max_end is not None and min_pts is not None and max_end > min_pts:
            duration = (max_end - start_pts) * tb
            if n_packets > 1 and n_dur < n_packets / 2:
                # packet durations missing: last timestamp + one frame interval
                duration = (max_pts - start_pts) * tb + (1.0 / fps if fps > 0 else 0.0)
        elif vs.duration is not None:
            duration = float(vs.duration * vs.time_base)
        elif c.duration is not None:
            duration = float(c.duration) / 1_000_000.0
        else:
            duration = n_packets / fps if fps > 0 else 0.0
        width, height = vs.codec_context.width, vs.codec_context.height
        rot = 0
        c.seek(0)
        for frame in c.decode(vs):
            rot = _rotation_quadrant(frame)
            width, height = frame.width, frame.height
            break
        if rot % 2 == 1:
            width, height = height, width
        v_start = float(start_pts * tb)
        a_start, a_rate, a_ch = None, None, 0
        a = _last_decodable_audio(c)
        if a is not None:
            a_start = float(a.start_time * a.time_base) if a.start_time is not None else v_start
            a_rate = a.codec_context.sample_rate or a.rate
            a_ch = a.codec_context.channels if hasattr(a.codec_context, "channels") else 2
    return {"duration": float(duration), "fps": fps, "width": int(width), "height": int(height), "rotation": rot * 90,
            "video_start": v_start, "audio_start": a_start, "audio_rate": a_rate, "audio_channels": a_ch,
            "frames_24": max(int(math.ceil(float(duration) * FPS - 1e-6)), 1)}


def canvas_for(width, height, mode, custom_w=544, custom_h=960):
    """Render canvas (multiples of 32) with the source's aspect ratio at the H3 area class."""
    if mode == SIZE_MODES[2]:
        return int(custom_w) // 32 * 32, int(custom_h) // 32 * 32
    area = CANVAS_768 if mode == SIZE_MODES[1] else CANVAS_544
    r = width / float(height)
    h = math.sqrt(area / r)
    w = r * h
    return max(32, int(round(w / 32.0)) * 32), max(32, int(round(h / 32.0)) * 32)


def decode_audio(path, video_start, max_seconds=None):
    """The whole soundtrack as a ComfyUI AUDIO dict, shifted so that sample 0 is the moment of the
    first video frame (phone/TikTok files often start the video 50-100 ms after the audio)."""
    with av.open(path) as c:
        a = _last_decodable_audio(c)
        if a is None:
            return None
        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="stereo")  # 5.1 / mono -> stereo
        chunks = []
        first_t = None
        rate = None
        for frame in c.decode(a):
            if first_t is None and frame.pts is not None:
                first_t = float(frame.pts * a.time_base)
            for rf in resampler.resample(frame):
                rate = rf.sample_rate
                chunks.append(rf.to_ndarray())
        for rf in resampler.resample(None) or []:
            chunks.append(rf.to_ndarray())
    if not chunks or not rate:
        return None
    data = np.concatenate(chunks, axis=1).astype(np.float32)
    if data.shape[0] == 1:
        data = np.concatenate([data, data], axis=0)
    shift = (video_start - (first_t if first_t is not None else video_start))
    n = int(round(abs(shift) * rate))
    if shift > 0 and n > 0:          # audio starts before the video: drop the lead-in
        data = data[:, n:]
    elif shift < 0 and n > 0:        # audio starts after the video: pad silence
        data = np.concatenate([np.zeros((data.shape[0], n), np.float32), data], axis=1)
    if max_seconds is not None:
        data = data[:, : int(round(max_seconds * rate))]
    return {"waveform": torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0), "sample_rate": int(rate)}


class H3RDSourceVideo:
    """Pick the video once. Length, orientation, render size and soundtrack are read from the file."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (_input_videos(), {"video_upload": True, "tooltip": "The source video (EDIT) or the motion clip (MOTION). Any frame rate; it is read on a 24 fps timeline."}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01, "tooltip": "Where to start in the video. 0 = from the beginning."}),
                "length_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01, "tooltip": "How much to render. 0 = everything from start_seconds to the end of the video."}),
                "render_size": (SIZE_MODES, {"default": SIZE_MODES[0], "tooltip": "auto picks portrait or landscape from the video itself (544x960 / 960x544 for 9:16 video)."}),
                "custom_width": ("INT", {"default": 544, "min": 64, "max": 2048, "step": 32}),
                "custom_height": ("INT", {"default": 960, "min": 64, "max": 2048, "step": 32}),
            }
        }

    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT", "INT", "INT", "INT", "INT", "AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("video_path", "source_seconds", "source_start_seconds", "width", "height", "ref_width", "ref_height", "audio", "fps", "info")
    FUNCTION = "read"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Reads length, orientation, render size and soundtrack from the picked video."

    @classmethod
    def IS_CHANGED(cls, video, start_seconds, length_seconds, render_size, custom_width, custom_height):
        p = resolve_input_path(video)
        try:
            st = os.stat(p)
            return f"{p}:{st.st_mtime_ns}:{st.st_size}:{start_seconds}:{length_seconds}:{render_size}:{custom_width}:{custom_height}"
        except Exception:
            return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        # only `video` is named here, so the error is reported once and the other inputs keep ComfyUI's own checks
        if not os.path.isfile(resolve_input_path(video)):
            return f"Video file not found in ComfyUI/input: {video}. Upload the video on this node (or pick another one)."
        return True

    def read(self, video, start_seconds, length_seconds, render_size, custom_width, custom_height):
        path = resolve_input_path(video)
        info = probe_video(path)
        n_total = info["frames_24"]
        first = int(round(float(start_seconds) * FPS))
        if first >= n_total:
            raise ValueError(f"start_seconds {start_seconds} is past the end of the video ({n_total / FPS:.2f} s)")
        n = n_total - first
        if float(length_seconds) > 0:
            n = min(n, max(int(round(float(length_seconds) * FPS)), 1))
        w, h = canvas_for(info["width"], info["height"], render_size, custom_width, custom_height)
        rw, rh = canvas_for(info["width"], info["height"], SIZE_MODES[0])
        audio = decode_audio(path, info["video_start"])
        if audio is None:
            audio = {"waveform": torch.zeros(1, 2, int(round((n_total / FPS + 1.0) * 48000))), "sample_rate": 48000}
            atxt = "no audio track (silence)"
        else:
            atxt = f"audio {audio['sample_rate']} Hz aligned to the first video frame"
            need = int(round((n_total / FPS + 1.0) * audio["sample_rate"]))  # + 1 s: the last segment samples past the end
            have = audio["waveform"].shape[-1]
            if have < need:  # a soundtrack shorter than the picture: silence after it (every segment needs its slice)
                pad = torch.zeros(audio["waveform"].shape[:-1] + (need - have,), dtype=audio["waveform"].dtype)
                audio = {"waveform": torch.cat([audio["waveform"], pad], dim=-1), "sample_rate": audio["sample_rate"]}
        orient = "portrait" if h > w else ("landscape" if w > h else "square")
        txt = (f"{os.path.basename(path)}: {info['width']}x{info['height']} {orient}, {info['fps']:.3f} fps, "
               f"{info['duration']:.3f} s = {n_total} frames at 24 fps · rendering {n} frames ({n / FPS:.3f} s) from {first / FPS:.3f} s · "
               f"canvas {w}x{h} · {atxt}")
        print("[H3RD Source] " + txt)
        return (path, n / FPS, first / FPS, w, h, rw, rh, audio, float(info["fps"]), txt)


def _to_canvas(rgb, w, h):
    """uint8 HxWx3 numpy -> float tensor hxwx3: centre-crop to the canvas aspect, then Lanczos resize."""
    H, W = rgb.shape[:2]
    target = w / float(h)
    if abs(W / float(H) - target) > 1e-3:
        if W / float(H) > target:
            cw = int(round(H * target))
            x0 = (W - cw) // 2
            rgb = rgb[:, x0:x0 + cw]
        else:
            ch = int(round(W / target))
            y0 = (H - ch) // 2
            rgb = rgb[y0:y0 + ch, :]
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(rgb), "RGB")
    if im.size != (w, h):
        im = im.resize((w, h), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0)


def _decode_slice_once(path, times, count, width, height, back):
    """One decode pass. `back` = seconds to seek before the first wanted frame (None = decode from the start).
    Returns (frames, real_count, ok); ok is False when the seek landed after the first wanted frame."""
    out = torch.empty((count, int(height), int(width), 3), dtype=torch.float32)  # filled in place: no 2x peak from a stack
    cache = {}
    real = 0
    with av.open(path) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        tb = float(vs.time_base)
        start_pts = vs.start_time if vs.start_time is not None else 0
        seek_t = 0.0 if back is None else max(times[0] - back, 0.0)
        if seek_t > 0:
            c.seek(int(seek_t / tb) + start_pts, stream=vs, backward=True, any_frame=False)

        def conv(frame):
            key = frame.pts
            if key in cache:
                return cache[key]
            rgb = frame.to_ndarray(format="rgb24")
            q = _rotation_quadrant(frame)
            if q:
                rgb = np.rot90(rgb, k=q, axes=(0, 1)).copy()
            t = _to_canvas(rgb, width, height)
            cache.clear()
            cache[key] = t
            return t

        prev = None  # (time, frame)
        first_t = None
        k = 0
        for frame in c.decode(vs):
            if frame.pts is None:
                continue
            t = (frame.pts - start_pts) * tb
            if first_t is None:
                first_t = t
                # a seek in a file without a seek index (.ts / .mts / .m2ts) can land after the wanted frames
                if seek_t > 0 and t > times[0] + 0.5 / FPS:
                    return out, 0, False
            while k < count and t >= times[k] - 1e-9:
                if prev is not None and (times[k] - prev[0]) < (t - times[k]) - 1e-6:  # nearest frame; exact ties take the later one
                    out[k] = conv(prev[1])
                else:
                    out[k] = conv(frame)
                k += 1
                real += 1
            if k >= count:
                break
            prev = (t, frame)
        if prev is None and k == 0:
            if seek_t > 0:
                return out, 0, False
            raise ValueError(f"no frames decoded from {os.path.basename(path)} at {times[0]:.3f} s")
        while k < count:   # past the end of the video: repeat the last frame (the shortened last segment)
            out[k] = conv(prev[1])
            k += 1
    return out, real, True


def decode_slice(path, first, count, width, height):
    """Frames first .. first+count-1 of the 24 fps timeline (t = k/24 from the first video frame),
    each the source frame nearest in time; frames past the end repeat the last frame."""
    if av is None:
        raise RuntimeError("H3RD Load Segment needs PyAV (the 'av' package that ComfyUI installs).")
    times = [(first + k) / float(FPS) for k in range(count)]
    for back in (1.0, 10.0, None):  # seek 1 s early; files without a seek index: 10 s early, then from the start
        out, real, ok = _decode_slice_once(path, times, count, width, height, back)
        if ok:
            return out, real
    raise ValueError(f"no frames decoded from {os.path.basename(path)} at {times[0]:.3f} s")


class H3RDLoadSegment:
    """Decodes exactly the frames of the current slice (24 fps timeline, nearest source frame),
    resized to the canvas. Frames past the end of the video repeat the last frame, so every consumer
    sees a full slice on the last, shortened segment."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"forceInput": True}),
                "skip_frames": ("INT", {"default": 0, "min": 0, "max": 10_000_000, "forceInput": True}),
                "frame_count": ("INT", {"default": 141, "min": 1, "max": 100_000, "forceInput": True}),
                "width": ("INT", {"default": 544, "min": 32, "max": 8192, "forceInput": True}),
                "height": ("INT", {"default": 960, "min": 32, "max": 8192, "forceInput": True}),
            },
            "optional": {
                "match_size": ("IMAGE", {"tooltip": "If connected, frames are loaded at this image's size instead of width x height (used to paste the source back at the finished size)."}),
                "mirror_from": ("INT", {"default": -1, "min": -1, "max": 10_000_000, "forceInput": True,
                                        "tooltip": "Not used (2.3.3): kept so 2.3.1 / 2.3.2 workflow files load. The render never runs past the end of the video."}),
                # 2.4.0 CUT SCENES: the planner's slice_real_frames — the frames of this slice inside its shot
                "real_frames": ("INT", {"default": -1, "min": -1, "max": 100_000, "forceInput": True,
                                        "tooltip": "From the SEGMENT PLANNER (CUT SCENES): frames after this many repeat the last one, so a "
                                                   "segment never shows the next shot. Not wired / -1 = the whole slice."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "load"
    CATEGORY = "H3RD/long edit"

    def load(self, video_path, skip_frames, frame_count, width, height, match_size=None, mirror_from=-1, real_frames=-1):
        if match_size is not None:
            height, width = int(match_size.shape[1]), int(match_size.shape[2])
        skip, count = int(skip_frames), int(frame_count)
        keep = int(real_frames) if real_frames is not None else -1
        shot_end = 0 < keep < count
        # 2.3.3: mirror_from is ignored (2.3.1's backwards play for a longer AUDIO 1 is removed)
        images, real = decode_slice(video_path, skip, keep if shot_end else count, int(width), int(height))
        if shot_end:   # 2.4.0: the shot ends inside the slice — its last frame fills the rest (cut off after the render)
            images = torch.cat([images, images[-1:].expand(count - keep, -1, -1, -1)], dim=0).contiguous()
        pad = int(frame_count) - real
        info = (f"{os.path.basename(video_path)}: timeline frames [{skip_frames}, {skip_frames + frame_count}) at {width}x{height}"
                + (f" · last {pad} frames repeat the {'last frame of the shot (CUT SCENES)' if shot_end else 'end of the video'}"
                   if pad > 0 else ""))
        print("[H3RD LoadSegment] " + info)
        return (images, info)


# --------------------------------------------------------------------------------------
# 2.1 — workflow-01 structure: a separate RESOLUTION PRESET, VIDEO 3 + AUDIO 1 voiceover
# --------------------------------------------------------------------------------------
# (name, width, height). Multiples of 32, classes by the short edge as H3 itself defines them
# (core adapt_canvas: 768 short edge, area capped at 768x1344 -> 1:1 = 768x768, 9:16 = 768x1344).
# "Test" = the size every chain test ran at on a 24 GB card.
PRESETS = [
    ("Test · Portrait 544x960", 544, 960),
    ("Test · Landscape 960x544", 960, 544),
    ("Test · Square 544x544", 544, 544),
    ("720p · Portrait 704x1248", 704, 1248),
    ("720p · Landscape 1248x704", 1248, 704),
    ("720p · Square 704x704", 704, 704),
    ("Native 768p · Portrait 768x1344", 768, 1344),
    ("Native 768p · Landscape 1344x768", 1344, 768),
    ("Native 768p · Square 768x768", 768, 768),
    ("Custom · custom_width x custom_height", None, None),
]
PRESET_NAMES = [p[0] for p in PRESETS]
REF_SIZES = ["auto · test size for 720p / native (less VRAM)", "same as the render size"]
LOW_VRAM_AREA = 600_000   # above this the 24 GB card needs the low-VRAM attention / chunked feed-forward patches


def _area_canvas(w, h, area):
    """The canvas with the aspect of w x h and about `area` pixels, multiples of 32."""
    r = w / float(h)
    hh = math.sqrt(area / r)
    return max(32, int(round(r * hh / 32.0)) * 32), max(32, int(round(hh / 32.0)) * 32)


class H3RDResolutionPreset:
    """Render size for the whole chain, like workflow 01's RESOLUTION PRESET. Also gives the size the
    source slice is fed to the model as <Video 3> (test size for 720p / native: the reference video
    then costs no more than in a test render) and switches the low-VRAM patches on for big sizes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "preset": (PRESET_NAMES, {"default": PRESET_NAMES[0],
                                      "tooltip": "Test = fast drafts (tested on 24 GB). 720p = sharper, about 1.5x the time per step. Native 768p = H3's own size, the best quality, about 2x the time per step; needs the launch flags in the note. Pick the orientation of your video: a different shape is centre-cropped, never squeezed."}),
            "custom_width": ("INT", {"default": 544, "min": 256, "max": 2048, "step": 32}),
            "custom_height": ("INT", {"default": 960, "min": 256, "max": 2048, "step": 32}),
            "reference_video_size": (REF_SIZES, {"default": REF_SIZES[0],
                                                 "tooltip": "Size of the source slice given to the model as <Video 3>. auto = the test size for 720p / native renders (the usual practice; saves VRAM and time). It never changes the render size."}),
        }}

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "BOOLEAN", "STRING")
    RETURN_NAMES = ("width", "height", "ref_width", "ref_height", "low_vram", "info")
    FUNCTION = "pick"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Render size presets: test / 720p / native 768p in portrait, landscape and square."

    def pick(self, preset, custom_width, custom_height, reference_video_size):
        w, h = dict((p[0], (p[1], p[2])) for p in PRESETS).get(preset, (None, None))
        if w is None:
            w, h = int(custom_width) // 32 * 32, int(custom_height) // 32 * 32
        rw, rh = w, h
        if reference_video_size == REF_SIZES[0] and w * h > CANVAS_544 * 1.15:
            rw, rh = _area_canvas(w, h, CANVAS_544)
        low = w * h > LOW_VRAM_AREA
        info = (f"render {w}x{h} ({w * h / 1e6:.2f} MP) · <Video 3> fed at {rw}x{rh}"
                + (" · low-VRAM attention + chunked feed-forward ON" if low else ""))
        print("[H3RD Resolution] " + info)
        return (w, h, rw, rh, low, info)


def _stereo(wf):
    """[C, S] -> [2, S]."""
    if wf.shape[0] == 1:
        return wf.repeat(2, 1)
    if wf.shape[0] > 2:
        return wf[:2].clone()
    return wf


class H3RDSourceEditVideo:
    """VIDEO 3 — the source video of the edit (workflow 01's Video 3 slot), read on the 24 fps timeline.
    2.3.4: audio_1_auto ON = Video 3's own sound is AUDIO 1, by itself (what the user did by hand: export the sound of
    Video 3 and load it on AUDIO 1 — the video is steadier that way). A file loaded on AUDIO 1 replaces it. OFF (and
    every older workflow file) = AUDIO 1 only from a loaded file; muted, the model hears Video 3's sound as Video 3's."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (_input_videos(), {"video_upload": True, "tooltip": "The video to edit. Any frame rate; it is read on a 24 fps timeline."}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01, "tooltip": "Where to start in the video. 0 = from the beginning."}),
                "length_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01, "tooltip": "How much to render. 0 = everything from start_seconds to the end of the video."}),
                # 2.3.2: no longer used and hidden in the editor (kept so older workflow files load unchanged): with AUDIO 1
                # muted the model always hears Video 3's own sound, as in workflow 01; with AUDIO 1 on, only AUDIO 1
                "sound_to_model": ("BOOLEAN", {"default": True, "label_on": "not used (2.3.2)", "label_off": "not used (2.3.2)",
                                               "tooltip": "2.3.2: not used. AUDIO 1 muted: the model hears Video 3's own sound (as workflow 01). "
                                                          "AUDIO 1 on: the model hears AUDIO 1 only."}),
            },
            "optional": {
                "voiceover": ("AUDIO", {"tooltip": "AUDIO 1. Starts with the first rendered frame; the model hears it and it is the final "
                                                   "soundtrack, exactly as the file (cut at the end of the video). Muted = the video's own sound is kept."}),
                # 2.3.4: optional (default OFF) so older workflow files keep their AUDIO 1 exactly; the 2.3.4 workflow sets it ON
                "audio_1_auto": ("BOOLEAN", {"default": False, "label_on": "ON — Video 3's own sound is AUDIO 1",
                                             "label_off": "OFF — AUDIO 1 only from a file",
                                             "tooltip": "ON: Video 3's own sound is AUDIO 1, by itself — the model hears it as AUDIO 1 and it is the "
                                                        "final soundtrack (the same as exporting the sound of Video 3 and loading it on AUDIO 1). A file "
                                                        "loaded on AUDIO 1 replaces it. OFF: AUDIO 1 only from a loaded file."}),
                # 2.4.0: CUT SCENES (optional, default OFF: older workflow files and continuous videos render exactly as before)
                "cut_scenes": ("BOOLEAN", {"default": False, "label_on": "ON — the video has cuts: every shot renders on its own",
                                           "label_off": "OFF — one continuous shot",
                                           "tooltip": "ON for a video with cuts (hard cuts or jump cuts). The cuts are found by themselves; every "
                                                      "cut becomes a segment boundary and each shot starts fresh, so H3 never renders across a "
                                                      "cut. A found shot of under 6 frames (0.25 s: black frames, a long flash, a cut right "
                                                      "before the end) is not rendered on its own: it stays with the shot beside it. OFF: one "
                                                      "continuous shot, exactly as 2.3.4 (if Video 3 seems to have cuts, the info "
                                                      "says so). Use a new project name when you switch it."}),
                "cut_detection": (CUT_DETECTION, {"default": CUT_DETECTION[0],
                                                  "tooltip": "normal: hard cuts and clear jump cuts. sensitive: also very small jump cuts in calm "
                                                             "footage (fast movement can be taken for a cut). strict: only clear cuts. In every "
                                                             "mode a flash of up to 4 frames, a moderate change of the light (lamp, exposure, "
                                                             "white balance) and slow motion made of repeated frames are not cuts."}),
                "cut_times": ("STRING", {"default": "", "tooltip": "Empty = the cuts are found by themselves. To correct them: +4.2 adds a cut "
                                                                  "at 4.2 s, -9.75 takes out the found cut nearest to 9.75 s (at most 0.25 s "
                                                                  "away). A plain list without + or - (4.2, 9.75) replaces the search: exactly "
                                                                  "these cuts are used. Seconds of Video 3. The info line names every typed "
                                                                  "time that is not used, and why."}),
                # 2.4.2: AUDIO 1 MODE (not connected in older workflow files = copy the file, exactly as before)
                "new_voice": ("BOOLEAN", {"forceInput": True, "tooltip": "From AUDIO 1 MODE. ON = new voice: the character speaks the "
                                                                         "words of the AUDIO 1 file and the final sound is the voice H3 "
                                                                         "makes from it (as workflow 01). Not connected / OFF = copy "
                                                                         "the file, exactly as before."}),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT", "AUDIO", "AUDIO", "AUDIO", "STRING", "BOOLEAN", "BOOLEAN", "FLOAT", "STRING", "INT", "BOOLEAN",
                    "STRING")
    RETURN_NAMES = ("video_path", "source_seconds", "source_start_seconds", "video3_sound", "voiceover_sound", "final_sound",
                    "soundtrack_file", "voiceover_on", "video3_sound_off", "fps", "info", "mirror_from", "h3_sound", "cuts")
    FUNCTION = "read"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = ("Video 3 (source edit) + optional Audio 1: length, fps and sound read from the files. 2.3.4: audio_1_auto ON = "
                   "Video 3's own sound is AUDIO 1 by itself (a loaded AUDIO 1 file replaces it). 2.3.3: as 2.3.0 — AUDIO 1 on: the model "
                   "hears AUDIO 1 only and it is the final soundtrack, exactly as the file; AUDIO 1 muted: the model hears Video 3's own "
                   "sound (2.3.2). The outputs mirror_from (always -1) and h3_sound (always off) are kept for older workflow files.")

    @classmethod
    def IS_CHANGED(cls, video, start_seconds, length_seconds, sound_to_model=True, audio_1_auto=False, cut_scenes=False,
                   cut_detection="normal", cut_times="", **kwargs):
        # the voiceover is an upstream node: ComfyUI's cache key already follows it
        p = resolve_input_path(video)
        try:
            st = os.stat(p)
            return (f"{p}:{st.st_mtime_ns}:{st.st_size}:{start_seconds}:{length_seconds}:{sound_to_model}:{audio_1_auto is True}:"
                    f"{cut_scenes is True}:{cut_detection}:{cut_times}")
        except Exception:
            return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        if not os.path.isfile(resolve_input_path(video)):
            return f"Video file not found in ComfyUI/input: {video}. Upload the video on this node (or pick another one)."
        return True

    def read(self, video, start_seconds, length_seconds, sound_to_model=True, voiceover=None, audio_1_auto=False, cut_scenes=False,
             cut_detection="normal", cut_times="", new_voice=None, prompt=None, unique_id=None):
        new_voice = new_voice is True         # 2.4.2: only a real ON from AUDIO 1 MODE
        audio_1_auto = audio_1_auto is True   # only a real ON (an older file's misplaced upload value never switches it on)
        cut_on = cut_scenes is True           # 2.4.0: the same for CUT SCENES
        path = resolve_input_path(video)
        info = probe_video(path)
        n_total = info["frames_24"]
        first = int(round(float(start_seconds) * FPS))
        if first >= n_total:
            raise ValueError(f"start_seconds {start_seconds} is past the end of the video ({n_total / FPS:.2f} s)")
        n = n_total - first
        if float(length_seconds) > 0:
            n = min(n, max(int(round(float(length_seconds) * FPS)), 1))
        timeline_s = n_total / FPS + 1.0   # + 1 s: the last segment samples past the end
        sound = decode_audio(path, info["video_start"])
        has_sound = sound is not None
        if sound is None:
            sound = {"waveform": torch.zeros(1, 2, int(round(timeline_s * 48000))), "sample_rate": 48000}
            atxt = "Video 3 has no sound (silence)"
        else:
            atxt = f"Video 3 sound {sound['sample_rate']} Hz aligned to the first video frame"
            need = int(round(timeline_s * sound["sample_rate"]))
            have = sound["waveform"].shape[-1]
            if have < need:
                pad = torch.zeros(sound["waveform"].shape[:-1] + (need - have,), dtype=sound["waveform"].dtype)
                sound = {"waveform": torch.cat([sound["waveform"], pad], dim=-1), "sample_rate": sound["sample_rate"]}
        final, soundtrack, vo_on, vo_sound = sound, path, False, None
        h3_sound = False                      # 2.4.2 new voice: the soundtrack is the sound H3 makes with the lips
        # 2.4.5: AUDIO 1 — NEW VOICE set to `Video 3's own voice`: the node sends no sound, only this marker
        own_voice = new_voice and isinstance(voiceover, dict) and voiceover.get("h3rd_own_voice") is True
        if own_voice and not has_sound:
            raise ValueError("AUDIO 1 — NEW VOICE is set to Video 3's own voice, but Video 3 has no sound. Pick a voice file on "
                             "that node, or mute it (select it, Ctrl+M).")
        if new_voice and not own_voice and not (voiceover is not None and voiceover.get("waveform") is not None):
            raise ValueError("AUDIO 1 MODE is `new voice`, but no file is loaded on AUDIO 1. Switch the AUDIO 1 loader on "
                             "(select it, Ctrl+M) and pick the voice file, or set AUDIO 1 MODE back to `copy the file`.")
        if own_voice:
            # The voice is Video 3's own sound from the first rendered frame on, cut where the render ends — what
            # audio_1_auto puts on AUDIO 1, sample-aligned for any start_seconds. The model hears it as the voice and
            # makes the lips for the script. The final soundtrack is Video 3's own sound itself, sample-exact: h3_sound
            # stays off. (H3's own re-speaking of it is not used: at the start of a shot it can begin with a made-up
            # syllable or a garbled word — measured on a video with cuts, 2026-11-19 — and the original has none.)
            sr = int(sound["sample_rate"])
            wf = _stereo(sound["waveform"][0].detach().float().cpu())
            total = int(round(timeline_s * sr))
            off = int(round(first / FPS * sr))
            keep = max(min(int(round(n / FPS * sr)), wf.shape[-1] - off, total - off), 0)
            out = torch.zeros(2, total, dtype=torch.float32)
            out[:, off:off + keep] = wf[:, off:off + keep]
            final = {"waveform": out.unsqueeze(0), "sample_rate": sr}
            # for NEW VOICE words: the whole sound times the script (it holds the whole video's words), the span is the
            # rendered part
            vo_sound, vo_on = dict(final, h3rd_whole=sound, h3rd_span=(first / FPS, (first + n) / FPS)), True
            soundtrack = self._write_soundtrack(out, sr, path, first, n)
            atxt += (" · AUDIO 1 ON = Video 3's own voice (no file): the model hears it as the voice and the person speaks the "
                     "script with lips made for it; the final soundtrack is Video 3's own sound, sample-exact")
        elif voiceover is not None and voiceover.get("waveform") is not None:
            # 2.3.3: as 2.3.0 — the model hears AUDIO 1 only, and it is the final soundtrack exactly as the file (2.3.1's
            # comparison with Video 3's sound, 2.3.1's longer render and 2.3.2's H3 sound are removed)
            sr = int(voiceover["sample_rate"])
            wf = voiceover["waveform"][0].detach().float().cpu()
            wf = _stereo(wf)
            vo_s = wf.shape[-1] / float(sr)
            total = int(round(timeline_s * sr))
            off = int(round(first / FPS * sr))            # the voiceover starts with the first rendered frame
            keep = min(wf.shape[-1], max(int(round(n / FPS * sr)), 0))
            out = torch.zeros(2, total, dtype=torch.float32)
            out[:, off:off + keep] = wf[:, :keep]
            final = {"waveform": out.unsqueeze(0), "sample_rate": sr}
            vo_sound, vo_on = final, True
            h3_sound = new_voice
            soundtrack = self._write_soundtrack(out, sr, path, first, n, prefix=(H3_SOUND_PREFIX if h3_sound else "voiceover_"))
            atxt += (f" · AUDIO 1 ON{' (a loaded file: it replaces the automatic Video 3 sound)' if audio_1_auto else ''} ({vo_s:.2f} s, {sr} Hz"
                     + (f"; longer than the render, cut at {n / FPS:.2f} s" if vo_s > n / FPS + 0.05 else
                        (f"; silence after {vo_s:.2f} s" if vo_s < n / FPS - 0.05 else "")) + "): " + ("NEW VOICE — the model hears AUDIO 1 as the voice, the character speaks the script, and the final soundtrack is "
                                  "the sound H3 makes with the lips, segment by segment (as workflow 01)" if h3_sound else
                                  "the model hears AUDIO 1 and it is the final soundtrack, exactly as the file"))
        elif audio_1_auto:
            # 2.3.4: Video 3's own sound is AUDIO 1 — exactly what loading its exported sound on AUDIO 1 did, but sample-aligned
            # to the first video frame: AUDIO 1 starts with the first rendered frame, so it is Video 3's sound from there on.
            # 2.3.5 (the user asked: one rule): a Video 3 without sound gives AUDIO 1 as silence of its length, like loading a
            # silent file of that length on AUDIO 1 — AUDIO 1 is always on while audio_1_auto is
            sr = int(sound["sample_rate"])
            wf = _stereo(sound["waveform"][0].detach().float().cpu())
            total = int(round(timeline_s * sr))
            off = int(round(first / FPS * sr))
            keep = max(min(int(round(n / FPS * sr)), wf.shape[-1] - off, total - off), 0)
            out = torch.zeros(2, total, dtype=torch.float32)
            out[:, off:off + keep] = wf[:, off:off + keep]
            final = {"waveform": out.unsqueeze(0), "sample_rate": sr}
            vo_sound, vo_on = final, True
            soundtrack = self._write_soundtrack(out, sr, path, first, n)
            if has_sound:
                atxt += (" · AUDIO 1 = Video 3's own sound (automatic): the model hears it as AUDIO 1 and it is the final soundtrack "
                         "(as when you load the sound of Video 3 on AUDIO 1)")
            else:
                atxt += (f" · AUDIO 1 = silence of Video 3's length (automatic, Video 3 has no sound): the model hears it as AUDIO 1 "
                         f"and the final video is silent (as when you load a silent file of {n / FPS:.2f} s on AUDIO 1)")
        else:
            atxt += " · AUDIO 1 muted: the model hears Video 3's own sound and it is the final soundtrack (as workflow 01)"
        orient = "portrait" if info["height"] > info["width"] else ("landscape" if info["width"] > info["height"] else "square")
        cuts_out, ctxt = self._cuts(path, info, first, n, cut_on, cut_detection, cut_times)
        txt = (f"{os.path.basename(path)}: {info['width']}x{info['height']} {orient}, {info['fps']:.3f} fps, "
               f"{info['duration']:.3f} s = {n_total} frames at 24 fps · rendering {n} frames ({n / FPS:.3f} s) from {first / FPS:.3f} s · {atxt}"
               f" · {ctxt}")
        print("[H3RD Video 3] " + txt)
        # video3_sound_off: AUDIO 1 on -> only AUDIO 1 reaches the model (2.3.0); AUDIO 1 muted -> Video 3's sound does (2.3.2)
        return (path, n / FPS, first / FPS, sound, vo_sound, final, soundtrack, vo_on, bool(vo_on), float(info["fps"]), txt, -1,
                bool(h3_sound), cuts_out)

    @staticmethod
    def _cuts(path, info, first, n, cut_on, detection, typed):
        """2.4.0 CUT SCENES -> (the planner's cuts string, info text). ON: the cuts typed in cut_times, else the ones found;
        a failure stops the run (the user asked for cut handling). OFF: the search only feeds an info line; a failure is
        silent and nothing else changes.
        2.4.1: cut_times with a + or - in front of a time corrects the found cuts instead of replacing them (+4.2 adds a
        cut, -9.75 takes out the found cut nearest to 9.75 s) — one missed cut no longer means typing all of them. A plain
        list replaces the search exactly as before. The info names every typed time that is not used and why (2.4.0
        dropped it without a word), and the found cuts that are left out because the shot would be a sliver."""
        from .h3rd_cuts import MIN_SHOT_FRAMES, correct_cuts, detect_cuts, encode, is_correction, parse_times
        typed = str(typed or "").strip()
        unused, left_out = [], []
        if cut_on and typed and not is_correction(typed):   # a typo stops the run with a clear message
            frames = parse_times(typed, first, n, unused)
            how = "typed in cut_times"
        else:
            try:
                found, took, left_out = detect_cuts(path, first, n, info["width"], info["height"], detection)
            except Exception as e:
                if cut_on:
                    raise RuntimeError(f"CUT SCENES could not search Video 3 for cuts ({type(e).__name__}: {e}). Type the cut times in "
                                       f"cut_times (seconds of Video 3, e.g. 4.2, 9.75"
                                       + (" — all of them, without + or -" if typed else "") + "), or switch CUT SCENES off.")
                print(f"[H3RD Video 3] cut search skipped ({type(e).__name__}: {e})")
                return encode(False, []), "CUT SCENES OFF"
            frames = [int(k) for k, *_ in found]
            mode = f"{str(detection).split()[0]}{f', {took:.1f} s' if took else ''}"
            how = f"found ({mode})"
            if cut_on and typed:                             # + / - entries: the found cuts, corrected
                frames, added, removed, unused = correct_cuts(typed, frames, first, n, [k for k, *_ in left_out])
                how = f"(found: {mode}; cut_times: {added} added, {removed} taken out)"
        at = ", ".join(f"{(first + k) / FPS:.2f}" for k in frames)
        if cut_on:
            txt = (f"CUT SCENES ON: {len(frames)} cut{'s' if len(frames) != 1 else ''} {how}"
                   + (f" at {at} s -> {len(frames) + 1} shots, each rendered on its own" if frames else " — one shot, rendered as usual"))
            if unused:
                txt += " · cut_times not used: " + ", ".join(unused)
            slivers = [int(k) for k, *_ in left_out if int(k) not in frames]
            if slivers:
                txt += (f" · {len(slivers)} found cut{'s' if len(slivers) != 1 else ''} left out (at "
                        f"{', '.join(f'{(first + k) / FPS:.2f}' for k in slivers)} s): a shot of under {MIN_SHOT_FRAMES} frames "
                        f"is not rendered on its own")
        else:
            txt = "CUT SCENES OFF" + (f" — Video 3 seems to have {len(frames)} cut{'s' if len(frames) != 1 else ''} (at {at} s): for a video "
                                      f"with cuts switch CUT SCENES on and use a new project name" if frames else "")
        return encode(cut_on, frames), txt

    @staticmethod
    def _write_soundtrack(wf, sr, video_path, first, n, prefix="voiceover_"):
        """The voiceover on the source timeline as a WAV, for the final mux (survives restarts). 2.4.2: named h3sound_...
        in new voice mode — the stitch then joins the sound H3 made with every segment instead."""
        import hashlib
        from .h3rd_stitch import _write_wav
        h = hashlib.sha1()
        h.update(wf.numpy().tobytes())
        h.update(f"{os.path.basename(video_path)}|{first}|{n}|{sr}".encode())
        base = folder_paths.get_output_directory() if folder_paths else os.path.abspath("output")
        d = os.path.join(base, "h3_chain", "_soundtracks")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{prefix}{h.hexdigest()[:16]}.wav")
        if not os.path.isfile(p):
            _write_wav({"waveform": wf, "sample_rate": sr}, p)
        return p


class H3RDAudioSlice:
    """The part of a sound for this segment. No sound in (a muted AUDIO 1) = no sound out, so the
    prompt node simply gets no <Audio 1>. `off` ON = no sound out (the Video 3 sound is not given to
    the model while a voiceover is on: one voice to lip-sync to). Silence pads a slice that runs
    past the end."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 360000.0, "forceInput": True}),
            "duration_seconds": ("FLOAT", {"default": 5.875, "min": 0.0, "max": 36000.0, "forceInput": True}),
        }, "optional": {"audio": ("AUDIO",), "off": ("BOOLEAN", {"forceInput": True})}}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "cut"
    CATEGORY = "H3RD/long edit"

    def cut(self, start_seconds, duration_seconds, audio=None, off=False):
        if audio is None or off:
            return (None,)
        sr = int(audio["sample_rate"])
        wf = audio["waveform"]
        a = int(round(float(start_seconds) * sr))
        n = max(int(round(float(duration_seconds) * sr)), 1)
        piece = wf[..., a:a + n]
        if piece.shape[-1] < n:
            pad = torch.zeros(piece.shape[:-1] + (n - piece.shape[-1],), dtype=wf.dtype)
            piece = torch.cat([piece, pad], dim=-1)
        return ({"waveform": piece.contiguous(), "sample_rate": sr},)


NODE_CLASS_MAPPINGS = {
    "H3RDSourceVideo": H3RDSourceVideo,
    "H3RDLoadSegment": H3RDLoadSegment,
    "H3RDResolutionPreset": H3RDResolutionPreset,
    "H3RDSourceEditVideo": H3RDSourceEditVideo,
    "H3RDAudioSlice": H3RDAudioSlice,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RDSourceVideo": "H3RD Source Video (reads length + size)",
    "H3RDLoadSegment": "H3RD Load Segment Frames",
    "H3RDResolutionPreset": "H3RD Resolution Preset (test / 720p / native)",
    "H3RDSourceEditVideo": "H3RD Video 3 · Source Edit (+ Audio 1 voiceover)",
    "H3RDAudioSlice": "H3RD Audio Slice (this segment)",
}
