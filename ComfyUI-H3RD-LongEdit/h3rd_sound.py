"""2.4.2: NEW VOICE (AUDIO 1 MODE) — the soundtrack is the sound H3 made together with the lips, as in workflow 01.

Why. H3 gets AUDIO 1 as a reference: ComfyUI 0.43 packs it before the new video and the new sound on the model's time
axis (PackedLayout), the same way it packs Video 3. Nothing ties a moment of AUDIO 1 to the same moment of the new
video, so H3 speaks AUDIO 1 again on its own clock, in its own sound track, and moves the lips with that track (the
picture and the sound are made together). Workflow 01 keeps that track as the video's sound (its
H3SourceEditAudioPriority: "Audio 1 or Audio 2 ... keeps H3 native/generated output audio"). Measured on the user's
workflow 01 render with a new voice (00179): the mouth follows that track (no delay) and the track is not in time with
the voice file — the file under the picture cannot fit.

History. 2.3.2 had exactly this sound path (this file is its SEGMENT SOUND and stitch code) and 2.3.3 took it out again
because the lips still did not follow a new script: the other half was missing — the spoken words in the prompt
(h3rd_voice, 2.4.2). 2.3.2 switched it on by comparing AUDIO 1 with Video 3's sound; 2.4.2 has a switch instead
(AUDIO 1 MODE -> VIDEO 3 new_voice -> h3_sound).

What happens in `new voice` mode (h3_sound = True):
  * SEGMENT SOUND (render): the segment file gets the sound decoded from the render's own latent, for its delivered
    frames — the sound its lips were made with.
  * SEGMENT SOUND (finish): motion / face refine keep the render's sound, as workflow 01 does (motion refine starts
    from it, face refine locks it), and their files carry it too.
  * The stitch joins the segments' own sound (the project's soundtrack file is named h3sound_..., which tells it so).
`copy the file` (the default), AUDIO 1 automatic or muted: h3_sound is False, SEGMENT SOUND hands on the very sound it
was given, the latent and the audio VAE are never asked for, and the stitch does what 2.4.1 does.
"""
import os

import numpy as np
import torch

from .h3rd_common import FPS, run_ffmpeg

SOUND_PREFIX = "h3sound_"   # the project's soundtrack file: "join the segments' own sound"
STITCH_SR = 48000           # the rate the stitch joins the segment sounds at
JOIN_FADE_S = 0.002         # 2 ms out / in at every join: no click where two segments' sounds meet


def is_h3_soundtrack(path):
    return bool(path) and os.path.basename(str(path)).startswith(SOUND_PREFIX)


def decode_h3_audio(vae, samples):
    """The sound of an H3 audio + video latent, exactly as ComfyUI's VAE Decode Audio gives it."""
    if not callable(getattr(vae, "decode", None)):
        import nodes   # the CPU test kit's stand-in VAE (no model): its stand-in decoder
        si = getattr(nodes, "NODE_CLASS_MAPPINGS", {}).get("SI_VAEDecodeAudio")
        if si is None:
            raise ValueError("AUDIO VAE: this is not an audio VAE (pick minimax_h3_audio_vae_fp32 on AUDIO VAE)")
        return si().run(samples=samples, vae=vae)[0]
    try:
        from comfy_extras.nodes_audio import vae_decode_audio
        return vae_decode_audio(vae, samples)
    except ImportError:   # ComfyUI before the helper: the same steps
        lat = samples["samples"]
        if getattr(lat, "is_nested", False):
            lat = lat.unbind()[-1]
        audio = vae.decode(lat).movedim(-1, 1)
        std = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
        std[std < 1.0] = 1.0
        audio = audio / std
        sr = getattr(vae, "audio_sample_rate_output", getattr(vae, "audio_sample_rate", 44100))
        return {"waveform": audio, "sample_rate": int(sr)}


def cut(audio, start_s, dur_s):
    """[start_s, start_s + dur_s) of an AUDIO, exactly dur_s long (silence where the sound is shorter)."""
    wf = audio["waveform"]
    if wf.dim() == 2:
        wf = wf.unsqueeze(0)
    sr = int(audio["sample_rate"])
    a, n = int(round(float(start_s) * sr)), max(int(round(float(dur_s) * sr)), 0)
    out = torch.zeros(wf.shape[0], wf.shape[1], n, dtype=wf.dtype)
    lo, hi = max(a, 0), min(a + n, wf.shape[-1])
    if hi > lo:
        out[..., lo - a:hi - a] = wf[..., lo:hi]
    return {"waveform": out, "sample_rate": sr}


class H3RDSegmentSound:
    """The sound of one segment's file. NEW VOICE (h3_sound): the sound H3 made with this segment's lips, decoded from its
    latent, for the delivered frames — as workflow 01 keeps H3's own sound. Otherwise final_sound (AUDIO 1, or Video 3's
    own sound) is handed on as it is, and nothing is decoded."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "final_sound": ("AUDIO", {"tooltip": "AUDIO 1 or Video 3's own sound, cut to this segment: handed on unless AUDIO 1 MODE is new voice."}),
                "h3_sound": ("BOOLEAN", {"forceInput": True, "tooltip": "From VIDEO 3: AUDIO 1 MODE is new voice."}),
                "skip_frames": ("INT", {"forceInput": True, "tooltip": "Frames of the latent before the first delivered frame (the replay head)."}),
                "frames": ("INT", {"forceInput": True, "tooltip": "Delivered frames of this segment."}),
            },
            "optional": {
                "av_latent": ("LATENT", {"lazy": True, "tooltip": "The segment's audio + video latent: the render's output, or its saved chain latent."}),
                "audio_vae": ("VAE", {"lazy": True}),
                "extra_skip": ("INT", {"forceInput": True, "tooltip": "Added to skip_frames (the planner's delivery offset)."}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "info")
    FUNCTION = "sound"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = ("AUDIO 1 MODE new voice -> the segment's sound is the sound H3 made with its lips (as workflow 01); "
                   "otherwise AUDIO 1 / Video 3's own sound, handed on as it is.")

    def check_lazy_status(self, final_sound=None, h3_sound=False, skip_frames=0, frames=0, av_latent=None, audio_vae=None, extra_skip=0):
        if h3_sound is not True:
            return []
        return [k for k, v in (("av_latent", av_latent), ("audio_vae", audio_vae)) if v is None]

    def sound(self, final_sound, h3_sound=False, skip_frames=0, frames=0, av_latent=None, audio_vae=None, extra_skip=0):
        if h3_sound is not True:
            return (final_sound, "AUDIO 1 / Video 3's own sound (handed on as it is)")
        if av_latent is None or audio_vae is None:
            raise ValueError("SEGMENT SOUND: AUDIO 1 MODE is new voice, but the segment latent or the AUDIO VAE is not connected")
        full = decode_h3_audio(audio_vae, av_latent)
        skip = int(skip_frames or 0) + int(extra_skip or 0)
        n = int(frames or 0)
        out = cut(full, skip / float(FPS), n / float(FPS))
        have = full["waveform"].shape[-1] / float(full["sample_rate"])
        info = (f"new voice: this segment's sound is the sound H3 made with its lips (as workflow 01) — frames "
                f"[{skip}, {skip + n}) of the latent's {have:.2f} s, {full['sample_rate']} Hz")
        print("[H3RD Sound] " + info)
        return (out, info)


# --------------------------------------------------------------------------------------------------------------------
# the stitch: the segments' own sound, joined sample-exact
# --------------------------------------------------------------------------------------------------------------------
def file_sound(path, ff, sr=STITCH_SR):
    """A video file's sound as float32 (2, samples) at sr, from the first video frame (None: the file has no sound)."""
    r = run_ffmpeg([ff, "-v", "error", "-i", path, "-map", "0:a:0", "-vn", "-af", "aresample=async=1:first_pts=0",
                    "-ac", "2", "-ar", str(int(sr)), "-f", "f32le", "-"])
    if r.returncode != 0 or not r.stdout:
        return None
    x = np.frombuffer(r.stdout, dtype="<f4")
    return x[:len(x) // 2 * 2].reshape(-1, 2).T.copy()


def join_sounds(parts, sr=STITCH_SR):
    """Concatenate (2, n) float arrays, with a 2 ms fade out / in at every join."""
    k = int(round(JOIN_FADE_S * sr))
    parts = [np.array(p, dtype=np.float32, copy=True) for p in parts]
    for i in range(1, len(parts)):
        a, b = parts[i - 1], parts[i]
        if k > 0 and a.shape[1] > 2 * k and b.shape[1] > 2 * k:
            a[:, -k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
            b[:, :k] *= np.linspace(0.0, 1.0, k, dtype=np.float32)
    return np.concatenate(parts, axis=1) if parts else np.zeros((2, 0), np.float32)


def write_wav(x, sr, path):
    from .h3rd_stitch import _write_wav
    return _write_wav({"waveform": torch.from_numpy(np.ascontiguousarray(x)), "sample_rate": int(sr)}, path)


def segments_sound_wav(files, counts, ff, wav_path, sr=STITCH_SR):
    """The sound of every segment file, each cut / padded to exactly its frames, joined. -> (seconds, notes)."""
    parts, notes = [], []
    for p, c in zip(files, counts):
        n = int(round(int(c) / float(FPS) * sr))
        x = file_sound(p, ff, sr)
        y = np.zeros((2, n), np.float32)
        if x is None:
            notes.append(f"{os.path.basename(p)} has no sound: silence there")
        else:
            m = min(n, x.shape[1])
            y[:, :m] = x[:, :m]
            if x.shape[1] + int(0.05 * sr) < n:
                notes.append(f"{os.path.basename(p)}: its sound ends {(n - x.shape[1]) / sr:.2f} s before its last frame (silence there)")
        parts.append(y)
    full = join_sounds(parts, sr)
    write_wav(np.clip(full, -1.0, 1.0), sr, wav_path)
    return full.shape[1] / float(sr), notes


NODE_CLASS_MAPPINGS = {"H3RDSegmentSound": H3RDSegmentSound}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDSegmentSound": "H3RD Segment Sound (new voice: the sound H3 made with the lips)"}
