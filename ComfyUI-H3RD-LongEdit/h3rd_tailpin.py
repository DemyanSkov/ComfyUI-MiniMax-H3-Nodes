"""2.2.6 — re-rendering one segment (TAIL PIN, group 05). Taken unchanged from 2.2.4; 2.2.4's TIMING LOCK and
2.2.5's TIMING DRAFT are gone.

SEGMENT REVIEW can render one segment again. Its start continues the previous segment (Motion Context, as always);
its end is pinned to the last 22 frames of the version it replaces — the frames the next segment was rendered from —
so the next join stays as it was. The replaced chain latent is kept under takes/. In every other run the node passes
the conditioning through untouched.
"""
import glob
import os
import shutil
import time

from .h3rd_common import chain_dir, sanitize_project, starts_shot

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
PIN_CHOICES = ["22 — the next join stays seamless (recommended)", "5 — shorter pin, the end can change more", "off"]


def pixel_frames(latent_t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(int(latent_t)))


def step_offsets(latent_t):
    out, acc = [], 0
    for k in range(int(latent_t)):
        out.append(acc)
        acc += FRAME_PER_TOKEN[k % 5]
    return out


def steps_for_frames(n):
    k, covered = 0, 0
    while covered < n:
        covered += FRAME_PER_TOKEN[k % 5]
        k += 1
    return k if covered == n else None


def video_of(latent):
    s = latent["samples"]
    parts = list(s.unbind()) if hasattr(s, "unbind") else list(s) if isinstance(s, (list, tuple)) else [s]
    v = parts[0]
    return v.unsqueeze(0) if v.ndim == 4 else v


def chain_clip(project, clip_index):
    hits = glob.glob(os.path.join(glob.escape(chain_dir(project)), f"*_{int(clip_index):05d}.safetensors"))
    return hits[0] if hits else None


# ----------------------------------------------------------------------------------------------
# TAIL PIN (SEGMENT REVIEW: re-render one segment)
# ----------------------------------------------------------------------------------------------
class H3RDTailPin:
    """Only when SEGMENT REVIEW re-renders ONE segment (▶ RE-RENDER this segment) and a later segment exists: pins
    the last frames of the version being replaced at the end of the new render, so the next segment — rendered from
    exactly those frames — still joins seamlessly. The head is Motion Context's as always. Every other run: off."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING",),
            "latent": ("LATENT", {"tooltip": "The latent being rendered (its length and size)."}),
            "project": ("STRING", {"forceInput": True}),
            "segment_index": ("INT", {"forceInput": True}),
            "segment_count": ("INT", {"forceInput": True}),
            "rerender": ("STRING", {"forceInput": True, "tooltip": "From FINISH CONTROL: 'single' when SEGMENT REVIEW re-renders one segment."}),
            "pin_frames": (PIN_CHOICES, {"default": PIN_CHOICES[0]}),
        }}

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "info")
    FUNCTION = "pin"
    CATEGORY = "H3RD/long edit"

    def pin(self, conditioning, latent, project, segment_index, segment_count, rerender, pin_frames):
        project = sanitize_project(project)
        k = int(segment_index)

        def done(info):
            print("[H3RD TailPin] " + info)
            return (conditioning, info)

        if str(rerender or "") != "single":
            return done("off (not a single-segment re-render)")
        if str(pin_frames).startswith("off"):
            return done("off (pin_frames = off): the join to the next segment may jump")
        if k >= int(segment_count) - 1:
            return done(f"segment {k} is the last one: nothing follows it")
        if starts_shot(project, k + 1):   # 2.4.0 CUT SCENES: the next segment starts a new shot and continues nothing
            return done(f"segment {k + 1} starts a new shot (CUT SCENES): nothing to keep — segment {k}'s end is free")
        if chain_clip(project, k + 2) is None:
            return done(f"segment {k + 1} is not rendered yet: nothing to keep")
        old = chain_clip(project, k + 1)
        if old is None:
            return done(f"segment {k} has no saved latent to pin from")
        import comfy.utils
        data = comfy.utils.load_torch_file(old, safe_load=True)
        if "video" not in data:
            return done(f"{os.path.basename(old)} has no video stream — not pinned")
        prev = data["video"]
        prev = prev.unsqueeze(0) if prev.ndim == 4 else prev
        tgt = video_of(latent)
        if tuple(prev.shape[1:]) != tuple(tgt.shape[1:]):
            raise ValueError(f"H3RD Tail Pin: the saved segment {k} is {tuple(prev.shape)}, this render is {tuple(tgt.shape)} — "
                             f"the size or length changed since it was rendered. Use ▶ RE-RENDER from here to the end instead.")
        n = 22 if str(pin_frames).startswith("22") else 5
        steps = steps_for_frames(n)
        total = int(tgt.shape[2])
        start = total - steps
        if steps is None or start < 0 or start % 5 != 0:
            return done(f"a {n}-frame pin does not fit this clip's latent grid — not pinned")
        first = pixel_frames(total) - pixel_frames(steps)
        keyframes = [{"resolved_frame_index": first + off, "latent": prev[:1, :, start + j:start + j + 1].clone()}
                     for j, off in enumerate(step_offsets(steps))]
        out = []
        for emb, extra in conditioning:
            d = extra.copy()
            kept = [dict(kf) for kf in (d.get("minimax_keyframes") or []) if kf.get("resolved_frame_index", 0) < first]
            d["minimax_keyframes"] = kept + keyframes
            out.append([emb, d])
        keep = os.path.join(chain_dir(project), "takes")
        os.makedirs(keep, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        try:
            shutil.copy2(old, os.path.join(keep, f"clip_{k + 1:05d}_{stamp}.safetensors"))
        except Exception as e:
            print(f"[H3RD TailPin] could not keep a copy of {os.path.basename(old)}: {e}")
        info = (f"segment {k}: its last {n} frames are pinned to the version it replaces (frames {first}-{first + n - 1}), "
                f"so segment {k + 1} still continues seamlessly · old latent kept in takes/")
        print("[H3RD TailPin] " + info)
        return (out, info)


NODE_CLASS_MAPPINGS = {"H3RDTailPin": H3RDTailPin}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDTailPin": "H3RD Tail Pin (re-render one segment, keep the next join)"}
