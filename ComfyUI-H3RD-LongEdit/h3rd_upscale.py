"""2.2.9: the FINISH upscale (group 10) is SeedVR2 — numz' ComfyUI-SeedVR2_VideoUpscaler, a video restoration
model that adds real detail and keeps the picture (it does not re-render the scene). It replaces 2.2.8's H3 latent
upscale + low-noise refine, which at a native 768p render ran H3 at 1664x960 (past the size it holds the references
at) and came out softer than the render, with colour smears from the strict chroma copy.

This module:
    H3RD Free GPU Memory   before SeedVR2: unloads ComfyUI's models (H3 is still on the GPU from the render), because
                           SeedVR2 loads its own models outside ComfyUI's memory manager and would not find room
    H3RD Save Join Head    in the finish output: keeps the last frames before a segment's first delivered frame — the
                           same moment as the previous segment's last frames, upscaled in THIS segment's run — so the
                           stitch can blend every join over a few frames instead of cutting from one upscale to the
                           next (each segment is upscaled on its own, so its fine detail differs a little)

Files: h3_chain/<project>/joins/seg_NN.mkv (lossless FFV1) + seg_NN.json (which run wrote it). A SEGMENT REVIEW
upscale take keeps its own join head next to its lossless frames (h3_chain/<project>/passes/..._join.mkv).
"""
import os
import time

import torch

from .h3rd_common import chain_dir, read_json, sanitize_project, write_json, starts_shot

JOIN_FRAMES = 8          # frames a join is blended over (1/3 s) — the 2.2.9 default of the node; the 2.3.3 workflow sets 22
BLEND_PASSES = "upscale"  # 2.2.9: only upscale-only finishes were blended. 2.3.3: every finish (motion / face re-render each
                          # segment on its own: the join is blended over the 22 frames both segments rendered — h3rd_seamless)
SEAM_APPLIED = "matched to the end of segment"   # in SEAM MATCH's info when it changed the first delivered frame


def joins_dir(project):
    return os.path.join(chain_dir(project), "joins")


def join_paths(project, index):
    base = os.path.join(joins_dir(project), f"seg_{int(index):02d}")
    return base + ".mkv", base + ".json"


def _remove(*paths):
    for p in paths:
        try:
            if p and os.path.isfile(p):
                os.remove(p)
        except Exception:
            pass


def join_head(images, aligned_index, frames, project, index, seam_info=None):
    """The `frames` frames before the first delivered one (images = every sampled frame, replay head first), with the
    full correction SEAM MATCH gave the first delivered frame (it leaves the frames before it as rendered), so a blend
    into them ends exactly where this segment starts. None when there is nothing to keep."""
    from .h3rd_quality import apply_tone, colour_locked, is_identity, seam_transform
    n = int(images.shape[0])
    a = max(min(int(aligned_index), n - 1), 0)
    P = max(min(int(frames), a), 0)
    if int(index) <= 0 or P <= 0:
        return None, "segment 0 / no frames before the first delivered one"
    head = images[a - P: a]
    how = "as rendered"
    if seam_info is None or SEAM_APPLIED in str(seam_info):
        try:
            g, o, _, skin = seam_transform(project, int(index), images[a], fresh=False,
                                           skin_aware=colour_locked(sanitize_project(project), int(index)))
            if g is not None and not is_identity(g, o):
                head = apply_tone(head, 0, g, o, 10 ** 9, skin_aware=skin)   # fade 1e9 frames = the full step on all of them
                how = "with SEAM MATCH's correction"
        except Exception as e:
            how = f"as rendered (seam fit not readable: {type(e).__name__})"
    return head, how


# ----------------------------------------------------------------------------------------------
# H3RD Free GPU Memory
# ----------------------------------------------------------------------------------------------
class H3RDFreeGPUMemory:
    """Unloads every model ComfyUI holds on the GPU, then passes the frames on. Put it right before a node that loads
    its own models outside ComfyUI's memory manager (SeedVR2): after a render, H3 still fills most of the card."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE", {"tooltip": "Passed through unchanged."})}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Frees the GPU for SeedVR2 (unloads ComfyUI's models; they load again when a later node needs them)."

    def run(self, images):
        import gc
        info = "freed the GPU"
        try:
            import comfy.model_management as mm
            dev = mm.get_torch_device()
            before = mm.get_free_memory(dev) / 2 ** 30
            mm.unload_all_models()
            gc.collect()
            mm.soft_empty_cache()
            after = mm.get_free_memory(dev) / 2 ** 30
            info = f"freed the GPU for the upscaler: {before:.1f} GB -> {after:.1f} GB free"
        except Exception as e:
            info = f"could not free the GPU ({type(e).__name__}: {e}) — continuing"
        print("[H3RD Upscale] " + info)
        return (images, info)


# ----------------------------------------------------------------------------------------------
# H3RD Save Join Head
# ----------------------------------------------------------------------------------------------
class H3RDSaveJoinHead:
    """Finish output, after SEAM MATCH (frames pass through unchanged): keeps this segment's last `blend_frames`
    frames before its first delivered frame. They show the same moment as the previous segment's last frames, finished
    in this segment's run, so FINAL_FINISHED.mp4 blends each join over them instead of cutting. 2.2.9 kept them for
    upscale-only finishes; 2.3.3 for every finish (motion refine and face refine re-render each segment on its own)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The finished frames, every sampled frame (replay head first), after SEAM MATCH."}),
                "project": ("STRING", {"forceInput": True}),
                "segment_index": ("INT", {"forceInput": True}),
                "aligned_index": ("INT", {"forceInput": True}),
                "passes": ("STRING", {"forceInput": True}),
                "blend_frames": ("INT", {"default": JOIN_FRAMES, "min": 0, "max": 22,
                                         "tooltip": "Frames each join is blended over in FINAL_FINISHED.mp4 (22 = 0.9 s, the whole replay head). 0 = plain cuts."}),
            },
            "optional": {
                "seam_info": ("STRING", {"forceInput": True, "tooltip": "SEAM MATCH's info: its correction is given to these frames too."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Keeps the frames that let FINAL_FINISHED.mp4 blend the joins of finished segments (no cut)."

    def run(self, images, project, segment_index, aligned_index, passes, blend_frames=JOIN_FRAMES, seam_info=None):
        from .h3rd_review import write_frames
        from .h3rd_stitch import raw_segment_files
        project = sanitize_project(project)
        k = int(segment_index)
        mkv, js = join_paths(project, k)
        passes = str(passes or "")
        if k <= 0:
            _remove(mkv, js)
            return (images, "join head: segment 0 starts the video — nothing to keep")
        if int(blend_frames) <= 0:
            _remove(mkv, js)
            return (images, "join head: blend_frames 0 — the join stays a cut")
        if starts_shot(project, k):   # 2.4.0 CUT SCENES
            _remove(mkv, js)
            info = f"join head: segment {k} starts a new shot (CUT SCENES) — the cut stays a cut"
            print("[H3RD Join] " + info)
            return (images, info)
        head, how = join_head(images, aligned_index, blend_frames, project, k, seam_info)
        if head is None:
            _remove(mkv, js)
            return (images, f"join head: not kept ({how})")
        try:
            write_frames(head, mkv)
            raw = raw_segment_files(project).get(k)
            write_json(js, {"version": 1, "segment": k, "frames": int(head.shape[0]), "passes": passes,
                            "width": int(head.shape[2]), "height": int(head.shape[1]), "time": time.time(),
                            "render_file": os.path.basename(raw) if raw else None,
                            "render_mtime": os.path.getmtime(raw) if raw else None})
            info = (f"join head: kept the {int(head.shape[0])} frames before segment {k}'s first frame ({how}) — "
                    f"FINAL_FINISHED.mp4 blends the join from segment {k - 1} over them, no cut")
        except Exception as e:
            _remove(mkv, js)
            info = f"join head: could not be written ({type(e).__name__}: {e}) — the join stays a cut"
        print(("[H3RD Upscale] " if passes == BLEND_PASSES else "[H3RD Join] ") + info)
        return (images, info)


def finished_passes(path):
    """'upscale' from .../finish/seg_03_upscale_00001_.mp4 (the planner's finish prefix + Save Video's counter)."""
    import re
    m = re.match(r"seg_\d+_(.+?)_\d{5}_?\.mp4$", os.path.basename(str(path or "")))
    return m.group(1) if m else ""


def finished_join_head(project, index, fin_path):
    """(mkv path, '') when finished segment `index` kept a join head in the same run that wrote `fin_path`,
    else (None, why)."""
    mkv, js = join_paths(project, index)
    meta = read_json(js)
    if not meta or not os.path.isfile(mkv):
        return None, "no join head"
    try:
        dt = os.path.getmtime(fin_path) - float(meta.get("time") or 0)
    except Exception:
        return None, "finished file not readable"
    if not -5.0 <= dt <= 600.0:   # written just before the trim and Save Video of the same run
        return None, "the join head belongs to another finish run"
    return mkv, ""


NODE_CLASS_MAPPINGS = {"H3RDFreeGPUMemory": H3RDFreeGPUMemory, "H3RDSaveJoinHead": H3RDSaveJoinHead}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDFreeGPUMemory": "H3RD Free GPU Memory (before SeedVR2)",
                              "H3RDSaveJoinHead": "H3RD Save Join Head (blends the joins of finished segments)"}
