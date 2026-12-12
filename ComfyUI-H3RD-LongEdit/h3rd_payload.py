"""Lets a Video 3 / Audio 1 reference (audio refs) and the Motion Context audio pin (keyframe audio)
be used in the same render.

ComfyUI 0.43's own MiniMaxH3.extra_conds builds the audio list as keyframe audio + reference audio,
in the order PackedLayout packs them. ComfyUI-H3-Multishot replaces extra_conds with a "merge
patch" that rebuilds the list from the reference audio ONLY when both are present, so a segment that
has both a pinned head (Motion Context) and an audio reference stops in _embed_and_pack with
"shape mismatch [470, 32] vs [530, 32]" (H3 Long Edit round 1, every segment after the first).

This wrapper sits on top of whatever is installed and changes nothing unless the audio rows handed
to the model do not match the packed layout; then it rebuilds the list the way stock ComfyUI does
and uses it only if that matches the layout exactly.
"""
import comfy.model_base as _mb

_MARK = "_h3rd_audio_rows_fix"


def _rows(latents):
    return sum(int(z.shape[-1]) * 2 for z in latents)


def _wrap(inner):
    def extra_conds(self, **kwargs):
        out = inner(self, **kwargs)
        kf = kwargs.get("minimax_keyframes") or []
        refs = kwargs.get("minimax_refs") or []
        if not kf or not refs:
            return out
        cond = out.get("minimax_payload")
        payload = getattr(cond, "cond", None) if cond is not None else None
        if not isinstance(payload, dict) or payload.get("layout") is None:
            return out
        want = int((~payload["layout"].audio_update).sum())
        have = payload.get("cond_audio_latents") or []
        if _rows(have) == want:
            return out
        stock = ([k["audio_latent"] for k in kf if k.get("audio_latent") is not None]
                 + [r["audio_latent"] for r in refs if r.get("audio_latent") is not None])
        if _rows(stock) == want:
            payload["cond_audio_latents"] = stock
            print(f"[H3RD] audio rows fixed: {len(stock)} audio conditions ({want} rows) for keyframes + references")
        return out

    setattr(extra_conds, _MARK, True)
    return extra_conds


def ensure_audio_rows_fix():
    """Idempotent: puts the wrapper on top of MiniMaxH3.extra_conds unless it already is on top."""
    cls = getattr(_mb, "MiniMaxH3", None)
    if cls is None:
        return False
    cur = cls.extra_conds
    if getattr(cur, _MARK, False):
        return True
    wrapped = _wrap(cur)
    # packs that detect each other by this marker (Motion-Context / Multishot) keep standing down
    for attr in ("_h3_motion_context_payload_patch", "_h3_avbank_merge"):
        if getattr(cur, attr, False):
            setattr(wrapped, attr, True)
    cls.extra_conds = wrapped
    return True
