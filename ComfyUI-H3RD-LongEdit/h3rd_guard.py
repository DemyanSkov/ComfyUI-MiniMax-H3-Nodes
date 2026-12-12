"""H3RD MODEL COMPILER GUARD — for 'RuntimeError: aimdo memory compile error' in the finish passes.

ComfyUI 0.35+ records the memory allocations of every MiniMax H3 forward in a "Comfy model compiler" malloc graph
(comfy-aimdo, with Dynamic VRAM). That plan keeps VRAM flat. When an allocation is freed out of the recorded order the
graph is poisoned and the pass fails with 'aimdo memory compile error' (comfy-aimdo issue #129). The same message also
appears when ANY other error stops a forward half way: ComfyUI's cleanup then aborts the half-recorded graph, the abort
fails, and its message replaces the real one (out of memory, for example).

Modes (2.3.1):
  on — off by itself if aimdo fails (default): the compiler stays on, as in workflow 01, so VRAM stays flat and the
       pass is as fast as ComfyUI makes it. If aimdo's graph breaks, its plan is thrown away and that step runs again
       with a fresh one; if that breaks too, the step runs again without the compiler and the rest of this pass stays
       without it (the next pass starts with it again). Any other error is shown as itself: the half-recorded graph is
       cleaned up first, so the aimdo message can no longer hide it.
  off for this pass: 2.3.0's setting. No compiler for this model at all: no crash from it, but no flat VRAM either —
       on a 24 GB card at Native 768p the motion pass then spills out of VRAM and crawls (2.3.0's 7-8 hour motion pass).
  on (ComfyUI's default): untouched.
Every other model, the render included, keeps ComfyUI's behaviour.
"""
import gc
import threading

_TLS = threading.local()
_PATCHED = {"done": False, "ok": False, "why": ""}

MODES = ["on — off by itself if aimdo fails (recommended)",
         "off for this pass (fixes 'aimdo memory compile error')",
         "on (ComfyUI's default)"]


def _off_depth():
    return getattr(_TLS, "off", 0)


def _install():
    """Wrap comfy.model_prefetch.malloc_graph_enabled once (H3's forward looks it up at call time)."""
    if _PATCHED["done"]:
        return _PATCHED["ok"]
    _PATCHED["done"] = True
    try:
        import comfy.model_prefetch as mp
    except Exception as e:  # older ComfyUI: no compiler, nothing to switch off
        _PATCHED["why"] = f"this ComfyUI has no model compiler ({type(e).__name__})"
        return False
    orig = getattr(mp, "malloc_graph_enabled", None)
    if orig is None:
        _PATCHED["why"] = "this ComfyUI has no malloc_graph_enabled"
        return False
    if getattr(orig, "_h3rd_guarded", False):
        _PATCHED["ok"] = True
        return True

    def guarded(device, *args, **kwargs):
        if _off_depth() > 0:
            return False
        return orig(device, *args, **kwargs)

    guarded._h3rd_guarded = True
    guarded._h3rd_original = orig
    mp.malloc_graph_enabled = guarded
    _PATCHED["ok"] = True
    return True


def _is_aimdo(e):
    s = str(e).lower()
    return "aimdo" in s and ("compile" in s or "graph" in s)


def _drop_graph_quietly():
    """Throw away this thread's malloc graph (a poisoned graph's abort fails: that failure is swallowed here) and the
    prefetch queues of the failed forward, so the next forward starts clean."""
    try:
        import comfy.model_prefetch as mp
    except Exception:
        return
    try:
        mp.cleanup_malloc_graph()      # pops the graph before aborting it, so it is gone even if abort raises
    except Exception:
        pass
    try:
        mp.cleanup_prefetch_queues()   # the graph is gone now: this only resets the prefetch queues
    except Exception:
        pass


def _outer_sample_wrapper(executor, *args, **kwargs):
    """'off for this pass': no compiler while this sampler runs."""
    _TLS.off = _off_depth() + 1
    try:
        return executor(*args, **kwargs)
    finally:
        _TLS.off = max(_off_depth() - 1, 0)


def _outer_sample_fallback(executor, *args, **kwargs):
    """'on — off by itself': a fresh pass starts with the compiler on and no failures counted."""
    prev = (getattr(_TLS, "fallback", False), getattr(_TLS, "fails", 0))
    _TLS.fallback, _TLS.fails = False, 0
    try:
        return executor(*args, **kwargs)
    finally:
        if _TLS.fallback:
            _TLS.off = max(_off_depth() - 1, 0)
        _TLS.fallback, _TLS.fails = prev


def _release_memory():
    gc.collect()
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        pass


def _apply_model_fallback(executor, *args, **kwargs):
    """One model forward. aimdo broke -> the same step again with a fresh compiler plan; broke again -> the same step
    without the compiler, and the rest of this pass without it."""
    while True:
        failed = False
        try:
            return executor(*args, **kwargs)
        except RuntimeError as e:
            if not _is_aimdo(e) or getattr(_TLS, "fallback", False):
                _drop_graph_quietly()      # the real error is raised as itself, not as ComfyUI's failed abort
                raise
            failed = True
        except BaseException:
            _drop_graph_quietly()
            raise
        if failed:                         # outside the except: the failed forward's tensors are released first
            _drop_graph_quietly()
            _release_memory()
            _TLS.fails = getattr(_TLS, "fails", 0) + 1
            if _TLS.fails == 1:
                print("[H3RD Compiler Guard] aimdo memory compile error: the compiler's plan is thrown away and this step runs again with a fresh one")
                continue
            _TLS.fallback = True
            _TLS.off = _off_depth() + 1    # released by _outer_sample_fallback at the end of the pass
            print("[H3RD Compiler Guard] aimdo memory compile error again: this step runs again and the rest of the pass without "
                  "ComfyUI's model compiler (the next pass starts with it again)")


class H3RDCompilerOff:
    """MODEL in, MODEL out. Guards a finish pass against 'aimdo memory compile error' (see the module notes). The 2.3.1
    default keeps ComfyUI's model compiler on and only switches it off for the rest of a pass that hits the error."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "compiler": (MODES, {"default": MODES[0], "tooltip": "on — off by itself: as workflow 01, fast and flat on VRAM; if aimdo "
                                 "fails, the step runs again with a fresh compiler plan, then without the compiler. off for this pass: "
                                 "2.3.0's setting (no crash, but VRAM is not flat: on 24 GB at Native 768p the motion pass crawls). "
                                 "on: ComfyUI untouched."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "info")
    FUNCTION = "apply"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Keeps ComfyUI's model compiler on for this pass (as workflow 01); if 'aimdo memory compile error' happens: a fresh plan, then off for the rest of the pass."

    def apply(self, model, compiler):
        mode = str(compiler)
        if mode.startswith("on (ComfyUI"):
            return (model, "compiler: on (ComfyUI's default)")
        if not _install():
            info = f"compiler: nothing to guard — {_PATCHED['why']}"
            print("[H3RD Compiler Guard] " + info)
            return (model, info)
        try:
            import comfy.patcher_extension as pe
            m = model.clone()
            if mode.startswith("off"):
                m.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, "h3rd_compiler_off", _outer_sample_wrapper)
                info = "compiler: off while this pass samples (2.3.0 setting)"
            else:
                m.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, "h3rd_compiler_guard", _outer_sample_fallback)
                m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "h3rd_compiler_guard", _apply_model_fallback)
                info = "compiler: on (as workflow 01); if aimdo fails: a fresh plan, then the rest of this pass without it"
        except Exception as e:
            info = f"compiler: could not attach to this model ({type(e).__name__}: {e}) — left as it is"
            print("[H3RD Compiler Guard] " + info)
            return (model, info)
        return (m, info)


NODE_CLASS_MAPPINGS = {"H3RDCompilerOff": H3RDCompilerOff}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDCompilerOff": "H3RD Model Compiler Guard ('aimdo memory compile error')"}
