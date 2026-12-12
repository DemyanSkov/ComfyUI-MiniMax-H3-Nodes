"""2.3.4: speed options around SPEED MODE (the user asked).

H3RD Turbo LoRAs (MODELS group)   the 8-step and the 4-step turbo LoRA file SPEED MODE uses. SPEED MODE (ExactMasterMemory)
                                  finds its turbo file by itself and has no file setting; `auto` keeps exactly that. A
                                  picked file: in that turbo mode SPEED MODE's own model output is set aside and the picked
                                  LoRA goes onto the model SPEED MODE started from (the LORA STACK's), at SPEED MODE's
                                  turbo_strength. Steps, sampler and the cache rule stay SPEED MODE's.
H3RD Pika Mode (beside SPEED MODE) Pika H3 Flex Ref2VA in 6 steps for the render, OFF by default: the Pika LoRA at 1.0, the
                                  `lcm` sampler, Pika's own six-step sigmas, FirstBlockCache off (H3RD Pika Schedule does
                                  the sampler and sigmas in ENGINE). Only with SPEED MODE OFF (Pika is a turbo of its own and
                                  is never stacked on one). The finish passes (motion / face refine) never use it.
                                  `pika_on` has its own type (H3RD_PIKA): a bypassed PIKA node (Ctrl+B) passes the model and
                                  use_cache through and leaves PIKA SCHEDULE without its input, i.e. Pika OFF — a BOOLEAN
                                  would be filled with use_cache by the bypass.
"""
import re

import comfy.samplers
import torch

try:
    import folder_paths
except Exception:   # outside ComfyUI (unit checks)
    folder_paths = None

AUTO = "auto — the file SPEED MODE finds itself"
PIKA_FILE = "pika_h3_flex_ref2va_v1_bf16.safetensors"
PIKA_SIGMAS = [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]   # Pika's knots 1000,750,500,250,100,40,0 at shift 12
PIKA_SAMPLER = "lcm"
PIKA_TYPE = "H3RD_PIKA"   # PIKA MODE -> PIKA SCHEDULE: True / False (its own type, see the module note)


def _loras():
    try:
        return list(folder_paths.get_filename_list("loras")) if folder_paths else []
    except Exception:
        return []


_LOADER = None


def _apply_lora(model, name, strength):
    """The LoRA file `name` (models/loras) on `model` at `strength`: ComfyUI's own LoraLoaderModelOnly (the node 2.3.3's
    TEST_pika6 used), one instance, so the last file stays cached as in that node."""
    global _LOADER
    if _LOADER is None:
        import nodes   # ComfyUI's nodes.py
        _LOADER = nodes.LoraLoaderModelOnly()
    return _LOADER.load_lora_model_only(model, name, float(strength))[0]


def speed_settings(prompt, unique_id, input_name="model"):
    """(speed_mode, turbo_strength) of the SPEED MODE node wired into this node's `input_name`, from the queued prompt."""
    try:
        me = prompt[str(unique_id)]
        src = me["inputs"][input_name]
        node = prompt[str(src[0])]
        if not str(node.get("class_type", "")).endswith("H3RDSpeedMode"):
            return None, None
        ins = node["inputs"]
        return str(ins.get("speed_mode", "")), float(ins.get("turbo_strength", 1.0))
    except Exception:
        return None, None


def turbo_tier(speed_mode):
    """8 / 4 for SPEED MODE's TURBO 8-step / 4-step modes, None for OFF (or a mode it cannot tell). The number right after
    TURBO counts (a label may name a 768p file too)."""
    s = str(speed_mode or "").lower()
    if "turbo" not in s:
        return None
    m = re.search(r"turbo\D{0,3}(\d+)", s) or re.search(r"(\d+)\s*-?\s*steps?\b", s)
    return int(m.group(1)) if m and m.group(1) in ("8", "4") else None


class H3RDTurboLoras:
    """MODELS: the turbo LoRA files of SPEED MODE's TURBO 8-step and TURBO 4-step. `auto` = the file SPEED MODE finds itself
    (unchanged). Pick your own file here, then pick that turbo mode on SPEED MODE."""

    @classmethod
    def INPUT_TYPES(cls):
        files = [AUTO] + _loras()
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "SPEED MODE's model."}),
                "base_model": ("MODEL", {"tooltip": "The model SPEED MODE starts from (the LORA STACK's)."}),
                "turbo_8_step": (files, {"default": AUTO, "tooltip": "The LoRA SPEED MODE's TURBO 8-step uses. auto = the file SPEED MODE finds itself."}),
                "turbo_4_step": (files, {"default": AUTO, "tooltip": "The LoRA SPEED MODE's TURBO 4-step uses. auto = the file SPEED MODE finds itself."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "info")
    FUNCTION = "pick"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "The 8-step / 4-step turbo LoRA files of SPEED MODE (auto = SPEED MODE's own file)."

    def pick(self, model, base_model, turbo_8_step, turbo_4_step, prompt=None, unique_id=None):
        mode, strength = speed_settings(prompt, unique_id)
        tier = turbo_tier(mode)
        if tier is None:
            if mode is None:
                info = "turbo LoRAs: SPEED MODE not found — its model unchanged"
            elif "turbo" in mode.lower():
                info = f"turbo LoRAs: SPEED MODE '{mode}' — not an 8-step / 4-step mode, SPEED MODE's own file"
            else:
                info = "turbo LoRAs: SPEED MODE is OFF — no turbo LoRA"
            print("[H3RD Turbo] " + info)
            return (model, info)
        choice = turbo_8_step if tier == 8 else turbo_4_step
        if not choice or choice == AUTO:
            info = f"turbo LoRAs: TURBO {tier}-step with SPEED MODE's own file (auto)"
            print("[H3RD Turbo] " + info)
            return (model, info)
        try:
            m = _apply_lora(base_model, choice, strength if strength is not None else 1.0)
        except FileNotFoundError:
            raise RuntimeError(f"TURBO LORAS: {choice} is not in models/loras — pick another file or auto.")
        info = (f"turbo LoRAs: TURBO {tier}-step with YOUR file {choice} at {strength:g} — SPEED MODE's own turbo file is set aside "
                f"(its steps, sampler and cache rule stay)")
        print("[H3RD Turbo] " + info)
        return (m, info)


class H3RDPikaMode:
    """Beside SPEED MODE: Pika H3 Flex 6 steps for the render — faster, a little less quality. OFF by default."""

    @classmethod
    def INPUT_TYPES(cls):
        files = _loras()
        opts = files if PIKA_FILE in files else [PIKA_FILE] + files
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The render's model (after SPEED MODE)."}),
                "use_cache": ("BOOLEAN", {"forceInput": True, "tooltip": "From SPEED MODE: OFF in its turbo modes."}),
                "pika": ("BOOLEAN", {"default": False, "label_on": "ON — Pika 6 steps (fast drafts)", "label_off": "OFF — SPEED MODE as set",
                                     "tooltip": "ON: the render uses the Pika H3 Flex LoRA, lcm and Pika's 6-step sigmas, without FirstBlockCache. "
                                                "Needs SPEED MODE OFF. The finish passes never use it."}),
                "pika_file": (opts, {"default": PIKA_FILE, "tooltip": "models/loras: pika_h3_flex_ref2va_v1_bf16.safetensors (1.96 GB, huggingface.co/Comfy-Org/MiniMax-H3 → loras)."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Pika's rule: 1.0."}),
            },
        }

    RETURN_TYPES = ("MODEL", "BOOLEAN", PIKA_TYPE, "STRING")
    RETURN_NAMES = ("model", "use_cache", "pika_on", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Pika H3 Flex 6 steps for the render (OFF by default; needs SPEED MODE OFF)."

    def run(self, model, use_cache, pika, pika_file, strength):
        if not pika:
            return (model, use_cache, False, "Pika: OFF")
        if not use_cache:
            info = "Pika: NOT used — SPEED MODE is in a turbo mode; Pika is a turbo of its own (set SPEED MODE OFF to use Pika)"
            print("[H3RD Pika] " + info)
            return (model, use_cache, False, info)
        try:
            m = _apply_lora(model, pika_file, strength)
        except FileNotFoundError:
            raise RuntimeError(f"Pika is ON but {pika_file} is not in models/loras. Download it (huggingface.co/Comfy-Org/MiniMax-H3 → loras) "
                               f"or switch PIKA MODE OFF.")
        info = f"Pika: ON — {pika_file} at {strength:g}, lcm, Pika's 6 steps, FirstBlockCache off (render only)"
        print("[H3RD Pika] " + info)
        return (m, False, True, info)


class H3RDPikaSchedule:
    """ENGINE: the render's sampler and sigmas — Pika's (lcm, six steps) while PIKA MODE is ON, else unchanged."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sigmas": ("SIGMAS",),
            "sampler": ("SAMPLER",),
        }, "optional": {
            "pika_on": (PIKA_TYPE, {"tooltip": "From PIKA MODE. Not connected (PIKA MODE bypassed or deleted) = Pika OFF."}),
        }}

    RETURN_TYPES = ("SIGMAS", "SAMPLER", "STRING")
    RETURN_NAMES = ("sigmas", "sampler", "info")
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"

    def run(self, sigmas, sampler, pika_on=False):
        if pika_on is not True:
            return (sigmas, sampler, "the render's own sampler and sigmas")
        s = torch.tensor(PIKA_SIGMAS, dtype=torch.float32)
        info = f"Pika: sampler {PIKA_SAMPLER}, sigmas {', '.join(f'{v:g}' for v in PIKA_SIGMAS)}"
        print("[H3RD Pika] " + info)
        return (s, comfy.samplers.sampler_object(PIKA_SAMPLER), info)


NODE_CLASS_MAPPINGS = {"H3RDTurboLoras": H3RDTurboLoras, "H3RDPikaMode": H3RDPikaMode, "H3RDPikaSchedule": H3RDPikaSchedule}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RDTurboLoras": "H3RD Turbo LoRAs (SPEED MODE's 8-step / 4-step files)",
                              "H3RDPikaMode": "H3RD Pika Mode (Pika H3 Flex 6 steps, render only)",
                              "H3RDPikaSchedule": "H3RD Pika Schedule (lcm + Pika's sigmas while Pika is on)"}
