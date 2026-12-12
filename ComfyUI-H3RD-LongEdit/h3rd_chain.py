"""REVIEW GATE, FINISH CONTROL and the small switches of the 2.0 architecture.

How the chain runs itself
-------------------------
The REVIEW GATE is the last node of a segment. It receives the API prompt that is running
(ComfyUI's hidden PROMPT input), and writes two follow-up prompts into the project's state file:
`next` (planner.segment_index + 1, or FINISH CONTROL.cursor + 1) and `reroll` (same segment,
planner.reroll + 1 = a new seed). In AUTOMATIC mode it queues `next` straight away through
ComfyUI's own /prompt endpoint; after the last segment it stitches FINAL.mp4. In MANUAL mode it
stops and waits: the APPROVE / RE-ROLL / APPROVE ALL / STOP / RESUME buttons (web/h3rd_longedit.js)
call /h3rd/chain/action, which queues the stored prompt. Because the follow-up prompts live in a
file next to the chain latents, the chain survives a closed browser tab or a ComfyUI restart.
"""
import asyncio
import copy
import glob
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import torch
import torch.nn.functional as F

from .h3rd_common import ANY, ExecutionBlocker, chain_dir, gpath, out_dir, read_json, rel_to_output, sanitize_project, video_dir, write_json
from .h3rd_stitch import AUDIO_MODES, WHICH, stitch_project

GATE_MODES = ["automatic — render every segment, then stitch", "manual — wait for APPROVE after every segment"]
JOBS = ["render", "finish"]
PLANNER = "H3RDSegmentPlanner"
FINISH = "H3RDFinishControl"


# ----------------------------------------------------------------------------------------------
# queueing through ComfyUI's own /prompt endpoint
# ----------------------------------------------------------------------------------------------
def _server():
    try:
        from server import PromptServer
        return PromptServer.instance
    except Exception:
        return None


def _is_https():
    try:
        from comfy.cli_args import args
        return bool(getattr(args, "tls_keyfile", None) and getattr(args, "tls_certfile", None))
    except Exception:
        return False


def _base_url():
    ps = _server()
    port = getattr(ps, "port", None) or 8188
    addr = getattr(ps, "address", None) or "127.0.0.1"
    if addr in ("0.0.0.0", ""):
        host = "127.0.0.1"
    elif addr == "::":
        host = "[::1]"
    elif ":" in addr and not addr.startswith("["):
        host = f"[{addr}]"
    else:
        host = addr
    return f"{'https' if _is_https() else 'http'}://{host}:{port}"


def migrate_prompt(prompt):
    """2.2.9: FINISH CONTROL's `upscale_1_25x` is now `upscale` (the SeedVR2 upscale). A prompt stored by an older
    pack (a gate's next / re-roll prompt) is renamed in place, so it still validates. Returns the prompt."""
    if isinstance(prompt, dict):
        for node in prompt.values():
            if isinstance(node, dict) and node.get("class_type") == FINISH:
                inp = node.get("inputs")
                if isinstance(inp, dict) and "upscale_1_25x" in inp:
                    v = inp.pop("upscale_1_25x")
                    inp.setdefault("upscale", v)
    return prompt


def _body(prompt, extra_pnginfo, client_id):
    extra = {"extra_pnginfo": extra_pnginfo} if extra_pnginfo else {}
    return {"prompt": migrate_prompt(copy.deepcopy(prompt)), "client_id": client_id or uuid.uuid4().hex, "extra_data": extra}


def queue_prompt_sync(prompt, extra_pnginfo=None, client_id=None):
    """Queue from a worker thread (a node). Proxies are bypassed: this is a call to ourselves."""
    data = json.dumps(_body(prompt, extra_pnginfo, client_id)).encode("utf-8")
    req = urllib.request.Request(_base_url() + "/prompt", data=data, headers={"Content-Type": "application/json"}, method="POST")
    handlers = [urllib.request.ProxyHandler({})]
    if _is_https():
        handlers.append(urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(req, timeout=120) as r:
            return json.loads(r.read().decode("utf-8")).get("prompt_id")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"ComfyUI refused the next prompt ({e.code}): {e.read().decode('utf-8', 'replace')[:600]}")


async def queue_prompt_async(prompt, extra_pnginfo=None, client_id=None):
    """Queue from inside the server's event loop (a route handler)."""
    import aiohttp
    async with aiohttp.ClientSession(trust_env=False) as s:
        kw = {"ssl": False} if _is_https() else {}
        async with s.post(_base_url() + "/prompt", json=_body(prompt, extra_pnginfo, client_id), **kw) as r:
            txt = await r.text()
            if r.status != 200:
                raise RuntimeError(f"ComfyUI refused the prompt ({r.status}): {txt[:600]}")
            return json.loads(txt).get("prompt_id")


# ----------------------------------------------------------------------------------------------
# prompt editing
# ----------------------------------------------------------------------------------------------
def _node_id(prompt, class_type):
    ids = [k for k, v in prompt.items() if isinstance(v, dict) and v.get("class_type") == class_type]
    if len(ids) != 1:
        raise RuntimeError(f"the workflow must contain exactly one {class_type} (found {len(ids)})")
    return ids[0]


def _set(prompt, node_id, name, value):
    cur = prompt[node_id]["inputs"].get(name)
    if isinstance(cur, list):
        raise RuntimeError(f"{prompt[node_id]['class_type']}.{name} is wired to another node; the REVIEW GATE can only "
                           f"advance a typed value. Unwire it.")
    prompt[node_id]["inputs"][name] = value


def _get(prompt, node_id, name, default=0):
    v = prompt[node_id]["inputs"].get(name, default)
    return default if isinstance(v, list) else v


def clean_prompt(prompt):
    """Deep copy without ComfyUI's per-run bookkeeping. 0.43 stores each node's IS_CHANGED result in the prompt
    dict itself ('is_changed', NaN for always-run nodes): carried into a queued prompt it would be reused instead
    of evaluated again, and the NaN makes that prompt invalid JSON for the browser (queue / history panels)."""
    p = copy.deepcopy(prompt or {})
    for node in p.values():
        if isinstance(node, dict):
            node.pop("is_changed", None)
    return migrate_prompt(p)


def build_followups(prompt, job, segment_index, position, order, gate_id):
    """(next_prompt or None, reroll_prompt, approve_all_prompt or None)."""
    prompt = clean_prompt(prompt)
    planner = _node_id(prompt, PLANNER)
    reroll = copy.deepcopy(prompt)
    _set(reroll, planner, "reroll", int(_get(prompt, planner, "reroll", 0) or 0) + 1)
    if position >= len(order) - 1:
        return None, reroll, None
    nxt = copy.deepcopy(prompt)
    _set(nxt, planner, "reroll", 0)
    if job == "finish":
        _set(nxt, _node_id(prompt, FINISH), "cursor", position + 1)
    else:
        _set(nxt, planner, "segment_index", int(order[position + 1]))
    approve_all = copy.deepcopy(nxt)
    if gate_id in approve_all:
        approve_all[gate_id]["inputs"]["mode"] = GATE_MODES[0]
    return nxt, reroll, approve_all


# ----------------------------------------------------------------------------------------------
# REVIEW GATE
# ----------------------------------------------------------------------------------------------
def _state_path(project, job):
    return os.path.join(chain_dir(project), f"gate_{job}.json")


def _stop_flag(project):
    """STOP request: JSON with the prompt ids that were running / queued for the project when STOP
    was pressed. Only a gate inside one of those prompts honours it, so a leftover flag (its segment
    was cancelled) can never pause a later chain."""
    return os.path.join(chain_dir(project), "stop.json")


def _prompt_project_job(prompt):
    """(project, job) of an API prompt that contains a planner, else (None, None)."""
    if not isinstance(prompt, dict):
        return None, None
    proj, job = None, "render"
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        ct, inp = node.get("class_type"), node.get("inputs") or {}
        if ct == PLANNER and isinstance(inp.get("project"), str):
            proj = sanitize_project(inp["project"])
        elif ct == FINISH and inp.get("finish") is True:
            # 2.2: one segment through one pass, queued by SEGMENT REVIEW — not part of a finish chain
            job = "review" if inp.get("review_job") == "manual" else "finish"
    return proj, (job if proj else None)


def job_of_prompt(prompt, fallback):
    """render / finish from the running prompt (FINISH CONTROL's switch), so a gate never acts on the wrong
    job even if its `job` widget was changed by hand (2.2)."""
    if isinstance(prompt, dict):
        for node in prompt.values():
            if isinstance(node, dict) and node.get("class_type") == FINISH:
                return "finish" if (node.get("inputs") or {}).get("finish") is True else "render"
    return fallback if fallback in JOBS else "render"


def _queued_for(project):
    """[(prompt_id, job, running)] of the prompts of `project` that are running or waiting in ComfyUI's queue."""
    ps = _server()
    q = getattr(ps, "prompt_queue", None) if ps else None
    if q is None:
        return []
    try:
        running, pending = q.get_current_queue_volatile()
    except Exception:
        try:
            running, pending = q.get_current_queue()
        except Exception:
            return []
    out = []
    for items, is_running in ((running, True), (pending, False)):
        for item in items or []:
            try:
                pid, prompt = item[1], item[2]
            except Exception:
                continue
            proj, job = _prompt_project_job(prompt)
            if proj == project:
                out.append((pid, job, is_running))
    return out


def _current_prompt_id():
    ps = _server()
    return getattr(ps, "last_prompt_id", None) if ps else None


def _take_stop(project):
    """True when STOP was pressed for the prompt that is running now (and clears that request)."""
    path = _stop_flag(project)
    flag = read_json(path)
    if not flag:
        return False
    ids = list(flag.get("prompt_ids") or [])
    cur = _current_prompt_id()
    if cur is not None and cur not in ids:
        return False
    rest = [i for i in ids if i != cur]
    try:
        if rest and cur is not None:
            write_json(path, {**flag, "prompt_ids": rest})
        else:
            os.remove(path)
    except Exception:
        pass
    return True


def _push_ui(state, final, client_id=None):
    """Show a file that a button produced (APPROVE on the last segment) on the gate node, as if it had run."""
    ps = _server()
    gid = state.get("gate_id")
    if ps is None or not gid:
        return
    images = [_ui_file(p) for p in (final, state.get("segment_file")) if p and os.path.isfile(p)]
    ui = {"images": images, "animated": (True,), "h3rd_status": [state.get("status", "")],
          "h3rd_gate": [{"project": state.get("project"), "job": state.get("job"), "awaiting": state.get("awaiting", False)}]}
    try:
        ps.send_sync("executed", {"node": gid, "display_node": gid, "output": ui, "prompt_id": state.get("prompt_id") or ""},
                     client_id or state.get("client_id"))
    except Exception:
        pass


def _newest_segment_file(project, job, index, passes=""):
    if job == "finish":
        pats = [gpath(os.path.join(video_dir(project), "finish"), f"seg_{index:02d}_*.mp4")]
    else:
        pats = [gpath(video_dir(project), f"seg_{index:02d}_*.mp4")]
    hits = [p for pat in pats for p in glob.glob(pat)]
    return max(hits, key=os.path.getmtime) if hits else None


def _ui_file(path):
    sub, fn = rel_to_output(path)
    return {"filename": fn, "subfolder": sub, "type": "output"}


_STITCH_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def _stitch_lock(project):
    """One stitch per project at a time (the gate's own stitch and a button-started one never overlap)."""
    with _LOCKS_GUARD:
        return _STITCH_LOCKS.setdefault(project, threading.Lock())


def _remove_queued(prompt_id):
    """Take a waiting prompt out of ComfyUI's queue (STOP that arrived while the gate was queueing it)."""
    ps = _server()
    q = getattr(ps, "prompt_queue", None) if ps else None
    try:
        return bool(q.delete_queue_item(lambda item: item[1] == prompt_id)) if q is not None else False
    except Exception:
        return False


def _missing_segments(project, count):
    """2.3: segments of `project` (0 .. count-1) that have no chain latent or no video file yet."""
    from .h3rd_core import segment_rendered
    return [i for i in range(int(count)) if not segment_rendered(project, i)]


def _ranges(nums):
    """[3, 4, 5, 8] -> '3-5, 8'."""
    out, start, prev = [], None, None
    for n in sorted(nums):
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = n
    if start is not None:
        out.append(f"{start}-{prev}" if prev > start else str(start))
    return ", ".join(out)


def _do_stitch(state):
    job = state["job"]
    return stitch_project(state["project"], which=WHICH[0] if job == "finish" else WHICH[1],
                          output_name="FINAL_FINISHED" if job == "finish" else "FINAL", audio_mode=AUDIO_MODES[0],
                          source_video=state.get("source_video"), source_start_seconds=state.get("source_start_seconds", 0.0),
                          master=bool(state.get("master")))


def _master_tail(report):
    """2.4.9: the master file's line of a stitch report, for a status text ('' when highest_quality was off)."""
    try:
        from .h3rd_master import note_of
        line = note_of(report)
        return (" " + line) if line else ""
    except Exception:
        return ""


class H3RDReviewGate:
    """End of every segment. AUTOMATIC: queues the next segment by itself and stitches FINAL.mp4
    after the last one. MANUAL: shows the segment and waits for APPROVE (next segment), RE-ROLL
    (same segment, new seed), APPROVE ALL (finish without stopping) or STOP."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO", {"tooltip": "Wire SAVE SEGMENT's output: the gate runs after the segment file is written."}),
                "project": ("STRING", {"forceInput": True}),
                "segment_index": ("INT", {"forceInput": True}),
                "segment_count": ("INT", {"forceInput": True}),
                "mode": (GATE_MODES, {"default": GATE_MODES[0], "tooltip": "automatic: Run once, every segment renders and FINAL.mp4 is stitched. manual: every segment stops here until you press APPROVE."}),
                "job": (JOBS, {"default": "render", "tooltip": "Set by the workflow and worked out by the gate itself from FINISH CONTROL (2.2): render for the chain, finish for the finish passes. Changing it has no effect."}),
                "auto_stitch": ("BOOLEAN", {"default": True, "tooltip": "Stitch the final video (soundtrack on top: AUDIO 1 voiceover, or the original sound) when the last segment is done."}),
            },
            "optional": {
                "latent_saved": ("STRING", {"forceInput": True, "tooltip": "Wire SAVE CHAIN LATENT's output, so the next segment is queued only after the chain latent exists."}),
                "source_video": ("STRING", {"forceInput": True}),
                "source_start_seconds": ("FLOAT", {"forceInput": True}),
                "finish_list": ("STRING", {"forceInput": True}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "Runs the chain: automatic (queues every segment, then stitches) or manual (APPROVE / RE-ROLL buttons)."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Always run, even when the segment itself comes from ComfyUI's cache (an unchanged re-run):
        # the gate is what moves the chain on, so it must never be skipped.
        return float("nan")

    def run(self, video, project, segment_index, segment_count, mode, job, auto_stitch, latent_saved=None, source_video="",
            source_start_seconds=0.0, finish_list="", follow_check=None, rerolls_if_off=None, prompt=None, extra_pnginfo=None,
            unique_id=None):
        # 2.2.8: follow_check / rerolls_if_off are no longer inputs; a 2.2.7 workflow still sends them and they are ignored
        project = sanitize_project(project)
        idx = int(segment_index)
        inferred = job_of_prompt(prompt, job)
        if inferred != job:
            print(f"[H3RD Gate] this gate's job widget says '{job}', but FINISH CONTROL makes this a {inferred} run — using {inferred}")
            job = inferred
        rr_mode = rerender_of_prompt(prompt) if job == "render" else ""
        if job == "finish":
            order = [int(x) for x in (finish_list or "").split(",") if x.strip().isdigit()] or [idx]
        elif rr_mode == "single":  # 2.2.4: SEGMENT REVIEW re-renders this one segment, then FINAL.mp4 is stitched again
            order = [idx]
        else:
            order = list(range(int(segment_count)))
        position = order.index(idx) if idx in order else len(order) - 1
        is_last = position >= len(order) - 1
        seg_file = _newest_segment_file(project, job, idx)
        # 2.4.9 HIGHEST QUALITY (the switch on SEGMENT REVIEW, read from the running workflow): this segment's file once
        # more as a master file, from the very frames Save Video wrote. Never in the chain's way: a failure is a line of
        # the status. Switch off, or an older workflow file: nothing happens here.
        master, master_tail = False, ""
        try:
            from .h3rd_master import gate_twin, say, switch_on
            master = switch_on(prompt)
            if master and seg_file:
                try:
                    say(gate_twin(project, video, seg_file))
                except Exception as e:
                    master_tail = f" ⚠ The master file of this segment was not written ({type(e).__name__}: {e})."
                    say(master_tail)
        except Exception:
            master = False
        old = read_json(_state_path(project, job), {}) or {}
        nxt, reroll, approve_all = build_followups(prompt or {}, job, idx, position, order, str(unique_id))
        ps = _server()
        client_id = getattr(ps, "client_id", None) if ps else None
        stopped = _take_stop(project)
        gid = str(unique_id)
        if stopped and gid in reroll:  # RE-ROLL after a STOP re-renders this segment and pauses again
            reroll[gid]["inputs"]["mode"] = GATE_MODES[1]
        automatic = (mode == GATE_MODES[0] or rr_mode == "single") and not stopped
        # 2.2.8: no FOLLOW CHECK any more — a segment is never re-rendered or flagged for how closely it follows Video 3.
        # Re-rendering a segment you do not like is done by hand: SEGMENT REVIEW -> RE-RENDER.
        try:
            first_run = idx == 0 and int(_get(prompt or {}, _node_id(prompt or {}, PLANNER), "reroll", 0) or 0) == 0
        except Exception:
            first_run = False
        # automatic re-rolls per segment, only for EMPTY segments (2.2.8: a new key, so 2.2.7's follow-check counts never count)
        rerolled = {} if first_run else dict(old.get("empty_rerolls") or {})
        attempts = int(rerolled.get(str(idx), 0))
        warn = ""
        # 2.2.7: a segment that came out EMPTY (black / blank frames where Video 3 has a picture) is never built on —
        # the next segment would start from it, and the rest of the video would follow it
        broken = None
        if job == "render" and seg_file:
            try:
                from .h3rd_quality import segment_broken
                broken = segment_broken(project, idx, seg_file, source_video or old.get("source_video"))
            except Exception as e:
                print(f"[H3RD Gate] empty-frame check skipped: {type(e).__name__}: {e}")
        max_rr_empty = 1
        if broken:
            warn = (f"⚠ Segment {idx} came out EMPTY: {broken['dead']} of its {broken['frames']} frames are black or blank where "
                    f"Video 3 has a picture" + (f" (still after {attempts} automatic re-roll{'s' if attempts > 1 else ''})" if attempts else "")
                    + ". ")
        name = "Segment" if job == "render" else "Finished segment"
        nxt_label = order[position + 1] if not is_last else None
        cur_id = _current_prompt_id()
        state = {
            "version": 2, "project": project, "job": job, "mode": mode, "segment_index": idx, "position": position,
            "order": order, "count": len(order), "is_last": is_last, "awaiting": False,
            "segment_file": seg_file, "final_file": None,
            "source_video": source_video or old.get("source_video"), "source_start_seconds": float(source_start_seconds or 0.0),
            "next_prompt": nxt, "reroll_prompt": reroll, "approve_all_prompt": approve_all, "template_prompt": clean_prompt(prompt),
            "extra_pnginfo": extra_pnginfo, "client_id": client_id, "gate_id": gid, "updated": time.time(),
            "finish_list": finish_list, "prompt_id": cur_id, "empty_rerolls": rerolled, "rerender": rr_mode,
            "empty": broken, "master": master,
        }
        final = None
        status = None
        if automatic and broken and attempts < max_rr_empty:
            try:
                new_id = queue_prompt_sync(reroll, extra_pnginfo, client_id)
                rerolled[str(idx)] = attempts + 1
                status = f"{warn}Rendering it again with a new seed (automatic re-roll {attempts + 1} of {max_rr_empty})."
                if _take_stop(project):  # STOP arrived while the re-roll was being queued
                    if _remove_queued(new_id):
                        stopped, automatic, status = True, False, None
                    else:
                        write_json(_stop_flag(project), {"prompt_ids": [new_id], "time": time.time()})
            except Exception as e:
                state["awaiting"] = True
                status = f"{warn}It could not be re-rolled automatically ({e}). Press RE-ROLL."
        elif automatic and broken:
            state["awaiting"] = True
            status = (f"{warn}The chain STOPPED here, so the rest of the video is not rendered from this segment. Look for an error in "
                      f"the console, then press RE-ROLL — or open SEGMENT REVIEW and use ⟲ RE-RENDER from here to the end.")
        elif automatic:
            if not is_last:
                waiting = [q for q in _queued_for(project) if q[1] == job and not q[2] and q[0] != cur_id]
                if waiting:  # Run was pressed twice: the other run carries the chain, this one stops here
                    status = (f"{name} {idx} done ({position + 1}/{len(order)}). Another Run of this project is already waiting "
                              f"in the queue; that run continues the chain.")
                else:
                    try:
                        new_id = queue_prompt_sync(nxt, extra_pnginfo, client_id)
                        status = f"{warn}{name} {idx} done ({position + 1}/{len(order)}). Segment {nxt_label} is queued and starts by itself."
                        if _take_stop(project):  # STOP arrived while the next segment was being queued
                            if _remove_queued(new_id):
                                stopped, automatic, status = True, False, None
                            else:
                                write_json(_stop_flag(project), {"prompt_ids": [new_id], "time": time.time()})
                    except Exception as e:
                        state["awaiting"] = True
                        status = f"{name} {idx} done, but the next segment could not be queued automatically ({e}). Press APPROVE."
            elif job == "render" and rr_mode == "single" and _missing_segments(project, int(segment_count)):
                # 2.3: SEGMENT REVIEW rendered one segment of a project that is not complete yet: no FINAL.mp4 until it is
                left = _missing_segments(project, int(segment_count))
                status = (f"{warn}Segment {idx} is rendered (SEGMENT REVIEW). Still to render: segment"
                          f"{'s' if len(left) > 1 else ''} {_ranges(left)} — press ▶ RENDER ALL REMAINING in SEGMENT REVIEW "
                          f"(or Run). FINAL.mp4 is stitched when every segment is there.")
            elif auto_stitch:
                try:
                    with _stitch_lock(project):
                        final, _rep = _do_stitch(state)
                    state["final_file"] = final
                    master_tail += _master_tail(_rep)
                    if rr_mode == "single" and len(glob.glob(gpath(video_dir(project), f"seg_{idx:02d}_*.mp4"))) <= 1:
                        # 2.3: ▶ RENDER of the last segment that was missing (its first render)
                        status = (f"{warn}Segment {idx} is rendered — every segment is there now. {os.path.basename(final)} is "
                                  f"written (soundtrack on top).")
                    elif rr_mode == "single":
                        status = (f"{warn}Segment {idx} is rendered again (SEGMENT REVIEW · RE-RENDER). {os.path.basename(final)} is "
                                  f"stitched again with the new version; the older versions stay in the folder.")
                    else:
                        status = f"{warn}All {len(order)} done. {os.path.basename(final)} is written (soundtrack on top)."
                except Exception as e:
                    state["awaiting"] = True
                    status = f"All {len(order)} done, but stitching failed: {e}. Fix it and press APPROVE to stitch again."
            else:
                status = f"All {len(order)} done. auto_stitch is OFF — run the STITCH workflow."
        if status is None:
            if stopped and gid in reroll:
                reroll[gid]["inputs"]["mode"] = GATE_MODES[1]
            state["awaiting"] = True
            why = ("Paused because STOP was pressed. " if stopped else "") + (warn + "RE-ROLL recommended. " if warn else "")
            if is_last:
                status = (f"{why}{name} {idx} ready ({position + 1}/{len(order)}, the last one). APPROVE stitches "
                          f"{'FINAL_FINISHED' if job == 'finish' else 'FINAL'}.mp4 · RE-ROLL renders it again with a new seed.")
            else:
                status = (f"{why}{name} {idx} ready ({position + 1}/{len(order)}). APPROVE renders segment {nxt_label} · "
                          f"RE-ROLL renders segment {idx} again with a new seed · APPROVE ALL finishes the rest without stopping.")
        status += master_tail
        state["status"] = status
        state["empty_rerolls"] = rerolled
        write_json(_state_path(project, job), state)
        print("[H3RD Gate] " + status.replace("·", "-").encode("ascii", "replace").decode("ascii"))
        images = [_ui_file(p) for p in (final, seg_file) if p]
        ui = {"images": images, "animated": (True,), "h3rd_status": [status],
              "h3rd_gate": [{"project": project, "job": job, "awaiting": state["awaiting"]}]}
        return {"ui": ui, "result": (status,)}


# ----------------------------------------------------------------------------------------------
# button actions (HTTP routes used by web/h3rd_longedit.js)
# ----------------------------------------------------------------------------------------------
def _start_stitch(st, path, cid):
    """Stitch in a background thread so the button's HTTP request returns at once (a re-encode can take minutes)."""
    project = st["project"]
    lock = _stitch_lock(project)
    if not lock.acquire(blocking=False):
        return {"ok": False, "message": "Stitching is already running for this project — the video appears here when it is done."}
    out_name = "FINAL_FINISHED" if st.get("job") == "finish" else "FINAL"
    st["awaiting"] = False
    st["status"] = f"Stitching {out_name}.mp4 … it appears on this node when it is done."
    write_json(path, st)

    def work():
        try:
            final, _rep = _do_stitch(st)
            st["final_file"] = final
            st["status"] = f"Approved. {os.path.basename(final)} is written (soundtrack on top)." + _master_tail(_rep)
            write_json(path, st)
            _push_ui(st, final, cid)
        except Exception as e:
            st["awaiting"] = True
            st["status"] = f"Stitching failed: {e}"
            write_json(path, st)
            _push_ui(st, None, cid)
        finally:
            lock.release()

    threading.Thread(target=work, name=f"h3rd-stitch-{project}", daemon=True).start()
    return {"ok": True, "message": st["status"]}


async def _queue_stored(st, path, key, cid, status):
    """Queue one of the stored follow-up prompts; `awaiting` is cleared first so a double click cannot queue twice."""
    p = st.get(key)
    if not p:
        return {"ok": False, "message": "This gate has no stored follow-up prompt — press Run."}
    was = st.get("awaiting", False)
    st["awaiting"] = False
    write_json(path, st)
    try:
        await queue_prompt_async(p, st.get("extra_pnginfo"), cid)
    except Exception as e:
        st["awaiting"] = was
        write_json(path, st)
        return {"ok": False, "message": f"Could not queue it: {e}"}
    st["status"] = status
    write_json(path, st)
    return {"ok": True, "message": status}


async def do_action(project, job, action, client_id=None):
    project = sanitize_project(project)
    job = job if job in JOBS else "render"
    path = _state_path(project, job)
    st = read_json(path)
    queued = _queued_for(project)
    if st and st.get("awaiting"):  # the prompt that produced this waiting state may still be finishing: not "busy"
        queued = [q for q in queued if q[0] != st.get("prompt_id")]
    if action == "status":
        if not st:
            return {"ok": False, "message": "", "busy": bool(queued)}
        return {"ok": True, "message": st.get("status", ""), "awaiting": st.get("awaiting", False), "busy": bool(queued)}
    if action == "stop":
        if not queued:
            if st and st.get("awaiting"):
                return {"ok": True, "message": f"Already paused at segment {st.get('segment_index')} — nothing is rendering. APPROVE continues."}
            return {"ok": True, "message": f"Nothing of project '{project}' is rendering or queued — there is nothing to stop."}
        write_json(_stop_flag(project), {"prompt_ids": [q[0] for q in queued], "time": time.time()})
        return {"ok": True, "message": "STOP noted: the chain pauses after the segment that is rendering now (APPROVE continues it later). "
                                       "To cancel that segment as well, press ComfyUI's cancel (X) button."}
    if action not in ("approve", "approve_all", "reroll", "resume"):
        return {"ok": False, "message": f"unknown action '{action}'"}
    if not st:
        return {"ok": False, "message": f"No {job} run found for project '{project}' yet. Press Run first."}
    if _stitch_lock(project).locked():
        return {"ok": False, "message": "Stitching is running — the video appears on this node when it is done."}
    if queued:
        return {"ok": False, "message": f"Project '{project}' has a segment rendering or queued right now — wait until it shows up "
                                        f"here (or press STOP)."}
    cid = client_id or st.get("client_id")
    idx = st.get("segment_index")
    order = st.get("order") or [idx]
    pos = int(st.get("position") or 0)
    nxt = order[pos + 1] if pos + 1 < len(order) else None
    name = "segment" if job == "render" else "finished segment"
    if action == "reroll":
        # allowed whenever nothing of this project is rendering: manual review, after STOP, or after the chain ended
        return await _queue_stored(st, path, "reroll_prompt", cid, f"Re-rolling {name} {idx} with a new seed.")
    if action in ("approve", "approve_all") and not st.get("awaiting"):
        if st.get("is_last") and st.get("final_file") and os.path.isfile(st["final_file"]):
            return {"ok": False, "message": f"The chain is finished: {os.path.basename(st['final_file'])} is written. "
                                            f"RE-ROLL renders the last segment again; Run starts a new chain."}
        return {"ok": False, "message": "Nothing is waiting here and nothing is rendering — the chain was interrupted "
                                        "(cancel, or ComfyUI was restarted). Press RESUME to continue it."}
    # approve / approve_all while waiting, or resume of an interrupted chain: continue after the stored position
    if st.get("is_last"):
        if action == "resume" and st.get("final_file") and os.path.isfile(st["final_file"]) and not st.get("awaiting"):
            return {"ok": True, "message": f"Nothing to resume: {os.path.basename(st['final_file'])} is written."}
        return _start_stitch(st, path, cid)
    key = "approve_all_prompt" if action == "approve_all" else "next_prompt"
    if action == "approve_all":
        status = f"Approved {name} {idx}. Rendering segment {nxt} and every one after it without stopping."
    elif action == "approve":
        status = f"Approved {name} {idx}. Rendering segment {nxt}."
    else:
        status = f"Resuming: rendering segment {nxt} (after {name} {idx})."
    return await _queue_stored(st, path, key, cid, status)


def _cross_site(request):
    """Same-origin check for the button routes (ComfyUI's own check is off with --enable-cors-header)."""
    if (request.headers.get("Sec-Fetch-Site") or "").lower() == "cross-site":
        return True
    origin = request.headers.get("Origin")
    host = request.headers.get("Host")
    if origin and host and origin.lower() != "null":
        o = urllib.parse.urlparse(origin)
        h = urllib.parse.urlsplit("//" + host)
        if (o.hostname or "").lower() != (h.hostname or "").lower():
            return True
    return False


def register_routes():
    if getattr(register_routes, "_done", False):
        return
    ps = _server()
    if ps is None:
        return
    from aiohttp import web

    @ps.routes.post("/h3rd/chain/action")
    async def _action(request):
        if _cross_site(request):
            return web.json_response({"ok": False, "message": "cross-site request blocked"}, status=403)
        try:
            body = await request.json()
        except Exception:
            body = {}
        try:
            res = await do_action(body.get("project", ""), body.get("job", "render"), body.get("action", ""), body.get("client_id"))
        except Exception as e:
            res = {"ok": False, "message": f"{type(e).__name__}: {e}"}
        return web.json_response(res)

    @ps.routes.get("/h3rd/chain/status")
    async def _status(request):
        res = await do_action(request.rel_url.query.get("project", ""), request.rel_url.query.get("job", "render"), "status")
        return web.json_response(res)

    register_routes._done = True


# ----------------------------------------------------------------------------------------------
# FINISH CONTROL
# ----------------------------------------------------------------------------------------------
class H3RDFinishControl:
    """OFF: Run renders the chain. ON: Run walks the listed segments through the passes that are
    switched on (motion refine -> upscale -> face refine, in that order) and stitches
    FINAL_FINISHED.mp4 from the newest version of every segment. 2.2: the SEGMENT REVIEW buttons
    queue single-segment, single-pass runs through this node (review_job = manual); you never set that.
    2.2.9: `upscale` (was `upscale_1_25x`) runs SeedVR2 in group 10 — same switch, same place.
    2.4.7: `face_refine_from_original` (optional, the last widget, OFF = exactly as before). With motion_refine and
    face_refine both ON, face refine works on the motion-refined frames of the same run — it always did. ON: it works
    on the original render instead; both passes are then made from the render, each is kept as its own take, and the
    finished segment is the face refine. Two outputs are appended for it (`face_after_motion`, `face_passes`); no
    output moved. In a workflow without an upscale group the web extension hides `upscale` (it was only marked)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "finish": ("BOOLEAN", {"default": False, "label_on": "ON — Run finishes the segments below", "label_off": "OFF — Run renders the chain"}),
                "segments": ("STRING", {"default": "all", "tooltip": "all, or a list: 0,3,5,7 · ranges work too: 2-5"}),
                "motion_refine": ("BOOLEAN", {"default": False, "tooltip": "Group 09: re-renders the fast parts with more frames (less smear)."}),
                "upscale": ("BOOLEAN", {"default": True, "tooltip": "Group 10: SeedVR2 upscale to 1080p — sharper, real detail, the same picture "
                                                                    "(it does not re-render the scene). Joins are blended in FINAL_FINISHED.mp4."}),
                "face_refine": ("BOOLEAN", {"default": False, "tooltip": "Group 11: crops the face, re-renders it larger, stitches it back."}),
                "cursor": ("INT", {"default": 0, "min": 0, "max": 9999, "tooltip": "Position in the list — moved by the FINISH gate. Leave 0."}),
            },
            "optional": {
                "review_job": ("STRING", {"forceInput": True, "tooltip": "Set by the SEGMENT REVIEW buttons for one manual pass. Leave unconnected."}),
                "review_source": ("STRING", {"forceInput": True, "tooltip": "Set by the SEGMENT REVIEW buttons (original, motion:K, upscale:K). Leave unconnected."}),
                # 2.4.7: appended as the last widget, so a workflow file keeps every widget value in its place
                "face_refine_from_original": ("BOOLEAN", {
                    "default": False,
                    "label_on": "ON — face refine works on the original render",
                    "label_off": "OFF — face refine works on the motion-refined video",
                    "tooltip": "Only matters when motion_refine and face_refine are both ON. OFF (default): the segment goes through "
                               "motion refine first, and face refine works on that motion-refined video. ON: face refine works on the "
                               "original render instead — both passes are then made from the render, each is kept as its own take "
                               "(FINAL_MOTION.mp4 and FINAL_FACE.mp4), and FINAL_FINISHED.mp4 holds the face refine. With motion_refine "
                               "OFF, face refine always works on the original render."}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("BOOLEAN", "BOOLEAN", "STRING", "INT", "BOOLEAN", "BOOLEAN", "BOOLEAN", "STRING", "STRING",
                    "BOOLEAN", "STRING", "STRING", "BOOLEAN", "STRING", "BOOLEAN", "STRING")
    RETURN_NAMES = ("finish_on", "render_on", "segments", "cursor", "motion_on", "upscale_on", "face_on", "passes", "info",
                    "auto_finish_on", "run_tag", "source", "upscale_from_frames", "rerender",
                    # 2.4.7, appended (no output of an older workflow file moves): does face refine take the motion-refined
                    # frames of this run (FACE 1 — INPUT), and the passes its take is made of (SAVE PASS — face result)
                    "face_after_motion", "face_passes")
    FACE_AFTER_MOTION_SLOT = 14
    FUNCTION = "control"
    CATEGORY = "H3RD/long edit"

    def control(self, finish, segments, motion_refine, face_refine, cursor, upscale=None, review_job="", review_source="original",
                upscale_1_25x=None, face_refine_from_original=False, prompt=None):
        # 2.2.9: `upscale_1_25x` (2.2.8 and older prompts) still counts when `upscale` is not given
        up = bool(upscale if upscale is not None else (upscale_1_25x if upscale_1_25x is not None else False))
        has_upscale = workflow_has_pass(prompt, "upscale")
        if up and not has_upscale:  # 2.3: the workflow has no upscale group — the switch does nothing
            print("[H3RD Finish] upscale is ON, but this workflow has no upscale group (2.3) — ignored")
            up = False
        passes = "+".join(n for n, on in (("motion", motion_refine), ("upscale", up), ("face", face_refine)) if on) or "none"
        if finish and passes == "none":
            raise ValueError("FINISH CONTROL is ON but no pass is switched on — turn on motion_refine"
                             + (", upscale" if has_upscale else "") + " and/or face_refine.")
        f = bool(finish)
        manual = f and str(review_job or "") == "manual"
        source = str(review_source or "original") if manual else "original"
        from_frames = manual and not source.startswith("original")
        # 2.2.4: SEGMENT REVIEW ▶ RE-RENDER queues a render run with review_job = rerender, review_source = single | to_end
        rerender = str(review_source or "") if (not f and str(review_job or "") == "rerender") else ""
        if rerender not in ("single", "to_end"):
            rerender = ""
        # 2.4.7: with motion refine and face refine both ON, face refine works on the motion-refined frames of this run
        # (as it always did) — unless face_refine_from_original is ON: then on the original render, as in a face-only run
        direct = bool(face_refine_from_original) and bool(motion_refine) and bool(face_refine)
        if direct and not finish_output_wired(prompt, self.FACE_AFTER_MOTION_SLOT):
            # a workflow file from before 2.4.7: its face refine is wired to `motion_on`, so the switch cannot reach it
            print("[H3RD Finish] face_refine_from_original is ON, but this workflow file is older than 2.4.7 (its face refine is "
                  "wired to motion_on) — ignored: face refine works on the motion-refined video. Use the 2.4.7 workflow.")
            direct = False
        face_after_motion = f and bool(motion_refine) and not direct
        face_passes = ("+".join(p for p in passes.split("+") if p != "motion") or "none") if direct else passes
        if manual:
            info = f"MANUAL (SEGMENT REVIEW): segment {segments} through {passes}, from {source}"
        elif rerender:
            info = "RE-RENDER (SEGMENT REVIEW): " + ("this one segment, its end pinned to the version it replaces" if rerender == "single"
                                                     else "this segment and every one after it")
        else:
            info = (f"FINISH ON: segments '{segments}' through {passes}" if finish else "FINISH OFF: Run renders the chain")
            if finish and direct:
                info += " — face refine works on the original render (face_refine_from_original)"
        print("[H3RD Finish] " + info)
        return (f, not f, segments, int(cursor), f and motion_refine, f and up, f and face_refine, passes, info,
                f and not manual, "manual" if manual else "auto", source, f and (bool(motion_refine) or from_frames), rerender,
                face_after_motion, face_passes)


def finish_output_wired(prompt, slot):
    """2.4.7: is output `slot` of FINISH CONTROL wired to anything in the running workflow? True when unknown."""
    if not isinstance(prompt, dict) or not prompt:
        return True
    ids = {str(k) for k, v in prompt.items() if isinstance(v, dict) and v.get("class_type") == FINISH}
    if not ids:
        return True
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        for v in (node.get("inputs") or {}).values():
            if isinstance(v, (list, tuple)) and len(v) == 2 and str(v[0]) in ids and v[1] == slot:
                return True
    return False


def workflow_has_pass(prompt, pass_name):
    """2.3: does the running workflow have this pass group (a SAVE PASS node for it)? True when unknown."""
    if not isinstance(prompt, dict) or not prompt:
        return True
    for node in prompt.values():
        if isinstance(node, dict) and str(node.get("class_type", "")).endswith("H3RDSavePass"):
            if (node.get("inputs") or {}).get("pass_name") == pass_name:
                return True
    return False


def rerender_of_prompt(prompt):
    """'single' / 'to_end' when the prompt is a SEGMENT REVIEW re-render (2.2.4), else ''."""
    if isinstance(prompt, dict):
        for node in prompt.values():
            if isinstance(node, dict) and node.get("class_type") == FINISH:
                inp = node.get("inputs") or {}
                if inp.get("finish") is not True and inp.get("review_job") == "rerender" and inp.get("review_source") in ("single", "to_end"):
                    return inp["review_source"]
    return ""


# ----------------------------------------------------------------------------------------------
# small switches
# ----------------------------------------------------------------------------------------------
class H3RDBlockUnless:
    """Passes `value` through when `enable` is ON; otherwise blocks everything behind it silently
    (and never evaluates what is in front of it)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": (ANY, {"lazy": True}), "enable": ("BOOLEAN", {"forceInput": True})}}

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("value",)
    FUNCTION = "run"
    CATEGORY = "H3RD/long edit"

    def check_lazy_status(self, value=None, enable=False):
        return ["value"] if enable and value is None else []

    def run(self, value=None, enable=False):
        return (value,) if enable else (ExecutionBlocker(None),)


class H3RDPickLatent:
    """b when use_b is ON, else a. Only the chosen branch is evaluated."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"use_b": ("BOOLEAN", {"forceInput": True})},
                "optional": {"a": ("LATENT", {"lazy": True}), "b": ("LATENT", {"lazy": True})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "pick"
    CATEGORY = "H3RD/long edit"

    def check_lazy_status(self, use_b=False, a=None, b=None):
        want = "b" if use_b else "a"
        return [want] if (b if use_b else a) is None else []

    def pick(self, use_b=False, a=None, b=None):
        out = b if use_b else a
        if out is None:
            raise ValueError("H3RD Pick Latent: the chosen input is not connected")
        return (out,)


class H3RDPickModel:
    """b when use_b is ON, else a. Only the chosen branch is evaluated (2.1: the low-VRAM patches run
    only for the 720p / native presets)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"use_b": ("BOOLEAN", {"forceInput": True})},
                "optional": {"a": ("MODEL", {"lazy": True}), "b": ("MODEL", {"lazy": True})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "pick"
    CATEGORY = "H3RD/long edit"

    def check_lazy_status(self, use_b=False, a=None, b=None):
        want = "b" if use_b else "a"
        return [want] if (b if use_b else a) is None else []

    def pick(self, use_b=False, a=None, b=None):
        out = b if use_b else a
        if out is None:
            raise ValueError("H3RD Pick Model: the chosen input is not connected")
        return (out,)


class H3RDPickImages:
    """The first of first / second / third whose switch is ON, else fallback. Only that branch is evaluated."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"use_first": ("BOOLEAN", {"forceInput": True})},
                "optional": {"use_second": ("BOOLEAN", {"forceInput": True}), "use_third": ("BOOLEAN", {"forceInput": True}),
                             "first": ("IMAGE", {"lazy": True}), "second": ("IMAGE", {"lazy": True}),
                             "third": ("IMAGE", {"lazy": True}), "fallback": ("IMAGE", {"lazy": True})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "pick"
    CATEGORY = "H3RD/long edit"

    @staticmethod
    def _which(use_first, use_second, use_third):
        return "first" if use_first else "second" if use_second else "third" if use_third else "fallback"

    def check_lazy_status(self, use_first=False, use_second=False, use_third=False, first=None, second=None, third=None, fallback=None):
        w = self._which(use_first, use_second, use_third)
        return [w] if {"first": first, "second": second, "third": third, "fallback": fallback}[w] is None else []

    def pick(self, use_first=False, use_second=False, use_third=False, first=None, second=None, third=None, fallback=None):
        w = self._which(use_first, use_second, use_third)
        out = {"first": first, "second": second, "third": third, "fallback": fallback}[w]
        if out is None:
            raise ValueError(f"H3RD Pick Images: input '{w}' is chosen but not connected")
        return (out,)


class H3RDLoadChainLatent:
    """A rendered segment's chain latent (written by Motion Context Save Latent) as a standard H3 AV latent,
    for the finish passes. Its cache key covers every chain latent on disk, so a finish pass whose inputs did
    not change is taken from ComfyUI's cache instead of being rendered again."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent_folder": ("STRING", {"forceInput": True}), "clip_index": ("INT", {"forceInput": True})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "H3RD/long edit"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # ComfyUI 0.43 passes None for wired inputs, so the fingerprint is over all chain latents
        try:
            files = sorted(glob.glob(os.path.join(glob.escape(os.path.join(out_dir(), "h3_chain")), "*", "*_?????.safetensors")))
            return "|".join(f"{p}:{os.stat(p).st_mtime_ns}:{os.stat(p).st_size}" for p in files)
        except Exception:
            return float("nan")

    def load(self, latent_folder, clip_index):
        import comfy.nested_tensor
        import comfy.utils
        folder = os.path.join(out_dir(), str(latent_folder))
        hits = glob.glob(gpath(folder, f"*_{int(clip_index):05d}.safetensors"))
        if not hits:
            raise ValueError(f"no chain latent clip_{int(clip_index):05d} in output/{latent_folder} — render that segment first")
        data = comfy.utils.load_torch_file(hits[0], safe_load=True)
        if "video" not in data or "audio" not in data:
            raise ValueError(f"{os.path.basename(hits[0])} is not a Motion Context chain latent (no video/audio streams)")
        video = data["video"].contiguous().clone()
        audio = data["audio"].contiguous().clone()
        print(f"[H3RD Finish] loaded {os.path.basename(hits[0])}: video {tuple(video.shape)}, audio {tuple(audio.shape)}")
        return ({"samples": comfy.nested_tensor.NestedTensor((video, audio))},)


class H3RDSplitAV:
    """Video part of an H3 audio+video latent (for the 3D latent upscaler)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"av_latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("video_latent",)
    FUNCTION = "split"
    CATEGORY = "H3RD/long edit"

    def split(self, av_latent):
        s = av_latent["samples"]
        if getattr(s, "is_nested", False):
            v = s.tensors[0]
        elif isinstance(s, (list, tuple)):
            v = s[0]
        else:
            v = s
        return ({"samples": v},)


class H3RDJoinAV:
    """New video latent + the audio of an existing H3 AV latent -> an H3 AV latent."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video_latent": ("LATENT",), "av_latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("av_latent",)
    FUNCTION = "join"
    CATEGORY = "H3RD/long edit"

    def join(self, video_latent, av_latent):
        import comfy.nested_tensor
        v = video_latent["samples"]
        if getattr(v, "is_nested", False):
            v = v.tensors[0]
        s = av_latent["samples"]
        audio = s.tensors[1] if getattr(s, "is_nested", False) else s[1]
        ref = s.tensors[0] if getattr(s, "is_nested", False) else s[0]
        if tuple(v.shape[-3:]) != tuple(ref.shape[-3:]):
            raise ValueError(f"H3RD Join AV: video latent {tuple(v.shape)} does not match the segment latent {tuple(ref.shape)}")
        return ({"samples": comfy.nested_tensor.NestedTensor((v.to(ref.dtype), audio))},)


class H3RDPasteBack:
    """Pastes the source back wherever paste_mask is 1 (the plate around the person), at the size
    of `images`. The mask is resized to fit; the source should already be loaded at that size."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "source": ("IMAGE",), "paste_mask": ("MASK",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "paste"
    CATEGORY = "H3RD/long edit"

    def paste(self, images, source, paste_mask):
        n, h, w = images.shape[0], images.shape[1], images.shape[2]

        def fit_frames(t, k):
            if t.shape[0] >= k:
                return t[:k]
            return torch.cat([t, t[-1:].expand(k - t.shape[0], *t.shape[1:])], dim=0)
        src = fit_frames(source, n).to(images.device, images.dtype)
        if src.shape[1:3] != (h, w):
            src = F.interpolate(src.permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False, antialias=True).permute(0, 2, 3, 1).clamp(0, 1)
        m = paste_mask if paste_mask.dim() == 3 else paste_mask.unsqueeze(0)
        m = fit_frames(m, n).to(images.device, images.dtype)
        if m.shape[1:3] != (h, w):
            m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
        m = m.clamp(0, 1).unsqueeze(-1)
        return (torch.lerp(images, src, m),)  # one output tensor, no full-size temporaries


NODE_CLASS_MAPPINGS = {
    "H3RDReviewGate": H3RDReviewGate,
    "H3RDFinishControl": H3RDFinishControl,
    "H3RDBlockUnless": H3RDBlockUnless,
    "H3RDPickLatent": H3RDPickLatent,
    "H3RDPickImages": H3RDPickImages,
    "H3RDPickModel": H3RDPickModel,
    "H3RDLoadChainLatent": H3RDLoadChainLatent,
    "H3RDSplitAV": H3RDSplitAV,
    "H3RDJoinAV": H3RDJoinAV,
    "H3RDPasteBack": H3RDPasteBack,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RDReviewGate": "H3RD Review Gate (auto / manual chain)",
    "H3RDFinishControl": "H3RD Finish Control (pick segments + passes)",
    "H3RDBlockUnless": "H3RD Block Unless",
    "H3RDPickLatent": "H3RD Pick Latent",
    "H3RDPickImages": "H3RD Pick Images",
    "H3RDPickModel": "H3RD Pick Model",
    "H3RDLoadChainLatent": "H3RD Load Chain Latent (finish)",
    "H3RDSplitAV": "H3RD Split AV Latent (video)",
    "H3RDJoinAV": "H3RD Join AV Latent",
    "H3RDPasteBack": "H3RD Paste Source Back",
}
