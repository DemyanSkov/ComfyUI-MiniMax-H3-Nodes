"""Shared helpers for ComfyUI-H3RD-LongEdit 2.0 (paths, JSON state, ffmpeg, blockers)."""
import glob
import json
import os
import re
import shutil
import tempfile
import time

try:
    import folder_paths
except Exception:  # pragma: no cover - standalone tests
    folder_paths = None

try:
    from comfy_execution.graph_utils import ExecutionBlocker
except Exception:  # pragma: no cover
    class ExecutionBlocker:  # type: ignore
        def __init__(self, message=None):
            self.message = message

FPS = 24


class AnyType(str):
    """Matches every socket type (the usual ComfyUI wildcard idiom; 0.43 also treats '*' as Any)."""

    def __ne__(self, other):
        return False


ANY = AnyType("*")


def out_dir():
    return folder_paths.get_output_directory() if folder_paths else os.path.abspath("output")


def sanitize_project(project):
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", (project or "").strip()) or "H3_PROJECT"


def chain_dir(project):
    return os.path.join(out_dir(), "h3_chain", sanitize_project(project))


def video_dir(project):
    return os.path.join(out_dir(), "video", "H3_LongEdit", sanitize_project(project))


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def plan_entry(project, index):
    """2.4.0: the SEGMENT PLANNER's entry for segment `index` of a project (its plan.json), or None."""
    segs = (read_json(os.path.join(chain_dir(project), "plan.json")) or {}).get("segments") or []
    try:
        i = int(index)
    except (TypeError, ValueError):
        return None
    return segs[i] if 0 <= i < len(segs) and isinstance(segs[i], dict) else None


def starts_shot(project, index):
    """2.4.0 CUT SCENES: True when segment `index` (> 0) starts a new shot of Video 3. Nothing is carried over into it
    from the segment before (no replay frames, no seam / colour / texture join, no join blending): the cut stays a cut.
    Always False for a project rendered without CUT SCENES."""
    s = plan_entry(project, index)
    return bool(s and int(index) > 0 and s.get("shot_start"))


def shot_of(project, index):
    """2.4.0 CUT SCENES: the shot (0, 1, ...) segment `index` belongs to, or None for a project rendered without CUT SCENES.
    Every shot keeps its own identity anchor and its own colour and texture reference, like a project of its own."""
    s = plan_entry(project, index)
    if not s or s.get("shot") is None:
        return None
    try:
        return int(s["shot"])
    except (TypeError, ValueError):
        return None


def write_json(path, data):
    """Atomic write (temp file + replace) so a crash never leaves half a state file."""
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        for attempt in range(40):  # Windows: the target can be open for a moment (a reader, antivirus, OneDrive)
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.05)
    except Exception:
        try:
            os.remove(tmp)
        except Exception:
            pass
        raise


def ffmpeg_exe():
    for cand in ("ffmpeg", "ffmpeg.exe"):
        p = shutil.which(cand)
        if p:
            return p
    try:  # imageio-ffmpeg ships a binary and is installed on most ComfyUI setups
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def rel_to_output(path):
    """(subfolder, filename) of a file under the output directory, for UI previews."""
    rel = os.path.relpath(path, out_dir())
    sub, fn = os.path.split(rel)
    return sub.replace(os.sep, "/"), fn


def gpath(directory, pattern):
    """glob pattern inside `directory`, with the directory escaped ('D:\\AI [portable]\\...' has glob brackets)."""
    return os.path.join(glob.escape(directory), pattern)


def run_ffmpeg(cmd):
    """subprocess.run for ffmpeg with stderr decoded as UTF-8 (Windows' ANSI code page fails on paths and tags)."""
    import subprocess
    if cmd and os.path.basename(str(cmd[0])).lower().startswith("ffmpeg") and "-nostdin" not in cmd:
        cmd = [cmd[0], "-nostdin"] + list(cmd[1:])
    r = subprocess.run(cmd, capture_output=True)
    r.stderr_text = (r.stderr or b"").decode("utf-8", "replace")
    return r
