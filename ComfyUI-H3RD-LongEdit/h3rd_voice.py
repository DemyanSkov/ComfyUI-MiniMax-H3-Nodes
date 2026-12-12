"""2.4.2: NEW VOICE — a voice file on AUDIO 1 whose words the character speaks with lip-sync, as workflow 01 does it.

What workflow 01 does (read from the user's renders 00178 / 00179 and its prompt node, which is this workflow's prompt node):
the prompt carries the spoken words and names <Audio 1> as the voice, H3 speaks them again in its own sound track and
makes the lips together with that track, and that track is the video's sound. Long Edit had the second half once (2.3.2:
SEGMENT SOUND, the stitch joins the segments' own sound) and took it out again in 2.3.3 because the lips did not follow:
the first half was never there — the Long Edit prompt has no spoken words and tells H3 to follow the original mouth.

This file is the first half. Two nodes, both do nothing unless NEW VOICE is switched on:

H3RDVoiceMode    AUDIO 1 MODE: `copy the file (as before)` (default) or `new voice`, and the script: the words of the
                 AUDIO 1 file. Its `new_voice` goes to VIDEO 3 (h3_sound -> SEGMENT SOUND, the stitch) and to the node below.
H3RDVoiceScript  one render = one segment, and a segment hears only its own piece of AUDIO 1, so it must be given only the
                 words of that piece. The node finds when each word of the script is spoken in the file (Whisper, when a
                 Whisper model is already on this computer — nothing is ever downloaded; else an estimate from the pauses),
                 takes the words of this segment and puts the spoken line in front of the prompt (the prompt node's
                 prompt_prefix, where the LoRA trigger words already go). `copy the file`: the trigger words pass through
                 as the very same text, the sound is not looked at, and the render is the one 2.4.1 makes.

2.4.4: AUDIO 1 is ONE node in the workflow.

H3RDVoiceInput   AUDIO 1 — NEW VOICE: the voice file, its script and the speaker. In the workflow it is muted by default.
                 Muted, it sends nothing: VIDEO 3 gets no voice file and no new_voice, so AUDIO 1 is Video 3's own sound
                 and the lips follow Video 3 (what a muted AUDIO 1 loader gave). Switched on, it is `new voice`: the file
                 is read with ComfyUI's own Load Audio code, so VIDEO 3 gets the very sound the loader gave.
                 A muted node sends nothing, so H3RDVoiceScript takes `voice` as an optional input now.
H3RDVoiceMode    not in the 2.4.4 workflow (`copy the file` with a file is gone there); kept for 2.4.2 / 2.4.3 files.

2.4.5: Video 3's OWN voice with lips made for it — no second file.

Muted, the sound is copied and the lips are a copy of Video 3's mouth: weak on a swapped person. Real lip-sync with the
video's own voice came from the node switched on with the video itself as the voice file and its words in `script`
(tested 2026-11-18). 2.4.5 builds that in.

H3RDVoiceInput   the first entry of its file list is `Video 3's own voice (no file needed)`. With it the node sends no
                 sound, only a marker: VIDEO 3 takes its own sound as the voice (from start_seconds on, cut where the
                 render ends) and the person speaks `script` with lips made for the words. The soundtrack is Video 3's
                 own sound itself, sample-exact — not H3's re-speaking of it, which can begin a shot with a made-up
                 syllable. No second upload, and any start_seconds.
H3RDVoiceScript  with Video 3's own voice the words are timed on the WHOLE sound of Video 3 (`script` holds the whole
                 video's words) and a segment gets the ones spoken inside the rendered part, so a test of a few
                 seconds needs no shorter script. A voice file is handled exactly as in 2.4.4.
"""
import difflib
import hashlib
import os
import re

import numpy as np

MODES = ["copy the file (as before)", "new voice — the character speaks the script"]
WHISPER_ORDER = ("small.en", "small", "base.en", "base", "tiny.en", "tiny")   # the best one that is already on the disk
TAG = "[H3RD New Voice] "

_TIMES = {}   # (sound hash, script hash) -> ([(start, end)] per script word, how)


def is_on(mode):
    return str(mode) == MODES[1] or mode is True


# --------------------------------------------------------------------------------------------------------------------
# the script
# --------------------------------------------------------------------------------------------------------------------
def script_words(script):
    """The script as words, each with the punctuation that hangs on it. Line breaks are spaces."""
    return [w for w in re.split(r"\s+", str(script or "").replace("\r", " ").replace("\n", " ").strip()) if w]


def norm(word):
    """A word as its letters and digits only, lower case — in any alphabet (Whisper writes every language in its own)."""
    return re.sub(r"[\W_]+", "", str(word).lower().replace("’", "").replace("'", ""), flags=re.UNICODE)


def weight(word):
    """Roughly how long a word takes to say: its vowel groups; without Latin vowels (another alphabet), its length."""
    w = norm(word)
    return float(len(re.findall(r"[aeiouy]+", w)) or max(1, round(len(w) / 2.5)))


def ends_sentence(word):
    return bool(re.search(r"[.!?…]['\"”’)]*$", word))


# --------------------------------------------------------------------------------------------------------------------
# the sound
# --------------------------------------------------------------------------------------------------------------------
def mono(audio, sr=16000):
    """AUDIO -> float32 mono at sr (linear resampling: enough for finding words and pauses)."""
    wf = audio["waveform"]
    wf = wf[0] if wf.dim() == 3 else wf
    x = wf.detach().float().mean(dim=0).cpu().numpy()
    sr0 = int(audio["sample_rate"])
    if sr0 != sr and len(x) > 1:
        t = np.arange(int(round(len(x) * sr / float(sr0)))) * (sr0 / float(sr))
        x = np.interp(t, np.arange(len(x)), x)
    return np.ascontiguousarray(x, dtype=np.float32)


def speech_spans(x, sr=16000, hop_s=0.02, min_pause_s=0.14, min_speech_s=0.06):
    """[(start, end)] seconds where somebody speaks: loudness above a floor taken from the file itself."""
    hop = int(sr * hop_s)
    n = len(x) // hop
    if n < 3:
        return []
    rms = np.sqrt((x[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    peak = float(np.percentile(rms, 97))
    if peak < 1e-4:
        return []
    on = rms > max(peak * 0.06, 1e-4)
    spans, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        if not v and start is not None:
            spans.append([start * hop_s, i * hop_s])
            start = None
    if start is not None:
        spans.append([start * hop_s, n * hop_s])
    merged = []
    for s in spans:   # a short dip inside a word is not a pause
        if merged and s[0] - merged[-1][1] < min_pause_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(a, b) for a, b in merged if b - a >= min_speech_s]


def estimate_times(x, words, sr=16000):
    """Without a speech model: the words spread over the spoken parts of the file by how long each takes to say. When the
    file has as many spoken parts as the script has sentences, every sentence gets its own part (pauses = full stops)."""
    spans = speech_spans(x, sr) or [(0.0, len(x) / float(sr))]
    sentences, cur = [], []
    for t in words:
        cur.append(t)
        if ends_sentence(t):
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)
    if len(sentences) == len(spans) and len(spans) > 1:
        out = []
        for sent, (a, b) in zip(sentences, spans):
            w = np.array([weight(t) for t in sent], dtype=np.float64)
            e = a + np.concatenate([[0.0], np.cumsum(w)]) / max(w.sum(), 1e-9) * (b - a)
            out += [(float(e[i]), float(e[i + 1])) for i in range(len(sent))]
        return out
    total = sum(b - a for a, b in spans)
    w = np.array([weight(t) for t in words], dtype=np.float64)
    edges = np.concatenate([[0.0], np.cumsum(w)]) / max(w.sum(), 1e-9) * total   # on the "speech only" clock

    def real(t):
        for a, b in spans:
            if t <= b - a + 1e-9:
                return a + max(t, 0.0)
            t -= b - a
        return spans[-1][1]
    return [(real(edges[i]), real(edges[i + 1])) for i in range(len(words))]


def whisper_model_file():
    """The best Whisper model that is already on this computer, or None. Nothing is downloaded."""
    roots = [os.path.join(os.path.expanduser("~"), ".cache", "whisper")]
    env = os.environ.get("XDG_CACHE_HOME")
    if env:
        roots.insert(0, os.path.join(env, "whisper"))
    for name in WHISPER_ORDER:
        for r in roots:
            p = os.path.join(r, name + ".pt")
            if os.path.isfile(p):
                return name, r
    return None


def whisper_words(x):
    """[(word, start, end)] heard in the file, or None when Whisper or a local model is not there."""
    found = whisper_model_file()
    if found is None:
        return None, "no Whisper model on this computer"
    try:
        import whisper
    except Exception as e:
        return None, f"Whisper is not installed ({type(e).__name__})"
    name, root = found
    try:
        model = whisper.load_model(name, device="cpu", download_root=root)
        res = model.transcribe(x, word_timestamps=True, fp16=False, condition_on_previous_text=False, verbose=None)
    except Exception as e:
        return None, f"Whisper failed ({type(e).__name__}: {e})"
    out = []
    for seg in res.get("segments") or []:
        for w in seg.get("words") or []:
            if norm(w.get("word", "")):
                out.append((w["word"].strip(), float(w["start"]), float(w["end"])))
    return (out or None), f"Whisper {name}"


def align(words, heard, fallback):
    """Times for the script's words from the words Whisper heard. The script is the truth for the text; a word Whisper
    did not hear the same way gets its time between its neighbours (shared out as in the estimate)."""
    a, b = [norm(w) for w in words], [norm(h[0]) for h in heard]
    times = [None] * len(words)
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            times[blk.a + k] = (heard[blk.b + k][1], heard[blk.b + k][2])
    found = [t is not None for t in times]
    hits = sum(found)
    if hits < max(2, -(-len(words) // 2)):          # under half of the script heard: not the same words
        return None, hits, found
    i = 0
    while i < len(words):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(words) and times[j] is None:
            j += 1
        lo = times[i - 1][1] if i > 0 else min(fallback[i][0], times[j][0] if j < len(words) else fallback[i][0])
        hi = times[j][0] if j < len(words) else max(fallback[j - 1][1], lo)
        hi = max(hi, lo)
        w = np.array([weight(t) for t in words[i:j]])
        e = lo + np.concatenate([[0.0], np.cumsum(w)]) / max(w.sum(), 1e-9) * (hi - lo)
        for k in range(i, j):
            times[k] = (float(e[k - i]), float(e[k - i + 1]))
        i = j
    return times, hits, found


def word_times(audio, script):
    """[(start, end)] seconds for every word of the script on the sound's own clock, and how they were found."""
    words = script_words(script)
    if not words:
        return [], [], "no script"
    x = mono(audio)
    key = (hashlib.sha1(x.tobytes()).hexdigest(), hashlib.sha1(" ".join(words).encode("utf-8")).hexdigest())
    if key in _TIMES:
        return words, _TIMES[key][0], _TIMES[key][1]
    est = estimate_times(x, words)
    heard, how = whisper_words(x)
    times = None
    if heard:
        times, hits, found = align(words, heard, est)
        how = (f"{how}: {hits} of {len(words)} words found in the sound" if times is not None
               else f"{how} heard other words than the script ({hits} of {len(words)} match) — times estimated from the pauses")
        if times is not None:
            # the script goes on after the sound ends (a voice file longer than the video is cut at the video's end): the
            # words after the last one that was heard, when the sound stops right there, belong to no segment
            last = max(i for i, f in enumerate(found) if f)
            spans = speech_spans(x)
            left = words[last + 1:]
            # ... and only when there is no room left for them (0.15 s a word): a last word that Whisper merely heard
            # differently is still spoken and stays
            if left and spans and spans[-1][1] - times[last][1] < 0.15 * len(left):
                for i in range(last + 1, len(words)):
                    times[i] = (float("inf"), float("inf"))
                how += (f"; the last {len(left)} script word{'s' if len(left) != 1 else ''} ({' '.join(left)}) come after the end of the "
                        f"sound and are left out")
    else:
        how = f"times estimated from the pauses ({how})"
    if times is None:
        times = est
    _TIMES[key] = (times, how)
    return words, times, how


def words_between(words, times, t0, t1):
    """The words whose middle is spoken in [t0, t1)."""
    return [w for w, (a, b) in zip(words, times) if t0 <= (a + b) / 2.0 < t1]


# --------------------------------------------------------------------------------------------------------------------
# the line that goes in front of the prompt
# --------------------------------------------------------------------------------------------------------------------
def spoken_line(words, speaker):
    who = str(speaker or "").strip() or "<Subject 1>"
    if not words:
        return f"In this part {who} does not speak: the lips stay together and {who} is silent."
    text = " ".join(words).replace("“", "").replace("”", "").replace('"', "")
    return (f"In this part {who} speaks on camera in the voice of <Audio 1> and says exactly these words, without paraphrasing, adding, "
            f"skipping or repeating any word: “{text}” The mouth, jaw and lips of {who} are performed anew for these words: they form "
            f"every syllable in sync with the voice. The mouth movements of the original person in <Video 3> are not copied.")


def join_prefix(prefix, line):
    """The prompt node writes `prefix, prompt`: the trigger words stay first, the spoken line follows them."""
    p = str(prefix or "").strip().rstrip(", ")
    return (p + ", " + line) if p else line


class H3RDVoiceMode:
    """AUDIO 1 MODE. `copy the file` (default): AUDIO 1 is used exactly as before. `new voice`: a voice file is loaded on
    AUDIO 1 and the character speaks its words with lip-sync — H3 speaks them again in its own voice track (your voice,
    cloned), and that track is the video's sound, as in workflow 01. Type the words of the file into `script`."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mode": (MODES, {"default": MODES[0], "tooltip": "copy the file: exactly as before (a file on AUDIO 1 is the final sound as it is; "
                                                             "the lips follow Video 3). new voice: the character speaks the words of the "
                                                             "AUDIO 1 file with lip-sync; the final sound is the voice H3 makes from it."}),
            "script": ("STRING", {"multiline": True, "default": "", "tooltip": "new voice only: the words spoken in the AUDIO 1 file, exactly "
                                                                              "as spoken, in one piece. The workflow gives every segment its "
                                                                              "own part."}),
            "speaker": ("STRING", {"default": "<Subject 1>", "tooltip": "new voice only: who speaks, named as in your prompt (<Subject 1> = the "
                                                                       "first person of subject_definitions)."}),
        }}

    RETURN_TYPES = ("BOOLEAN", "H3RD_VOICE")
    RETURN_NAMES = ("new_voice", "voice")
    FUNCTION = "mode_out"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "AUDIO 1 MODE: copy the file (as before) / new voice (the character speaks the script with lip-sync, as workflow 01)."

    def mode_out(self, mode, script="", speaker="<Subject 1>"):
        on = is_on(mode)
        if on and not script_words(script):
            raise ValueError("AUDIO 1 MODE is `new voice`, but the script is empty. Type the words of the AUDIO 1 file into `script` "
                             "(or switch back to `copy the file`).")
        return (on, {"on": on, "script": str(script or ""), "speaker": str(speaker or "")})


class H3RDVoiceScript:
    """NEW VOICE — this segment's words. Passes the LoRA trigger words on to the prompt node; with a new voice the spoken
    line of this segment follows them. No new voice (`voice` not connected, its node muted, or `copy the file`): the very
    same text goes through and the sound is never read."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 360000.0, "forceInput": True,
                                        "tooltip": "SEGMENT PLANNER: where this segment's piece of AUDIO 1 starts."}),
            "duration_seconds": ("FLOAT", {"default": 5.875, "min": 0.0, "max": 36000.0, "forceInput": True,
                                           "tooltip": "SEGMENT PLANNER: how long that piece is."}),
        }, "optional": {
            # 2.4.4: optional — AUDIO 1 — NEW VOICE is muted by default, and a muted node sends nothing (= no new voice)
            "voice": ("H3RD_VOICE", {"tooltip": "AUDIO 1 — NEW VOICE: voice (AUDIO 1 MODE in 2.4.2 / 2.4.3 workflow files). "
                                                "Not connected, or its node muted: no new voice."}),
            "prefix": ("STRING", {"forceInput": True, "tooltip": "LORA STACK: trigger_prefix (passed on in front of the spoken line)."}),
            "audio": ("AUDIO", {"lazy": True, "tooltip": "VIDEO 3: voiceover_sound (AUDIO 1 on Video 3's clock). Read in new voice mode only."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt_prefix", "info")
    FUNCTION = "line"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = "NEW VOICE: puts this segment's spoken words in front of the prompt. copy the file: passes the trigger words through unchanged."

    def check_lazy_status(self, voice=None, audio=None, **kwargs):
        return ["audio"] if (isinstance(voice, dict) and voice.get("on") and audio is None) else []

    def line(self, start_seconds, duration_seconds, voice=None, prefix=None, audio=None):
        if not (isinstance(voice, dict) and voice.get("on")):
            return (prefix if prefix is not None else "", "no new voice: nothing added to the prompt")
        if audio is None or audio.get("waveform") is None:
            raise ValueError("AUDIO 1 MODE is `new voice`, but no file is loaded on AUDIO 1. Switch the AUDIO 1 loader on (Ctrl+M) and "
                             "pick the voice file, or switch AUDIO 1 MODE back to `copy the file`.")
        # 2.4.5 — Video 3's own voice: VIDEO 3 hands on the whole sound of Video 3 (the script holds the whole video's
        # words, so they are timed on the whole sound) and the rendered part (a segment gets only the words spoken
        # inside it). A voice file has neither key and is handled exactly as in 2.4.4.
        whole, span = audio.get("h3rd_whole"), audio.get("h3rd_span")
        own = isinstance(whole, dict) and whole.get("waveform") is not None
        words, times, how = word_times(whole if own else audio, voice.get("script", ""))
        t0 = float(start_seconds)
        t1 = float(start_seconds) + float(duration_seconds)
        if own and span:
            t0, t1 = max(t0, float(span[0])), min(t1, float(span[1]))
        mine = words_between(words, times, t0, t1)
        line = spoken_line(mine, voice.get("speaker"))
        info = (f"{'Video 3 own voice' if own else 'new voice'}: {len(mine)} of {len(words)} script words are spoken in this segment ({t0:.2f}-{t1:.2f} s): "
                f"{' '.join(mine) if mine else '(none)'} · {how}")
        print(TAG + info)
        return (join_prefix(prefix, line), info)


# --------------------------------------------------------------------------------------------------------------------
# 2.4.4: AUDIO 1 — NEW VOICE: the voice file and its words in one node
# --------------------------------------------------------------------------------------------------------------------
_SOUND_EXT = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".mov", ".mkv", ".webm")
VOICE_NODE = "AUDIO 1 — NEW VOICE"
OWN_VOICE = "Video 3's own voice (no file needed)"   # 2.4.5: the first entry of the node's file list — Video 3's own sound is the voice


def is_own_voice(name):
    return str(name) == OWN_VOICE


def _no_script(name):
    what = "the words spoken in the video" if is_own_voice(name) else "the words of the voice file"
    return (f"{VOICE_NODE} is switched on, but `script` is empty. Type {what} into `script` — "
            f"or mute the node (select it, Ctrl+M) to keep Video 3's own sound.")


def _folder_paths():
    try:
        import folder_paths
        return folder_paths
    except Exception:  # pragma: no cover - outside ComfyUI (tests)
        return None


def input_sounds():
    """The sound files of ComfyUI's input folder (what ComfyUI's own Load Audio lists)."""
    fp = _folder_paths()
    if fp is None:
        return []
    try:
        d = fp.get_input_directory()
        files = [f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))]
    except Exception:
        return []
    try:
        hits = fp.filter_files_content_types(files, ["audio", "video"])
    except Exception:
        hits = [f for f in files if f.lower().endswith(_SOUND_EXT)]
    return sorted(hits)


def sound_path(name):
    fp = _folder_paths()
    return fp.get_annotated_filepath(str(name)) if fp is not None else str(name)


def sound_exists(name):
    fp = _folder_paths()
    try:
        return bool(fp.exists_annotated_filepath(str(name))) if fp is not None else os.path.isfile(str(name))
    except Exception:
        return False


def load_sound(path):
    """The file as ComfyUI's AUDIO, read by ComfyUI's own Load Audio code: the very sound that node gives."""
    try:
        from comfy_extras.nodes_audio import load as core_load
    except Exception:
        core_load = None
    if core_load is not None:
        wav, sr = core_load(path)
    else:  # a ComfyUI without that function: the same reading with torchaudio
        import torchaudio
        wav, sr = torchaudio.load(path)
    return {"waveform": wav.unsqueeze(0), "sample_rate": int(sr)}


class H3RDVoiceInput:
    """AUDIO 1 — NEW VOICE (2.4.4): the voice file and its words in one node.
    Muted (the workflow's default): the node sends nothing. AUDIO 1 is Video 3's own sound and the lips follow Video 3.
    Switched on: the person speaks the words of the file with lip-sync — H3 speaks them again in its own voice track (your
    voice, cloned), and that track is the video's sound. Pick or upload the voice file and type its words into `script`.
    2.4.5: `audio` = `Video 3's own voice (no file needed)`: the voice is Video 3's own sound — the lips are made for the
    words in `script` (the words spoken in the video) and the video keeps its own sound, sample-exact. No file is read
    here: the node sends a marker and VIDEO 3 takes its own sound."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            # 2.4.5: the first entry needs no file — Video 3's own sound is the voice
            "audio": ([OWN_VOICE] + input_sounds(), {
                "tooltip": "Video 3's own voice (no file needed): the video keeps its own sound and the lips are made for the "
                           "words in script. Or a voice file for a new voice (from ComfyUI's input folder; the button "
                           "below uploads one) — make it about as long as the video."}),
            "script": ("STRING", {"multiline": True, "default": "", "tooltip": "The words that are spoken — in the video (Video 3's own "
                                                                              "voice) or in the voice file — exactly as spoken, in one "
                                                                              "piece. The workflow gives every segment its own part."}),
            "speaker": ("STRING", {"default": "<Subject 1>", "tooltip": "Who speaks, named as in your prompt (<Subject 1> = the first "
                                                                       "person of subject_definitions)."}),
        }}

    RETURN_TYPES = ("AUDIO", "BOOLEAN", "H3RD_VOICE")
    RETURN_NAMES = ("audio", "new_voice", "voice")
    FUNCTION = "voice_in"
    CATEGORY = "H3RD/long edit"
    DESCRIPTION = ("AUDIO 1 — NEW VOICE: the voice file and its script in one node. Muted = Video 3's own sound, the lips follow "
                   "Video 3. Switched on = the person speaks the script with lip-sync, in the voice of the file — or, with "
                   "`Video 3's own voice (no file needed)`, the video keeps its own sound and the lips are made for the "
                   "script (2.4.5).")

    @classmethod
    def IS_CHANGED(cls, audio, script="", speaker="<Subject 1>"):
        if is_own_voice(audio):            # 2.4.5: no file here — VIDEO 3 reads its own sound and follows its own file
            return OWN_VOICE
        m = hashlib.sha256()               # as ComfyUI's Load Audio: the file's content, so a replaced file is read again
        try:
            with open(sound_path(audio), "rb") as f:
                m.update(f.read())
        except Exception:
            return float("nan")
        return m.digest().hex()

    @classmethod
    def VALIDATE_INPUTS(cls, audio, script=""):
        if not is_own_voice(audio) and not sound_exists(audio):
            return (f"{VOICE_NODE} is switched on, but its voice file is not there: {audio}. Pick or upload the voice file, "
                    f"or pick `{OWN_VOICE}` — or mute the node (select it, Ctrl+M) to keep Video 3's own sound.")
        if isinstance(script, str) and not script_words(script):
            return _no_script(audio)
        return True

    def voice_in(self, audio, script="", speaker="<Subject 1>"):
        if not script_words(script):
            raise ValueError(_no_script(audio))
        if is_own_voice(audio):
            # 2.4.5: no file is read. The marker tells VIDEO 3 to take its own sound as the voice.
            return ({"waveform": None, "sample_rate": 0, "h3rd_own_voice": True}, True,
                    {"on": True, "script": str(script or ""), "speaker": str(speaker or ""), "own": True})
        sound = load_sound(sound_path(audio))
        return (sound, True, {"on": True, "script": str(script or ""), "speaker": str(speaker or "")})


NODE_CLASS_MAPPINGS = {"H3RDVoiceMode": H3RDVoiceMode, "H3RDVoiceScript": H3RDVoiceScript, "H3RDVoiceInput": H3RDVoiceInput}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RDVoiceMode": "H3RD AUDIO 1 Mode (copy the file / new voice + script)",
    "H3RDVoiceScript": "H3RD New Voice · this segment's words",
    "H3RDVoiceInput": "H3RD AUDIO 1 · New Voice (the voice file + its script · muted = Video 3's own sound)",
}
