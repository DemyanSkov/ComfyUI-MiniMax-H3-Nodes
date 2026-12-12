"""ComfyUI-H3RD-LongEdit 2.4.10 — glue nodes for the H3 Reference Director "Long Edit" workflows.

No MiniMax-H3 internals live here. The pack reads the source video, plans the segment chain, runs
it (REVIEW GATE: automatic or manual with APPROVE / RE-ROLL buttons), picks the finish passes,
keeps every pass of every segment for the SEGMENT REVIEW node (2.2), keeps the colour of every segment
where segment 0 had it (COLOUR LOCK, 2.2.2), re-renders single segments from SEGMENT REVIEW with seamless joins
(2.2.4/2.2.6), never builds the chain on an empty (black) segment (2.2.7) and stitches the result with the original
soundtrack. 2.2.8: no FOLLOW CHECK — the gate never re-renders or flags a segment for how closely it follows Video 3.
2.2.9: the FINISH upscale is SeedVR2 (its own node pack); this pack frees the GPU for it and blends the joins of the
upscaled segments in FINAL_FINISHED.mp4 / FINAL_MANUAL.mp4.
2.3: Run continues an unfinished project; SEGMENT REVIEW renders single missing segments or all remaining ones; segment
length in seconds (balanced split); optional TEXTURE LOCK; no model compiler for the finish passes (aimdo crash); the whole
video after motion / face refine (FINAL_MOTION.mp4 / FINAL_FACE.mp4); the 2.3 workflow has no upscale group.
2.3.1: the finish passes keep ComfyUI's model compiler on, as workflow 01 does (2.3.0 switched it off, which made motion
refine crawl); if 'aimdo memory compile error' happens, the step runs again with a fresh compiler plan, then without
it; optional MOTION BUDGET (default: no cap, as workflow 01). AUDIO 1 with new words: Video 3's own sound goes to the
model together with AUDIO 1, as in workflow 01, so the character speaks AUDIO 1 (AUDIO 1 = Video 3's own voice: as
2.3.0). A longer AUDIO 1 makes the render longer (the video plays backwards past its end).
2.3.2: AUDIO 1 with new words — the soundtrack is the sound H3 made together with the lips, segment by segment, as in
workflow 01 (2.1-2.3.1 put the AUDIO 1 file under the picture; H3 speaks AUDIO 1 again on its own timing, so the lips
did not match the file). SEGMENT SOUND gives every segment and finish file that sound; the stitch joins it. REBUILD WITH
H3's SOUND shows it on a project rendered before, without rendering again. VIDEO 3 has no sound_to_model switch any more
(hidden: AUDIO 1 muted = the model hears Video 3's own sound, as in workflow 01). The Long Edit LORA STACK shows a
CHARACTER SWAP on / off switch where spatial physics was (editor only: it sets custom_lora_1).
2.3.3: seamless joins after motion refine and face refine (h3rd_seamless): a segment's motion refine continues from the
previous segment's refined end (CARRY IN: its replay frames start from it), the refined frames go back to the render's
colours (MATCH RENDER), and FINAL_FINISHED / FINAL_MOTION / FINAL_FACE / FINAL_MANUAL blend every join into a finished
segment over the 22 frames both segments rendered, aligned by optical flow; segments are joined on exact frame times.
AUDIO 1 is back to 2.3.0: the model hears AUDIO 1 only and it is the final soundtrack, exactly as the file, cut at the end
of the video. Everything added for lip-sync to a new script is removed: 2.3.1's comparison of AUDIO 1 with Video 3's
sound (both to the model) and its longer render for a longer AUDIO 1 (backwards play), 2.3.2's H3 sound as the soundtrack
(SEGMENT SOUND only passes the sound through, for 2.3.2 files) and its rebuild check.
2.3.4: VIDEO 3 audio_1_auto (optional, OFF for older files; the 2.3.4 workflow sets it ON): Video 3's own sound is AUDIO 1
by itself — what loading its exported sound on AUDIO 1 did, sample-aligned to the first rendered frame; a file on AUDIO 1
still replaces it. H3RD Turbo LoRAs (h3rd_speed): the 8-step / 4-step turbo LoRA file of SPEED MODE's turbo modes,
`auto` = SPEED MODE's own. H3RD Pika Mode + H3RD Pika Schedule: Pika H3 Flex in 6 steps for the render (the Pika LoRA,
lcm, Pika's sigmas, FirstBlockCache off), OFF by default, never on top of a turbo mode, never in the finish passes.
SEGMENT REVIEW ★ FINAL tab: FINAL.mp4, FINAL_MOTION.mp4 and FINAL_FACE.mp4, each from the newest version of every
segment, with ⧉ STITCH (POST /h3rd/review/stitch_final).
2.3.5 (pack only, the 2.3.4 workflow is unchanged): with audio_1_auto ON, a Video 3 without sound gives AUDIO 1 as silence of
its length (as a silent file of that length on AUDIO 1) — one rule, AUDIO 1 is always on while audio_1_auto is.
2.4.0: CUT SCENES (VIDEO 3, optional, OFF = exactly as before): for a video with cuts. The cuts are found by themselves
(h3rd_cuts: hard cuts and clear jump cuts; or typed in cut_times); the SEGMENT PLANNER puts a segment boundary on every
cut and starts each shot fresh (no Motion Context replay across a cut, a shot's slice never shows the next shot), and
SEAM MATCH, COLOUR LOCK / TEXTURE LOCK joins, TAIL PIN, motion refine's CARRY IN, join heads and every stitch leave a cut
a cut. Every shot is rendered like a project of its own: its first segment carries the face picture as the IDENTITY ANCHOR
and is the shot's COLOUR LOCK / TEXTURE LOCK reference, and its later segments use that shot's anchor and references —
nothing of one shot's person, room or light is carried into another (the next shot may show someone else). With the
switch OFF, VIDEO 3 only says in its info when Video 3 seems to have cuts.
2.4.1 (CUT SCENES): the cut search no longer takes repeated frames (slow motion made by showing every frame 3 or 4 times),
a change of the light or the end of a 4-frame flash for cuts, and a found shot of under 6 frames is not rendered on its
own; cut_times +4.2 / -9.75 correct the found cuts (a plain list still replaces the search). With CUT SCENES a segment that
starts a shot gets no Anti-Burn (as segment 0), its anchor is not taken from its first 12 frames, and a shot without a
face keeps no anchor (its later segments carry the face picture).
2.4.2 (AUDIO 1 MODE, on `copy the file` by default = exactly 2.4.1): `new voice` — a voice file on AUDIO 1 whose words the
person speaks with the lips made for them, as workflow 01 does it. The words: every segment gets the words of its own piece
of AUDIO 1 in front of the prompt (h3rd_voice: AUDIO 1 MODE + script, NEW VOICE words; Whisper for the word times when it
is already on the computer, else an estimate from the pauses). The sound: 2.3.2's SEGMENT SOUND and stitch code are back
(h3rd_sound) — the segment file and FINAL carry the sound H3 made with the lips. VIDEO 3 has a new_voice input.
2.4.3: no node code changed. The workflow fixes the segment length at 5.9 s: a value node in the ENGINE group feeds the
planner's max_segment_seconds (5.9 s segments stay in step with Video 3; longer ones drift, much shorter ones lose the lips).
2.4.4: AUDIO 1 is one node in the workflow — AUDIO 1 — NEW VOICE (h3rd_voice: H3RDVoiceInput = the voice file, script and
speaker; muted by default = Video 3's own sound and Video 3's lips, switched on = new voice). `copy the file` with a file is
no longer in the workflow; H3RDVoiceMode stays for 2.4.2 / 2.4.3 workflow files. NEW VOICE words takes `voice` as an optional
input (a muted node sends nothing). web/h3rd_voice.js: the node's own upload button and player.
2.4.5: Video 3's own voice with lips made for it — the file list of AUDIO 1 — NEW VOICE starts with `Video 3's own voice
(no file needed)`. The node then sends a marker instead of a sound, VIDEO 3 takes its own sound as the voice the model hears
(the soundtrack stays Video 3's own sound, sample-exact), and NEW VOICE words times the script on the whole sound of Video 3
and gives a segment the words of the rendered part. A muted node and a voice file run the 2.4.4 code.

2.4.6: the Anti-Burn LoRA is no longer part of the workflow (tested on three full videos: it does not stop a long shot
getting darker and it softens fine detail). SEGMENT PLANNER's extra_lora_from_segment / extra_lora_strength are hidden and
not used; they stay declared so that a workflow file keeps every widget value in its place. Output 14 (`unused`) always
gives 0.0, so the ANTI-BURN LORA node of an older workflow file stays off. A render is exactly 2.4.5 with Anti-Burn off.
2.4.7: FINISH CONTROL. In a workflow without an upscale group the `upscale` switch is hidden (it was only marked
"ignored"); it stays declared, in its place. New optional switch face_refine_from_original, the last widget, OFF = exactly
as before: with motion_refine and face_refine both ON, face refine works on the motion-refined frames of the same run. ON:
face refine works on the original render instead (both passes made from the render, each kept as its own take; the finished
segment is the face refine). Two outputs are appended for it, face_after_motion and face_passes; no output moved.
2.4.8: no node code changed. The 2.4.8 workflow changes texts only: the PICTURE 1 loader is titled PICTURE 1 — FACE / FULL
FRAME, and the note PICTURES says what PICTURE 1 holds when nobody is replaced (the face of the person or animal in the
video) and when nobody is in the video (a full frame of it).
2.4.9: HIGHEST QUALITY (h3rd_master). SEGMENT REVIEW has a new optional switch highest_quality, its last widget, OFF =
exactly 2.4.8. ON: every video the workflow writes is also saved as a master file for upscalers and editing programs —
Apple ProRes 4444 (10 bit, full colour sharpness, uncompressed sound): every segment, finished segment and take in the
project's MASTER folder, every final next to its mp4 as <FINAL...>_MASTER.mov. A twin is written from the very frames
that go to the mp4 encoder; a final master is joined from the twins without compressing them again (only the 22 frames a
join is blended over are mixed anew). The REVIEW GATE, SAVE PASS and PASS VIDEO read the switch from the running workflow
(SAVE PASS and PASS VIDEO got the hidden PROMPT input for it); the mp4 files are made exactly as before.
2.4.10: no node code changed. The 2.4.10 workflow has one new note beside AUDIO 1 — NEW VOICE: switch the node on for a
replaced person who talks (the words spoken in the video go into script) or for a voice file; leave it off when the person
who talks is not replaced or nobody talks — switched on there, the render no longer follows the video (rendered 22 Nov 2026).
Drop this folder into ComfyUI/custom_nodes/ (replace the old one) and restart ComfyUI.
"""
from .h3rd_core import NODE_CLASS_MAPPINGS as _CORE, NODE_DISPLAY_NAME_MAPPINGS as _CORE_N
from .h3rd_source import NODE_CLASS_MAPPINGS as _SRC, NODE_DISPLAY_NAME_MAPPINGS as _SRC_N
from .h3rd_chain import NODE_CLASS_MAPPINGS as _CHAIN, NODE_DISPLAY_NAME_MAPPINGS as _CHAIN_N, register_routes
from .h3rd_review import NODE_CLASS_MAPPINGS as _REV, NODE_DISPLAY_NAME_MAPPINGS as _REV_N, register_review_routes
from .h3rd_quality import NODE_CLASS_MAPPINGS as _QUAL, NODE_DISPLAY_NAME_MAPPINGS as _QUAL_N
from .h3rd_colour import NODE_CLASS_MAPPINGS as _COL, NODE_DISPLAY_NAME_MAPPINGS as _COL_N
from .h3rd_tailpin import NODE_CLASS_MAPPINGS as _TIM, NODE_DISPLAY_NAME_MAPPINGS as _TIM_N
from .h3rd_upscale import NODE_CLASS_MAPPINGS as _UP, NODE_DISPLAY_NAME_MAPPINGS as _UP_N
from .h3rd_texture import NODE_CLASS_MAPPINGS as _TEX, NODE_DISPLAY_NAME_MAPPINGS as _TEX_N
from .h3rd_guard import NODE_CLASS_MAPPINGS as _GRD, NODE_DISPLAY_NAME_MAPPINGS as _GRD_N
from .h3rd_motion import NODE_CLASS_MAPPINGS as _MOT, NODE_DISPLAY_NAME_MAPPINGS as _MOT_N
from .h3rd_sound import NODE_CLASS_MAPPINGS as _SND, NODE_DISPLAY_NAME_MAPPINGS as _SND_N
from .h3rd_seamless import NODE_CLASS_MAPPINGS as _SEAM, NODE_DISPLAY_NAME_MAPPINGS as _SEAM_N
from .h3rd_speed import NODE_CLASS_MAPPINGS as _SPD, NODE_DISPLAY_NAME_MAPPINGS as _SPD_N
from .h3rd_voice import NODE_CLASS_MAPPINGS as _VOX, NODE_DISPLAY_NAME_MAPPINGS as _VOX_N
from .h3rd_stitch import H3RDChainStitch

NODE_CLASS_MAPPINGS = {**_CORE, **_SRC, **_CHAIN, **_REV, **_QUAL, **_COL, **_TIM, **_UP, **_TEX, **_GRD, **_MOT, **_SND, **_SEAM, **_SPD, **_VOX,
                       "H3RDChainStitch": H3RDChainStitch}
NODE_DISPLAY_NAME_MAPPINGS = {**_CORE_N, **_SRC_N, **_CHAIN_N, **_REV_N, **_QUAL_N, **_COL_N, **_TIM_N, **_UP_N, **_TEX_N, **_GRD_N, **_MOT_N, **_SND_N,
                              **_SEAM_N, **_SPD_N, **_VOX_N, "H3RDChainStitch": "H3RD Chain Stitch (join + original audio)"}
WEB_DIRECTORY = "./web"

try:  # 2.1: <Video 3> / <Audio 1> audio references + the Motion Context audio pin in one render
    from .h3rd_payload import ensure_audio_rows_fix
    ensure_audio_rows_fix()
except Exception as e:
    print(f"[H3RD LongEdit] audio-rows fix not installed: {e}")

try:
    register_routes()
except Exception as e:  # never stop ComfyUI from starting because of the buttons
    print(f"[H3RD LongEdit] could not register the review-gate routes: {e}")

try:
    register_review_routes()
except Exception as e:
    print(f"[H3RD LongEdit] could not register the segment-review routes: {e}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
