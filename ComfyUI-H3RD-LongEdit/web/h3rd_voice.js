// H3RD Long Edit 2.4.4 — AUDIO 1 — NEW VOICE: the voice file's upload button and its player, on the node itself.
// 2.4.5: the list's first entry, `Video 3's own voice (no file needed)`, has no file: the player stays empty for it.
// ComfyUI's own upload button and player belong to its Load Audio node. This node brings its own, made only of the
// pieces every pack uses: a button widget, a DOM widget and POST /upload/image (the upload ComfyUI's loaders use).
// Both sit after the node's own three widgets (audio, script, speaker) and are not saved in the workflow, so the
// saved values never move. Without this file the node still works: the file list shows ComfyUI's input folder.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const VOICE_IN = "H3RDVoiceInput";
const OWN_VOICE = "Video 3's own voice (no file needed)";   // 2.4.5: the first entry of the list — nothing to play, VIDEO 3 holds the sound
const PLAYER_H = 54;

// "name.wav" | "sub/name.wav" | "name.wav [input]" -> the address ComfyUI serves the file from
function soundUrl(value) {
  let name = String(value || "").trim();
  let type = "input";
  const m = name.match(/^(.*) \[(input|output|temp)\]$/);
  if (m) { name = m[1]; type = m[2]; }
  const cut = name.lastIndexOf("/");
  const sub = cut >= 0 ? name.slice(0, cut) : "";
  const file = cut >= 0 ? name.slice(cut + 1) : name;
  return api.apiURL(`/view?filename=${encodeURIComponent(file)}&type=${type}&subfolder=${encodeURIComponent(sub)}`);
}

function listed(widget, value) {
  const vals = widget?.options?.values;
  return Array.isArray(vals) ? vals.includes(value) : true;
}

async function uploadSound(node, fileWidget, file, status) {
  if (!file || node._h3rdVoiceBusy) return;
  node._h3rdVoiceBusy = true;
  status("uploading " + file.name + " …");
  try {
    const body = new FormData();
    body.append("image", file);                      // ComfyUI's upload takes any file under this name
    const resp = await api.fetchApi("/upload/image", { method: "POST", body });
    if (resp.status !== 200) throw new Error(resp.status + " " + resp.statusText);
    const data = await resp.json();
    const name = data.subfolder ? data.subfolder + "/" + data.name : data.name;
    const vals = fileWidget.options?.values;
    if (Array.isArray(vals) && !vals.includes(name)) vals.push(name);
    fileWidget.value = name;
    fileWidget.callback?.(name);
    status("");
  } catch (e) {
    status("upload failed: " + (e?.message || e));
    console.warn("[H3RD] AUDIO 1 — NEW VOICE: upload failed:", e);
  } finally {
    node._h3rdVoiceBusy = false;
    node.setDirtyCanvas?.(true, true);
  }
}

function setupVoiceInput(node) {
  if ((node.comfyClass || node.type) !== VOICE_IN || node._h3rdVoice) return;
  const fileWidget = (node.widgets || []).find((w) => w.name === "audio");
  if (!fileWidget) return;
  node._h3rdVoice = {};

  // the upload button
  const picker = document.createElement("input");
  picker.type = "file";
  picker.accept = "audio/*,video/*";
  picker.style.display = "none";
  document.body.append(picker);
  const button = node.addWidget("button", "choose a voice file to upload", null, () => picker.click(), { serialize: false });
  if (button) button.serialize = false;
  const idle = "choose a voice file to upload";
  const status = (text) => {
    if (button) { button.label = text || idle; button.name = text || idle; }
    node.setDirtyCanvas?.(true, true);
  };
  picker.onchange = async () => {
    const f = picker.files && picker.files[0];
    picker.value = "";
    await uploadSound(node, fileWidget, f, status);
  };
  node._h3rdVoice.upload = (f) => uploadSound(node, fileWidget, f, status);   // also used by the pack's own test

  // the player
  let audio = null;
  try {
    audio = document.createElement("audio");
    audio.controls = true;
    audio.classList.add("comfy-audio");
    audio.setAttribute("name", "media");
    audio.style.width = "100%";
    const w = node.addDOMWidget("voice_player", "H3RD_VOICE_PLAYER", audio, {
      serialize: false, getMinHeight: () => PLAYER_H, getMaxHeight: () => PLAYER_H, hideOnZoom: false,
    });
    if (w) w.serialize = false;
  } catch (e) {
    audio = null;
    console.warn("[H3RD] AUDIO 1 — NEW VOICE: player not added:", e);
  }
  const show = () => {
    if (!audio) return;
    const v = fileWidget.value;
    const url = v && v !== OWN_VOICE && listed(fileWidget, v) ? soundUrl(v) : "";
    if (audio.getAttribute("src") !== url) {
      if (url) audio.src = url; else audio.removeAttribute("src");
    }
  };
  node._h3rdVoice.show = show;
  const callback = fileWidget.callback;
  fileWidget.callback = function () {
    const r = callback?.apply(this, arguments);
    show();
    return r;
  };
  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    picker.remove();
    return onRemoved?.apply(this, arguments);
  };
  show();
}

app.registerExtension({
  name: "h3rd.longedit.voiceinput",
  nodeCreated(node) {
    try { setupVoiceInput(node); } catch (e) { console.warn("[H3RD] AUDIO 1 — NEW VOICE: upload button not added:", e); }
  },
  loadedGraphNode(node) {       // a loaded workflow: the saved file name is in place now
    try { setupVoiceInput(node); node._h3rdVoice?.show?.(); } catch (e) { /* the node works without the player */ }
  },
});
