// H3RD Long Edit 2.3.2 — buttons for the REVIEW GATE; VIDEO 3 without its old sound switch; the LORA STACK swap switch;
// FINISH CONTROL's `upscale` switch is hidden when the workflow has no
// upscale group (2.3 removed it; 2.2.9 workflows keep theirs; 2.3 to 2.4.6 only marked the switch).
// The buttons call /h3rd/chain/action; the server queues the follow-up prompt that the gate stored
// when the segment finished, so they keep working after a page reload or a ComfyUI restart.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const GATE = "H3RDReviewGate";
const PLANNER = "H3RDSegmentPlanner";

const CSS = `
.h3rd-gate{display:flex;flex-direction:column;gap:6px;color:#ddd;font:12px/1.35 sans-serif;width:100%;box-sizing:border-box;padding:2px 0 4px;}
.h3rd-row{display:flex;gap:6px;}
.h3rd-row button{flex:1;cursor:pointer;border:1px solid #555;background:#2a2a2a;color:#ddd;border-radius:4px;padding:7px 4px;font:12px sans-serif;}
.h3rd-row button:hover{background:#3a3a3a;}
.h3rd-row button.go{border-color:#3f8a5a;background:#1e3527;color:#cfeed9;}
.h3rd-row button.go.hot{background:#2c6a43;color:#fff;}
.h3rd-row button.stop{border-color:#8a4a4a;}
.h3rd-meta{opacity:.85;font-size:11.5px;min-height:46px;max-height:62px;overflow:auto;white-space:normal;word-break:break-word;}
`;

let cssDone = false;
function injectCss() {
  if (cssDone) return;
  cssDone = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
}

function swallow(el) {
  for (const t of ["pointerdown", "mousedown", "pointerup", "mouseup", "click", "dblclick", "contextmenu", "wheel"]) {
    el.addEventListener(t, (e) => e.stopPropagation());
  }
}

function sanitize(p) {
  const s = String(p ?? "").trim().replace(/[^A-Za-z0-9_\-]+/g, "_");
  return s || "H3_PROJECT";
}

function graphNodes(graph) {
  return graph?._nodes || graph?.nodes || [];
}

function projectFor(node) {
  if (node._h3rd?.project) return node._h3rd.project;
  const planner = graphNodes(node.graph || app.graph).find((n) => (n.comfyClass || n.type) === PLANNER);
  return sanitize(planner?.widgets?.find((w) => w.name === "project")?.value);
}

function jobFor(node) {
  // 2.2: the gate works out render / finish itself and reports it; the hidden widget is only the fallback
  return node._h3rd?.job || node.widgets?.find((w) => w.name === "job")?.value || "render";
}

function hideWidget(node, name) {
  const w = node.widgets?.find((x) => x.name === name);
  if (!w) return;
  w.hidden = true;
  w.computeSize = () => [0, -4];
  if (w.options) w.options.hidden = true;
}

function setMeta(node, text, awaiting) {
  const h = node._h3rd;
  if (!h) return;
  h.meta.textContent = text || "";
  if (awaiting !== undefined) h.approve.classList.toggle("hot", !!awaiting);
}

function toast(ok, detail) {
  try {
    app.extensionManager?.toast?.add?.({ severity: ok ? "success" : "warn", summary: "H3 Long Edit", detail, life: 7000 });
  } catch (e) { /* older frontends: the status line is enough */ }
}

async function act(node, action) {
  const h = node._h3rd;
  if (h.busy) return;
  h.busy = true;
  setMeta(node, "…");
  try {
    const r = await api.fetchApi("/h3rd/chain/action", {
      timeoutMs: 120000, // queueing a large prompt can take a few seconds; stitching runs in the background
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, project: projectFor(node), job: jobFor(node), client_id: api.clientId ?? api.initialClientId ?? null }),
    });
    const j = await r.json();
    setMeta(node, j.message, false);
    toast(!!j.ok, j.message);
  } catch (e) {
    setMeta(node, "Request failed: " + e);
  } finally {
    h.busy = false;
  }
}

async function refresh(node) {
  try {
    const q = new URLSearchParams({ project: projectFor(node), job: jobFor(node) });
    const r = await api.fetchApi("/h3rd/chain/status?" + q.toString());
    const j = await r.json();
    if (j.ok && j.message) setMeta(node, j.message, j.awaiting);
  } catch (e) { /* no state yet */ }
}

app.registerExtension({
  name: "h3rd.longedit.reviewgate",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== GATE) return;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      injectCss();
      const root = document.createElement("div");
      root.className = "h3rd-gate";
      const mk = (txt, title, cls) => {
        const b = document.createElement("button");
        b.textContent = txt;
        b.title = title;
        if (cls) b.className = cls;
        return b;
      };
      const approve = mk("✔ APPROVE", "Accept this segment and render the next one (on the last segment: stitch the final video).", "go");
      const reroll = mk("↻ RE-ROLL", "Render this same segment again with a new seed.");
      const all = mk("⏩ APPROVE ALL", "Accept this segment and render all remaining segments without stopping, then stitch.");
      const stop = mk("■ STOP", "Pause the chain after the segment that is rendering now.", "stop");
      const resume = mk("▶ RESUME", "Continue an interrupted chain at the first segment that is missing.");
      const row1 = document.createElement("div");
      row1.className = "h3rd-row";
      row1.append(approve, reroll);
      const row2 = document.createElement("div");
      row2.className = "h3rd-row";
      row2.append(all, stop, resume);
      const meta = document.createElement("div");
      meta.className = "h3rd-meta";
      meta.textContent = "Run the workflow. Automatic mode renders every segment by itself; manual mode stops here after each one.";
      root.append(row1, row2, meta);
      swallow(root);
      // fixed height: two button rows + a 3-line status, so the segment preview below never covers them
      const w = this.addDOMWidget("h3rd_gate_buttons", "H3RD_GATE", root, {
        serialize: false, getMinHeight: () => 136, getMaxHeight: () => 136, hideOnZoom: false,
      });
      if (w) w.serialize = false; // keep it out of the saved workflow's widgets_values too
      this._h3rd = { meta, approve, busy: false, project: null, job: null };
      hideWidget(this, "job"); // set by the workflow; the gate decides render / finish from FINISH CONTROL
      approve.onclick = (e) => { e.stopPropagation(); act(this, "approve"); };
      reroll.onclick = (e) => { e.stopPropagation(); act(this, "reroll"); };
      all.onclick = (e) => { e.stopPropagation(); act(this, "approve_all"); };
      stop.onclick = (e) => { e.stopPropagation(); act(this, "stop"); };
      resume.onclick = (e) => { e.stopPropagation(); act(this, "resume"); };
      setTimeout(() => refresh(this), 1500);
      return r;
    };
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const g = message?.h3rd_gate?.[0];
      if (g && this._h3rd) {
        this._h3rd.project = g.project;
        if (g.job === "render" || g.job === "finish") this._h3rd.job = g.job;
      }
      const s = message?.h3rd_status?.[0];
      if (s) {
        setMeta(this, s, g?.awaiting);
        if (g?.awaiting) toast(true, s);
      }
    };
  },
});

// 2.3: the workflow has no upscale group (SAVE PASS 'upscale') -> FINISH CONTROL ignores `upscale`.
// 2.4.7: the switch is hidden then (2.3 to 2.4.6 showed it, marked "no upscale group in this workflow (ignored)"). It stays
// in the file, so a workflow keeps every widget value in its place; a 2.2.9 workflow with its upscale group keeps the switch.
function markUpscale(node) {
  const has = graphNodes(node.graph || app.graph).some((n) => (n.comfyClass || n.type) === "H3RDSavePass"
    && String(n.widgets?.find((w) => w.name === "pass_name")?.value || "") === "upscale");
  if (!has) hideWidget(node, "upscale");
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "h3rd.longedit.finishcontrol",
  loadedGraphNode(node) {
    if ((node.comfyClass || node.type) !== "H3RDFinishControl") return;
    setTimeout(() => markUpscale(node), 0);
  },
});

// 2.3.2: VIDEO 3 decides about its sound by itself — `sound_to_model` is not used any more and is hidden (it stays in
// the file, so older workflows load with every value in its place)
// 2.3.4: audio_1_auto (Video 3's own sound is AUDIO 1). A workflow file saved before 2.3.4 has no value for it: the editor
// fills the widgets by position, so the upload button's value lands on audio_1_auto. Put it back — OFF, so an older file
// keeps its AUDIO 1 exactly as it was.
function fixAudio1Auto(node) {
  // an older file has fewer values than VIDEO 3 now has widgets: the upload button's value lands on the first new
  // switch (2.3.4: audio_1_auto; 2.4.0: cut_scenes). Give it back to the upload button and set the switch OFF.
  const up = node.widgets?.find((w) => w.name === "upload");
  for (const name of ["audio_1_auto", "cut_scenes"]) {
    const a = node.widgets?.find((w) => w.name === name);
    if (!a || typeof a.value === "boolean") continue;
    if (up && typeof a.value === "string") up.value = a.value;
    a.value = false;
  }
  const det = node.widgets?.find((w) => w.name === "cut_detection");
  const vals = det?.options?.values || [];
  if (det && vals.length && !vals.includes(det.value)) det.value = vals[0];
  const typed = node.widgets?.find((w) => w.name === "cut_times");
  if (typed && typeof typed.value !== "string") typed.value = "";
}

app.registerExtension({
  name: "h3rd.longedit.video3",
  nodeCreated(node) {
    if ((node.comfyClass || node.type) !== "H3RDSourceEditVideo") return;
    hideWidget(node, "sound_to_model");
  },
  loadedGraphNode(node) {
    if ((node.comfyClass || node.type) !== "H3RDSourceEditVideo") return;
    fixAudio1Auto(node);
  },
});

// 2.3.2: the LORA STACK of the Long Edit workflow (properties.h3rd_swap_toggle) shows a CHARACTER SWAP on / off switch where
// spatial physics was (hidden: not for edits). The switch only sets custom_lora_1 — the swap LoRA's own slot, with its file,
// strength and look window as before — to the swap file (ON) or to "none" (OFF). Nothing new reaches the LoRA stack.
const SWAP_DEFAULT = "h3_character_swap_v1.5.safetensors";
const SPATIAL = ["spatial_physics", "spatial_physics_strength", "spatial_physics_file"];

function setupSwapToggle(node) {
  if ((node.comfyClass || node.type) !== "H3RDLoraStack" || !node.properties?.h3rd_swap_toggle) return;
  const ws = node.widgets || [];
  const file = ws.find((w) => w.name === "custom_lora_1");
  if (!file) return;
  const strength = ws.find((w) => w.name === "custom_lora_1_strength");
  if (node._h3rdSwap) { node._h3rdSwap.sync(); return; }
  for (const n of SPATIAL) hideWidget(node, n);
  const pick = () => {
    const vals = file.options?.values || [];
    const kept = node.properties.h3rd_swap_file;
    if (kept && kept !== "none" && (!vals.length || vals.includes(kept))) return kept;
    return vals.find((v) => /character[_ -]?swap/i.test(String(v))) || SWAP_DEFAULT;
  };
  const toggle = node.addWidget("toggle", "character_swap", file.value !== "none", (v) => {
    if (v) {
      file.value = pick();
    } else {
      if (file.value && file.value !== "none") node.properties.h3rd_swap_file = file.value;
      file.value = "none";
    }
    node.setDirtyCanvas?.(true, true);
  }, { on: "ON — person swap", off: "OFF — no person is replaced", serialize: false });
  toggle.serialize = false; // never in widgets_values: the file keeps every value in its place
  toggle.label = "character_swap";
  // show it where spatial physics was
  const at = ws.findIndex((w) => w.name === SPATIAL[0]);
  const me = ws.indexOf(toggle);
  if (at >= 0 && me > at) { ws.splice(me, 1); ws.splice(at, 0, toggle); }
  file.label = "character_swap_file";
  if (strength) strength.label = "character_swap_strength";
  const sync = () => {
    toggle.value = !!file.value && file.value !== "none";
    if (toggle.value) node.properties.h3rd_swap_file = file.value;
  };
  const cb = file.callback;
  file.callback = function () {
    const r = cb?.apply(this, arguments);
    sync();
    return r;
  };
  node._h3rdSwap = { toggle, sync };
  sync();
  node.setSize?.([node.size[0], node.computeSize()[1]]);
  node.setDirtyCanvas?.(true, true);
}

// 2.4.6: the Anti-Burn LoRA is no longer part of the workflow. SEGMENT PLANNER's two settings for it are not used any
// more and are hidden (they stay in the file, so older workflows load with every value in its place)
function hidePlannerExtraLora(node) {
  hideWidget(node, "extra_lora_from_segment");
  hideWidget(node, "extra_lora_strength");
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "h3rd.longedit.planner",
  nodeCreated(node) {
    if ((node.comfyClass || node.type) !== PLANNER) return;
    hidePlannerExtraLora(node);
  },
  loadedGraphNode(node) {
    if ((node.comfyClass || node.type) !== PLANNER) return;
    hidePlannerExtraLora(node);
  },
});

app.registerExtension({
  name: "h3rd.longedit.swaptoggle",
  nodeCreated(node) { // a pasted / duplicated LORA STACK: its properties arrive right after creation
    if ((node.comfyClass || node.type) !== "H3RDLoraStack") return;
    setTimeout(() => setupSwapToggle(node), 0);
  },
  loadedGraphNode(node) {
    if ((node.comfyClass || node.type) !== "H3RDLoraStack") return;
    setTimeout(() => setupSwapToggle(node), 0);
  },
});
