// H3RD Long Edit 2.3 — SEGMENT REVIEW: a tab per segment with the original render and every finish pass.
// 2.4.9: the switch `highest_quality` on this node (OFF by default). ON: every video the workflow writes is also saved as a
// master file (ProRes 4444 .mov): segments and takes in the project's MASTER folder, every final next to its mp4 as
// <FINAL...>_MASTER.mov. The panel says which videos have a master file, sends the switch along with the two STITCH
// buttons, and says so when a final's master cannot be made (a segment rendered while the switch was OFF has none).
// 2.3.4: a ★ FINAL tab after the segment tabs — FINAL RENDERS: the whole video of the base render (FINAL.mp4), after motion
// refine (FINAL_MOTION.mp4) and after face refine (FINAL_FACE.mp4), each from the newest version of every segment, with
// ⧉ STITCH (enabled once every segment has one; the workflow also stitches them by itself at the end of every run).
// 2.3: ▶ RENDER a segment that is not rendered yet (after a crash or a STOP) and ▶ RENDER ALL REMAINING; the upscale
// card only appears for projects that have upscale takes from 2.2.9 (2.3 has no upscale group); a pass whose group is
// not in the workflow on screen has no ▶ RUN button.
// 2.2.9: the upscale card is SeedVR2 (group 10); picked upscale takes in a row are blended at their joins.
// 2.2.4: ⟲ RE-RENDER one segment (head from the previous segment, end pinned to the version it replaces, so both
// joins stay seamless; FINAL.mp4 is stitched again) or from it to the end; every render of a segment is kept and
// can be picked for FINAL_MANUAL.mp4.
// manual view: RUN sends one segment through one pass (the workflow on screen, queued as a FINISH job for that
// segment only) and the result appears in the same tab; pick a version per segment and stitch FINAL_MANUAL.mp4.
// automatic view: every stage the FINISH CONTROL runs produced. Everything is read from /h3rd/review/state.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "H3RDSegmentReview";
const PLANNER = "H3RDSegmentPlanner";
const STAGES = [
  { key: "original", title: "ORIGINAL RENDER", group: "the render" },
  { key: "motion", title: "MOTION REFINE", group: "finish pass" },
  { key: "upscale", title: "UPSCALE · SeedVR2 1080p", group: "finish pass" },
  { key: "face", title: "FACE REFINE", group: "finish pass" },
];
const SAVE_PASS = "H3RDSavePass";

// 2.3: the stages shown: the upscale card only when the workflow on screen has an upscale group (2.2.9) or the project
// has upscale takes from one
function stagesOf(d, node) {
  return STAGES.filter((st) => st.key !== "upscale" || d?.upscale_takes || (node && workflowHasPass(node, "upscale")));
}

// 2.3: does the workflow on screen have this pass's group (its SAVE PASS node)?
function workflowHasPass(node, pass) {
  return graphNodes(node.graph || app.graph).some((n) => (n.comfyClass || n.type) === SAVE_PASS
    && String(n.widgets?.find((w) => w.name === "pass_name")?.value || "") === pass);
}
const LABEL = { original: "original", motion: "motion refine", upscale: "upscale", face: "face refine" };
const SOURCES_FOR = { motion: ["original"], upscale: ["original", "motion"], face: ["original", "motion", "upscale"] };
const POLL_MS = 3000;
// 2.3.4: the ★ FINAL tab's three videos
const FINAL_KINDS = [
  { key: "render", letter: "R", title: "BASE RENDER", file: "FINAL.mp4" },
  { key: "motion", letter: "M", title: "MOTION REFINE", file: "FINAL_MOTION.mp4" },
  { key: "face", letter: "F", title: "FACE REFINE", file: "FINAL_FACE.mp4" },
];
function finalDots(d) {
  return FINAL_KINDS.map((k) => {
    const x = (d.final_renders || {})[k.key];
    return x?.file ? (x.up_to_date ? 1 : 2) : 0;
  });
}

// 2.4.9 HIGHEST QUALITY: ONE switch. A workflow can hold several SEGMENT REVIEW nodes (group 7: the manual view, group 8:
// the FINISH view). The switch is shown on the first of them (the lowest node id) and counts for the whole workflow; the
// others keep theirs hidden and OFF, and every panel reads the one that is shown.
const MASTER_SWITCH = "highest_quality";
function switchNode(node) {
  const all = graphNodes(node?.graph || app.graph).filter((n) => (n.comfyClass || n.type) === NODE);
  if (!all.length) return node;
  return all.reduce((a, b) => (Number(b.id) < Number(a.id) ? b : a));
}
function masterOn(node) {
  return switchNode(node)?.widgets?.find((w) => w.name === MASTER_SWITCH)?.value === true;
}
function placeSwitch(node) {
  const w = node?.widgets?.find((x) => x.name === MASTER_SWITCH);
  if (!w || !node.graph) return;
  const own = switchNode(node) === node;
  if (own && w.hidden) {
    w.hidden = false;
    delete w.computeSize;
    if (w.options) w.options.hidden = false;
    node.setDirtyCanvas?.(true, true);
  } else if (!own && (!w.hidden || w.value !== false)) {
    w.hidden = true;
    w.computeSize = () => [0, -4];
    if (w.options) w.options.hidden = true;
    w.value = false;
    node.setDirtyCanvas?.(true, true);
  }
}

const CSS = `
.h3rv{box-sizing:border-box;width:100%;height:100%;display:flex;flex-direction:column;gap:6px;color:#ddd;font:12px/1.35 sans-serif;padding:2px 2px 4px;overflow:hidden;}
.h3rv *{box-sizing:border-box;}
.h3rv-head{display:flex;align-items:center;gap:8px;min-height:24px;}
.h3rv-head .t{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.h3rv-head .t b{color:#fff;}
.h3rv button{cursor:pointer;border:1px solid #555;background:#2a2a2a;color:#ddd;border-radius:4px;padding:4px 9px;font:12px sans-serif;}
.h3rv button:hover{background:#3a3a3a;}
.h3rv button:disabled{opacity:.45;cursor:default;}
.h3rv button.go{border-color:#3f8a5a;background:#1e3527;color:#cfeed9;}
.h3rv button.go:hover{background:#2c6a43;color:#fff;}
.h3rv select{background:#222;color:#ddd;border:1px solid #555;border-radius:4px;padding:3px 4px;font:12px sans-serif;max-width:100%;}
.h3rv-tabs{display:flex;flex-wrap:wrap;gap:4px;max-height:66px;overflow:auto;}
.h3rv-tab{position:relative;min-width:44px;padding:4px 8px 5px;border:1px solid #444;border-radius:5px;background:#1d1d1d;color:#999;cursor:pointer;text-align:center;}
.h3rv-tab.ok{color:#ddd;border-color:#5a5a5a;background:#262626;}
.h3rv-tab.sel{border-color:#6aa3ff;background:#1c2b44;color:#fff;}
.h3rv-tab .dots{display:block;font-size:9px;letter-spacing:1px;line-height:9px;height:9px;color:#666;}
.h3rv-tab .dots i{font-style:normal;}
.h3rv-tab .dots i.on{color:#7fd39a;}
.h3rv-tab .dots i.old{color:#d3a44f;}
.h3rv-tab.busy::after{content:"";position:absolute;top:3px;right:3px;width:6px;height:6px;border-radius:50%;background:#f0a640;}
.h3rv-page{flex:1;min-height:0;display:flex;flex-direction:column;gap:6px;}
.h3rv-ph{display:flex;align-items:center;gap:8px;color:#bbb;}
.h3rv-ph .t{flex:1;}
.h3rv-cards{flex:1;min-height:0;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;align-items:start;align-content:start;}
.h3rv-cards.three{grid-template-columns:repeat(3,minmax(0,1fr));}
.h3rv-cards.land{grid-template-columns:repeat(2,minmax(0,1fr));}
.h3rv-card{display:flex;flex-direction:column;gap:4px;min-width:0;border:1px solid #3a3a3a;border-radius:6px;background:#1a1a1a;padding:6px;}
.h3rv-card.pick{border-color:#c9a23c;box-shadow:0 0 0 1px #c9a23c inset;}
.h3rv-card .ct{display:flex;align-items:baseline;gap:6px;}
.h3rv-card .ct b{color:#fff;font-size:12px;}
.h3rv-card .ct span{color:#888;font-size:11px;}
.h3rv-vid{position:relative;width:100%;background:#0c0c0c;border-radius:4px;overflow:hidden;display:flex;align-items:center;justify-content:center;aspect-ratio:var(--ar,9/16);max-height:560px;}
.h3rv-vid video{width:100%;height:100%;object-fit:contain;display:block;background:#000;}
.h3rv-vid .empty{color:#666;padding:10px;text-align:center;font-size:11.5px;}
.h3rv-vid .badge{position:absolute;left:6px;top:6px;background:rgba(0,0,0,.72);border:1px solid #f0a640;color:#ffd28a;border-radius:4px;padding:2px 6px;font-size:11px;}
.h3rv-meta{color:#aaa;font-size:11px;min-height:30px;word-break:break-word;}
.h3rv-meta .warn{color:#e3b45a;}
.h3rv-meta .err{color:#ff8a80;}
.h3rv-row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;}
.h3rv-row label{display:flex;align-items:center;gap:4px;cursor:pointer;color:#cfcfcf;}
.h3rv-foot{display:flex;align-items:center;gap:8px;border-top:1px solid #333;padding-top:6px;min-height:34px;}
.h3rv-foot .t{flex:1;color:#bbb;word-break:break-word;}
.h3rv-foot .t .warn{color:#e3b45a;}
.h3rv-final{display:flex;gap:8px;align-items:center;}
.h3rv-final video{height:120px;max-width:260px;background:#000;border-radius:4px;}
.h3rv-msg{padding:24px;color:#aaa;text-align:center;}
.h3rv-path{color:#7f8c8a;font-size:10.5px;user-select:text;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.h3rv-rr{border:1px solid #3a4a5e;border-radius:5px;background:#18202a;padding:5px 7px;}
.h3rv-rr .t{flex:1;color:#aab;}
.h3rv-rr .warn{color:#e3b45a;}
.h3rv-rr .err{color:#ff8a80;}
.h3rv-time{color:#9fc3e6;font-size:11.5px;}
.h3rv-time.bad{color:#ffcf8a;}
.h3rv-nr{border:1px solid #3f6a4c;border-radius:5px;background:#16231a;padding:5px 7px;}
.h3rv-nr .t{flex:1;color:#b8cdbd;}
.h3rv-nr .warn{color:#e3b45a;}
.h3rv-nr .err{color:#ff8a80;}
.h3rv-tab.miss{border-style:dashed;}
.h3rv-tab.fin{border-color:#7a662c;color:#e8d9a8;background:#262115;}
.h3rv-tab.fin.sel{border-color:#e0b84a;background:#3a2f14;color:#fff;}
.h3rv-fin-note{color:#9aa;font-size:11px;}
`;

let cssDone = false;
function injectCss() {
  if (cssDone) return;
  cssDone = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function swallow(e) {
  for (const t of ["pointerdown", "mousedown", "pointerup", "mouseup", "click", "dblclick", "contextmenu"]) {
    e.addEventListener(t, (ev) => ev.stopPropagation());
  }
}

function sanitize(p) {
  const s = String(p ?? "").trim().replace(/[^A-Za-z0-9_\-]+/g, "_");
  return s || "H3_PROJECT";
}

function graphNodes(graph) {
  return graph?._nodes || graph?.nodes || [];
}

function projectOf(node) {
  const planner = graphNodes(node.graph || app.graph).find((n) => (n.comfyClass || n.type) === PLANNER);
  return planner ? sanitize(planner.widgets?.find((w) => w.name === "project")?.value) : null;
}

function viewOf(node) {
  const v = String(node.widgets?.find((w) => w.name === "view")?.value || "");
  return v.startsWith("auto") ? "auto" : "manual";
}

function toast(ok, detail) {
  try {
    app.extensionManager?.toast?.add?.({ severity: ok ? "success" : "warn", summary: "Segment Review", detail, life: 6000 });
  } catch (e) { /* the status line is enough */ }
}

function viewUrl(v) {
  if (!v) return null;
  const q = new URLSearchParams({ filename: v.filename, subfolder: v.subfolder || "", type: "output", t: String(Math.round((v.mtime || 0) * 1000)) });
  return api.apiURL("/view?" + q.toString());
}

function fmtTime(t) {
  if (!t) return "";
  const d = new Date(t * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) + " " + d.toLocaleDateString([], { day: "2-digit", month: "short" });
}

function secs(frames) {
  return frames > 0 ? (frames / 24).toFixed(2) + " s" : "";
}

async function post(route, body) {
  const r = await api.fetchApi(route, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}

// 2.4.9: one line about a final's master file — what is there, and (switch ON) why it is not there. m = the server's
// {name, file: {text, mtime}, up_to_date, no_twin: [segments without a master file]}; ready = the final can be stitched
function masterLine(m, on, ready, mp4) {
  if (!m || (!m.file && !on)) return null;
  const none = m.no_twin || [];
  const why = none.length ? `segment${none.length > 1 ? "s" : ""} ${none.join(", ")} ${none.length > 1 ? "have" : "has"} no master file (rendered while highest_quality was OFF) — render ${none.length > 1 ? "them" : "it"} again with the switch ON` : "";
  if (m.file) {
    const txt = `master file: ${m.name} · ${m.file.text} · ${fmtTime(m.file.mtime)}`;
    if (m.up_to_date) return el("span", "h3rv-fin-note", "★ " + txt);
    return el("span", "warn", `${txt} — older than ${mp4}` + (on ? (why ? ": " + why : " — press ⧉ STITCH") : ""));
  }
  if (why) return el("span", "warn", `master file: not written — ${why}`);
  return ready ? el("span", "h3rv-fin-note", `master file: ${m.name} is written with the next ⧉ STITCH`) : null;
}

// ------------------------------------------------------------------------------------------------
function currentTake(stage) {
  const takes = stage?.takes || [];
  if (!takes.length) return null;
  return takes.find((t) => t.take === stage.current) || takes[takes.length - 1];
}

function latestRenderJob(data, seg) {
  const jobs = (data.render_jobs || []).filter((j) => j.segment === seg);
  return jobs.length ? jobs[jobs.length - 1] : null;
}

function latestJob(data, seg, pass) {
  const jobs = (data.jobs || []).filter((j) => j.segment === seg && j.pass === pass);
  return jobs.length ? jobs[jobs.length - 1] : null;
}

function lineageText(t, view) {
  if (!t) return "";
  if (view === "auto") {
    const before = (t.lineage || []).map((x) => LABEL[x[0]]);
    return before.length ? "after " + before.join(" → ") + " (same run)" : "from the original render";
  }
  const chain = (t.lineage || []).map((x) => `${LABEL[x[0]]} t${x[1]}`);
  return chain.length ? "from " + chain.join(" → ") : "from the original render";
}

function sourceChoices(seg, pass) {
  const out = [];
  for (const s of SOURCES_FOR[pass]) {
    if (s === "original") {
      out.push({ value: "original", text: "from: original render" });
      continue;
    }
    const t = currentTake(seg.stages[s]);
    if (t && t.video && !t.outdated && t.frames_ok) out.push({ value: s, text: `from: ${LABEL[s]} take ${t.take}` });
  }
  return out;
}

// ------------------------------------------------------------------------------------------------
class Review {
  constructor(node) {
    this.node = node;
    this.sel = 0;
    this.data = null;
    this.sigTabs = "";
    this.sigPage = "";
    this.sigFoot = "";
    this.source = {}; // "seg:pass" -> chosen source
    this.renderView = {}; // seg -> render take shown in the ORIGINAL RENDER card (2.2.4)
    this.finalTab = false; // 2.3.4: the ★ FINAL tab is open
    this.pending = new Set(); // "seg:pass" clicked, waiting for the queue to show it
    this.root = el("div", "h3rv");
    this.head = el("div", "h3rv-head");
    this.tabs = el("div", "h3rv-tabs");
    this.page = el("div", "h3rv-page");
    this.foot = el("div", "h3rv-foot");
    this.root.append(this.head, this.tabs, this.page, this.foot);
    swallow(this.root);
    this.headText = el("div", "t", "…");
    // 2.3: renders every segment that is not rendered yet (after a crash, a STOP or a closed ComfyUI)
    this.restBtn = el("button", "go", "▶ RENDER ALL REMAINING");
    this.restBtn.style.display = "none";
    this.restBtn.onclick = () => this.renderSegments(-1, "rest");
    const refresh = el("button", "", "↻");
    refresh.title = "Read the project folder again";
    refresh.onclick = () => this.refresh(true);
    this.head.append(this.headText, this.restBtn, refresh);
  }

  get view() {
    return viewOf(this.node);
  }

  async refresh(force) {
    placeSwitch(this.node);   // 2.4.9: the switch highest_quality shows on one SEGMENT REVIEW node only
    const project = projectOf(this.node);
    if (!project) {
      this.headText.textContent = "No SEGMENT PLANNER in this workflow.";
      return;
    }
    if (document.hidden && !force) return;
    try {
      const q = new URLSearchParams({ project, view: this.view });
      const r = await api.fetchApi("/h3rd/review/state?" + q.toString());
      const j = await r.json();
      if (!j.ok) {
        this.headText.textContent = j.message || "could not read the project";
        return;
      }
      this.data = j;
      for (const key of [...this.pending]) {
        const [s, p] = key.split(":");
        const job = p === "render" ? latestRenderJob(j, Number(s)) : latestJob(j, Number(s), p);
        if (job && ["queued", "running"].includes(job.state)) this.pending.delete(key);
      }
      this.render(force);
    } catch (e) {
      this.headText.textContent = "Segment Review: " + e;
    }
  }

  render(force) {
    const d = this.data;
    if (!d) return;
    const n = d.segments.length;
    const rendered = d.segments.filter((s) => s.original).length;
    const kind = d.view === "auto" ? "AUTOMATIC — every stage of the FINISH CONTROL runs" : "MANUAL — run single segments through a pass";
    this.headText.innerHTML = "";
    const b = el("b", "", d.project);
    this.headText.append("Project ", b, ` · ${rendered}/${Math.max(n, d.planned || 0)} segments rendered · ${kind}`);
    this.headText.title = d.render_status || "";
    const left = (d.missing || []).length;
    const restBusy = d.busy || this.pending.has("-1:render");
    this.restBtn.style.display = left ? "" : "none";
    this.restBtn.textContent = this.pending.has("-1:render") ? "sending…" : `▶ RENDER ALL REMAINING (${left} left)`;
    this.restBtn.disabled = !!restBusy;
    this.restBtn.title = restBusy ? "A run of this project is rendering or queued — wait until it is done."
      : `Render segment${left > 1 ? "s" : ""} ${(d.missing || []).join(", ")} with the settings on screen, one after another, as Run would have continued; FINAL.mp4 is stitched after the last one.`;
    if (this.sel >= n) this.sel = Math.max(n - 1, 0);
    const sigTabs = JSON.stringify([this.sel, this.finalTab, finalDots(d), d.missing, stagesOf(d, this.node).length, d.segments.map((s) => [!!s.original, stagesOf(d, this.node).slice(1).map((st) => {
      const t = currentTake(s.stages[st.key]);
      return t ? (t.outdated ? 2 : 1) : 0;
    }), this.busySeg(s.index)])]);
    if (force || sigTabs !== this.sigTabs) {
      this.sigTabs = sigTabs;
      this.renderTabs();
    }
    const seg = d.segments[this.sel];
    const sigPage = JSON.stringify([this.sel, this.finalTab, masterOn(this.node), this.finalTab ? d.final_renders : null, [...this.pending].filter((k) => k.startsWith("final:")), d.view, seg, (d.jobs || []).filter((j) => seg && j.segment === seg.index),
      (d.render_jobs || []).filter((j) => seg && j.segment === seg.index), d.missing, d.busy, d.upscale_takes, [...this.pending], this.renderView]);
    if (force || sigPage !== this.sigPage) {
      this.sigPage = sigPage;
      this.renderPage();
    }
    const sigFoot = JSON.stringify([d.view, d.finals, d.stitch, d.finish_status, d.segments.map((s) => s.pick), d.masters, masterOn(this.node)]);
    if (force || sigFoot !== this.sigFoot) {
      this.sigFoot = sigFoot;
      this.renderFoot();
    }
  }

  busySeg(i) {
    const d = this.data;
    if ([...this.pending].some((k) => Number(k.split(":")[0]) === i)) return true;
    return (d?.jobs || []).concat(d?.render_jobs || []).some((j) => j.segment === i && ["queued", "running"].includes(j.state));
  }

  renderTabs() {
    const d = this.data;
    this.tabs.innerHTML = "";
    if (!d.segments.length) return;
    d.segments.forEach((s) => {
      const miss = (d.missing || []).includes(s.index);
      const t = el("div", "h3rv-tab" + (s.original ? " ok" : "") + (miss ? " miss" : "") + (s.index === this.sel ? " sel" : "") + (this.busySeg(s.index) ? " busy" : ""));
      t.append(el("span", "", `Seg ${s.index}`));
      const dots = el("span", "dots");
      for (const st of stagesOf(d, this.node).slice(1).map((x) => x.key)) {
        const ct = currentTake(s.stages[st]);
        const i = el("i", ct ? (ct.outdated ? "old" : "on") : "", st[0].toUpperCase());
        dots.append(i);
      }
      t.append(dots);
      const nr = (s.renders || []).length;
      t.title = s.original && !miss ? `segment ${s.index}: ${s.original.frames} frames${s.start != null ? ` · from ${(s.start / 24).toFixed(2)} s` : ""}${nr > 1 ? ` · ${nr} renders` : ""}` : `segment ${s.index}: not rendered yet — ▶ RENDER in its tab`;
      t.onclick = () => {
        this.sel = s.index;
        this.finalTab = false;
        this.render(true);
      };
      this.tabs.append(t);
    });
    // 2.3.4: ★ FINAL — the whole video after the render and after each finish pass
    const ft = el("div", "h3rv-tab fin" + (this.finalTab ? " sel" : ""));
    ft.append(el("span", "", "★ FINAL"));
    const fd = el("span", "dots");
    for (const [k, letter] of FINAL_KINDS.map((x) => [x.key, x.letter])) {
      const x = (d.final_renders || {})[k];
      fd.append(el("i", x?.file ? (x.up_to_date ? "on" : "old") : "", letter));
    }
    ft.append(fd);
    ft.title = "FINAL RENDERS — the whole video: the base render, after motion refine, after face refine (the newest version of every segment)";
    ft.onclick = () => {
      this.finalTab = true;
      this.render(true);
    };
    this.tabs.append(ft);
  }

  // 2.3.4: the FINAL RENDERS page
  renderFinalPage() {
    const d = this.data;
    const page = this.page;
    page.innerHTML = "";
    const ph = el("div", "h3rv-ph");
    ph.append(el("div", "t", "FINAL RENDERS — the whole video, each from the newest version of every segment. The workflow stitches them by itself at the end of every run; ⧉ STITCH does it again now."));
    const playAll = el("button", "", "⏯ play all from the start");
    playAll.title = "Starts the three videos together (only the first one with sound)";
    playAll.onclick = () => {
      [...page.querySelectorAll("video")].forEach((v, k) => {
        v.muted = k > 0;
        v.currentTime = 0;
        v.play().catch(() => {});
      });
    };
    ph.append(playAll);
    page.append(ph);
    const dir = el("div", "h3rv-path", `files: output/video/H3_LongEdit/${d.project}/FINAL.mp4 · FINAL_MOTION.mp4 · FINAL_FACE.mp4`
      + (masterOn(this.node) ? "  ·  highest_quality ON: also FINAL_MASTER.mov · FINAL_MOTION_MASTER.mov · FINAL_FACE_MASTER.mov (ProRes 4444)" : ""));
    dir.title = "Select and copy";
    page.append(dir);
    const o = d.segments.find((s) => s.original)?.original;
    const ar = o && o.width && o.height ? `${o.width}/${o.height}` : "9/16";
    const cards = el("div", "h3rv-cards " + (o && o.width > o.height ? "land" : "three"));
    for (const k of FINAL_KINDS) cards.append(this.finalCard(k, ar));
    page.append(cards);
  }

  finalCard(k, ar) {
    const d = this.data;
    const x = (d.final_renders || {})[k.key] || {};
    const c = el("div", "h3rv-card");
    const ct = el("div", "ct");
    ct.append(el("b", "", k.title), el("span", "", k.file));
    c.append(ct);
    const box = el("div", "h3rv-vid");
    box.style.setProperty("--ar", ar);
    const pend = this.pending.has("final:" + k.key);
    const running = pend || x.job?.state === "running";
    if (x.file) {
      const v = document.createElement("video");
      v.controls = true;
      v.loop = true;
      v.preload = "metadata";
      v.playsInline = true;
      v.src = viewUrl(x.file);
      box.append(v);
    } else {
      box.append(el("div", "empty", k.key === "render" ? "not stitched yet — FINAL.mp4 is written when every segment is rendered"
        : `not stitched yet — every segment needs a ${LABEL[k.key]} take (${x.have || 0} of ${x.count || 0})`));
    }
    if (running) box.append(el("div", "badge", pend ? "sending…" : "stitching…"));
    c.append(box);
    const meta = el("div", "h3rv-meta");
    const miss = x.missing || [];
    meta.append(`${x.have || 0} of ${x.count || 0} segments` + (k.key === "render" ? " rendered" : ` have a ${LABEL[k.key]} take`));
    meta.append(el("br"));
    if (x.complete) {
      meta.append(x.up_to_date ? el("span", "", "✓ up to date — the newest version of every segment")
        : el("span", "warn", x.file ? "newer versions since the last stitch — press ⧉ STITCH" : "every segment is there — press ⧉ STITCH"));
    } else {
      meta.append(el("span", "", `still to do: segment${miss.length > 1 ? "s" : ""} ${miss.join(", ")}`));
    }
    if (x.takes && x.takes.length) {
      meta.append(el("br"));
      meta.append(el("span", "h3rv-fin-note", "uses: " + x.takes.map((t) => `seg ${t[0]} ${t[1] === "auto" ? "FINISH" : "REVIEW"} t${t[2]}`).join(" · ")));
    }
    if (x.file) {
      meta.append(el("br"));
      meta.append(`${x.file.frames} frames · ${x.file.width}×${x.file.height} · ${fmtTime(x.file.mtime)}`);
    }
    const ml = masterLine(x.master, masterOn(this.node), !!x.complete, k.file);   // 2.4.9
    if (ml) {
      meta.append(el("br"));
      meta.append(ml);
    }
    if (x.job?.state === "error") {
      meta.append(el("br"));
      meta.append(el("span", "err", x.job.message || "stitching failed"));
    } else if (x.job?.state === "done" && x.job.message && x.up_to_date && Date.now() / 1000 - (x.job.time || 0) < 600) {
      // the last ⧉ STITCH's message, while it still describes the file (a newer take or render makes it old news)
      meta.append(el("br"));
      meta.append(el("span", "h3rv-fin-note", x.job.message));
    }
    c.append(meta);
    const row = el("div", "h3rv-row");
    const btn = el("button", "go", "⧉ STITCH " + k.file);
    btn.disabled = !x.complete || running;
    btn.title = x.complete ? `Join every segment's newest ${k.key === "render" ? "render" : LABEL[k.key] + " take"} into ${k.file}, with the soundtrack on top`
      : (k.key === "render" ? "Every segment must be rendered first" : `Every segment needs a ${LABEL[k.key]} take first (▶ RUN in its tab, or FINISH CONTROL)`);
    btn.onclick = async () => {
      const key = "final:" + k.key;
      this.pending.add(key);
      this.render(true);
      try {
        const r = await post("/h3rd/review/stitch_final", { project: d.project, which: k.key, master: masterOn(this.node) });
        toast(!!r.ok, r.message);
      } catch (e) {
        toast(false, "Could not stitch: " + e);
      }
      setTimeout(() => {
        this.pending.delete(key);
        this.refresh(true);
      }, 2500);
      this.refresh(true);
    };
    row.append(btn);
    c.append(row);
    return c;
  }

  renderPage() {
    const d = this.data;
    const page = this.page;
    if (this.finalTab) return this.renderFinalPage();
    page.innerHTML = "";
    if (!d.segments.length) {
      page.append(el("div", "h3rv-msg", `Nothing rendered yet for project ${d.project}. Run the workflow with FINISH CONTROL OFF — the segments appear here as they are rendered.`));
      return;
    }
    const seg = d.segments[this.sel];
    const ph = el("div", "h3rv-ph");
    const o = seg.original;
    const info = o ? `Segment ${seg.index} · ${o.frames} frames (${secs(o.frames)})` + (seg.start != null ? ` · ${(seg.start / 24).toFixed(2)}–${((seg.start + o.frames) / 24).toFixed(2)} s of the video` : "")
      : `Segment ${seg.index} · not rendered yet`;
    ph.append(el("div", "t", info));
    const playAll = el("button", "", "⏯ play all from the start");
    playAll.title = "Starts every video of this segment together (only the first one with sound)";
    playAll.onclick = () => {
      const vids = [...page.querySelectorAll("video")];
      vids.forEach((v, k) => {
        v.muted = k > 0;
        v.currentTime = 0;
        v.play().catch(() => {});
      });
    };
    ph.append(playAll);
    page.append(ph);
    if ((d.missing || []).includes(seg.index)) page.append(this.renderBar(seg));
    else if (d.view === "manual" && seg.original) page.append(this.rerenderBar(seg));
    const dir = el("div", "h3rv-path", `files: output/video/H3_LongEdit/${d.project}/  ·  passes: review/${d.view}/seg_${String(seg.index).padStart(2, "0")}_<pass>_tNN.mp4`
      + (masterOn(this.node) ? "  ·  highest_quality ON: master files in MASTER/ (same names, .mov)" : ""));
    dir.title = "Select and copy";
    page.append(dir);
    const stages = stagesOf(d, this.node);
    const cards = el("div", "h3rv-cards" + (o && o.width > o.height ? " land" : stages.length === 3 ? " three" : ""));
    const ar = o && o.width && o.height ? `${o.width}/${o.height}` : "9/16";
    for (const st of stages) cards.append(this.card(seg, st, ar));
    page.append(cards);
  }

  card(seg, st, ar) {
    const d = this.data;
    const manual = d.view === "manual";
    const isOrig = st.key === "original";
    const t = isOrig ? null : currentTake(seg.stages[st.key]);
    const pick = seg.pick || { version: "original" };
    const renders = seg.renders || [];
    const shown = isOrig ? this.shownRender(seg) : null;
    const video = isOrig ? (shown?.video || seg.original) : t?.video;
    const picked = isOrig
      ? pick.version === "original" && (pick.take ? (shown && !shown.current && pick.file === shown.video?.filename) : (!shown || shown.current))
      : pick.version === st.key && (!pick.take || pick.take === t?.take);
    const c = el("div", "h3rv-card" + (manual && picked && (isOrig || t) ? " pick" : ""));
    const ct = el("div", "ct");
    ct.append(el("b", "", st.title), el("span", "", st.group));
    c.append(ct);
    const box = el("div", "h3rv-vid");
    box.style.setProperty("--ar", ar);
    const key = `${seg.index}:${st.key}`;
    const job = isOrig ? null : latestJob(d, seg.index, st.key);
    const busy = !isOrig && (this.pending.has(key) || (job && ["queued", "running"].includes(job.state)));
    if (video) {
      const v = document.createElement("video");
      v.controls = true;
      v.loop = true;
      v.preload = "metadata";
      v.playsInline = true;
      v.src = viewUrl(video);
      box.append(v);
    } else {
      const hasGroup = isOrig || workflowHasPass(this.node, st.key);
      box.append(el("div", "empty", isOrig ? "not rendered yet" : !hasGroup ? `${st.title.split(" ·")[0].toLowerCase()} is not in this workflow` : manual ? `not run yet — ▶ RUN sends segment ${seg.index} through ${st.title.split(" ·")[0].toLowerCase()} with its current settings` : "this stage was not part of a FINISH CONTROL run yet"));
    }
    if (busy) box.append(el("div", "badge", this.pending.has(key) ? "sending…" : job.state === "running" ? "running…" : "queued…"));
    c.append(box);
    const meta = el("div", "h3rv-meta");
    if (isOrig) {
      if (renders.length > 1) {
        const s = el("select");
        for (const x of renders) {
          const op = el("option", "", `render ${x.take} of ${renders.length} · ${fmtTime(x.time)}${x.current ? " · current" : ""}`);
          op.value = String(x.take);
          if (shown && x.take === shown.take) op.selected = true;
          s.append(op);
        }
        s.onchange = () => {
          this.renderView[seg.index] = Number(s.value);
          this.render(true);
        };
        meta.append(s, el("br"));
      }
      if (video) meta.append(`${video.filename} · ${video.frames} frames · ${video.width}×${video.height}` + (video.master ? " · ★ master file" : ""));
      if (shown && !shown.current) {
        meta.append(el("br"));
        meta.append(el("span", "warn", "an older render — FINAL.mp4 and the passes use the current one; pick it here for FINAL_MANUAL.mp4"));
      }
    } else if (t) {
      const takes = seg.stages[st.key].takes;
      if (takes.length > 1) {
        const s = el("select");
        for (const x of takes) {
          const op = el("option", "", `take ${x.take} of ${takes.length} · ${fmtTime(x.time)}`);
          op.value = String(x.take);
          if (x.take === t.take) op.selected = true;
          s.append(op);
        }
        s.onchange = async () => {
          const r = await post("/h3rd/review/current", { project: d.project, view: d.view, segment: seg.index, pass: st.key, take: Number(s.value) });
          if (!r.ok) toast(false, r.message);
          this.refresh(true);
        };
        meta.append(s, el("br"));
      } else {
        meta.append(`take ${t.take} · ${fmtTime(t.time)}`, el("br"));
      }
      meta.append(`${lineageText(t, d.view)} · ${t.frames} frames · ${t.width}×${t.height}` + (t.video?.master ? " · ★ master file" : ""));
      if (t.outdated) {
        meta.append(el("br"));
        meta.append(el("span", "warn", "⚠ made from an older render of this segment"));
      }
      meta.title = "output/" + t.file;
    }
    if (job && job.state === "error") {
      meta.append(el("br"));
      meta.append(el("span", "err", "last run failed: " + (job.message || "see the console")));
    } else if (job && job.state === "cancelled") {
      meta.append(el("br"));
      meta.append(el("span", "warn", "last run was cancelled"));
    }
    c.append(meta);
    const row = el("div", "h3rv-row");
    if (manual && !isOrig && workflowHasPass(this.node, st.key)) {
      const choices = sourceChoices(seg, st.key);
      let sel = null;
      if (choices.length > 1) {
        sel = el("select");
        const want = this.source[key] || "original";
        for (const ch of choices) {
          const op = el("option", "", ch.text);
          op.value = ch.value;
          if (ch.value === want) op.selected = true;
          sel.append(op);
        }
        sel.onchange = () => {
          this.source[key] = sel.value;
        };
      }
      const run = el("button", "go", `▶ RUN ${LABEL[st.key]}`);
      run.title = `Queue segment ${seg.index} through ${st.title.split(" ·")[0].toLowerCase()} with the settings on screen. The result appears here.`;
      run.disabled = !seg.rendered || busy || (d.missing || []).includes(seg.index);
      run.onclick = () => this.run(seg.index, st.key, sel ? sel.value : "original");
      row.append(run);
      if (sel) row.append(sel);
    }
    if (manual && (isOrig ? !!video : !!t)) {
      const lab = el("label");
      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = `h3rv-pick-${this.node.id}-${seg.index}`;
      radio.checked = picked;
      radio.onchange = async () => {
        const older = isOrig && shown && !shown.current;
        const r = await post("/h3rd/review/pick", {
          project: d.project, view: d.view, segment: seg.index, version: st.key,
          take: isOrig ? (older ? shown.take : null) : (t?.take ?? null), file: older ? shown.video?.filename : null,
        });
        toast(!!r.ok, r.message);
        this.refresh(true);
      };
      lab.append(radio, isOrig ? (shown && !shown.current ? `use render ${shown.take} in final` : "use in final") : `use take ${t.take} in final`);
      lab.title = "FINAL_MANUAL.mp4 uses this version for this segment";
      row.append(lab);
    }
    if (row.childNodes.length) c.append(row);
    return c;
  }

  renderFoot() {
    const d = this.data;
    const f = this.foot;
    f.innerHTML = "";
    const final = d.view === "manual" ? d.finals?.FINAL_MANUAL : d.finals?.FINAL_FINISHED;
    const name = d.view === "manual" ? "FINAL_MANUAL.mp4" : "FINAL_FINISHED.mp4";
    const t = el("div", "t");
    if (d.view === "manual") {
      const picked = d.segments.filter((s) => s.pick && s.pick.version !== "original").map((s) => `${s.index}: ${LABEL[s.pick.version]}${s.pick.take ? " t" + s.pick.take : ""}`);
      t.append(picked.length ? `Final picks — ${picked.join(" · ")} · every other segment: the original render.` : "Final picks — every segment: the original render (pick a pass in a tab to use it).");
      if (d.stitch?.message) {
        t.append(el("br"));
        t.append(el("span", d.stitch.state === "error" ? "err" : "", d.stitch.message));
      }
      const ml = masterLine((d.masters || {}).FINAL_MANUAL, masterOn(this.node), d.segments.some((s) => s.original), name);   // 2.4.9
      if (ml) {
        t.append(el("br"));
        t.append(ml);
      }
      const btn = el("button", "go", "⧉ STITCH " + name);
      btn.title = "Join every segment (your picks, the original render elsewhere) and put the soundtrack on top";
      btn.disabled = d.stitch?.state === "running" || !d.segments.some((s) => s.original);
      btn.onclick = async () => {
        const r = await post("/h3rd/review/stitch", { project: d.project, view: d.view, master: masterOn(this.node) });
        toast(!!r.ok, r.message);
        this.refresh(true);
      };
      f.append(t, btn);
    } else {
      t.append(d.finish_status ? "FINISH gate: " + d.finish_status : "Run FINISH CONTROL — every pass of every listed segment appears in the tabs.");
      const ml = masterLine((d.masters || {}).FINAL_FINISHED, masterOn(this.node), false, name);   // 2.4.9
      if (ml) {
        t.append(el("br"));
        t.append(ml);
      }
      f.append(t);
    }
    if (final) {
      const box = el("div", "h3rv-final");
      const v = document.createElement("video");
      v.controls = true;
      v.preload = "metadata";
      v.src = viewUrl(final);
      v.title = name;
      box.append(v);
      f.append(box);
    }
  }

  shownRender(seg) {
    const renders = seg.renders || [];
    if (!renders.length) return null;
    const want = this.renderView[seg.index];
    const pick = seg.pick || {};
    const byWant = want != null ? renders.find((x) => x.take === want) : null;
    const byPick = pick.version === "original" && pick.file ? renders.find((x) => x.video && x.video.filename === pick.file) : null;
    return byWant || byPick || renders[renders.length - 1];
  }

  // 2.3: a segment that is not rendered yet: ▶ RENDER it (it continues from the previous segment, like the chain)
  renderBar(seg) {
    const d = this.data;
    const key = `${seg.index}:render`;
    const job = latestRenderJob(d, seg.index);
    const busy = this.pending.has(key) || (job && ["queued", "running"].includes(job.state));
    const prevMissing = seg.index > 0 && (d.missing || []).includes(seg.index - 1);
    const bar = el("div", "h3rv-row h3rv-nr");
    const one = el("button", "go", "▶ RENDER this segment");
    one.title = prevMissing ? `Segment ${seg.index} continues from segment ${seg.index - 1}, which is not rendered yet — render that one first (or ▶ RENDER ALL REMAINING).`
      : `Render segment ${seg.index} with the settings on screen` + (seg.index > 0 ? `, continuing from segment ${seg.index - 1}'s last frames (motion context), as the chain does.` : ".")
        + " Only this segment — FINAL.mp4 is stitched once every segment is there.";
    one.disabled = busy || prevMissing || !!d.busy;
    one.onclick = () => this.renderSegments(seg.index, "one");
    bar.append(one);
    const t = el("div", "t");
    if (busy) {
      t.append(el("span", "warn", this.pending.has(key) ? "sending…" : job.state === "running" ? "rendering…" : "queued…"));
    } else if (job && job.state === "error") {
      t.append(el("span", "err", "last render failed: " + (job.message || "see the console")));
    } else if (job && job.state === "cancelled") {
      t.append(el("span", "warn", "last render was cancelled"));
    } else if (prevMissing) {
      t.append(`not rendered yet — segment ${seg.index - 1} comes first`);
    } else if (d.busy) {
      t.append(el("span", "warn", "a run of this project is rendering or queued"));
    } else {
      t.append("not rendered yet");
    }
    bar.append(t);
    return bar;
  }

  async renderSegments(seg, mode) {
    const d = this.data;
    const key = `${seg}:render`;
    this.pending.add(key);
    this.render(true);
    try {
      const p = await app.graphToPrompt();
      const r = await post("/h3rd/review/render", {
        project: d.project, segment: seg, mode, prompt: p.output, workflow: p.workflow,
        client_id: api.clientId ?? api.initialClientId ?? null,
      });
      toast(!!r.ok, r.message);
      if (!r.ok) this.pending.delete(key);
    } catch (e) {
      this.pending.delete(key);
      toast(false, "Could not queue: " + e);
    }
    setTimeout(() => {
      this.pending.delete(key);
      this.refresh(true);
    }, 4000);
    this.refresh(true);
  }

  rerenderBar(seg) {
    const d = this.data;
    const key = `${seg.index}:render`;
    const job = latestJob(d, seg.index, "render");
    const busy = this.pending.has(key) || (job && ["queued", "running"].includes(job.state));
    const last = seg.index >= Math.max(d.planned || 0, d.segments.length) - 1;
    const bar = el("div", "h3rv-row h3rv-rr");
    const one = el("button", "go", "⟲ RE-RENDER this segment");
    one.title = `Render segment ${seg.index} again with a new seed and the settings on screen.` +
      (seg.index > 0 ? ` It starts from segment ${seg.index - 1}'s last frames (motion context), as in the chain.` : "") +
      (last ? "" : ` Its last 22 frames are pinned to the version it replaces, so segment ${seg.index + 1} still joins seamlessly.`) +
      " FINAL.mp4 is stitched again afterwards; the older render stays (pick it below if the new one is worse).";
    one.disabled = busy || !seg.rendered;
    one.onclick = () => this.rerender(seg.index, "single");
    bar.append(one);
    if (!last) {
      const all = el("button", "", "⟲ RE-RENDER from here to the end");
      all.title = `Render segment ${seg.index} and every segment after it again (new seeds) — when the end of this segment must change too.`;
      all.disabled = busy || !seg.rendered;
      all.onclick = () => this.rerender(seg.index, "to_end");
      bar.append(all);
    }
    const t = el("div", "t");
    const n = (seg.renders || []).length;
    if (busy) {
      t.append(el("span", "warn", this.pending.has(key) ? "sending…" : job.state === "running" ? "rendering again…" : "queued…"));
    } else if (job && job.state === "error") {
      t.append(el("span", "err", "last re-render failed: " + (job.message || "see the console")));
    } else if (job && job.state === "cancelled") {
      t.append(el("span", "warn", "last re-render was cancelled"));
    } else {
      t.append(n > 1 ? `${n} renders of this segment — the newest is current` : "one render of this segment");
    }
    bar.append(t);
    return bar;
  }

  async rerender(seg, mode) {
    const d = this.data;
    const key = `${seg}:render`;
    this.pending.add(key);
    this.render(true);
    try {
      const p = await app.graphToPrompt();
      const r = await post("/h3rd/review/rerender", {
        project: d.project, segment: seg, mode, prompt: p.output, workflow: p.workflow,
        client_id: api.clientId ?? api.initialClientId ?? null,
      });
      toast(!!r.ok, r.message);
      if (!r.ok) this.pending.delete(key);
      else delete this.renderView[seg];
    } catch (e) {
      this.pending.delete(key);
      toast(false, "Could not queue: " + e);
    }
    setTimeout(() => {
      this.pending.delete(key);
      this.refresh(true);
    }, 4000);
    this.refresh(true);
  }

  async run(seg, pass, source) {
    const d = this.data;
    const key = `${seg}:${pass}`;
    this.pending.add(key);
    this.render(true);
    try {
      const p = await app.graphToPrompt();
      const r = await post("/h3rd/review/run", {
        project: d.project, segment: seg, pass, source, prompt: p.output, workflow: p.workflow,
        client_id: api.clientId ?? api.initialClientId ?? null,
      });
      toast(!!r.ok, r.message);
      if (!r.ok) this.pending.delete(key);
    } catch (e) {
      this.pending.delete(key);
      toast(false, "Could not queue: " + e);
    }
    setTimeout(() => {
      this.pending.delete(key);
      this.refresh(true);
    }, 4000);
    this.refresh(true);
  }
}

const live = new Set();
let timer = null;
function ensureTimer() {
  if (timer) return;
  timer = setInterval(() => {
    for (const r of live) r.refresh(false);
  }, POLL_MS);
  for (const ev of ["executed", "execution_success", "execution_error", "execution_interrupted"]) {
    api.addEventListener(ev, () => setTimeout(() => {
      for (const r of live) r.refresh(false);
    }, 600));
  }
}

app.registerExtension({
  name: "h3rd.longedit.segmentreview",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      injectCss();
      const rv = new Review(this);
      this._h3rv = rv;
      const w = this.addDOMWidget("h3rd_segment_review", "H3RD_REVIEW", rv.root, { serialize: false, getMinHeight: () => 620, hideOnZoom: false });
      if (w) w.serialize = false;
      const vw = this.widgets?.find((x) => x.name === "view");
      if (vw) {
        const cb = vw.callback;
        vw.callback = function () {
          const res = cb?.apply(this, arguments);
          rv.sigTabs = rv.sigPage = rv.sigFoot = "";
          setTimeout(() => rv.refresh(true), 50);
          return res;
        };
      }
      // 2.4.9: the panel's lines about master files follow the switch at once
      const mw = this.widgets?.find((x) => x.name === MASTER_SWITCH);
      if (mw) {
        const cb = mw.callback;
        mw.callback = function () {
          const res = cb?.apply(this, arguments);
          rv.sigTabs = rv.sigPage = rv.sigFoot = "";
          setTimeout(() => rv.render(true), 50);
          return res;
        };
      }
      live.add(rv);
      ensureTimer();
      setTimeout(() => placeSwitch(this), 0);
      setTimeout(() => rv.refresh(true), 800);
      return r;
    };
    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      if (this._h3rv) live.delete(this._h3rv);
      return onRemoved?.apply(this, arguments);
    };
  },
  // 2.4.9: a loaded workflow file — every node has its id now: show the switch on the first SEGMENT REVIEW node only
  loadedGraphNode(node) {
    if ((node.comfyClass || node.type) !== NODE) return;
    setTimeout(() => {
      for (const r of live) placeSwitch(r.node);
    }, 0);
  },
});
