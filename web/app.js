/* ArkForge dashboard — zero dependencies. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const NS = "http://www.w3.org/2000/svg";

  const S = {
    presets: [],
    models: [],
    selectedPreset: "tiny",
    runModel: null,
    runName: "",
    targetSteps: 80,
    filter: "all",
    series: { step: [], loss: [], speed: [], ram: [], disk: [], ret: [] },
    lastChat: null,
    health: null,
    busy: false,
  };

  // ---------------------------------------------------------------- utils
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function fmtNum(n) {
    n = Number(n) || 0;
    if (n >= 1e12) return (n / 1e12).toFixed(2) + "T";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(Math.round(n));
  }
  function fmtBytes(b) {
    b = Number(b) || 0;
    if (b >= 1024 ** 3) return (b / 1024 ** 3).toFixed(2) + " GB";
    if (b >= 1024 ** 2) return (b / 1024 ** 2).toFixed(1) + " MB";
    if (b >= 1024) return (b / 1024).toFixed(0) + " KB";
    return b + " B";
  }
  function fmtTime(s) {
    s = Number(s) || 0;
    if (s >= 3600) return (s / 3600).toFixed(1) + "h";
    if (s >= 60) return (s / 60).toFixed(1) + "m";
    return s.toFixed(s < 10 ? 2 : 0) + "s";
  }
  function fmtPct(x) {
    return (100 * (Number(x) || 0)).toFixed(1) + "%";
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    let data = {};
    try { data = await res.json(); } catch (_) {}
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  let toastTimer = null;
  function toast(msg, kind = "") {
    const el = $("#toast");
    el.textContent = msg;
    el.className = "toast show " + kind;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.className = "toast " + kind; }, 3400);
  }

  // ---------------------------------------------------------------- tabs
  function switchTab(name) {
    $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
    if (name === "chat") updateModelSelect();
    if (name === "models") renderModels();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
  $$(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  document.addEventListener("click", (e) => {
    const g = e.target.closest("[data-goto]");
    if (g) switchTab(g.dataset.goto);
  });

  // ---------------------------------------------------------------- presets
  function renderPresets() {
    const wrap = $("#presets");
    wrap.innerHTML = S.presets.map((p) => `
      <label class="preset ${p.id === S.selectedPreset ? "selected" : ""}" data-id="${esc(p.id)}">
        <input type="radio" name="preset" value="${esc(p.id)}" ${p.id === S.selectedPreset ? "checked" : ""}>
        <div class="preset-top"><span class="preset-name">${esc(p.label)}</span><span class="preset-size">${esc(p.virtual)}</span></div>
        <p>${esc(p.blurb)}</p>
        <div class="preset-specs"><span>${esc(p.disk)} disk</span><span>${esc(p.ram)} RAM</span><span>${esc(p.core)}</span></div>
      </label>`).join("");
    $$(".preset", wrap).forEach((el) =>
      el.addEventListener("click", () => selectPreset(el.dataset.id))
    );
  }

  function selectPreset(id) {
    S.selectedPreset = id;
    renderPresets();
    const p = S.presets.find((x) => x.id === id);
    if (!p) return;
    $("#tSteps").value = p.steps;
    $("#tCtx").value = p.ctx;
    $("#tLoops").value = p.loops;
    $("#tBatch").value = p.batch;
    $("#tLr").value = p.lr;
    $("#tStage").value = p.stage_steps;
    $("#tCurriculum").checked = !!p.curriculum;
    $("#modelName").placeholder = p.label + " #" + (1 + (S.models.length % 99));
  }

  // ---------------------------------------------------------------- dataset
  function updateCharCount() {
    const n = $("#datasetText").value.length;
    $("#charCount").textContent = `${fmtNum(n)} chars`;
  }
  $("#datasetText").addEventListener("input", updateCharCount);

  async function loadStarter() {
    try {
      const res = await api("/api/dataset/load-starter", { method: "POST", body: "{}" });
      $("#datasetText").value = res.text || "";
      updateCharCount();
      $("#fileTags").innerHTML = `<span>starter corpus</span>`;
      toast("Starter corpus loaded", "ok");
    } catch (e) { toast(e.message, "error"); }
  }
  $("#starterBtn").addEventListener("click", loadStarter);
  $("#clearDataBtn").addEventListener("click", () => {
    $("#datasetText").value = "";
    $("#fileTags").innerHTML = "";
    updateCharCount();
  });

  const dropzone = $("#dropzone");
  const fileInput = $("#fileInput");
  $("#browseBtn").addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("click", (e) => { if (e.target === dropzone || e.target.closest(".drop-icon")) fileInput.click(); });
  ["dragenter", "dragover"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
  dropzone.addEventListener("drop", (e) => readFiles(e.dataTransfer.files));
  fileInput.addEventListener("change", () => readFiles(fileInput.files));

  function readFiles(files) {
    const arr = Array.from(files || []);
    if (!arr.length) return;
    let pending = arr.length;
    const parts = [];
    const tags = [];
    arr.forEach((f) => {
      const r = new FileReader();
      r.onload = () => {
        parts.push(String(r.result || ""));
        tags.push(`<span>${esc(f.name)}</span>`);
        if (--pending === 0) {
          const cur = $("#datasetText").value.trim();
          $("#datasetText").value = (cur ? cur + "\n\n" : "") + parts.join("\n\n");
          $("#fileTags").innerHTML = tags.join("");
          updateCharCount();
          toast(`${arr.length} file${arr.length > 1 ? "s" : ""} loaded`, "ok");
        }
      };
      r.onerror = () => { if (--pending === 0) toast("Could not read file", "error"); };
      r.readAsText(f);
    });
  }

  // ---------------------------------------------------------------- create
  async function createAndTrain() {
    if (S.busy) return;
    const name = $("#modelName").value.trim() || "Folded model";
    const text = $("#datasetText").value;
    const customOpen = $("#customBox").open;
    const payload = { name, preset: S.selectedPreset, text };
    if (customOpen) {
      payload.custom = {
        d_model: +$("#cD").value, heads: +$("#cH").value, kv_heads: +$("#cKV").value,
        ff: +$("#cFF").value, layers: +$("#cL").value, loops: +$("#cK").value,
        max_seq: +$("#cSeq").value, vocab: +$("#cVocab").value,
      };
    }
    const opts = {
      steps: +$("#tSteps").value, ctx: +$("#tCtx").value, loops: +$("#tLoops").value,
      batch: +$("#tBatch").value, lr: +$("#tLr").value, stage_steps: +$("#tStage").value,
      curriculum: $("#tCurriculum").checked,
    };
    const btn = $("#createBtn");
    const label = $(".btn-label", btn);
    const spin = $(".spinner", btn);
    S.busy = true;
    btn.disabled = true;
    label.textContent = "Forging model…";
    spin.hidden = false;
    try {
      const meta = await api("/api/models/create", { method: "POST", body: JSON.stringify(payload) });
      toast(`Created ${meta.name} · ${fmtBytes(meta.disk_bytes)}`, "ok");
      await refreshModels();
      setRunModel(meta.id, meta.name, opts.steps);
      label.textContent = "Starting training…";
      await api("/api/train/start", { method: "POST", body: JSON.stringify({ id: meta.id, ...opts }) });
      toast("Training started — watch the live forge", "ok");
      switchTab("train");
    } catch (e) {
      toast(e.message, "error");
    } finally {
      S.busy = false;
      btn.disabled = false;
      label.textContent = "Create & Start Training";
      spin.hidden = true;
    }
  }
  $("#createBtn").addEventListener("click", createAndTrain);

  // ---------------------------------------------------------------- live run
  function setRunModel(id, name, steps) {
    S.runModel = id;
    S.runName = name || id;
    S.targetSteps = Math.max(1, steps || 80);
    S.series = { step: [], loss: [], speed: [], ram: [], disk: [], ret: [] };
    $("#runName").textContent = S.runName;
    $("#runSub").textContent = `${id} · streaming from disk`;
    $("#liveStatus").textContent = "training";
    $("#liveStatus").className = "status-badge training";
    $("#pauseBtn").disabled = false;
    $("#resumeBtn").disabled = true;
    $("#stopBtn").disabled = false;
    $("#runLog").innerHTML = "";
    updateProgress(0, S.targetSteps);
    redrawCharts();
  }

  function updateProgress(step, target) {
    const pct = Math.max(0, Math.min(100, (step / Math.max(1, target)) * 100));
    $("#progressFill").style.width = pct.toFixed(1) + "%";
    $("#stepLabel").textContent = `step ${step} / ${target}`;
    $("#progressPct").textContent = pct.toFixed(0) + "%";
  }

  function onStep(ev) {
    if (!S.runModel) setRunModel(ev.id, ev.id, ev.step || 1);
    if (ev.id !== S.runModel) return;
    S.series.step.push(ev.step || 0);
    S.series.loss.push(Number(ev.loss) || 0);
    S.series.speed.push(Number(ev.tok_s) || 0);
    S.series.ram.push(Number(ev.ram_mb) || 0);
    S.series.disk.push(Number(ev.disk_mb_s) || 0);
    S.series.ret.push(Number(ev.retention) || 0);
    for (const k of Object.keys(S.series)) {
      if (S.series[k].length > 260) S.series[k].shift();
    }
    S.targetSteps = Math.max(S.targetSteps, ev.step || 0);

    $("#mLoss").textContent = (Number(ev.loss) || 0).toFixed(4);
    $("#mPpl").textContent = `perplexity ${(Number(ev.ppl) || 0).toFixed(1)}`;
    $("#mTok").textContent = `${(Number(ev.tok_s) || 0).toFixed(0)} tok/s`;
    $("#mSteps").textContent = `${(Number(ev.steps_s) || 0).toFixed(2)} steps/s`;
    $("#mRam").textContent = `${(Number(ev.ram_mb) || 0).toFixed(1)} MB`;
    $("#mDisk").textContent = `${(Number(ev.disk_mb_s) || 0).toFixed(0)} MB/s disk`;
    $("#mCpu").textContent = `cpu ${Math.round(Number(ev.cpu_pct) || 0)}%`;
    $("#mRet").textContent = fmtPct(ev.retention);
    $("#mLambda").textContent = `λ budget ${(Number(ev.lambda) || 0).toFixed(3)}`;
    $("#lossLast").textContent = `loss ${(Number(ev.loss) || 0).toFixed(4)}`;
    $("#speedLast").textContent = `${(Number(ev.tok_s) || 0).toFixed(0)} tok/s`;
    $("#ramLast").textContent = `${(Number(ev.ram_mb) || 0).toFixed(1)} MB`;
    $("#liveStatus").textContent = "training";
    $("#liveStatus").className = "status-badge training";
    $("#pauseBtn").disabled = false;
    $("#resumeBtn").disabled = true;
    $("#stopBtn").disabled = false;
    updateProgress(ev.step || 0, S.targetSteps);

    $("#ramPill").textContent = `RAM ${(Number(ev.ram_mb) || 0).toFixed(1)} MB`;
    $("#heroRam").textContent = `${(Number(ev.ram_mb) || 0).toFixed(1)} MB`;
    $("#loopPill").textContent = `${ev.loops || 1}× depth`;

    const g = $("#retGauge");
    const frac = Math.max(0, Math.min(1, Number(ev.retention) || 0));
    const circumference = 2 * Math.PI * 48;
    g.style.strokeDasharray = `${(circumference * frac).toFixed(1)} ${circumference.toFixed(1)}`;
    $("#gaugeVal").textContent = fmtPct(ev.retention);
    const ratio = frac > 0.0001 ? (1 - frac) / frac : 99;
    $("#compression").textContent = `1 : ${ratio.toFixed(ratio > 10 ? 0 : 1)}`;
    $("#ctxVal").textContent = `${ev.ctx || 0} tok`;
    $$("#loopLadder span").forEach((s) => s.classList.toggle("active", +s.dataset.k === (ev.loops || 1)));

    appendLog(`step ${ev.step} · loss ${(Number(ev.loss) || 0).toFixed(4)} · ${(Number(ev.tok_s) || 0).toFixed(0)} tok/s · ${(Number(ev.ram_mb) || 0).toFixed(1)} MB · keep ${fmtPct(ev.retention)}`);
    redrawCharts();
  }

  function appendLog(text, cls = "") {
    const log = $("#runLog");
    if (log.querySelector(".log-empty")) log.innerHTML = "";
    const div = document.createElement("div");
    div.className = cls;
    div.textContent = text;
    log.appendChild(div);
    while (log.children.length > 40) log.removeChild(log.firstChild);
    log.scrollTop = log.scrollHeight;
  }

  function onFinish(ev) {
    const ok = ev.event === "done";
    $("#liveStatus").textContent = ok ? "completed" : "stopped";
    $("#liveStatus").className = "status-badge " + (ok ? "completed" : "paused");
    $("#pauseBtn").disabled = true;
    $("#resumeBtn").disabled = true;
    $("#stopBtn").disabled = true;
    appendLog(ok ? `done · ${ev.steps} steps · ${fmtTime(ev.elapsed)}` : `stopped at step ${ev.steps}`, ok ? "ok" : "warn");
    toast(ok ? `Training finished in ${fmtTime(ev.elapsed)}` : "Training stopped", ok ? "ok" : "");
    refreshModels();
  }

  $("#pauseBtn").addEventListener("click", async () => {
    if (!S.runModel) return;
    try {
      await api("/api/train/pause", { method: "POST", body: JSON.stringify({ id: S.runModel }) });
      $("#liveStatus").textContent = "paused"; $("#liveStatus").className = "status-badge paused";
      $("#pauseBtn").disabled = true; $("#resumeBtn").disabled = false;
      toast("Training paused");
    } catch (e) { toast(e.message, "error"); }
  });
  $("#resumeBtn").addEventListener("click", async () => {
    if (!S.runModel) return;
    try {
      await api("/api/train/resume", { method: "POST", body: JSON.stringify({ id: S.runModel }) });
      $("#liveStatus").textContent = "training"; $("#liveStatus").className = "status-badge training";
      $("#pauseBtn").disabled = false; $("#resumeBtn").disabled = true;
      toast("Training resumed", "ok");
    } catch (e) { toast(e.message, "error"); }
  });
  $("#stopBtn").addEventListener("click", async () => {
    if (!S.runModel) return;
    try {
      await api("/api/train/stop", { method: "POST", body: JSON.stringify({ id: S.runModel }) });
      toast("Stopping after the current step…");
    } catch (e) { toast(e.message, "error"); }
  });

  // ---------------------------------------------------------------- charts
  function drawChart(svgId, series, opts = {}) {
    const svg = $(svgId);
    if (!svg) return;
    const vb = svg.viewBox.baseVal;
    const W = vb.width, H = vb.height;
    const pad = { l: 34, r: 8, t: 10, b: 18 };
    const grid = svg.querySelector(".chart-grid");
    const dataAll = series.flatMap((s) => s.data).filter((v) => Number.isFinite(v));
    if (grid) grid.innerHTML = "";
    if (!dataAll.length) {
      series.forEach((s) => { const p = $("#" + s.id); if (p) p.setAttribute("d", ""); });
      return;
    }
    let min = Math.min(...dataAll), max = Math.max(...dataAll);
    if (max - min < 1e-9) { min -= 0.5; max += 0.5; }
    const span = max - min;
    min -= span * 0.08; max += span * 0.08;
    const n = Math.max(...series.map((s) => s.data.length), 2);
    const X = (i) => pad.l + (W - pad.l - pad.r) * (i / (n - 1));
    const Y = (v) => pad.t + (H - pad.t - pad.b) * (1 - (v - min) / (max - min));

    if (grid) {
      for (let g = 0; g <= 4; g++) {
        const yy = pad.t + (H - pad.t - pad.b) * (g / 4);
        const line = document.createElementNS(NS, "line");
        line.setAttribute("x1", pad.l); line.setAttribute("x2", W - pad.r);
        line.setAttribute("y1", yy); line.setAttribute("y2", yy);
        grid.appendChild(line);
        const tx = document.createElementNS(NS, "text");
        tx.setAttribute("x", 2); tx.setAttribute("y", yy + 3);
        const val = max - (max - min) * (g / 4);
        tx.textContent = Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(2);
        grid.appendChild(tx);
      }
    }

    series.forEach((s) => {
      const path = $("#" + s.id);
      if (!path) return;
      const pts = s.data.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`);
      if (pts.length < 2) { path.setAttribute("d", ""); return; }
      const d = "M" + pts.join(" L");
      path.setAttribute("d", d);
      if (s.areaId) {
        const area = $("#" + s.areaId);
        if (area) area.setAttribute("d", `${d} L${X(s.data.length - 1).toFixed(1)},${(H - pad.b).toFixed(1)} L${X(0).toFixed(1)},${(H - pad.b).toFixed(1)} Z`);
      }
    });

    const dot = svg.querySelector("circle");
    if (dot && series.length) {
      const s = series[0];
      if (s.data.length) {
        dot.setAttribute("cx", X(s.data.length - 1));
        dot.setAttribute("cy", Y(s.data[s.data.length - 1]));
        dot.style.display = "";
      } else dot.style.display = "none";
    }
  }

  function redrawCharts() {
    drawChart("#lossChart", [
      { id: "lossPath", areaId: "lossArea", data: S.series.loss },
    ]);
    drawChart("#speedChart", [{ id: "speedPath", data: S.series.speed }]);
    drawChart("#ramChart", [
      { id: "ramPath", data: S.series.ram },
      { id: "diskPath", data: S.series.disk },
    ]);
  }

  // ---------------------------------------------------------------- models
  async function refreshModels() {
    try {
      const data = await api("/api/models");
      S.models = data.models || [];
      $("#modelCount").textContent = S.models.length;
      renderModels();
      updateModelSelect();
    } catch (e) { /* offline */ }
  }

  function statusBadge(st) {
    const map = {
      training: "training", completed: "completed", paused: "paused",
      stopped: "paused", failed: "failed", ready: "ready",
    };
    return `<span class="status-badge ${map[st] || ""}">${esc(st || "ready")}</span>`;
  }

  function renderModels() {
    const grid = $("#modelGrid");
    const empty = $("#modelEmpty");
    let list = S.models.slice();
    if (S.filter === "training") list = list.filter((m) => m.status === "training" || m.status === "paused");
    if (S.filter === "completed") list = list.filter((m) => m.status === "completed" || m.status === "stopped");
    grid.innerHTML = list.map((m) => {
      const le = m.last_event || {};
      const loss = m.loss ?? le.loss;
      const steps = m.steps ?? le.step ?? 0;
      const tok = m.tokens_trained ?? le.tokens ?? 0;
      return `
      <article class="model-card" data-id="${esc(m.id)}">
        <div class="model-head">
          <div><h3>${esc(m.name)}</h3><div class="sub">${esc(m.preset_label || m.preset)} · ${esc(m.quant || "")} · ${esc(m.tokenizer_kind || "byte")}</div></div>
          ${statusBadge(m.status)}
        </div>
        <div class="model-big">${fmtNum(m.virtual_params)}<span>virtual params</span></div>
        <div class="model-stats">
          <div><label>disk</label><b>${fmtBytes(m.disk_bytes)}</b></div>
          <div><label>physical</label><b>${fmtNum(m.physical_params)}</b></div>
          <div><label>steps</label><b>${fmtNum(steps)}</b></div>
          <div><label>tokens</label><b>${fmtNum(tok)}</b></div>
          <div><label>loss</label><b>${loss == null ? "—" : Number(loss).toFixed(4)}</b></div>
          <div><label>depth</label><b>${m.cur_loops || 1}× / ${m.loops_max || 1}×</b></div>
        </div>
        <div class="model-actions">
          <button class="btn" data-action="chat">Chat</button>
          <a class="btn ghost" href="/api/models/${encodeURIComponent(m.id)}/download">Export</a>
          <button class="btn ghost" data-action="train" ${m.status === "training" ? "disabled" : ""}>${steps > 0 ? "Continue" : "Train"}</button>
          <button class="btn danger" data-action="delete">Delete</button>
        </div>
      </article>`;
    }).join("");
    empty.hidden = list.length !== 0;
    if (!list.length && S.models.length && S.filter !== "all") {
      empty.hidden = false;
      empty.querySelector("h3").textContent = "Nothing in this filter";
      empty.querySelector("p").textContent = "Try All, or start another model.";
    }
  }

  $("#modelGrid").addEventListener("click", async (e) => {
    const card = e.target.closest(".model-card");
    if (!card) return;
    const id = card.dataset.id;
    const btn = e.target.closest("[data-action]");
    if (!btn) return;
    const action = btn.dataset.action;
    const meta = S.models.find((m) => m.id === id);
    if (action === "chat") {
      switchTab("chat");
      const sel = $("#chatModel");
      sel.value = id;
      $("#chatPrompt").focus();
    } else if (action === "delete") {
      if (!confirm(`Delete ${meta ? meta.name : id}? This removes the .arkmodel file.`)) return;
      try {
        await api(`/api/models/${encodeURIComponent(id)}`, { method: "DELETE" });
        toast("Model deleted");
        refreshModels();
      } catch (err) { toast(err.message, "error"); }
    } else if (action === "train") {
      const preset = S.presets.find((p) => p.id === (meta && meta.preset)) || S.presets[0] || {};
      const opts = {
        steps: preset.steps || 80, ctx: preset.ctx || 64, loops: preset.loops || 1,
        batch: preset.batch || 1, lr: preset.lr || 0.001,
        stage_steps: preset.stage_steps || 40, curriculum: !!preset.curriculum,
      };
      try {
        setRunModel(id, meta ? meta.name : id, opts.steps);
        await api("/api/train/start", { method: "POST", body: JSON.stringify({ id, ...opts }) });
        toast("Training started", "ok");
        switchTab("train");
      } catch (err) { toast(err.message, "error"); }
    }
  });

  $$("#modelFilters .chip").forEach((b) => b.addEventListener("click", () => {
    S.filter = b.dataset.filter;
    $$("#modelFilters .chip").forEach((x) => x.classList.toggle("active", x === b));
    renderModels();
  }));

  // ---------------------------------------------------------------- chat
  function updateModelSelect() {
    const sel = $("#chatModel");
    const prev = sel.value;
    const usable = S.models.filter((m) => m.status !== "failed");
    sel.innerHTML = usable.length
      ? usable.map((m) => `<option value="${esc(m.id)}">${esc(m.name)} · ${fmtNum(m.virtual_params)} (${esc(m.status)})</option>`).join("")
      : `<option value="">No models yet</option>`;
    if (prev && usable.some((m) => m.id === prev)) sel.value = prev;
    $("#sendBtn").disabled = !usable.length;
  }

  async function sendChat() {
    const id = $("#chatModel").value;
    if (!id) { toast("Create a model first", "error"); return; }
    const prompt = $("#chatPrompt").value;
    const body = {
      id, prompt,
      max_tokens: +$("#chatMax").value,
      temperature: +$("#chatTemp").value,
      top_k: +$("#chatTopK").value,
    };
    const btn = $("#sendBtn");
    btn.disabled = true;
    $("#response").innerHTML = `<div class="response-empty"><span class="typing"><i></i><i></i><i></i></span> streaming through the folded stack…</div>`;
    try {
      const res = await api("/api/chat", { method: "POST", body: JSON.stringify(body) });
      S.lastChat = res;
      renderChat(res);
      $("#xRam").textContent = `${(Number(res.ram_mb) || 0).toFixed(1)} MB`;
    } catch (e) {
      $("#response").innerHTML = `<div class="response-empty">${esc(e.message)}</div>`;
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
    }
  }
  $("#sendBtn").addEventListener("click", sendChat);
  $("#chatPrompt").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); sendChat(); }
  });
  $("#chatTemp").addEventListener("input", () => { $("#chatTempOut").textContent = (+$("#chatTemp").value).toFixed(1); });
  $("#chatTopK").addEventListener("input", () => { $("#chatTopKOut").textContent = $("#chatTopK").value; });
  $$(".examples .chip").forEach((b) => b.addEventListener("click", () => { $("#chatPrompt").value = b.dataset.example; $("#chatPrompt").focus(); }));

  function renderChat(res) {
    const xray = $("#xrayToggle").checked;
    const wrap = document.createElement("div");
    wrap.className = "answer-block";
    const p = document.createElement("div");
    p.className = "answer-prompt";
    p.textContent = "prompt · " + (res.prompt || "");
    const t = document.createElement("div");
    t.className = "answer-text";
    t.textContent = res.text || "(no tokens generated)";
    const stats = document.createElement("div");
    stats.className = "answer-stats";
    stats.innerHTML = `<span><b>${res.tokens.length}</b> tokens</span>
      <span><b>${fmtPct(res.retention)}</b> routes kept</span>
      <span><b>${res.loops}×</b> folded depth</span>
      <span><b>${(Number(res.ram_mb) || 0).toFixed(1)} MB</b> engine RAM</span>`;
    wrap.append(p, t, stats);
    if (xray) {
      const chips = document.createElement("div");
      chips.className = "xray-prompt";
      chips.style.marginTop = "12px";
      (res.prompt_pieces || []).forEach((piece, i) => {
        const tr = (res.trace || [])[i] || { retained: 0, total: 1 };
        const frac = tr.total > 0 ? tr.retained / tr.total : 0;
        const state = frac >= 0.5 ? "kept" : (frac > 0 ? "mixed" : "folded");
        const span = document.createElement("span");
        const visible = piece && piece.trim() ? piece : (piece || "·");
        span.className = "tok " + (piece && piece.trim() ? state : "space");
        span.textContent = visible;
        span.title = `kept ${tr.retained}/${tr.total} layer-groups`;
        chips.appendChild(span);
      });
      wrap.appendChild(chips);
    }
    $("#response").innerHTML = "";
    $("#response").appendChild(wrap);
    renderXray(res);
  }

  function renderXray(res) {
    const box = $("#xrayPrompt");
    box.innerHTML = "";
    const xray = $("#xrayToggle").checked;
    if (!res) { box.innerHTML = `<span class="muted">No prompt yet.</span>`; return; }
    if (!xray) {
      box.innerHTML = `<span class="muted">X-Ray off. Enable it to color prompt tokens by routing decision.</span>`;
      return;
    }
    let kept = 0, folded = 0;
    (res.prompt_pieces || []).forEach((piece, i) => {
      const tr = (res.trace || [])[i] || { retained: 0, total: 1 };
      const frac = tr.total > 0 ? tr.retained / tr.total : 0;
      if (frac > 0) kept++; else folded++;
      const state = frac >= 0.5 ? "kept" : (frac > 0 ? "mixed" : "folded");
      const span = document.createElement("span");
      const visible = piece && piece.trim() ? piece : (piece || "·");
      span.className = "tok " + (piece && piece.trim() ? state : "space");
      span.textContent = visible;
      span.title = `kept ${tr.retained}/${tr.total} layer-groups`;
      box.appendChild(span);
    });
    $("#xRetained").textContent = `${kept} / ${kept + folded}`;
    $("#xFolded").textContent = `${folded}`;
    $("#xLoops").textContent = `${res.loops || 1}×`;
    $("#xrayNote").textContent = `${kept} of ${kept + folded} prompt tokens kept at least one layer-group in the exact KV cache (${fmtPct(res.retention)} of all token-layer routes). The rest were folded into the recurrent state.`;
  }

  $("#xrayToggle").addEventListener("change", () => {
    if (S.lastChat) renderChat(S.lastChat);
    else renderXray(null);
  });

  // ---------------------------------------------------------------- SSE
  function connectSSE() {
    const es = new EventSource("/api/events");
    es.onopen = () => setCore(true);
    es.onerror = () => setCore(false);
    es.onmessage = (e) => {
      let ev;
      try { ev = JSON.parse(e.data); } catch (_) { return; }
      handleEvent(ev);
    };
  }

  function handleEvent(ev) {
    switch (ev.event) {
      case "snapshot":
        if (ev.presets && ev.presets.length) { S.presets = ev.presets; renderPresets(); }
        if (ev.models) { S.models = ev.models; $("#modelCount").textContent = S.models.length; renderModels(); updateModelSelect(); }
        break;
      case "model_created":
        refreshModels();
        break;
      case "step":
        onStep(ev);
        break;
      case "stage":
        appendLog(`unfolded → ${ev.loops}× loops · ctx ${ev.ctx}`, "ok");
        toast(`Space unfolded to ${ev.loops}× loops / ${ev.ctx} tokens`, "ok");
        break;
      case "done":
      case "stopped":
        onFinish(ev);
        break;
      case "run_started":
        if (ev.id) setRunModel(ev.id, (S.models.find((m) => m.id === ev.id) || {}).name || ev.id, S.targetSteps);
        break;
      case "run_finished":
        refreshModels();
        break;
      case "status":
        if (ev.id === S.runModel) {
          $("#liveStatus").textContent = ev.status;
          $("#liveStatus").className = "status-badge " + (ev.status === "paused" ? "paused" : "training");
        }
        break;
      case "model_deleted":
        refreshModels();
        break;
      case "error":
        toast(ev.message || "engine error", "error");
        break;
    }
  }

  function setCore(ok) {
    const pill = $("#corePill");
    pill.classList.toggle("offline", !ok);
    pill.innerHTML = `<i class="dot"></i> ${ok ? "core online" : "reconnecting"}`;
  }

  // ---------------------------------------------------------------- boot
  async function boot() {
    bindAdvanced();
    updateCharCount();
    try {
      S.health = await api("/api/health");
      setCore(!!S.health.core_present);
    } catch (_) { setCore(false); }
    try {
      const [p, m] = await Promise.all([api("/api/presets"), api("/api/models")]);
      S.presets = p.presets || [];
      S.models = m.models || [];
      renderPresets();
      selectPreset(S.selectedPreset);
      $("#modelCount").textContent = S.models.length;
      renderModels();
      updateModelSelect();
    } catch (e) {
      toast("Could not load presets: " + e.message, "error");
    }
    redrawCharts();
    connectSSE();
  }

  function bindAdvanced() {
    $("#customBox").addEventListener("toggle", () => {
      if ($("#customBox").open) toast("Custom mode: FP32 tiny model with your dimensions");
    });
    $("#trainOpts").addEventListener("toggle", () => {});
  }

  boot();
})();
