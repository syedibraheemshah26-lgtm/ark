/* ArkForge dashboard — zero dependencies, offline-first. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const NS = "http://www.w3.org/2000/svg";

  const S = {
    models: [],
    scopes: [],
    categories: [],
    scopeQuery: "",
    scopeCategory: "all",
    newScopeQuery: "",
    newScopeCategory: "all",
    scout: null,
    scoutActive: false,
    selectedId: null,
    selected: null,
    selectedScopes: [],
    scopeDirty: false,
    ws: "train",
    series: { step: [], loss: [], speed: [], ram: [], disk: [], ret: [] },
    lastChat: null,
    chatLog: [],
    chatModelId: null,
    busy: false,
    newTarget: 1_000_000,
    newScopes: ["general_knowledge"],
    newBudget: null,
    newOmni: false,
    scopeOmni: false,
    newFolder: null,
    estimate: null,
    health: null,
    hardware: null,
    version: null,
    movePreview: null,
    lastStep: 0,
    startLoss: null,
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
    if (b >= 1024 ** 4) return (b / 1024 ** 4).toFixed(2) + " TB";
    if (b >= 1024 ** 3) return (b / 1024 ** 3).toFixed(2) + " GB";
    if (b >= 1024 ** 2) return (b / 1024 ** 2).toFixed(1) + " MB";
    if (b >= 1024) return (b / 1024).toFixed(0) + " KB";
    return b + " B";
  }
  function fmtTime(s) {
    s = Number(s) || 0;
    if (s >= 86400) return (s / 86400).toFixed(1) + "d";
    if (s >= 3600) return (s / 3600).toFixed(1) + "h";
    if (s >= 60) return (s / 60).toFixed(1) + "m";
    return s.toFixed(s < 10 ? 1 : 0) + "s";
  }
  function fmtPct(x) { return (100 * (Number(x) || 0)).toFixed(1) + "%"; }
  function clamp(x, lo, hi) { return Math.max(lo, Math.min(hi, x)); }

  function parseSize(v) {
    const s = String(v ?? "").trim().toLowerCase().replace(/,/g, "").replace(/_/g, "");
    const m = s.match(/^([0-9]*\.?[0-9]+)\s*([kmbt]?)$/);
    if (!m) return 500_000_000;
    const mult = { "": 1, k: 1e3, m: 1e6, b: 1e9, t: 1e12 }[m[2]];
    return Math.max(500_000, Math.min(1_000_000_000_000, Math.round(parseFloat(m[1]) * mult)));
  }
  function parseBytes(v) {
    if (v == null || v === "") return null;
    if (typeof v === "number") return Math.max(1, Math.round(v));
    const s = String(v).trim().toLowerCase().replace(/,/g, "");
    const m = s.match(/^([0-9]*\.?[0-9]+)\s*([kmgt]?)(i?b)?$/);
    if (!m) return null;
    const mult = { "": 1, k: 1024, m: 1024 ** 2, g: 1024 ** 3, t: 1024 ** 4 }[m[2]];
    return Math.max(1, Math.round(parseFloat(m[1]) * mult));
  }
  function budgetToSlider(budget, minB, optB) {
    minB = Math.max(1, Number(minB) || 1); optB = Math.max(minB, Number(optB) || minB);
    if (optB <= minB) return 1000;
    const t = Math.log(Math.max(minB, Number(budget) || optB) / minB) / Math.log(optB / minB);
    return Math.round(clamp(t, 0, 1) * 1000);
  }
  function sliderToBudget(v, minB, optB) {
    minB = Math.max(1, Number(minB) || 1); optB = Math.max(minB, Number(optB) || minB);
    return Math.round(minB * Math.pow(optB / minB, clamp(Number(v) / 1000, 0, 1)));
  }
  function sliderToParams(v) {
    const min = Math.log10(1e6), max = Math.log10(1e12);
    return Math.round(10 ** (min + (max - min) * (Number(v) / 1000)));
  }
  function paramsToSlider(n) {
    const min = Math.log10(1e6), max = Math.log10(1e12);
    return Math.round(1000 * ((Math.log10(Math.max(1e6, n)) - min) / (max - min)));
  }

  const HORIZON_MIN = 1_000_000;
  const HORIZON_MAX = 50_000_000_000_000;
  const HORIZON_SAT = 15_000_000_000_000;
  function fmtTokens(n) {
    n = Number(n) || 0;
    if (n >= 1e12) return (n / 1e12).toFixed(2) + "T";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    return String(Math.round(n));
  }
  function logLerp(lo, hi, t) {
    t = clamp(t, 0, 1);
    return Math.round(Math.exp(Math.log(lo) + (Math.log(hi) - Math.log(lo)) * t));
  }
  function frontierTokens(params) {
    const p = Math.max(1, Number(params) || 1);
    let n;
    if (p <= 100_000_000) {
      n = logLerp(500_000_000, 50_000_000_000,
        (Math.log(Math.max(p, 1e6)) - Math.log(1e6)) / (Math.log(1e8) - Math.log(1e6)));
    } else if (p <= 500_000_000) {
      n = logLerp(50_000_000_000, 250_000_000_000,
        (Math.log(p) - Math.log(1e8)) / (Math.log(5e8) - Math.log(1e8)));
    } else if (p <= 10_000_000_000) {
      n = logLerp(250_000_000_000, HORIZON_SAT,
        (Math.log(p) - Math.log(5e8)) / (Math.log(1e10) - Math.log(5e8)));
    } else {
      n = HORIZON_SAT;
    }
    return Math.max(HORIZON_MIN, Math.min(HORIZON_MAX, n));
  }
  function parseTokenBudget(v) {
    const s = String(v ?? "").trim().toLowerCase().replace(/,/g, "").replace(/_/g, "");
    const m = s.match(/^([0-9]*\.?[0-9]+)\s*([kmbt]?)$/);
    if (!m) return 1_000_000_000;
    const mult = { "": 1, k: 1e3, m: 1e6, b: 1e9, t: 1e12 }[m[2]];
    return Math.max(HORIZON_MIN, Math.min(HORIZON_MAX, Math.round(parseFloat(m[1]) * mult)));
  }
  function horizonLabel(tokens) {
    return `Auto-Horizon: ${fmtTokens(tokens)} Tokens${tokens >= HORIZON_SAT ? " (Frontier Match)" : ""}`;
  }
  function updateHorizonUI() {
    const auto = $("#autoHorizon")?.checked !== false;
    const manual = $("#manualHorizonWrap");
    if (manual) manual.hidden = auto;
    if ($("#manualHorizonSlider")) $("#manualHorizonSlider").disabled = auto;
    if ($("#manualHorizonInput")) $("#manualHorizonInput").disabled = auto;
    const params = Number(S.selected?.virtual_params || S.selected?.target_params || 1_000_000);
    if ($("#horizonLive")) $("#horizonLive").textContent = horizonLabel(frontierTokens(params));
    if (!auto && $("#manualHorizonInput") && $("#manualHorizonOut")) {
      const n = parseTokenBudget($("#manualHorizonInput").value);
      $("#manualHorizonOut").textContent = `${fmtTokens(n)} Tokens`;
    }
  }
  function manualSliderToTokens(v) {
    const t = clamp(Number(v) / 1000, 0, 1);
    return Math.round(HORIZON_MIN * Math.pow(HORIZON_MAX / HORIZON_MIN, t));
  }
  function tokensToManualSlider(n) {
    const t = Math.log(Math.max(HORIZON_MIN, n) / HORIZON_MIN) / Math.log(HORIZON_MAX / HORIZON_MIN);
    return Math.round(clamp(t, 0, 1) * 1000);
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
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
    toastTimer = setTimeout(() => { el.className = "toast " + kind; }, 3600);
  }

  function statusClass(st) {
    if (st === "pausing" || st === "stopping") return st;
    if (st === "training") return "training";
    if (st === "paused") return "paused";
    if (st === "failed") return "failed";
    if (st === "completed" || st === "ready") return "completed";
    return "";
  }
  function statusText(st) {
    if (st === "starting") return "waking engine…";
    if (st === "pausing") return "pausing…";
    if (st === "stopping") return "stopping…";
    if (st === "training") return "training";
    return st || "ready";
  }

  // ---------------------------------------------------------------- tabs
  function switchWs(name) {
    S.ws = name;
    $$("#wsTabs button").forEach((b) => b.classList.toggle("active", b.dataset.ws === name));
    $$(".ws-panel").forEach((p) => p.classList.toggle("active", p.id === "ws-" + name));
    if (name === "telemetry") redrawCharts();
  }
  $("#wsTabs").addEventListener("click", (e) => {
    const b = e.target.closest("[data-ws]");
    if (b) switchWs(b.dataset.ws);
  });

  // ---------------------------------------------------------------- sidebar
  function renderSidebar() {
    $("#modelCount").textContent = S.models.length;
    const list = $("#modelList");
    if (!S.models.length) {
      list.innerHTML = `<div class="side-empty">No models yet.<br><span>Create one to get started.</span></div>`;
      return;
    }
    list.innerHTML = S.models.map((m) => {
      const st = m.status || "ready";
      const active = m.id === S.selectedId ? " active" : "";
      const scopes = (m.scopes || []).slice(0, 2).map(scopeLabel).join(" + ") || "general";
      return `
      <div class="model-item${active}" data-id="${esc(m.id)}" role="button" tabindex="0">
        <span class="status-dot ${statusClass(st)}"></span>
        <span>
          <span class="m-name">${esc(m.name)}</span>
          <span class="m-sub">${esc(statusText(st))} · ${esc(scopes)}</span>
        </span>
        <span class="m-badge">${esc(m.target_label || fmtNum(m.virtual_params))}</span>
        <button class="m-menu" type="button" aria-label="Model actions">⋯</button>
        <div class="menu-pop" hidden>
          <button type="button" data-act="rename">Rename</button>
          <a data-act="export" href="/api/models/${encodeURIComponent(m.id)}/download">Export .arkmodel</a>
          <button type="button" data-act="delete" class="danger">Delete</button>
        </div>
      </div>`;
    }).join("");
  }

  function updateSidebarLive() {
    $$("#modelList .model-item").forEach((el) => {
      const m = S.models.find((x) => x.id === el.dataset.id);
      if (!m) return;
      const dot = $(".status-dot", el);
      if (dot) dot.className = "status-dot " + statusClass(m.status);
      const sub = $(".m-sub", el);
      if (sub) sub.textContent = `${statusText(m.status)} · ${fmtNum(m.steps || 0)} steps`;
    });
  }

  $("#modelList").addEventListener("click", async (e) => {
    const menuBtn = e.target.closest(".m-menu");
    if (menuBtn) {
      e.stopPropagation();
      const item = menuBtn.closest(".model-item");
      const pop = $(".menu-pop", item);
      $$(".menu-pop").forEach((p) => { if (p !== pop) p.hidden = true; });
      pop.hidden = !pop.hidden;
      return;
    }
    const act = e.target.closest("[data-act]");
    if (act) {
      e.stopPropagation();
      const item = act.closest(".model-item");
      const id = item.dataset.id;
      const meta = S.models.find((m) => m.id === id);
      if (act.dataset.act === "rename") {
        const name = prompt("Rename model", meta ? meta.name : id);
        if (name && name.trim()) {
          try {
            await api(`/api/models/${encodeURIComponent(id)}/rename`, { method: "POST", body: JSON.stringify({ name: name.trim() }) });
            await refreshModels();
            toast("Model renamed", "ok");
          } catch (err) { toast(err.message, "error"); }
        }
      } else if (act.dataset.act === "delete") {
        if (!confirm(`Delete ${meta ? meta.name : id}? This removes the .arkmodel file.`)) return;
        try {
          await api(`/api/models/${encodeURIComponent(id)}`, { method: "DELETE" });
          if (S.selectedId === id) clearSelection();
          await refreshModels();
          toast("Model deleted");
        } catch (err) { toast(err.message, "error"); }
      }
      $$(".menu-pop").forEach((p) => { p.hidden = true; });
      return;
    }
    const item = e.target.closest(".model-item");
    if (item) selectModel(item.dataset.id);
  });
  $("#modelList").addEventListener("keydown", (e) => {
    const item = e.target.closest(".model-item");
    if (item && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); selectModel(item.dataset.id); }
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".model-item")) $$(".menu-pop").forEach((p) => { p.hidden = true; });
  });

  // ---------------------------------------------------------------- selection
  function clearSelection() {
    S.selectedId = null;
    S.selected = null;
    S.selectedScopes = [];
    S.scopeDirty = false;
    S.lastChat = null;
    renderSidebar();
    renderAll(true);
  }

  async function selectModel(id) {
    if (!id) return;
    S.selectedId = id;
    S.selected = S.models.find((m) => m.id === id) || null;
    if (!S.selected) {
      try { S.selected = await api(`/api/models/${encodeURIComponent(id)}`); } catch (_) { S.selected = null; }
    }
    S.selectedScopes = [...(S.selected?.scopes || [])];
    S.scopeDirty = false;
    S.lastChat = null;
    S.lastStep = Number(S.selected?.steps || 0);
    S.startLoss = S.selected?.start_loss ?? S.selected?.loss ?? null;
    S.series = { step: [], loss: [], speed: [], ram: [], disk: [], ret: [] };
    $("#sidebar").classList.remove("open");
    renderSidebar();
    renderAll(true);
  }

  function renderAll(full) {
    const m = S.selected;
    if (!m) {
      $("#trainEmpty").hidden = false;
      $("#trainWorkspace").hidden = true;
      $("#chatEmpty").hidden = false;
      $("#chatWorkspace").hidden = true;
      $("#telemetryEmpty").hidden = false;
      $("#telemetryWorkspace").hidden = true;
      $("#wsName").textContent = "Choose a model";
      $("#wsSub").textContent = "Create one, or pick a session from the sidebar.";
      $("#wsStatus").textContent = "idle";
      $("#wsStatus").className = "status-badge";
      $("#exportBtn").hidden = true;
      ["sumTarget", "sumDepth", "sumScopes", "sumRam", "sumProgress"].forEach((id) => { $("#" + id).textContent = "—"; });
      return;
    }
    $("#trainEmpty").hidden = true;
    $("#trainWorkspace").hidden = false;
    $("#chatEmpty").hidden = true;
    $("#chatWorkspace").hidden = false;
    $("#telemetryEmpty").hidden = true;
    $("#telemetryWorkspace").hidden = false;
    $("#wsName").textContent = m.name || m.id;
    $("#wsSub").textContent = `${fmtNum(m.virtual_params)} virtual · ${m.quant || "ternary"} · ${m.tokenizer_kind || "byte"} tokenizer`;
    $("#wsStatus").textContent = statusText(m.status);
    $("#wsStatus").className = "status-badge " + statusClass(m.status);
    $("#exportBtn").hidden = false;
    $("#exportBtn").href = `/api/models/${encodeURIComponent(m.id)}/download`;
    renderSummary(m);
    renderTrain(m, full);
    renderStorage(m);
    renderReadiness(m);
    renderChatMeta(m);
    renderTelemetryMeta(m);
  }

  function renderSummary(m) {
    $("#sumTarget").textContent = m.target_label || fmtNum(m.target_params || m.virtual_params);
    $("#sumDepth").textContent = `${m.loops_max || 1}× folded`;
    const scopes = (m.scopes || []).map(scopeLabel);
    $("#sumScopes").textContent = scopes.length ? scopes.join(" + ") : "none";
    const ram = m.last_ram_mb ? `${Number(m.last_ram_mb).toFixed(1)} MB` : (m.ram_estimate_mb ? `~${m.ram_estimate_mb} MB` : "—");
    $("#sumRam").textContent = ram;
    $("#ramPill").textContent = ram === "—" ? "RAM —" : `RAM ${ram}`;
    $("#sumProgress").textContent = `${Math.round(100 * (Number(m.progress) || 0))}%`;
  }

  // ---------------------------------------------------------------- scopes
  const DEFAULT_CATEGORIES = [
    { id: "all", label: "All", icon: "✦" },
    { id: "reasoning", label: "Reasoning", icon: "🧠" },
    { id: "coding", label: "Coding", icon: "💻" },
    { id: "design", label: "Design & 3D", icon: "🎨" },
    { id: "agents", label: "Agents", icon: "🤖" },
    { id: "writing", label: "Writing", icon: "✍️" },
    { id: "science", label: "Science & More", icon: "🔬" },
  ];

  const LEGACY_LABELS = {
    reasoning: "Step-by-Step Chain-of-Thought",
    coding: "Python & Scripting",
    uiux: "UI/UX Design Systems",
    web3d: "3D Web (Three.js & WebGL)",
    agentic: "Agentic Tool-Use & Function Calling",
    general: "General Knowledge & Q&A",
  };
  function scopeById(id) {
    return S.scopes.find((x) => x.id === id) || null;
  }
  function scopeLabel(id) {
    if (LEGACY_LABELS[id]) return LEGACY_LABELS[id];
    const s = scopeById(id);
    return s ? s.label : id;
  }
  function categoryLabel(id) {
    const c = (S.categories.length ? S.categories : DEFAULT_CATEGORIES).find((x) => x.id === id);
    return c ? c.label : "";
  }
  function visibleScopes() {
    return S.scopes.filter((s) => !s.hidden);
  }
  function omniScopeIds() {
    return S.scopes.filter((s) => !s.hidden && !s.custom).map((s) => s.id);
  }
  function scopeMatches(s, query) {
    if (!query) return true;
    const q = query.toLowerCase();
    return [s.label, s.blurb, s.id, ...(s.keywords || [])]
      .join(" ").toLowerCase().includes(q);
  }
  function scopeCards(selected, disabled, query = "", category = "all") {
    const list = visibleScopes().filter((s) => {
      if (category !== "all" && s.category !== category) return false;
      return scopeMatches(s, query);
    });
    if (!list.length) {
      return `<div class="scope-empty">No scopes match that search. Type a new domain above to create one.</div>`;
    }
    return list.map((s) => {
      const on = selected.includes(s.id);
      return `<button class="scope-card ${on ? "selected" : ""}" data-scope="${esc(s.id)}" type="button" ${disabled ? "disabled" : ""} aria-pressed="${on}">
        <span class="s-icon">${esc(s.icon)}</span>
        <span class="s-body"><span class="s-name">${esc(s.label)}</span><span class="s-blurb">${esc(s.blurb)}</span><span class="s-cat">${esc(categoryLabel(s.category) || "Custom")}</span></span>
        <span class="s-check"></span>
      </button>`;
    }).join("");
  }

  function renderCategories(prefix, category) {
    const id = prefix ? `${prefix}ScopeCategories` : "scopeCategories";
    const cats = S.categories.length ? S.categories : DEFAULT_CATEGORIES;
    $("#" + id).innerHTML = cats.map((c) =>
      `<button class="scope-cat ${category === c.id ? "active" : ""}" data-cat="${esc(c.id)}" type="button">${esc(c.icon)} ${esc(c.label)}</button>`
    ).join("");
  }

  function renderActiveScopes(prefix, selected) {
    const id = prefix ? `${prefix}ActiveScopes` : "activeScopes";
    const el = $("#" + id);
    if (!selected.length) {
      el.innerHTML = `<span class="hint">No active scopes yet — pick one below.</span>`;
      return;
    }
    el.innerHTML = selected.map((sid) => {
      const s = scopeById(sid);
      const label = scopeLabel(sid);
      return `<span class="active-scope"><span class="a-icon">${esc(s?.icon || "✨")}</span>${esc(label)}<button type="button" data-remove-scope="${esc(sid)}" aria-label="Remove ${esc(label)}">×</button></span>`;
    }).join("");
  }

  function renderScopeAdd(prefix, selected, query, category) {
    const wrap = $("#" + (prefix ? `${prefix}ScopeAddWrap` : "scopeAddWrap"));
    const btn = $("#" + (prefix ? `${prefix}ScopeAddBtn` : "scopeAddBtn"));
    const exact = visibleScopes().some((s) => s.label.toLowerCase() === query.trim().toLowerCase());
    if (!query.trim() || exact) { wrap.hidden = true; return; }
    wrap.hidden = false;
    btn.textContent = `+ Add Custom Scope: '${query.trim()}'`;
    btn.dataset.customQuery = query.trim();
  }

  function renderScopeLibrary(prefix, selected, disabled) {
    const query = prefix ? S.newScopeQuery : S.scopeQuery;
    const category = prefix ? S.newScopeCategory : S.scopeCategory;
    const searchId = prefix ? `${prefix}ScopeSearch` : "scopeSearch";
    const input = $("#" + searchId);
    if (document.activeElement !== input) input.value = query;
    renderCategories(prefix, category);
    renderActiveScopes(prefix, selected);
    const gridId = prefix ? `${prefix}ScopeGrid` : "scopeGrid";
    $("#" + gridId).innerHTML = scopeCards(selected, disabled, query, category);
    renderScopeAdd(prefix, selected, query, category);
  }

  function renderTrainScopes(m, full) {
    if (!m) return;
    const busy = ["starting", "training", "pausing", "stopping"].includes(m.status);
    if (!S.scopeDirty) S.selectedScopes = [...(m.scopes || [])];
    renderScopeLibrary("", S.selectedScopes, busy);
    const ob = $("#omniBtn");
    if (ob) ob.classList.toggle("active", !!S.scopeOmni);
    $("#scopeHint").textContent = busy ? "Pause training to edit scopes" : "Search, filter, or add a custom domain";
    $("#scopeStatus").textContent = S.scopeDirty ? "Unsaved scope changes" : `Active: ${(m.scopes || []).map(scopeLabel).join(" + ") || "none"}`;
    $("#applyScopesBtn").hidden = !S.scopeDirty || busy;
    $("#trainOnline").checked = !!m.online;
    if (full) {
      $("#customText").value = "";
      $("#fileTags").innerHTML = "";
    }
  }

  function markScopeDirty() {
    const current = [...(S.selected?.scopes || [])].sort().join(",");
    const chosen = [...S.selectedScopes].sort().join(",");
    S.scopeDirty = current !== chosen;
    renderTrainScopes(S.selected, false);
  }

  async function createCustomScope(label, prefix) {
    label = String(label || "").trim();
    if (!label) {
      label = window.prompt("Name the new scope (for example: Rust Embedded or Blender Python):") || "";
      label = label.trim();
    }
    if (!label) return;
    const online = prefix ? !!$("#onlineToggle")?.checked : !!$("#trainOnline")?.checked;
    try {
      const r = await api("/api/scopes/custom", {
        method: "POST",
        body: JSON.stringify({ label, online }),
      });
      const catalog = r.catalog || {};
      S.scopes = catalog.scopes || S.scopes;
      S.categories = catalog.categories || S.categories;
      const sid = r.scope.id;
      if (prefix) {
        if (!S.newScopes.includes(sid)) S.newScopes.push(sid);
        S.newScopeQuery = "";
        S.newScopeCategory = "all";
        renderNewScopes();
      } else {
        if (!S.selectedScopes.includes(sid)) S.selectedScopes.push(sid);
        S.scopeQuery = "";
        S.scopeCategory = "all";
        markScopeDirty();
      }
      if (r.scout && S.selected) S.selected.scout = r.scout;
      if (r.scout && r.scout.active) S.scoutActive = true;
      renderScout(r.scout);
      toast(`Custom scope ready: ${r.scope.label} · Data Scout queued`, "ok");
    } catch (e) {
      toast(e.message, "error");
    }
  }

  $("#scopeGrid").addEventListener("click", (e) => {
    const card = e.target.closest("[data-scope]");
    if (!card || card.disabled) return;
    const id = card.dataset.scope;
    S.scopeOmni = false;
    if (S.selectedScopes.includes(id)) S.selectedScopes = S.selectedScopes.filter((x) => x !== id);
    else S.selectedScopes.push(id);
    markScopeDirty();
  });

  $("#newScopeGrid").addEventListener("click", (e) => {
    const card = e.target.closest("[data-scope]");
    if (!card) return;
    const id = card.dataset.scope;
    S.newOmni = false;
    if (S.newScopes.includes(id)) S.newScopes = S.newScopes.filter((x) => x !== id);
    else S.newScopes.push(id);
    renderNewScopes();
  });

  function bindScopeTools(prefix) {
    const search = $("#" + (prefix ? `${prefix}ScopeSearch` : "scopeSearch"));
    const cats = $("#" + (prefix ? `${prefix}ScopeCategories` : "scopeCategories"));
    const active = $("#" + (prefix ? `${prefix}ActiveScopes` : "activeScopes"));
    const add = $("#" + (prefix ? `${prefix}ScopeAddBtn` : "scopeAddBtn"));
    const newBtn = $("#" + (prefix ? `${prefix}ScopeNewBtn` : "scopeNewBtn"));
    search.addEventListener("input", () => {
      if (prefix) S.newScopeQuery = search.value;
      else S.scopeQuery = search.value;
      if (prefix) renderNewScopes();
      else renderTrainScopes(S.selected, false);
    });
    cats.addEventListener("click", (e) => {
      const b = e.target.closest("[data-cat]");
      if (!b) return;
      if (prefix) S.newScopeCategory = b.dataset.cat;
      else S.scopeCategory = b.dataset.cat;
      if (prefix) renderNewScopes();
      else renderTrainScopes(S.selected, false);
    });
    active.addEventListener("click", (e) => {
      const b = e.target.closest("[data-remove-scope]");
      if (!b) return;
      const id = b.dataset.removeScope;
      if (prefix) {
        S.newScopes = S.newScopes.filter((x) => x !== id);
        renderNewScopes();
      } else {
        S.selectedScopes = S.selectedScopes.filter((x) => x !== id);
        markScopeDirty();
      }
    });
    add.addEventListener("click", () => createCustomScope(add.dataset.customQuery || search.value, prefix));
    newBtn.addEventListener("click", () => createCustomScope(search.value.trim(), prefix));
  }

  bindScopeTools("");
  bindScopeTools("new");

  $("#newOmniBtn").addEventListener("click", () => {
    S.newOmni = true;
    S.newScopes = omniScopeIds();
    S.newScopeQuery = "";
    S.newScopeCategory = "all";
    renderNewScopes();
    toast(`Frontier Omni-Scope armed · ${S.newScopes.length} domains`, "ok");
  });
  $("#newClearScopesBtn").addEventListener("click", () => {
    S.newOmni = false;
    S.newScopes = [];
    renderNewScopes();
  });
  $("#omniBtn").addEventListener("click", () => {
    S.scopeOmni = true;
    S.selectedScopes = omniScopeIds();
    markScopeDirty();
    toast(`Frontier Omni-Scope armed · ${S.selectedScopes.length} domains`, "ok");
  });
  $("#clearScopesBtn").addEventListener("click", () => {
    S.scopeOmni = false;
    S.selectedScopes = [];
    markScopeDirty();
  });

  async function applyScopes() {
    if (!S.selected || !S.scopeDirty) return;
    const body = {
      scopes: S.selectedScopes,
      text: $("#customText").value,
      online: $("#trainOnline").checked,
      omni: !!S.scopeOmni,
    };
    const btn = $("#applyScopesBtn");
    btn.disabled = true;
    try {
      const meta = await api(`/api/models/${encodeURIComponent(S.selected.id)}/scopes`, { method: "POST", body: JSON.stringify(body) });
      S.selected = meta;
      S.selectedScopes = [...(meta.scopes || [])];
      S.scopeDirty = false;
      S.startLoss = meta.loss ?? null;
      await refreshModels();
      renderScout(meta.scout);
      toast("Scopes updated · token stream rebuilt", "ok");
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
    }
  }
  $("#applyScopesBtn").addEventListener("click", applyScopes);

  // ---------------------------------------------------------------- curiosity
  function renderCuriosity(c) {
    if (!c) return;
    S.curiosity = c;
    if ($("#curiosityToggle")) $("#curiosityToggle").checked = !!c.enabled;
    if ($("#curiosityParams") && c.unlock_params) $("#curiosityParams").value = String(c.unlock_params);
    if ($("#curiositySteps") && c.unlock_steps) $("#curiositySteps").value = c.unlock_steps;
    if ($("#curiosityImmediate")) $("#curiosityImmediate").checked = !!c.immediate;
    if ($("#curiosityText")) $("#curiosityText").textContent = c.message || "Curiosity: idle";
    if ($("#curiosityMeta")) {
      $("#curiosityMeta").textContent = `${fmtNum(c.queries || 0)} queries · ${fmtNum(c.verified || 0)} verified · ${fmtBytes(c.buffer_bytes || 0)}`;
    }
    const log = $("#curiosityLog");
    if (log) {
      const rows = (c.log || []).slice(-6).reverse();
      log.innerHTML = rows.map((r) =>
        `<div class="curiosity-row"><b>${esc(r.topic || "topic")}</b>` +
        `<span>${esc(r.query || "")}</span>` +
        `<em>${esc((r.sources || []).join(", ") || "offline")} · ${r.cross_verified ? "cross-verified" : "single source"} · ${fmtBytes(r.chars || 0)}</em></div>`
      ).join("") || `<span class="muted">No research yet. The loop unlocks at the maturity threshold.</span>`;
    }
  }

  async function saveCuriosity(patch) {
    try {
      const c = await api("/api/curiosity", { method: "POST", body: JSON.stringify(patch) });
      renderCuriosity(c);
      toast("Curiosity settings updated", "ok");
    } catch (e) { toast(e.message, "error"); }
  }

  async function refreshCuriosity() {
    try { renderCuriosity(await api("/api/curiosity")); } catch (_) { /* optional */ }
  }

  // ---------------------------------------------------------------- training
  function renderScout(scout) {
    const s = scout || S.scout || {};
    S.scout = s;
    const feed = $("#scoutFeed");
    if (!feed) return;
    feed.classList.toggle("active", !!s.active);
    $("#scoutText").textContent = s.message || "Data Scout: idle";
    const bytes = Number(s.buffer_bytes) || 0;
    const cap = Number(s.buffer_cap) || 20 * 1024 * 1024;
    $("#scoutBuffer").textContent = `${fmtBytes(bytes)} / ${fmtBytes(cap)} rolling`;
  }

  function renderTrain(m, full) {
    $("#sizeVirtual").textContent = fmtNum(m.virtual_params);
    $("#sizeTarget").textContent = m.target_label || fmtNum(m.target_params || m.virtual_params);
    $("#sizePhysical").textContent = fmtNum(m.physical_params);
    $("#sizeDisk").textContent = fmtBytes(m.disk_bytes);
    $("#sizeRam").textContent = m.last_ram_mb ? `${Number(m.last_ram_mb).toFixed(1)} MB` : (m.ram_estimate_mb ? `~${m.ram_estimate_mb} MB` : "—");
    $("#depthLabel").textContent = `${m.loops_max || 1}× folded`;
    $$("#loopLadder span").forEach((s) => s.classList.toggle("active", +s.dataset.k === Number(m.loops_max || 1)));

    const busy = ["starting", "training", "pausing", "stopping"].includes(m.status);
    $("#expandBtn").disabled = busy;
    $("#expandHint").textContent = busy ? "Pause training to expand capacity without losing weights." : `You can expand up to ${m.max_target_label || "—"} without starting over.`;

    renderTrainScopes(m, full);
    renderModelThreads(m);
    renderDisk(m);
    renderScout(m.scout || S.scout);

    if (full) {
      const d = m.train_defaults || {};
      $("#trainMode").value = m.training_mode && m.training_mode !== "custom" ? m.training_mode : "continuous";
      $("#trainCtx").value = d.ctx || m.cur_ctx || 256;
      $("#startLoops").value = d.loops || m.cur_loops || 1;
      $("#targetLoss").value = m.target_loss || 1.8;
      $("#lossTargetWrap").hidden = $("#trainMode").value !== "target_loss";
      $("#sessionHint").textContent = $("#trainMode").selectedOptions[0]?.textContent || "Train smoothly until you pause";
      if (m.auto_horizon !== undefined) $("#autoHorizon").checked = !!m.auto_horizon;
      if (m.target_tokens && !$("#autoHorizon").checked) {
        $("#manualHorizonInput").value = fmtTokens(m.target_tokens);
        $("#manualHorizonSlider").value = tokensToManualSlider(m.target_tokens);
      }
      updateHorizonUI();
    }

    const st = m.status || "ready";
    $("#startBtn").hidden = st !== "ready";
    $("#pauseBtn").hidden = !["starting", "training", "pausing"].includes(st);
    $("#pauseBtn").textContent = st === "pausing" ? "Pausing…" : "Pause";
    $("#resumeBtn").hidden = !["paused", "stopped", "completed", "failed"].includes(st);
    $("#resumeBtn").textContent = st === "completed" ? "Continue training" : "Resume training";
    $("#stopBtn").hidden = !["starting", "training", "paused", "pausing", "stopping"].includes(st);
    $("#startBtn").disabled = S.scopeDirty;
    $("#pauseBtn").disabled = !["starting", "training"].includes(st);
    $("#resumeBtn").disabled = S.scopeDirty;
    $("#stopBtn").disabled = !["starting", "training", "paused"].includes(st);

    updateProgressUI(
      Number(m.progress) || 0,
      Number(m.steps) || 0,
      Number(m.tokens_trained) || 0,
      m.eta_sec,
      m.status
    );
    renderStatusStrip(m);
    renderScopeProgress(m);
  }

  function fidelityLabel(pct, fallback) {
    pct = Number(pct) || 0;
    if (pct >= 96) return "Full Capacity · 0% degradation";
    if (pct >= 78) return "Balanced · light folding";
    if (pct >= 55) return "Moderate Compression";
    return "Ultra-Compact · high compression";
  }

  function renderDisk(m) {
    if (!m) return;
    const optB = Number(m.optimal_disk_bytes || m.disk_bytes || 0);
    const minB = Number(m.min_disk_bytes || Math.max(1, Math.round(optB / Math.max(1, m.capacity_loops || 4096))) || 1);
    const budget = Number(m.disk_budget_bytes || m.disk_bytes || optB);
    const pct = Number(m.fidelity_pct ?? (budget >= optB ? 100 : 35));
    const slider = $("#diskSlider");
    if (slider) slider.value = budgetToSlider(budget, minB, optB);
    $("#diskBudgetLabel").textContent = `${fmtBytes(budget)} · ${m.fidelity_label || fidelityLabel(pct)}`;
    $("#diskSizeLabel").textContent = `now ${fmtBytes(m.disk_bytes)} · ${m.loops_max || 1}× folded · ${fmtNum(m.physical_params || 0)} physical`;
    $("#diskFidelityLabel").textContent = `${pct.toFixed(0)}% ${fidelityLabel(pct)}`;
    $("#diskFidelityBar").style.width = `${clamp(pct, 0, 100)}%`;
    const busy = ["starting", "training", "pausing", "stopping"].includes(m.status);
    $("#applyDiskBtn").disabled = busy;
    $("#diskSlider").disabled = busy;
    $("#diskHint").textContent = busy ? "Pause training before repacking" : "Drag left to squeeze · right to restore full fidelity";
    $("#diskNote").textContent = busy
      ? "Pause or stop training before shrinking or re-expanding the model."
      : "Shrinking folds adjacent physical blocks and keeps per-loop Rank-4 adapters; expanding unrolls them again. Weights stay safe and live RAM stays under 150 MB.";
  }

  function renderStorage(m) {
    if (!m) return;
    $("#storePath").textContent = m.dir || "—";
    $("#storeSize").textContent = m.total_size_label || fmtBytes(m.total_bytes || m.disk_bytes || 0);
    $("#moveModelBtn").disabled = false;
  }

  function renderReadiness(m) {
    if (!m) return;
    const steps = Number(m.steps || 0);
    let r = m.readiness;
    if (r && Number(r.steps) !== steps) r = null;
    if (!r) {
      if (steps < 25) r = { level: "baby", label: "Untrained / Baby Stage", hint: "Expect random characters until ~25+ steps.", progress: steps / 25 };
      else if (steps < 250) r = { level: "early", label: "Early Babble", hint: "Learning spelling and word rhythm.", progress: (steps - 25) / 225 };
      else if (steps < 2000) r = { level: "forming", label: "Forming Patterns", hint: "Learning scope syntax and formatting.", progress: (steps - 250) / 1750 };
      else r = { level: "coherent", label: "Coherent Specialist", hint: "Ready for real prompts in its trained scopes.", progress: 1 };
    }
    const box = $("#chatReadiness");
    if (!box) return;
    box.className = "readiness " + (r.level || "");
    $("#readinessLabel").textContent = r.label || "—";
    $("#readinessSteps").textContent = `${fmtNum(steps)} steps`;
    $("#readinessHint").textContent = r.hint || "";
    $("#readinessBar").style.width = `${clamp(Number(r.progress) || 0, 0, 1) * 100}%`;
    const canWarm = steps < 25 && m.status !== "training" && m.status !== "pausing";
    $("#warmupBtn").hidden = !canWarm;
    $("#warmupBtn").disabled = !canWarm;
  }

  function renderModelThreads(m) {
    const el = $("#modelThreads");
    if (!el) return;
    const h = S.hardware || {};
    const max = Math.max(1, Number(h.cpu_threads) || navigator.hardwareConcurrency || 1);
    el.max = max;
    const fallback = Math.min(2, Math.max(1, Math.floor(max / 2)));
    const current = Math.max(1, Math.min(max, Number(m?.threads) || fallback));
    el.value = current;
    el.disabled = !m;
    $("#modelThreadsOut").textContent = `${current} of ${max}`;
    $("#modelThreadsVal").textContent = m ? `${current} threads` : "—";
  }

  function renderHardware(h) {
    if (!h) return;
    S.hardware = h;
    const safe = $("#safeModeToggle");
    safe.checked = !!h.safe_mode;
    $("#ramPercent").value = h.ram_percent ?? 50;
    $("#ramPercentOut").textContent = `${h.ram_percent ?? 50}%`;
    $("#ramPercent").disabled = !!h.safe_mode;
    $("#ramCacheValue").textContent = `${h.target_cache_mb ?? 0} MB`;
    $("#ramHint").textContent = h.safe_mode
      ? `Safe mode locks the engine near ~150 MB. Free RAM now: ${h.available_free_ram_mb || 0} MB.`
      : `Pinning up to ${h.target_cache_mb || 0} MB of hot tiles from ${h.safe_max_ram_mb || 0} MB safe free RAM.`;
    const wave = $("#waveToggle");
    const waveHz = $("#waveHz");
    if (wave) wave.checked = h.wave_enabled !== false;
    if (waveHz) {
      waveHz.value = h.wave_hz ?? 4;
      waveHz.disabled = h.wave_enabled === false;
      const hz = Number(h.wave_hz) || 4;
      $("#waveHzOut").textContent = h.wave_enabled === false ? "Auto · off" : `Auto · ${hz}/sec`;
      $("#waveValue").textContent = h.wave_enabled === false ? "off" : `Auto · ${hz}/sec`;
    }
    const newSafe = $("#newSafeMode");
    if (newSafe) {
      $("#newRamPercent").value = h.ram_percent ?? 50;
      const newGpu = $("#newGpuToggle");
      newGpu.value = h.gpu_enabled ? "on" : "off";
      newGpu.disabled = !h.gpu_detected;
      $("#newVramPercent").value = h.vram_percent ?? 60;
      $("#newVramPercent").disabled = !h.gpu_enabled;
    }
    const gpu = $("#gpuToggle");
    gpu.disabled = !h.gpu_detected;
    gpu.checked = !!h.gpu_enabled;
    $("#gpuName").textContent = h.gpu_detected
      ? `${h.gpu_name || "GPU"} · ${h.vram_total_mb || 0} MB VRAM · ${h.reason || ""}`
      : (h.reason || "Disabled: No compatible GPU detected");
    $("#vramPercent").value = h.vram_percent ?? 60;
    $("#vramPercentOut").textContent = `${h.vram_percent ?? 60}%`;
    $("#vramPercent").disabled = !h.gpu_enabled;
    $("#vramValue").textContent = h.gpu_enabled ? `${h.vram_budget_mb || 0} MB` : "—";
    $("#hwLiveLabel").textContent = `${h.available_free_ram_mb || 0} MB free`;
  }

  async function saveHardware(patch) {
    try {
      const h = await api("/api/hardware", { method: "POST", body: JSON.stringify(patch) });
      renderHardware(h);
      toast(h.gpu_detected ? "Hardware budget updated" : "Hardware budget updated · CPU-only", "ok");
    } catch (e) { toast(e.message, "error"); }
  }

  function renderStatusStrip(m) {
    const scopes = (m.scopes || []).map(scopeLabel).join(" + ") || "none";
    const ram = m.last_ram_mb ? `${Number(m.last_ram_mb).toFixed(1)} MB` : (m.ram_estimate_mb ? `~${m.ram_estimate_mb} MB` : "—");
    const horizon = m.horizon?.short_label || (m.target_tokens ? fmtTokens(m.target_tokens) : "—");
    $("#statusStrip").innerHTML = `Target: <b>${esc(m.target_label || fmtNum(m.virtual_params))}</b> &nbsp;•&nbsp; Horizon: <b>${esc(horizon)} tokens</b> &nbsp;•&nbsp; Learning: <b>${esc(scopes)}</b> &nbsp;•&nbsp; Depth: <b>${m.loops_max || 1}× folded</b> &nbsp;•&nbsp; Hops: <b>${m.active_hops || 16}</b> &nbsp;•&nbsp; RAM: <b>${esc(ram)}</b>`;
  }

  function renderScopeProgress(m) {
    const steps = m.scope_steps || {};
    const toks = m.scope_tokens || {};
    const ids = Object.keys(steps).filter((id) => steps[id] > 0 || (m.scopes || []).includes(id));
    if (!ids.length) { $("#scopeProgress").innerHTML = ""; return; }
    $("#scopeProgress").innerHTML = ids.map((id) => `
      <div class="scope-stat"><span>${esc(scopeLabel(id))}</span><b>${fmtNum(steps[id] || 0)} steps · ${fmtNum(toks[id] || 0)} tokens</b></div>
    `).join("");
  }

  function updateProgressUI(progress, step, tokens, eta, status) {
    const pct = clamp(Number(progress) || 0, 0, 1);
    $("#progressFill").style.width = (pct * 100).toFixed(1) + "%";
    $("#progressPct").textContent = (pct * 100).toFixed(0) + "%";
    $("#progressLabel").textContent = status === "training" ? "Training in progress" : status === "paused" ? "Paused · weights safe" : status === "completed" ? "Training complete" : "Ready to train";
    $("#stepLabel").textContent = `${fmtNum(step)} steps`;
    $("#tokenLabel").textContent = `${fmtNum(tokens)} tokens`;
    $("#etaLabel").textContent = eta == null || !isFinite(eta) ? "ETA —" : `ETA ${fmtTime(eta)}`;
    $("#sumProgress").textContent = `${Math.round(pct * 100)}%`;
  }

  function computeProgress(ev) {
    const m = S.selected;
    if (!m) return { progress: 0, eta: null };
    const step = Number(ev.step) || 0;
    const target = Number(m.target_steps) || 0;
    if (target > 0) {
      return { progress: clamp(step / target, 0, 1), eta: ev.steps_s > 0 ? Math.max(0, (target - step) / ev.steps_s) : null };
    }
    if (m.training_mode === "target_loss") {
      const goal = Number(m.target_loss || 1.8);
      const start = Number(S.startLoss ?? m.start_loss ?? ev.loss ?? goal);
      let progress = 0;
      if (start > goal) progress = (start - Number(ev.loss || 0)) / (start - goal);
      else progress = Number(ev.loss || 0) <= goal ? 1 : 0;
      if (!isFinite(progress) || progress <= 0) progress = 1 - Math.exp(-step / 2000);
      return { progress: clamp(progress, 0, 1), eta: null };
    }
    return { progress: clamp(1 - Math.exp(-step / 2500), 0, 1), eta: null };
  }

  function optimisticRunning() {
    if (!S.selected) return;
    S.selected.status = "starting";
    S.selected.progress = Number(S.selected.progress) || 0;
    renderTrain(S.selected, false);
    $("#startBtn").hidden = true;
    $("#resumeBtn").hidden = true;
    $("#pauseBtn").hidden = false;
    $("#pauseBtn").disabled = false;
    $("#stopBtn").hidden = false;
    $("#progressLabel").textContent = "Waking engine & running Step 1…";
    $("#progressPct").textContent = "1%";
  }

  function startTraining() {
    if (!S.selected) return;
    if (S.scopeDirty) { toast("Apply or discard scope changes first", "error"); return; }
    optimisticRunning();
    const mode = $("#trainMode").value;
    const auto = $("#autoHorizon").checked;
    const body = {
      id: S.selected.id,
      mode,
      loops: +$("#startLoops").value || 1,
      ctx: +$("#trainCtx").value || 256,
      auto_horizon: auto,
    };
    if (!auto) body.target_tokens = parseTokenBudget($("#manualHorizonInput").value);
    if (mode === "target_loss") body.target_loss = +$("#targetLoss").value || 1.8;
    api("/api/train/start", { method: "POST", body: JSON.stringify(body) })
      .then(() => { toast("Training started", "ok"); refreshModels(); })
      .catch((e) => { toast(e.message, "error"); if (S.selected) { S.selected.status = "ready"; renderTrain(S.selected, false); } refreshModels(false); });
  }

  function resumeTraining() {
    if (!S.selected) return;
    if (S.scopeDirty) { applyScopes().then(() => doResume()); return; }
    doResume();
  }
  function doResume() {
    optimisticRunning();
    const mode = $("#trainMode").value;
    const auto = $("#autoHorizon").checked;
    const body = { id: S.selected.id, mode, loops: +$("#startLoops").value || 1, ctx: +$("#trainCtx").value || 256, auto_horizon: auto };
    if (!auto) body.target_tokens = parseTokenBudget($("#manualHorizonInput").value);
    if (mode === "target_loss") body.target_loss = +$("#targetLoss").value || 1.8;
    api("/api/train/resume", { method: "POST", body: JSON.stringify(body) })
      .then(() => { toast("Training resumed", "ok"); refreshModels(); })
      .catch((e) => { toast(e.message, "error"); if (S.selected) { S.selected.status = "ready"; renderTrain(S.selected, false); } refreshModels(false); });
  }

  $("#startBtn").addEventListener("click", startTraining);
  $("#resumeBtn").addEventListener("click", resumeTraining);
  $("#pauseBtn").addEventListener("click", () => {
    if (!S.selected) return;
    S.selected.status = "paused";
    $("#pauseBtn").textContent = "Pausing…";
    $("#pauseBtn").disabled = true;
    $("#progressLabel").textContent = "Paused · engine stays warm";
    api("/api/train/pause", { method: "POST", body: JSON.stringify({ id: S.selected.id }) })
      .then(() => { toast("Paused instantly · weights safe", "ok"); refreshModels(false); })
      .catch((e) => { toast(e.message, "error"); if (S.selected) { S.selected.status = "training"; renderTrain(S.selected, false); } refreshModels(false); });
  });
  $("#stopBtn").addEventListener("click", () => {
    if (!S.selected) return;
    api("/api/train/stop", { method: "POST", body: JSON.stringify({ id: S.selected.id }) })
      .then(() => { toast("Stopping…"); refreshModels(); })
      .catch((e) => toast(e.message, "error"));
  });
  $("#trainMode").addEventListener("change", () => {
    $("#lossTargetWrap").hidden = $("#trainMode").value !== "target_loss";
    $("#sessionHint").textContent = $("#trainMode").selectedOptions[0]?.textContent || "";
  });
  $("#autoHorizon").addEventListener("change", updateHorizonUI);
  $("#manualHorizonSlider").addEventListener("input", () => {
    const n = manualSliderToTokens($("#manualHorizonSlider").value);
    $("#manualHorizonInput").value = fmtTokens(n);
    $("#manualHorizonOut").textContent = `${fmtTokens(n)} Tokens`;
  });
  $("#manualHorizonInput").addEventListener("change", () => {
    const n = parseTokenBudget($("#manualHorizonInput").value);
    $("#manualHorizonInput").value = fmtTokens(n);
    $("#manualHorizonSlider").value = tokensToManualSlider(n);
    $("#manualHorizonOut").textContent = `${fmtTokens(n)} Tokens`;
  });

  // ---------------------------------------------------------------- expand
  function openExpand() {
    const m = S.selected;
    if (!m) return;
    if (["training", "pausing", "stopping"].includes(m.status)) { toast("Pause training before expanding", "error"); return; }
    $("#expandCurrent").textContent = fmtNum(m.virtual_params);
    $("#expandPhysical").textContent = fmtNum(m.physical_params);
    $("#expandMax").textContent = m.max_target_label || "—";
    $("#expandInput").value = m.target_label || "2B";
    $("#expandSlider").value = paramsToSlider(Math.min(parseSize(m.target_label), m.max_target_params || parseSize(m.target_label)));
    updateExpandPreview();
    $("#expandModal").hidden = false;
  }
  function updateExpandPreview() {
    const m = S.selected;
    if (!m) return;
    const target = parseSize($("#expandInput").value);
    const phys = Number(m.physical_params) || 1;
    const cap = Number(m.capacity_loops) || 64;
    const loops = clamp(Math.round(target / phys), 1, cap);
    const virtual = phys * loops;
    $("#expandLoops").textContent = `${loops}×`;
    const btn = $("#doExpandBtn");
    const current = Number(m.loops_max) || 1;
    if (loops <= current) {
      btn.disabled = true;
      $("#expandNote").textContent = `Choose a target above ${fmtNum(m.virtual_params)} (currently ${current}× folded).`;
    } else {
      btn.disabled = false;
      $("#expandNote").textContent = `New capacity: ${fmtNum(virtual)} virtual parameters · ${loops}× folded. All trained weights are kept.`;
    }
  }
  $("#expandBtn").addEventListener("click", openExpand);
  $("#closeExpand").addEventListener("click", () => { $("#expandModal").hidden = true; });
  $("#expandModal").addEventListener("click", (e) => { if (e.target === $("#expandModal")) $("#expandModal").hidden = true; });
  $("#expandInput").addEventListener("input", () => {
    $("#expandSlider").value = paramsToSlider(parseSize($("#expandInput").value));
    updateExpandPreview();
  });
  $("#expandSlider").addEventListener("input", () => {
    $("#expandInput").value = fmtNum(sliderToParams($("#expandSlider").value));
    updateExpandPreview();
  });
  $("#doExpandBtn").addEventListener("click", async () => {
    if (!S.selected) return;
    const target = parseSize($("#expandInput").value);
    const btn = $("#doExpandBtn");
    btn.disabled = true;
    try {
      const meta = await api(`/api/models/${encodeURIComponent(S.selected.id)}/expand`, { method: "POST", body: JSON.stringify({ target_params: target }) });
      S.selected = meta;
      $("#expandModal").hidden = true;
      await refreshModels();
      renderAll(true);
      toast(`Expanded to ${fmtNum(meta.virtual_params)} virtual · ${meta.loops_max}× folded`, "ok");
    } catch (e) { toast(e.message, "error"); }
    finally { btn.disabled = false; }
  });

  // ---------------------------------------------------------------- new model
  function openNew() {
    $("#newModal").hidden = false;
    $("#modelName").value = "";
    S.newScopes = ["general_knowledge"];
    S.newOmni = false;
    S.newTarget = 1_000_000;
    S.newBudget = null;
    $("#onlineToggle").checked = false;
    $("#newSafeMode").checked = true;
    $("#newCustomText").value = "";
    $("#newFileTags").innerHTML = "";
    $("#newMode").value = "continuous";
    $("#newLossWrap").hidden = true;
    if (S.hardware) renderHardware(S.hardware);
    renderNewScopes();
    setNewTarget(1_000_000);
    loadFolder($("#newFolder").value || null);
  }
  function closeNew() { $("#newModal").hidden = true; }

  function setNewTarget(n) {
    S.newTarget = clamp(parseSize(n), 500_000, 1_000_000_000_000);
    S.newBudget = null;
    if ($("#newDiskSlider")) $("#newDiskSlider").value = 1000;
    $("#sizeInput").value = fmtNum(S.newTarget);
    $("#sizeSlider").value = paramsToSlider(S.newTarget);
    $$("#sizeChips .chip").forEach((b) => b.classList.toggle("active", Number(b.dataset.params) === S.newTarget));
    $("#modelName").placeholder = `${fmtNum(S.newTarget)} model`;
    updatePreview();
  }

  let previewTimer = null;
  function updatePreview() {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(async () => {
      try {
        const est = await api("/api/estimate", { method: "POST", body: JSON.stringify({ target_params: S.newTarget, disk_budget: S.newBudget }) });
        S.estimate = est;
        $("#previewTarget").textContent = est.target_label;
        $("#previewDisk").textContent = fmtBytes(est.disk_bytes);
        $("#previewRam").textContent = `~${est.ram_mb} MB`;
        $("#previewShape").textContent = `d${est.d_model} · ${est.layers}L · ${est.loops}×`;
        $("#previewFidelity").textContent = `${Number(est.fidelity_pct).toFixed(0)}%`;
        $("#previewMax").textContent = est.max_target_label;
        $("#newDiskBudget").textContent = `${fmtBytes(est.disk_budget_bytes)} · ${est.loops}× folded`;
        $("#newFidelityLabel").textContent = `${Number(est.fidelity_pct).toFixed(0)}% ${fidelityLabel(est.fidelity_pct)}`;
        $("#newFidelityBar").style.width = `${clamp(Number(est.fidelity_pct), 0, 100)}%`;
        $("#newDiskSlider").value = budgetToSlider(est.disk_budget_bytes, est.min_disk_bytes, est.optimal_disk_bytes);
      } catch (_) { /* preview is optional */ }
    }, 180);
  }

  function renderNewScopes() {
    renderScopeLibrary("new", S.newScopes, false);
    const b = $("#newOmniBtn");
    if (b) b.classList.toggle("active", !!S.newOmni);
  }

  $("#newModelBtn").addEventListener("click", openNew);
  $("#emptyNewBtn").addEventListener("click", openNew);
  $("#closeModal").addEventListener("click", closeNew);
  $("#newModal").addEventListener("click", (e) => { if (e.target === $("#newModal")) closeNew(); });
  $("#sizeChips").addEventListener("click", (e) => {
    const b = e.target.closest("[data-params]");
    if (b) setNewTarget(Number(b.dataset.params));
  });
  $("#sizeSlider").addEventListener("input", () => setNewTarget(sliderToParams($("#sizeSlider").value)));
  $("#sizeInput").addEventListener("change", () => setNewTarget($("#sizeInput").value));
  $("#newMode").addEventListener("change", () => { $("#newLossWrap").hidden = $("#newMode").value !== "target_loss"; });

  $("#newDiskSlider").addEventListener("input", () => {
    const est = S.estimate;
    if (!est) return;
    S.newBudget = sliderToBudget($("#newDiskSlider").value, est.min_disk_bytes, est.optimal_disk_bytes);
    updatePreview();
  });

  async function loadFolder(path, pick = false) {
    try {
      const r = await api("/api/browse-folder", {
        method: "POST",
        body: JSON.stringify({ path: path || $("#newFolder").value || null, pick }),
      });
      S.newFolder = r.path;
      $("#newFolder").value = r.path;
      $("#folderInfo").textContent = `${fmtBytes(r.free_bytes)} free of ${fmtBytes(r.total_bytes)} on this drive`;
      $("#quickFolders").innerHTML = (r.quick || []).map((p) =>
        `<button type="button" class="quick-folder" data-folder="${esc(p)}">${esc(p)}</button>`
      ).join("");
    } catch (e) {
      $("#folderInfo").textContent = e.message;
    }
  }
  $("#browseFolderBtn").addEventListener("click", () => loadFolder($("#newFolder").value, true));
  $("#newFolder").addEventListener("change", () => loadFolder($("#newFolder").value, false));
  $("#quickFolders").addEventListener("click", (e) => {
    const b = e.target.closest("[data-folder]");
    if (b) loadFolder(b.dataset.folder, false);
  });

  $("#diskSlider").addEventListener("input", () => {
    const m = S.selected;
    if (!m) return;
    const optB = Number(m.optimal_disk_bytes || m.disk_bytes || 1);
    const minB = Number(m.min_disk_bytes || Math.max(1, Math.round(optB / Math.max(1, m.capacity_loops || 4096))));
    const budget = sliderToBudget($("#diskSlider").value, minB, optB);
    const t = clamp(Math.log(budget / minB) / Math.max(1e-9, Math.log(optB / minB)), 0, 1);
    const pct = 35 + 65 * t;
    $("#diskBudgetLabel").textContent = `${fmtBytes(budget)} budget · ${fidelityLabel(pct)}`;
    $("#diskFidelityLabel").textContent = `${pct.toFixed(0)}% ${fidelityLabel(pct)}`;
    $("#diskFidelityBar").style.width = `${pct}%`;
    $("#diskNote").textContent = `Apply to repack ${fmtBytes(m.disk_bytes)} → ${fmtBytes(budget)}. Current virtual capacity ${fmtNum(m.virtual_params)}.`;
  });

  $("#applyDiskBtn").addEventListener("click", async () => {
    const m = S.selected;
    if (!m) return;
    const optB = Number(m.optimal_disk_bytes || m.disk_bytes || 1);
    const minB = Number(m.min_disk_bytes || Math.max(1, Math.round(optB / Math.max(1, m.capacity_loops || 4096))));
    const budget = sliderToBudget($("#diskSlider").value, minB, optB);
    const btn = $("#applyDiskBtn");
    btn.disabled = true;
    btn.textContent = "Repacking…";
    try {
      const r = await api(`/api/models/${encodeURIComponent(m.id)}/repack`, {
        method: "POST", body: JSON.stringify({ disk_budget: budget }),
      });
      S.selected = r.model;
      await refreshModels();
      renderAll(true);
      toast(`Repacked to ${fmtBytes(r.model.disk_bytes)} · ${r.model.loops_max}× folded`, "ok");
    } catch (e) { toast(e.message, "error"); }
    finally { btn.disabled = false; btn.textContent = "Apply disk size"; }
  });

  async function createModel() {
    if (S.busy) return;
    const name = $("#modelName").value.trim() || `${fmtNum(S.newTarget)} model`;
    const scopes = S.newScopes.length ? [...S.newScopes] : ["general_knowledge"];
    const text = $("#newCustomText").value;
    const online = $("#onlineToggle").checked;
    const mode = $("#newMode").value;
    const btn = $("#createBtn");
    const label = $(".btn-label", btn);
    const spin = $(".spinner", btn);
    S.busy = true;
    btn.disabled = true;
    label.textContent = "Building model…";
    spin.hidden = false;
    try {
      const meta = await api("/api/models/create", {
        method: "POST",
        body: JSON.stringify({
          name, target_params: S.newTarget, scopes, text, online,
          omni: !!S.newOmni,
          disk_budget: S.newBudget,
          save_dir: $("#newFolder").value.trim() || null,
          vocab: S.newTarget <= 2_000_000 ? 256 : 2048,
          safe_mode: $("#newSafeMode").checked,
          ram_percent: +$("#newRamPercent").value || 50,
          gpu_enabled: $("#newGpuToggle").value === "on",
          vram_percent: +$("#newVramPercent").value || 60,
          ...(+$("#newThreads").value ? { threads: +$("#newThreads").value } : {}),
          ...(+$("#newHops").value ? { hops: +$("#newHops").value } : {}),
        }),
      });
      await refreshModels();
      await selectModel(meta.id);
      closeNew();
      toast(`Created ${meta.name} · ${fmtBytes(meta.disk_bytes)}`, "ok");
      const defaults = meta.train_defaults || {};
      const body = {
        id: meta.id, mode,
        loops: defaults.loops || 1,
        ctx: defaults.ctx || 256,
        auto_horizon: $("#autoHorizon").checked,
      };
      if (mode === "target_loss") body.target_loss = +$("#newTargetLoss").value || 1.8;
      await api("/api/train/start", { method: "POST", body: JSON.stringify(body) });
      toast("Training started — watch it live", "ok");
      switchWs("train");
      refreshModels();
    } catch (e) {
      toast(e.message, "error");
    } finally {
      S.busy = false;
      btn.disabled = false;
      label.textContent = "Create & Start Training";
      spin.hidden = true;
    }
  }
  $("#createBtn").addEventListener("click", createModel);

  // ---------------------------------------------------------------- dataset upload
  function bindDropzone(zoneId, inputId, browseId, textId, tagsId) {
    const zone = $("#" + zoneId), input = $("#" + inputId);
    $("#" + browseId).addEventListener("click", () => input.click());
    zone.addEventListener("click", (e) => { if (e.target === zone) input.click(); });
    ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("drag"); }));
    const read = (files) => {
      const arr = Array.from(files || []);
      if (!arr.length) return;
      let pending = arr.length;
      const parts = [], tags = [];
      arr.forEach((f) => {
        const r = new FileReader();
        r.onload = () => {
          parts.push(String(r.result || ""));
          tags.push(`<span>${esc(f.name)}</span>`);
          if (--pending === 0) {
            const cur = $("#" + textId).value.trim();
            $("#" + textId).value = (cur ? cur + "\n\n" : "") + parts.join("\n\n");
            $("#" + tagsId).innerHTML = tags.join("");
            toast(`${arr.length} file${arr.length > 1 ? "s" : ""} loaded`, "ok");
          }
        };
        r.onerror = () => { if (--pending === 0) toast("Could not read file", "error"); };
        r.readAsText(f);
      });
    };
    zone.addEventListener("drop", (e) => read(e.dataTransfer.files));
    input.addEventListener("change", () => read(input.files));
  }
  bindDropzone("dropzone", "fileInput", "browseBtn", "customText", "fileTags");
  bindDropzone("newDropzone", "newFileInput", "newBrowseBtn", "newCustomText", "newFileTags");
  $("#loadStarterBtn").addEventListener("click", async () => {
    try {
      const r = await api("/api/dataset/load-starter", { method: "POST", body: "{}" });
      $("#newCustomText").value = r.text || "";
      toast(`Loaded built-in starter dataset · ${fmtNum(r.chars || 0)} chars`, "ok");
    } catch (e) { toast(e.message, "error"); }
  });

  // ---------------------------------------------------------------- chat
  function renderChatMeta(m) {
    $("#sendBtn").disabled = !m;
    if (!m) { S.chatModelId = null; S.chatLog = []; renderFeed(); }
    else if (S.chatModelId !== m.id) {
      S.chatModelId = m.id;
      S.chatLog = [];
      S.lastChat = null;
      renderFeed();
    }
    renderReadiness(m);
  }

  function xrayChips(res) {
    const box = document.createElement("div");
    box.className = "msg-xray";
    box.hidden = !$("#xrayToggle").checked;
    (res.prompt_pieces || []).forEach((piece, i) => {
      const tr = (res.trace || [])[i] || { retained: 0, total: 1 };
      const frac = tr.total > 0 ? tr.retained / tr.total : 0;
      const state = frac >= 0.5 ? "kept" : (frac > 0 ? "mixed" : "folded");
      const span = document.createElement("span");
      span.className = "tok " + (piece && piece.trim() ? state : "space");
      span.textContent = piece && piece.trim() ? piece : (piece || "·");
      span.title = `kept ${tr.retained}/${tr.total} layer-groups`;
      box.appendChild(span);
    });
    return box;
  }

  function renderFeed() {
    const feed = $("#chatFeed");
    if (!feed) return;
    feed.innerHTML = "";
    if (!S.chatLog.length) {
      feed.innerHTML = `<div class="feed-empty"><b>Start a conversation</b><span>Ask a question, say hello, or continue a story. Replies stream through the folded Ark stack.</span></div>`;
      return;
    }
    S.chatLog.forEach((res) => {
      const user = document.createElement("div");
      user.className = "msg user";
      const ub = document.createElement("div");
      ub.className = "bubble user-bubble";
      ub.textContent = res.prompt || "";
      user.appendChild(ub);
      feed.appendChild(user);

      const model = document.createElement("div");
      model.className = "msg model";
      const mb = document.createElement("div");
      mb.className = "bubble model-bubble";
      const txt = document.createElement("div");
      txt.className = "bubble-text";
      txt.textContent = res.text || "(no tokens generated)";
      mb.appendChild(txt);

      const meta = document.createElement("div");
      meta.className = "bubble-meta";
      meta.innerHTML = `<span><b>${(res.tokens || []).length}</b> tokens</span>
        <span><b>${fmtPct(res.retention)}</b> kept</span>
        <span><b>${res.loops || 1}×</b> depth</span>
        <span><b>${(Number(res.ram_mb) || 0).toFixed(1)} MB</b> RAM</span>`;
      if (res.grounded) {
        const g = document.createElement("span");
        g.className = "grounded-badge";
        g.textContent = "grounded memory";
        meta.appendChild(g);
      }
      mb.appendChild(meta);

      const chips = xrayChips(res);
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "xray-message-btn";
      toggle.textContent = "Ark X-Ray";
      toggle.addEventListener("click", () => { chips.hidden = !chips.hidden; });
      mb.append(toggle, chips);

      model.appendChild(mb);
      feed.appendChild(model);
    });
    feed.scrollTop = feed.scrollHeight;
    const last = S.chatLog[S.chatLog.length - 1];
    if (last) renderXray(last);
  }

  function renderChat(res) {
    if (!res) return;
    const last = S.chatLog[S.chatLog.length - 1];
    if (last !== res) S.chatLog.push(res);
    renderFeed();
  }

  function renderXray(res) {
    const box = $("#xrayPrompt");
    box.innerHTML = "";
    if (!res) { box.innerHTML = `<span class="muted">No prompt yet.</span>`; return; }
    if (!$("#xrayToggle").checked) {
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
      span.className = "tok " + (piece && piece.trim() ? state : "space");
      span.textContent = piece && piece.trim() ? piece : (piece || "·");
      span.title = `kept ${tr.retained}/${tr.total} layer-groups`;
      box.appendChild(span);
    });
    $("#xRetained").textContent = `${kept} / ${kept + folded}`;
    $("#xFolded").textContent = `${folded}`;
    $("#xLoops").textContent = `${res.loops || 1}×`;
    $("#xHops").textContent = `${res.active_hops || 1}`;
    $("#xRam").textContent = `${(Number(res.ram_mb) || 0).toFixed(1)} MB`;
    $("#xrayNote").textContent = `${kept} of ${kept + folded} prompt tokens kept at least one layer-group in the exact KV cache (${fmtPct(res.retention)} of all token-layer routes). The rest were folded into the recurrent state.`;
  }

  async function sendChat() {
    if (!S.selected) { toast("Pick a model first", "error"); return; }
    const prompt = $("#chatPrompt").value.trim();
    if (!prompt) { toast("Write a message first", "error"); return; }
    const btn = $("#sendBtn");
    btn.disabled = true;
    const feed = $("#chatFeed");
    if (feed && !S.chatLog.length) feed.innerHTML = "";
    const typing = document.createElement("div");
    typing.className = "msg model typing-msg";
    typing.innerHTML = `<div class="bubble model-bubble"><span class="typing">generating through the folded stack…</span></div>`;
    feed.appendChild(typing);
    feed.scrollTop = feed.scrollHeight;
    try {
      const res = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({
          id: S.selected.id, prompt,
          max_tokens: +$("#chatMax").value,
          temperature: +$("#chatTemp").value,
          top_k: +$("#chatTopK").value,
          context_window: +$("#chatCtx").value || 4096,
        }),
      });
      S.lastChat = res;
      S.chatLog.push(res);
      renderFeed();
      $("#chatPrompt").value = "";
      if (res.paused_for_chat) {
        toast(res.resumed ? "Training paused for chat · auto-resumed" : "Training paused for chat", res.resumed ? "ok" : "error");
      }
      if (res.readiness) { S.selected.readiness = res.readiness; renderReadiness(S.selected); }
    } catch (e) {
      typing.remove();
      const err = document.createElement("div");
      err.className = "msg model";
      err.innerHTML = `<div class="bubble model-bubble error-bubble">${esc(e.message)}</div>`;
      feed.appendChild(err);
      feed.scrollTop = feed.scrollHeight;
      toast(e.message, "error");
    } finally { btn.disabled = false; }
  }
  $("#sendBtn").addEventListener("click", sendChat);
  $("#chatPrompt").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
  });
  $("#chatTemp").addEventListener("input", () => { $("#chatTempOut").textContent = (+$("#chatTemp").value).toFixed(1); });
  $("#chatTopK").addEventListener("input", () => { $("#chatTopKOut").textContent = $("#chatTopK").value; });
  $$(".examples .chip").forEach((b) => b.addEventListener("click", () => { $("#chatPrompt").value = b.dataset.example; $("#chatPrompt").focus(); }));
  $("#xrayToggle").addEventListener("change", () => { renderFeed(); if (S.lastChat) renderXray(S.lastChat); else renderXray(null); });

  async function quickWarmup() {
    if (!S.selected) return;
    const btn = $("#warmupBtn");
    btn.disabled = true;
    try {
      await api("/api/train/warmup", { method: "POST", body: JSON.stringify({ id: S.selected.id }) });
      toast("25 warmup steps started — chat again when it finishes", "ok");
      await refreshModels(false);
    } catch (e) { toast(e.message, "error"); }
    finally { btn.disabled = false; }
  }
  $("#warmupBtn").addEventListener("click", quickWarmup);

  // ---------------------------------------------------------------- hardware
  $("#modelThreads").addEventListener("input", () => {
    const v = +$("#modelThreads").value;
    $("#modelThreadsOut").textContent = `${v} of ${$("#modelThreads").max}`;
    $("#modelThreadsVal").textContent = `${v} threads`;
  });
  $("#modelThreads").addEventListener("change", async () => {
    if (!S.selected) return;
    try {
      const r = await api("/api/threads", {
        method: "POST",
        body: JSON.stringify({ id: S.selected.id, threads: +$("#modelThreads").value }),
      });
      S.selected.threads = r.threads;
      $("#modelThreadsVal").textContent = `${r.threads} threads`;
      toast(`Compute threads set to ${r.threads}`, "ok");
    } catch (e) { toast(e.message, "error"); }
  });
  $("#safeModeToggle").addEventListener("change", () => {
    saveHardware({ safe_mode: $("#safeModeToggle").checked });
  });
  $("#ramPercent").addEventListener("input", () => {
    $("#ramPercentOut").textContent = `${$("#ramPercent").value}%`;
  });
  $("#ramPercent").addEventListener("change", () => {
    saveHardware({ safe_mode: false, ram_percent: +$("#ramPercent").value });
  });
  $("#waveToggle").addEventListener("change", () => {
    saveHardware({ wave_enabled: $("#waveToggle").checked });
  });
  $("#waveHz").addEventListener("input", () => {
    const hz = +$("#waveHz").value;
    $("#waveHzOut").textContent = `${hz} Hz / ${Math.round(1000 / hz)}ms`;
  });
  $("#waveHz").addEventListener("change", () => {
    saveHardware({ wave_enabled: true, wave_hz: +$("#waveHz").value });
  });
  $("#gpuToggle").addEventListener("change", () => {
    saveHardware({ gpu_enabled: $("#gpuToggle").checked });
  });
  $("#curiosityToggle").addEventListener("change", () => {
    saveCuriosity({ enabled: $("#curiosityToggle").checked });
  });
  $("#curiosityParams").addEventListener("change", () => {
    saveCuriosity({ unlock_params: +$("#curiosityParams").value });
  });
  $("#curiositySteps").addEventListener("change", () => {
    saveCuriosity({ unlock_steps: +$("#curiositySteps").value });
  });
  $("#curiosityImmediate").addEventListener("change", () => {
    saveCuriosity({ immediate: $("#curiosityImmediate").checked });
  });
  $("#vramPercent").addEventListener("input", () => {
    $("#vramPercentOut").textContent = `${$("#vramPercent").value}%`;
  });
  $("#vramPercent").addEventListener("change", () => {
    saveHardware({ gpu_enabled: true, vram_percent: +$("#vramPercent").value });
  });

  // ---------------------------------------------------------------- move model
  function openMove() {
    if (!S.selected) { toast("Pick a model first", "error"); return; }
    $("#moveDestination").value = `${S.selected.dir || ""}-moved`;
    S.movePreview = null;
    $("#movePreview").hidden = true;
    $("#doMoveBtn").disabled = true;
    $("#moveModal").hidden = false;
  }
  function closeMove() { $("#moveModal").hidden = true; }

  async function previewMove() {
    if (!S.selected) return;
    const dest = $("#moveDestination").value.trim();
    if (!dest) { toast("Enter a destination folder", "error"); return; }
    const btn = $("#previewMoveBtn");
    btn.disabled = true;
    try {
      const p = await api(`/api/models/${encodeURIComponent(S.selected.id)}/move/preview`, {
        method: "POST", body: JSON.stringify({ destination: dest }),
      });
      S.movePreview = p;
      $("#movePreview").hidden = false;
      $("#moveName").textContent = p.name || S.selected.name;
      $("#moveSize").textContent = p.size_label;
      $("#moveFree").textContent = p.free_label;
      $("#moveTarget").textContent = p.destination;
      $("#moveMessage").textContent = p.message;
      $("#doMoveBtn").disabled = !p.ok;
    } catch (e) { toast(e.message, "error"); }
    finally { btn.disabled = false; }
  }

  async function doMove() {
    if (!S.selected || !S.movePreview) return;
    const btn = $("#doMoveBtn");
    btn.disabled = true;
    btn.textContent = "Moving & verifying…";
    try {
      const r = await api(`/api/models/${encodeURIComponent(S.selected.id)}/move`, {
        method: "POST", body: JSON.stringify({ destination: $("#moveDestination").value.trim() }),
      });
      closeMove();
      await refreshModels();
      await selectModel(S.selected.id);
      toast(`Moved to ${r.moved_to}${r.resumed ? " · training resumed" : ""}`, "ok");
    } catch (e) { toast(e.message, "error"); btn.disabled = false; }
    finally { btn.textContent = "Move model safely"; }
  }
  $("#moveModelBtn").addEventListener("click", openMove);
  $("#closeMove").addEventListener("click", closeMove);
  $("#moveModal").addEventListener("click", (e) => { if (e.target === $("#moveModal")) closeMove(); });
  $("#previewMoveBtn").addEventListener("click", previewMove);
  $("#doMoveBtn").addEventListener("click", doMove);

  // ---------------------------------------------------------------- telemetry
  function renderTelemetryMeta(m) {
    if (m.loss != null) $("#mLoss").textContent = Number(m.loss).toFixed(4);
    if (m.last_ram_mb) $("#mRam").textContent = `${Number(m.last_ram_mb).toFixed(1)} MB`;
    if (m.cur_loops) $$("#telemetryLadder span").forEach((s) => s.classList.toggle("active", +s.dataset.k === Number(m.cur_loops)));
  }

  function appendLog(text, cls = "") {
    const log = $("#runLog");
    if (!log) return;
    if (log.querySelector(".log-empty")) log.innerHTML = "";
    const div = document.createElement("div");
    div.className = cls;
    div.textContent = text;
    log.appendChild(div);
    while (log.children.length > 40) log.removeChild(log.firstChild);
    log.scrollTop = log.scrollHeight;
  }

  function drawChart(canvasId, series) {
    const cv = $(canvasId);
    if (!cv || !cv.getContext) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const pad = { l: 36, r: 8, t: 10, b: 18 };
    ctx.clearRect(0, 0, W, H);
    const dataAll = series.flatMap((s) => s.data).filter((v) => Number.isFinite(v));
    if (!dataAll.length) return;
    let min = Math.min(...dataAll), max = Math.max(...dataAll);
    if (max - min < 1e-9) { min -= 0.5; max += 0.5; }
    const span = max - min;
    min -= span * 0.08; max += span * 0.08;
    const n = Math.max(...series.map((s) => s.data.length), 2);
    const X = (i) => pad.l + (W - pad.l - pad.r) * (i / (n - 1));
    const Y = (v) => pad.t + (H - pad.t - pad.b) * (1 - (v - min) / (max - min));

    ctx.strokeStyle = "#223047";
    ctx.fillStyle = "#64748b";
    ctx.font = "10px ui-monospace, monospace";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const yy = pad.t + (H - pad.t - pad.b) * (g / 4);
      ctx.beginPath();
      ctx.moveTo(pad.l, yy);
      ctx.lineTo(W - pad.r, yy);
      ctx.stroke();
      const val = max - (max - min) * (g / 4);
      ctx.fillText(Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(2), 2, yy + 3);
    }

    const colors = ["#38e8ff", "#8b5cf6", "#3ddc97", "#ff9f43"];
    series.forEach((s, si) => {
      if (s.data.length < 2) return;
      const color = s.color || colors[si % colors.length];
      ctx.beginPath();
      s.data.forEach((v, i) => {
        const px = X(i), py = Y(v);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash(s.dash || []);
      ctx.stroke();
      ctx.setLineDash([]);
      if (s.areaId && series.indexOf(s) === 0) {
        ctx.lineTo(X(s.data.length - 1), H - pad.b);
        ctx.lineTo(X(0), H - pad.b);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, pad.t, 0, H - pad.b);
        grad.addColorStop(0, "rgba(56,232,255,.28)");
        grad.addColorStop(1, "rgba(56,232,255,0)");
        ctx.fillStyle = grad;
        ctx.fill();
      }
      const last = s.data[s.data.length - 1];
      ctx.beginPath();
      ctx.arc(X(s.data.length - 1), Y(last), 3, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    });
  }

  function redrawCharts() {
    drawChart("#lossChart", [{ data: S.series.loss, areaId: "loss", color: "#38e8ff" }]);
    drawChart("#speedChart", [{ data: S.series.speed, color: "#8b5cf6" }]);
    drawChart("#ramChart", [
      { data: S.series.ram, color: "#3ddc97" },
      { data: S.series.disk, color: "#ff9f43", dash: [5, 4] },
    ]);
  }

  // ---------------------------------------------------------------- SSE
  function onStep(ev) {
    if (!S.selected || ev.id !== S.selected.id) return;
    const m = S.selected;
    S.series.step.push(ev.step || 0);
    S.series.loss.push(Number(ev.loss) || 0);
    S.series.speed.push(Number(ev.tok_s) || 0);
    S.series.ram.push(Number(ev.ram_mb) || 0);
    S.series.disk.push(Number(ev.disk_mb_s) || 0);
    S.series.ret.push(Number(ev.retention) || 0);
    for (const k of Object.keys(S.series)) if (S.series[k].length > 260) S.series[k].shift();

    if (S.startLoss == null) S.startLoss = Number(ev.loss) || null;
    const step = Number(ev.step) || 0;
    const tokens = Number(ev.tokens) || Number(m.tokens_trained) || 0;
    const prevTokens = Number(m.tokens_trained) || 0;
    const delta = Math.max(0, tokens - prevTokens);
    m.steps = step;
    m.tokens_trained = tokens;
    m.loss = ev.loss;
    m.ppl = ev.ppl;
    m.cur_loops = ev.loops || 1;
    m.cur_ctx = ev.ctx;
    m.last_ram_mb = Number(ev.ram_mb) || 0;
    m.active_hops = ev.hops || m.active_hops;
    m.threads = ev.threads || m.threads;
    m.active_tile = ev.tile ?? m.active_tile;
    m.hot_pct = ev.hot_pct ?? m.hot_pct;
    for (const k of ["wave_jolts", "wave_tiles", "ef_flips", "wave_hz",
      "wave_forward_pulses", "wave_backward_pulses", "wave_bins",
      "wave_importance", "wave_bin_spread", "ff_subchunks", "ff_skipped", "ff_tokens"]) {
      if (ev[k] != null) m[k] = ev[k];
    }
    if (ev.scout) { m.scout = ev.scout; S.scout = ev.scout; }
    m.status = "training";
    const scopeSteps = m.scope_steps || (m.scope_steps = {});
    const scopeTokens = m.scope_tokens || (m.scope_tokens = {});
    for (const sid of (m.scopes || [])) {
      scopeSteps[sid] = (Number(scopeSteps[sid]) || 0) + 1;
      scopeTokens[sid] = (Number(scopeTokens[sid]) || 0) + delta;
    }
    const prog = computeProgress(ev);
    m.progress = prog.progress;
    m.eta_sec = prog.eta;
    S.pendingStep = ev;
    if (!S.stepRaf) S.stepRaf = requestAnimationFrame(paintStep);
  }

  // Low-end devices get a single 4 FPS paint no matter how fast SSE ticks.
  function paintStep(ts) {
    const now = Number(ts) || performance.now();
    if (now - (S.lastStepPaint || 0) < 250) {
      S.stepRaf = requestAnimationFrame(paintStep);
      return;
    }
    S.stepRaf = 0;
    S.lastStepPaint = now;
    const ev = S.pendingStep;
    S.pendingStep = null;
    if (!ev || !S.selected) return;
    const m = S.selected;
    const step = Number(ev.step) || 0;
    const tokens = Number(ev.tokens) || Number(m.tokens_trained) || 0;
    const prog = { progress: Number(m.progress) || 0, eta: m.eta_sec };

    updateProgressUI(prog.progress, step, tokens, prog.eta, "training");
    renderStatusStrip(m);
    renderScout(m.scout || ev.scout || S.scout);
    renderScopeProgress(m);
    renderSummary(m);
    renderReadiness(m);
    updateSidebarLive();
    if (ev.curiosity) renderCuriosity(ev.curiosity);

    $("#mLoss").textContent = (Number(ev.loss) || 0).toFixed(4);
    $("#mPpl").textContent = `perplexity ${(Number(ev.ppl) || 0).toFixed(1)}`;
    $("#mTok").textContent = `${(Number(ev.tok_s) || 0).toFixed(0)} tok/s`;
    $("#mSteps").textContent = `${(Number(ev.steps_s) || 0).toFixed(2)} steps/s`;
    $("#mRam").textContent = `${(Number(ev.ram_mb) || 0).toFixed(1)} MB`;
    $("#mDisk").textContent = `${(Number(ev.disk_mb_s) || 0).toFixed(0)} MB/s disk`;
    $("#mCpu").textContent = `cpu ${Math.round(Number(ev.cpu_pct) || 0)}%`;
    $("#mRet").textContent = fmtPct(ev.retention);
    $("#mLambda").textContent = `λ budget ${(Number(ev.lambda) || 0).toFixed(3)}`;
    $("#mWave").textContent = `${Number(ev.wave_tiles) || 0} tiles · ${Number(ev.wave_bins) || 8} bins`;
    $("#mFlips").textContent = `${fmtNum(Number(ev.ef_flips) || 0)} flips · ${Number(ev.wave_jolts) || 0} jolts · f/b ${Number(ev.wave_forward_pulses) || 0}/${Number(ev.wave_backward_pulses) || 0} · ff ${Number(ev.ff_skipped) || 0}/${Number(ev.ff_subchunks) || 0}`;
    $("#lossLast").textContent = `loss ${(Number(ev.loss) || 0).toFixed(4)}`;
    $("#speedLast").textContent = `${(Number(ev.tok_s) || 0).toFixed(0)} tok/s`;
    $("#ramLast").textContent = `${(Number(ev.ram_mb) || 0).toFixed(1)} MB`;
    $("#ramPill").textContent = `RAM ${(Number(ev.ram_mb) || 0).toFixed(1)} MB`;

    const g = $("#retGauge");
    const frac = clamp(Number(ev.retention) || 0, 0, 1);
    const circumference = 2 * Math.PI * 48;
    g.style.strokeDasharray = `${(circumference * frac).toFixed(1)} ${circumference.toFixed(1)}`;
    $("#gaugeVal").textContent = fmtPct(ev.retention);
    const ratio = frac > 0.0001 ? (1 - frac) / frac : 99;
    $("#compression").textContent = `1 : ${ratio.toFixed(ratio > 10 ? 0 : 1)}`;
    $("#ctxVal").textContent = `${ev.ctx || 0} tok`;
    $("#hopsVal").textContent = `${ev.hops || m.active_hops || 1} active`;
    $("#tileVal").textContent = `tile ${ev.tile ?? "—"} · ${ev.trainer === "rls_local" ? "RLS" : "local"}`;
    $("#threadsVal").textContent = `${ev.threads || m.threads || 1} threads`;
    $$("#telemetryLadder span").forEach((s) => s.classList.toggle("active", +s.dataset.k === Number(ev.loops || 1)));

    appendLog(`step ${ev.step} · loss ${(Number(ev.loss) || 0).toFixed(4)} · ${(Number(ev.tok_s) || 0).toFixed(0)} tok/s · ${(Number(ev.ram_mb) || 0).toFixed(1)} MB · keep ${fmtPct(ev.retention)}`);
    if (S.ws === "telemetry") redrawCharts();
    if (step % 10 === 0) refreshModels(false);
  }

  function onRunEvent(ev) {
    const ok = ev.event === "done";
    const paused = ev.event === "paused";
    if (S.selected && ev.id === S.selected.id) {
      S.selected.status = paused ? "paused" : (ok ? "completed" : "stopped");
      $("#wsStatus").textContent = statusText(S.selected.status);
      $("#wsStatus").className = "status-badge " + statusClass(S.selected.status);
      appendLog(ok ? `done · ${fmtNum(ev.steps)} steps · ${fmtTime(ev.elapsed)}` : paused ? `paused at step ${fmtNum(ev.steps)}` : `stopped at step ${fmtNum(ev.steps)}`, ok ? "ok" : "warn");
      renderTrain(S.selected, false);
    }
    toast(ok ? `Training finished in ${fmtTime(ev.elapsed)}` : paused ? "Training paused" : "Training stopped", ok ? "ok" : "");
    refreshModels();
  }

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
        if (ev.categories) S.categories = ev.categories;
        if (ev.scopes) { S.scopes = ev.scopes; renderNewScopes(); }
        if (ev.scout) renderScout(ev.scout);
        if (ev.models) {
          S.models = ev.models;
          if (S.selectedId) S.selected = S.models.find((m) => m.id === S.selectedId) || S.selected;
          renderSidebar();
          renderAll(false);
        }
        break;
      case "step": onStep(ev); break;
      case "stage":
        appendLog(`unfolded → ${ev.loops}× loops · ctx ${ev.ctx}`, "ok");
        toast(`Space unfolded to ${ev.loops}× loops`, "ok");
        break;
      case "paused":
      case "done":
      case "stopped": onRunEvent(ev); break;
      case "run_started":
        if (S.selected && ev.id === S.selected.id) { S.selected.status = "training"; renderAll(false); }
        refreshModels(false);
        break;
      case "resumed":
        if (S.selected && ev.id === S.selected.id) { S.selected.status = "training"; renderTrain(S.selected, false); }
        refreshModels(false);
        break;
      case "status":
        if (S.selected && ev.id === S.selected.id && ev.status) {
          S.selected.status = ev.status;
          renderTrain(S.selected, false);
        }
        refreshModels(false);
        break;
      case "run_finished":
        refreshModels();
        break;
      case "scopes_updated":
        if (ev.scopes) S.scopes = ev.scopes;
        if (ev.categories) S.categories = ev.categories;
        if (ev.scout) renderScout(ev.scout);
        renderNewScopes();
        if (S.selected) renderTrainScopes(S.selected, false);
        break;
      case "model_created":
      case "model_updated":
      case "model_deleted":
        refreshModels();
        break;
      case "status":
        if (S.selected && ev.id === S.selected.id) {
          S.selected.status = ev.status;
          $("#wsStatus").textContent = statusText(ev.status);
          $("#wsStatus").className = "status-badge " + statusClass(ev.status);
          renderTrain(S.selected, false);
        }
        break;
      case "hardware":
        if (ev.hardware) renderHardware(ev.hardware);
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

  function renderVersion(v) {
    S.version = v || null;
    const pill = $("#versionPill");
    const btn = $("#updateBtn");
    if (!v) {
      pill.textContent = "v— • unknown";
      btn.textContent = "Check / Pull Latest Update";
      return;
    }
    pill.textContent = v.badge || `v${v.version || "?"} • ${v.short_commit || "unknown"}`;
    pill.classList.toggle("has-update", !!v.update_available);
    pill.title = v.update_available
      ? `${v.behind} new commit${v.behind === 1 ? "" : "s"} on origin/main`
      : (v.error ? v.error : "ArkForge is up to date");
    btn.textContent = v.update_available ? "Update Now" : "Check / Pull Latest Update";
    btn.title = v.error ? v.error : (v.can_update ? "Pull latest and rebuild" : "");
  }

  async function loadVersion(force = false) {
    try {
      const v = await api(`/api/version${force ? "?refresh=1" : ""}`);
      renderVersion(v);
      return v;
    } catch (e) {
      renderVersion(null);
      return null;
    }
  }

  async function updateArkforge() {
    const btn = $("#updateBtn");
    let v = S.version;
    if (!v || !v.update_available) {
      btn.disabled = true;
      btn.textContent = "Checking…";
      v = await loadVersion(true);
      btn.disabled = false;
      if (!v) { toast("Could not check for updates", "error"); return; }
      if (!v.update_available) {
        toast(v.error ? `Up to date check: ${v.error}` : "ArkForge is already up to date", "ok");
        return;
      }
    }
    if (!confirm(`Update ArkForge to ${v.short_remote_commit || "latest"}? The core will rebuild and the server will restart.`)) return;
    btn.disabled = true;
    btn.textContent = "Updating…";
    try {
      const r = await api("/api/update", { method: "POST", body: JSON.stringify({ restart: true }) });
      toast(r.updated ? "Updated · rebuilding complete · restarting…" : "Already up to date", "ok");
      if (r.restarting) setTimeout(() => location.reload(), 3000);
      else { renderVersion(r.version); btn.disabled = false; }
    } catch (e) {
      toast(e.message, "error");
      btn.disabled = false;
      btn.textContent = "Update Now";
      setTimeout(() => loadVersion(true), 1200);
    }
  }
  $("#updateBtn").addEventListener("click", updateArkforge);

  // ---------------------------------------------------------------- models refresh
  async function refreshModels(full = true) {
    try {
      const data = await api("/api/models");
      S.models = data.models || [];
      if (S.selectedId) {
        const m = S.models.find((x) => x.id === S.selectedId);
        if (m) {
          S.selected = m;
          if (!S.scopeDirty) S.selectedScopes = [...(m.scopes || [])];
        }
      }
      renderSidebar();
      renderAll(full);
    } catch (_) { /* keep the current view */ }
  }

  // ---------------------------------------------------------------- boot
  async function refreshScout() {
    try {
      const r = await api("/api/scout");
      const sc = r.scout;
      if (sc && sc.active) {
        S.scoutActive = true;
        if (S.selected) S.selected.scout = sc;
        renderScout(sc);
      } else if (sc && S.scoutActive) {
        S.scoutActive = false;
        if (S.selected) S.selected.scout = sc;
        renderScout(sc);
      } else if (sc && (!S.selected || !S.selected.scout)) {
        renderScout(sc);
      }
    } catch (_) { /* scout is optional */ }
  }

  async function boot() {
    $("#menuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
    try {
      S.health = await api("/api/health");
      setCore(!!S.health.core_present);
    } catch (_) { setCore(false); }
    try { renderHardware(await api("/api/hardware")); } catch (_) { /* optional */ }
    refreshCuriosity();
    try {
      const [scopes, models] = await Promise.all([api("/api/scopes"), api("/api/models")]);
      S.scopes = scopes.scopes || [];
      S.categories = scopes.categories || [];
      S.scout = scopes.scout || null;
      S.models = models.models || [];
      renderSidebar();
      renderNewScopes();
      if (S.models.length) await selectModel(S.models[0].id);
      else renderAll(true);
    } catch (e) {
      toast("Could not load models: " + e.message, "error");
    }
    redrawCharts();
    connectSSE();
    refreshScout();
    loadVersion(false);
    setInterval(refreshScout, 5000);
  }

  boot();
})();
