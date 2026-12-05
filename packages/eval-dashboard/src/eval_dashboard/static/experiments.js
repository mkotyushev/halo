/* Tab 3: Dual-View Experiment Graph (Research DAG + Model Genealogy + Project State + Markdown Drawer). */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const expState = {
    data: null,
    loaded: false,
    filtersInitialized: false,
    view: "research", // "research" | "genealogy" | "state"
    modelFilter: "active",
    evalFilter: "all",
    showPlanned: true,
    showProbes: true,
    focusMode: false,
    foldMode: "default", // "default" | "unfolded" | "folded" | "custom"
    collapsedDirs: new Set(),
    selection: null, // { type: "node" | "direction" | "edge", id: string, edgeObj?: object }
    coneIds: null, // Set<string> | null
    coneEdgeIds: null, // Set<string> | null
    transform: { x: 24, y: 24, scale: 1 },
    graphBounds: { width: 1000, height: 600 },
    nodePositions: new Map(), // id -> { x, y, width, height }
    elk: null,
    layoutSeq: 0,
  };

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtMetricValue(val, fmt) {
    if (val === null || val === undefined) return "—";
    if (typeof val !== "number" || Number.isNaN(val)) return String(val);
    if (fmt === "pct") return `${(val * 100).toFixed(val < 0.1 ? 2 : 1)}%`;
    if (fmt === "int") return `${Math.round(val)}`;
    if (fmt === "ratio") return `${val.toFixed(2)}×`;
    return Math.abs(val) < 10 ? val.toFixed(4) : val.toFixed(2);
  }

  function fmtDeltaBadge(delta, fmt, higherIsBetter = true) {
    if (!delta) return "";
    if (delta.version_mismatch) {
      return `<span class="exp-delta mismatch" title="Eval version mismatch: ${esc(delta.cur_version)} vs ${esc(delta.ref_version)}">${esc(delta.cur_version)}≠${esc(delta.ref_version)}</span>`;
    }
    if (delta.diff === null || delta.diff === undefined) return "";
    const d = Number(delta.diff);
    const isGood = higherIsBetter ? d > 0 : d < 0;
    if (fmt === "pct") {
      const pp = d * 100;
      if (Math.abs(pp) < 0.05) return `<span class="exp-delta flat">0.0</span>`;
      const cls = isGood ? "pos" : "neg";
      return `<span class="exp-delta ${cls}">${pp > 0 ? "+" : ""}${pp.toFixed(1)}</span>`;
    }
    if (Math.abs(d) < 1e-4) return `<span class="exp-delta flat">0</span>`;
    const cls = isGood ? "pos" : "neg";
    return `<span class="exp-delta ${cls}">${d > 0 ? "+" : ""}${d.toFixed(3)}</span>`;
  }

  function slugHeading(text) {
    return String(text || "")
      .toLowerCase()
      .replace(/[`*_~()[\]{}.,:;!?/'"]/g, "")
      .trim()
      .replace(/\s+/g, "-");
  }

  /* ==================== ZERO-DEP XSS-SAFE MARKDOWN RENDERER ==================== */

  function linkifyEntityRefs(html) {
    return html.replace(/<code>((?:E\d{3,4}|D\d{2,3}))<\/code>/g, (_, id) => {
      return `<button class="exp-inline-ref mono" data-jump-id="${esc(id)}" type="button">${esc(id)}</button>`;
    });
  }

  function renderInlineMd(raw) {
    let s = esc(raw);
    const codeTokens = [];
    s = s.replace(/`([^`]+)`/g, (_, code) => {
      const idx = codeTokens.length;
      codeTokens.push(`<code>${code}</code>`);
      return `\u0000CODE${idx}\u0000`;
    });
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, href) => {
      const safeHref = href.trim();
      if (/^https?:\/\//i.test(safeHref)) {
        return `<a href="${safeHref}" target="_blank" rel="noopener noreferrer">${label}</a>`;
      }
      if (/\.md(?:#.*)?$/i.test(safeHref)) {
        return `<a href="#" class="md-doc-link" data-doc-ref="${safeHref}">${label}</a>`;
      }
      return label;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeTokens[Number(idx)]);
    return linkifyEntityRefs(s);
  }

  function renderMarkdown(md) {
    const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      if (/^\s*```/.test(line)) {
        const lang = line.replace(/^\s*```/, "").trim();
        const buf = [];
        i += 1;
        while (i < lines.length && !/^\s*```/.test(lines[i])) {
          buf.push(lines[i]);
          i += 1;
        }
        i += 1;
        out.push(`<pre class="md-pre" data-lang="${esc(lang)}"><code>${esc(buf.join("\n"))}</code></pre>`);
        continue;
      }

      if (/^\s*$/.test(line)) {
        i += 1;
        continue;
      }

      const hMatch = line.match(/^(#{1,6})\s+(.*)$/);
      if (hMatch) {
        const lvl = hMatch[1].length;
        const text = hMatch[2].trim();
        out.push(`<h${lvl} id="${esc(slugHeading(text))}">${renderInlineMd(text)}</h${lvl}>`);
        i += 1;
        continue;
      }

      if (/^\s*---+\s*$/.test(line)) {
        out.push("<hr />");
        i += 1;
        continue;
      }

      if (/^\s*>\s?/.test(line)) {
        const qLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          qLines.push(lines[i].replace(/^\s*>\s?/, ""));
          i += 1;
        }
        out.push(`<blockquote>${qLines.map(renderInlineMd).join("<br/>")}</blockquote>`);
        continue;
      }

      if (line.includes("|") && i + 1 < lines.length && /^\s*\|?\s*[:\-]+\s*\|/.test(lines[i + 1])) {
        const splitRow = (r) =>
          r
            .trim()
            .replace(/^\|/, "")
            .replace(/\|$/, "")
            .split("|")
            .map((c) => c.trim());
        const headers = splitRow(line);
        const aligns = splitRow(lines[i + 1]).map((cell) => {
          if (cell.endsWith(":") && cell.startsWith(":")) return "center";
          if (cell.endsWith(":")) return "right";
          return "left";
        });
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].includes("|") && !/^\s*$/.test(lines[i])) {
          bodyRows.push(splitRow(lines[i]));
          i += 1;
        }
        const thead = headers
          .map((h, idx) => `<th style="text-align:${aligns[idx] || "left"}">${renderInlineMd(h)}</th>`)
          .join("");
        const tbody = bodyRows
          .map(
            (row) =>
              `<tr>${headers
                .map((_, idx) => `<td style="text-align:${aligns[idx] || "left"}">${renderInlineMd(row[idx] || "")}</td>`)
                .join("")}</tr>`
          )
          .join("");
        out.push(`<div class="table-wrap"><table class="md-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table></div>`);
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineMd(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
          i += 1;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineMd(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
          i += 1;
        }
        out.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      const para = [];
      while (
        i < lines.length &&
        !/^\s*$/.test(lines[i]) &&
        !/^(#{1,6}\s|```|>\s?|\s*[-*]\s+|\s*\d+\.\s+|\s*---+\s*$)/.test(lines[i])
      ) {
        para.push(lines[i]);
        i += 1;
      }
      out.push(`<p>${renderInlineMd(para.join(" "))}</p>`);
    }
    return out.join("\n");
  }

  function wireMarkdownInteractiveLinks(rootEl) {
    rootEl.querySelectorAll("[data-jump-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.jumpId;
        closeDocDrawer();
        focusEntity(id, true);
      });
    });
    rootEl.querySelectorAll(".md-doc-link").forEach((a) => {
      a.addEventListener("click", (ev) => {
        ev.preventDefault();
        openDocDrawer(a.dataset.docRef);
      });
    });
  }

  /* ==================== SLIDE-OVER MARKDOWN DRAWER ==================== */

  async function openDocDrawer(docRef) {
    if (!docRef) return;
    const [rawPath, anchor] = String(docRef).split("#");
    const cleanPath = rawPath.replace(/^\/+/, "");
    const drawer = $("doc-drawer");
    const backdrop = $("doc-drawer-backdrop");
    $("doc-drawer-title").textContent = cleanPath.split("/").pop() || "Note";
    $("doc-drawer-path").textContent = docRef;
    $("doc-drawer-body").innerHTML = `<p class="subtle-note">Loading ${esc(cleanPath)}…</p>`;
    drawer.hidden = false;
    backdrop.hidden = false;

    try {
      const resp = await fetch(`/api/docs/${encodeURI(cleanPath)}`, { cache: "no-store" });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ error: resp.statusText }));
        $("doc-drawer-body").innerHTML = `<p class="exp-err">${esc(err.error || "Could not load document.")}</p>`;
        return;
      }
      const data = await resp.json();
      $("doc-drawer-title").textContent = data.name || cleanPath;
      $("doc-drawer-body").innerHTML = renderMarkdown(data.content || "");
      wireMarkdownInteractiveLinks($("doc-drawer-body"));
      if (anchor) {
        const target = $("doc-drawer-body").querySelector(`#${CSS.escape(slugHeading(anchor))}`);
        if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
      } else {
        $("doc-drawer-body").scrollTop = 0;
      }
    } catch (err) {
      $("doc-drawer-body").innerHTML = `<p class="exp-err">${esc(String(err))}</p>`;
    }
  }

  function closeDocDrawer() {
    const drawer = $("doc-drawer");
    const backdrop = $("doc-drawer-backdrop");
    if (drawer) drawer.hidden = true;
    if (backdrop) backdrop.hidden = true;
  }

  /* ==================== DATA LOADING & FILTERING ==================== */

  function getNodeMap() {
    const map = new Map();
    for (const n of expState.data?.nodes || []) map.set(n.id, n);
    return map;
  }

  function getDirMap() {
    const map = new Map();
    for (const d of expState.data?.directions || []) map.set(d.id, d);
    return map;
  }

  function getReadyRunIds() {
    const set = new Set();
    for (const item of expState.data?.ready_queue || []) {
      if (item.kind === "planned_ready" || item.kind === "conditional_ready") {
        set.add(item.node_id);
      }
    }
    return set;
  }

  async function loadExperiments(force = false) {
    if (expState.loaded && !force) return;
    const resp = await fetch("/api/experiments", { cache: "no-store" });
    expState.data = await resp.json();
    expState.loaded = true;

    if (!expState.data.available) {
      $("exp-empty-state").hidden = false;
      $("exp-workspace").hidden = true;
      return;
    }
    $("exp-empty-state").hidden = true;
    $("exp-workspace").hidden = false;

    if (!expState.filtersInitialized) {
      expState.modelFilter = expState.data.project.active_base ? "active" : "all";
      expState.evalFilter = expState.data.project.active_eval_version || "all";
      expState.filtersInitialized = true;
      applyFoldMode("default", false);
    } else if (expState.foldMode === "default") {
      applyFoldMode("default", false);
    }

    populateFilterDropdowns();
    renderFrontierStrip();
    renderValidationBanner();
    renderStateView();
    await renderActiveView();
  }

  function populateFilterDropdowns() {
    const data = expState.data;
    const modelSel = $("exp-filter-model");
    const activeBase = data.project.active_base;
    const baseOpts = [
      activeBase ? `<option value="active">Active Target (${esc(activeBase)})</option>` : "",
      `<option value="all">All Models</option>`,
      ...(data.base_models || []).map(
        (b) => `<option value="${esc(b.id)}">${esc(b.id)} · ${esc(b.title)}${b.role ? ` (${esc(b.role)})` : ""}</option>`
      ),
    ];
    modelSel.innerHTML = baseOpts.join("");
    modelSel.value = expState.modelFilter;

    const evalSel = $("exp-filter-eval");
    const activeEv = data.project.active_eval_version;
    const evList = data.project.eval_versions || [];
    const seenEv = new Set();
    const evOpts = [];
    for (const ev of evList) {
      seenEv.add(ev.id);
      const tag = ev.id === activeEv ? " (active)" : "";
      evOpts.push(`<option value="${esc(ev.id)}">${esc(ev.id)}${tag}</option>`);
    }
    if (activeEv && !seenEv.has(activeEv)) {
      evOpts.push(`<option value="${esc(activeEv)}">${esc(activeEv)} (active)</option>`);
    }
    evOpts.push(`<option value="all">All Evals</option>`);
    evalSel.innerHTML = evOpts.join("");
    evalSel.value = expState.evalFilter;
  }

  function nodePassesFilter(node) {
    if (!expState.showPlanned && (node.status === "planned" || node.status === "conditional")) {
      return false;
    }
    if (!expState.showProbes && (node.kind === "probe" || node.kind === "benchmark" || node.kind === "data")) {
      return false;
    }
    if (expState.modelFilter === "active") {
      if (node.kind === "base" && node.role === "reference") return false;
      if (!node.scope_matches_active && node.root_base !== expState.data.project.active_base) return false;
    } else if (expState.modelFilter !== "all") {
      const target = expState.modelFilter;
      const targetNode = getNodeMap().get(target);
      const targetFam = targetNode ? targetNode.family : null;
      const matches =
        node.id === target ||
        node.root_base === target ||
        node.scope === "agnostic" ||
        node.scope === `model:${target}` ||
        (targetFam && node.scope === `family:${targetFam}`);
      if (!matches) return false;
    }
    return true;
  }

  /* ==================== FRONTIER STRIP & VALIDATION ==================== */

  function renderFrontierStrip() {
    const strip = $("exp-frontier-strip");
    const data = expState.data;
    const frontiers = data.frontiers || {};
    const active = frontiers.active_base;
    const niches = frontiers.niches || [];
    const readyCount = (data.ready_queue || []).length;
    const activeEv = data.project.active_eval_version;

    const parts = [];
    if (readyCount > 0) {
      parts.push(`
        <button class="exp-frontier-chip is-ready" id="exp-chip-ready" type="button" title="Jump directly to Next Queue in Project State">
          <span>▶</span>
          <span>${readyCount} ready</span>
        </button>`);
    }

    if (active) {
      const deltaHtml =
        active.delta_vs_base !== null && active.delta_vs_base !== undefined
          ? fmtDeltaBadge({ diff: active.delta_vs_base, version_mismatch: false }, "pct", true)
          : "";
      const tip = `Auto-computed Active-Base Frontier Champion: ${active.best_node_id} ${active.best_title} on ${active.metric} (${activeEv}). Click to focus its causal cone.`;
      const shortAlias = getNodeMap().get(active.best_node_id)?.aliases?.[0] || active.best_title;
      parts.push(`
        <button class="exp-frontier-chip is-primary" data-frontier-id="${esc(active.best_node_id)}" type="button" title="${esc(tip)}">
          <span class="exp-star">★</span>
          <span class="mono"><strong>${esc(active.best_node_id)}</strong></span>
          <span class="exp-chip-title">${esc(shortAlias)}</span>
          <span class="mono">${fmtMetricValue(active.score, "pct")}</span>
          ${deltaHtml}
        </button>`);
    }

    for (const niche of niches) {
      // Avoid duplicating the primary metric chip when ★ Active Base already displays it.
      if (active && niche.node_id === active.best_node_id && niche.metric === active.metric) {
        continue;
      }
      const tip = `Auto-computed Niche Champion for ${niche.label} (${niche.epistemic}, eval ${niche.eval_version}). Click to focus its causal cone.`;
      parts.push(`
        <button class="exp-frontier-chip" data-frontier-id="${esc(niche.node_id)}" type="button" title="${esc(tip)}">
          <span class="exp-niche-pip">◆</span>
          <span class="exp-chip-axis">${esc(niche.label)}:</span>
          <span class="mono"><strong>${esc(niche.node_id)}</strong></span>
          <span class="mono">${fmtMetricValue(niche.value, niche.fmt)}</span>
          ${fmtDeltaBadge(niche.delta_vs_active_base, niche.fmt, true)}
        </button>`);
    }

    strip.innerHTML = parts.join("");
    strip.querySelectorAll("[data-frontier-id]").forEach((btn) => {
      btn.addEventListener("click", () => focusEntity(btn.dataset.frontierId, true));
    });
    const readyBtn = $("exp-chip-ready");
    if (readyBtn) {
      readyBtn.addEventListener("click", () => openStateAtSection("next-queue-unblocked-planned-conditional-re-eval"));
    }
  }

  function renderValidationBanner() {
    const banner = $("exp-validation-banner");
    const v = expState.data.validation || { ok: true, errors: [], warnings: [] };
    if (v.ok && !v.warnings.length) {
      banner.hidden = true;
      return;
    }
    banner.hidden = false;
    banner.className = `exp-validation-banner ${v.ok ? "is-warn" : "is-err"}`;
    const items = [...v.errors.map((e) => `ERROR: ${e}`), ...v.warnings.map((w) => `WARN: ${w}`)];
    banner.innerHTML = `<strong>Graph integrity:</strong> ${items.slice(0, 3).map(esc).join(" · ")}${
      items.length > 3 ? ` (+${items.length - 3} more)` : ""
    }`;
  }

  /* ==================== CAUSAL CONE (BFS ANCESTORS + DESCENDANTS) ==================== */

  function computeCausalCone(seedId, edges) {
    const up = new Map();
    const down = new Map();
    for (const e of edges) {
      if (!up.has(e.target)) up.set(e.target, []);
      if (!down.has(e.source)) down.set(e.source, []);
      up.get(e.target).push(e);
      down.get(e.source).push(e);
    }
    const visitedNodes = new Set([seedId]);
    const visitedEdges = new Set();

    const walk = (adjMap, keyField) => {
      const q = [seedId];
      const seen = new Set([seedId]);
      while (q.length) {
        const cur = q.shift();
        for (const edge of adjMap.get(cur) || []) {
          visitedEdges.add(edge.id);
          const nxt = edge[keyField];
          if (!seen.has(nxt)) {
            seen.add(nxt);
            visitedNodes.add(nxt);
            q.push(nxt);
          }
        }
      }
    };
    walk(up, "source");
    walk(down, "target");
    return { nodes: visitedNodes, edges: visitedEdges };
  }

  /* ==================== ELK GRAPH BUILD & RENDERING ==================== */

  function getElk() {
    if (!expState.elk) {
      if (typeof window.ELK !== "function") {
        throw new Error("ELK layout engine failed to load (/static/vendor/elk.bundled.js)");
      }
      expState.elk = new window.ELK();
    }
    return expState.elk;
  }

  function cardHeightForNode(node, isGhost, bridgeCount = 0) {
    if (isGhost) return 78;
    const chipCount = (node.card_metrics || []).length;
    const hasGate = (node.parents || []).some((e) => e.rel === "triggers_if" && e.condition);
    const base = chipCount >= 2 || hasGate ? 120 : 104;
    return bridgeCount > 0 ? base + 24 : base;
  }

  function isFrontierNode(node, readyRunIds) {
    return (
      readyRunIds.has(node.id) ||
      node.status === "running" ||
      node.status === "planned" ||
      node.status === "conditional"
    );
  }

  /**
   * Deterministic Horizontal Swimlane layout for Research Graph (Option A + Secondary Cross-Lane Bridges):
   * - Every node stays strictly inside its own D## horizontal swimlane (zero nodes fall out of their direction).
   * - Columns are global topological layers: Completed History (left) | ▼ READY FRONTIER (aligned band) | Downstream Pipeline (right).
   * - Intra-lane edges + primary cross-lane causal spine (triggers_if, transfers_method, unbacked builds_on, orphan-guard) render as crisp wires.
   * - Secondary cross-lane links (reuses, fixes_confound, uses_data, evaluates, tests, merges, and redundant cross-lane builds_on) render as
   *   compact interactive Bridge Chips on the target card — hovering, selecting, or highlighting cone draws the live bezier bridge arc.
   */
  function buildSwimlaneResearchLayout(readyRunIds) {
    const data = expState.data;
    const nodeMap = getNodeMap();
    const visibleNodes = data.nodes.filter(nodePassesFilter);
    const visibleIds = new Set(visibleNodes.map((n) => n.id));

    const ghostIds = new Set();
    for (const e of data.research_edges) {
      if (visibleIds.has(e.target) && !visibleIds.has(e.source) && e.rel === "transfers_method") {
        ghostIds.add(e.source);
      }
    }
    const allNodes = [...visibleNodes, ...[...ghostIds].map((id) => nodeMap.get(id)).filter(Boolean)];
    const allIds = new Set(allNodes.map((n) => n.id));

    const frontierIds = new Set();
    const dirFrontierStats = new Map();
    for (const n of allNodes) {
      if (!ghostIds.has(n.id) && isFrontierNode(n, readyRunIds)) {
        frontierIds.add(n.id);
        if (!dirFrontierStats.has(n.direction)) {
          dirFrontierStats.set(n.direction, { ready: 0, running: 0, planned: 0 });
        }
        const st = dirFrontierStats.get(n.direction);
        if (readyRunIds.has(n.id)) st.ready += 1;
        else if (n.status === "running") st.running += 1;
        else st.planned += 1;
      }
    }

    const frontierBandIds = new Set();
    for (const n of allNodes) {
      if (!frontierIds.has(n.id)) continue;
      const hasFrontierParent = (n.parents || []).some((p) => frontierIds.has(p.id));
      if (readyRunIds.has(n.id) || (n.status === "running" && !hasFrontierParent)) {
        frontierBandIds.add(n.id);
      }
    }

    const dirOrder = data.directions.map((d) => d.id);
    const dirIndex = new Map(dirOrder.map((id, idx) => [id, idx]));
    const collapsedSet = expState.collapsedDirs;

    // Group visible nodes by direction into completed history vs active frontier.
    const histByDir = new Map();
    const frontByDir = new Map();
    for (const d of data.directions) {
      histByDir.set(d.id, []);
      frontByDir.set(d.id, []);
    }
    for (const n of allNodes) {
      if (!histByDir.has(n.direction)) continue;
      if (frontierIds.has(n.id)) frontByDir.get(n.direction).push(n);
      else histByDir.get(n.direction).push(n);
    }

    // 1. Compute global topological depth for all completed history nodes.
    const histNodes = allNodes.filter((n) => !frontierIds.has(n.id));
    const histIdSet = new Set(histNodes.map((n) => n.id));
    const histParents = new Map();
    for (const n of histNodes) histParents.set(n.id, []);
    for (const e of data.research_edges) {
      if (histIdSet.has(e.source) && histIdSet.has(e.target)) {
        histParents.get(e.target).push(e.source);
      }
    }
    const histDepthMemo = new Map();
    const getHistDepth = (id, stack = new Set()) => {
      if (histDepthMemo.has(id)) return histDepthMemo.get(id);
      if (stack.has(id)) return 0;
      stack.add(id);
      let d = 0;
      for (const p of histParents.get(id) || []) {
        d = Math.max(d, getHistDepth(p, stack) + 1);
      }
      stack.delete(id);
      histDepthMemo.set(id, d);
      return d;
    };
    for (const n of histNodes) getHistDepth(n.id);

    // Compress history columns across currently expanded history nodes (1 column when all histories are collapsed).
    const expandedHistDepths = new Set();
    for (const d of data.directions) {
      if (!collapsedSet.has(d.id)) {
        for (const n of histByDir.get(d.id) || []) {
          expandedHistDepths.add(histDepthMemo.get(n.id) || 0);
        }
      }
    }
    const sortedExpandedDepths = [...expandedHistDepths].sort((a, b) => a - b);
    const depthToHistCol = new Map(sortedExpandedDepths.map((dep, idx) => [dep, idx]));
    const anyHistNodes = histNodes.length > 0;
    const histColCount = anyHistNodes ? Math.max(1, sortedExpandedDepths.length) : 0;
    const frontierCol = histColCount;

    // 2. Compute global frontier columns: Partition 1 (frontierBand) locked at frontierCol; Partition 2 flows right.
    const frontParents = new Map();
    for (const id of frontierIds) frontParents.set(id, []);
    for (const e of data.research_edges) {
      if (frontierIds.has(e.source) && frontierIds.has(e.target)) {
        frontParents.get(e.target).push(e.source);
      }
    }
    const frontColMemo = new Map();
    const getFrontCol = (id, stack = new Set()) => {
      if (frontColMemo.has(id)) return frontColMemo.get(id);
      if (frontierBandIds.has(id)) {
        frontColMemo.set(id, frontierCol);
        return frontierCol;
      }
      if (stack.has(id)) return frontierCol + 1;
      stack.add(id);
      let c = frontierCol + 1;
      for (const p of frontParents.get(id) || []) {
        c = Math.max(c, getFrontCol(p, stack) + 1);
      }
      stack.delete(id);
      frontColMemo.set(id, c);
      return c;
    };
    let maxCol = Math.max(0, histColCount - 1);
    for (const id of frontierIds) {
      maxCol = Math.max(maxCol, getFrontCol(id));
    }

    // 3. Classify visible edges into Primary Wires vs Secondary Cross-Lane Bridges.
    const visibleEdges = data.research_edges.filter((e) => allIds.has(e.source) && allIds.has(e.target));

    const mapRenderEndpoint = (nodeId) => {
      const n = nodeMap.get(nodeId);
      if (!n) return null;
      if (frontierIds.has(nodeId)) return { id: nodeId, dir: n.direction, isCollapsedHist: false };
      if (collapsedSet.has(n.direction)) return { id: `hist:${n.direction}`, dir: n.direction, isCollapsedHist: true };
      return { id: nodeId, dir: n.direction, isCollapsedHist: false };
    };

    // Determine whether each visible target node already has an intra-lane or triggers_if/transfers_method parent.
    const targetHasStrongWire = new Set();
    for (const e of visibleEdges) {
      const srcN = nodeMap.get(e.source);
      const tgtN = nodeMap.get(e.target);
      if (!srcN || !tgtN) continue;
      if (srcN.direction === tgtN.direction && !(collapsedSet.has(srcN.direction) && !frontierIds.has(e.source) && !frontierIds.has(e.target))) {
        targetHasStrongWire.add(e.target);
      } else if (e.rel === "triggers_if" || e.rel === "transfers_method") {
        targetHasStrongWire.add(e.target);
      }
    }

    // Pre-pass: classify each raw edge as wire vs bridge, then promote closest-lane parent if a frontier node would have 0 incoming wires.
    const rawWireFlags = new Map();
    const incomingByTarget = new Map();
    for (const e of visibleEdges) {
      const srcN = nodeMap.get(e.source);
      const tgtN = nodeMap.get(e.target);
      if (!srcN || !tgtN) continue;
      if (!incomingByTarget.has(e.target)) incomingByTarget.set(e.target, []);
      incomingByTarget.get(e.target).push(e);

      const sameDir = srcN.direction === tgtN.direction;
      if (sameDir) {
        rawWireFlags.set(e.id, true);
      } else if (e.rel === "triggers_if" || e.rel === "transfers_method") {
        rawWireFlags.set(e.id, true);
      } else if (e.rel === "builds_on" && !targetHasStrongWire.has(e.target)) {
        rawWireFlags.set(e.id, true);
      } else {
        rawWireFlags.set(e.id, false);
      }
    }

    // Orphan-guard: if a frontier node (or expanded history node) has incoming edges but 0 incoming wires, promote the nearest-lane parent to a wire.
    for (const [tgtId, inEdges] of incomingByTarget.entries()) {
      const tgtN = nodeMap.get(tgtId);
      if (!tgtN) continue;
      if (!frontierIds.has(tgtId) && collapsedSet.has(tgtN.direction)) continue;
      const hasWire = inEdges.some((e) => rawWireFlags.get(e.id));
      if (!hasWire && inEdges.length > 0) {
        const tgtIdx = dirIndex.get(tgtN.direction) ?? 0;
        const ranked = [...inEdges].sort((a, b) => {
          const da = Math.abs((dirIndex.get(nodeMap.get(a.source)?.direction) ?? 0) - tgtIdx);
          const db = Math.abs((dirIndex.get(nodeMap.get(b.source)?.direction) ?? 0) - tgtIdx);
          if (da !== db) return da - db;
          return a.source.localeCompare(b.source);
        });
        rawWireFlags.set(ranked[0].id, true);
      }
    }

    // Aggregate wires & bridges on rendered endpoints (collapsing completed history endpoints into `hist:D##`).
    const wireMap = new Map();
    const bridgeMap = new Map();
    const bridgesByTarget = new Map(); // renderedTargetId -> bridgeMeta[]

    for (const e of visibleEdges) {
      const srcEp = mapRenderEndpoint(e.source);
      const tgtEp = mapRenderEndpoint(e.target);
      if (!srcEp || !tgtEp || srcEp.id === tgtEp.id) continue;
      // Suppress collapsed-history -> collapsed-history macro wires in swimlane view so the left column stays ultra-clean
      // (macro direction-to-direction DAG is one click away in Folded mode).
      if (srcEp.isCollapsedHist && tgtEp.isCollapsedHist) continue;

      const isWire = Boolean(rawWireFlags.get(e.id));
      const isMeta = srcEp.isCollapsedHist || tgtEp.isCollapsedHist;

      if (isWire) {
        const key = isMeta ? `w:${srcEp.id}->${tgtEp.id}` : `w:${srcEp.id}->${tgtEp.id}:${e.rel}`;
        if (!wireMap.has(key)) {
          wireMap.set(key, {
            id: isMeta ? `wire-${srcEp.id}-${tgtEp.id}` : e.id,
            source: srcEp.id,
            target: tgtEp.id,
            sourceDir: srcEp.dir,
            targetDir: tgtEp.dir,
            rel: e.rel,
            note: e.note,
            condition: e.condition,
            count: 1,
            isMeta,
            isBridge: false,
            originalEdges: [e],
          });
        } else {
          const prev = wireMap.get(key);
          prev.count += 1;
          prev.originalEdges.push(e);
          if (e.rel === "triggers_if") {
            prev.rel = "triggers_if";
            prev.condition = prev.condition || e.condition;
          }
        }
      } else {
        // Group secondary cross-lane bridges cleanly per (sourceDir, targetNode) so chips stay compact (e.g. `⇠ D04:E026+`).
        const bKey = `b:${srcEp.id}->${tgtEp.id}`;
        if (!bridgeMap.has(bKey)) {
          const rec = {
            id: `bridge-${srcEp.id}-${tgtEp.id}`,
            source: srcEp.id,
            target: tgtEp.id,
            sourceDir: srcEp.dir,
            targetDir: tgtEp.dir,
            rel: e.rel,
            note: e.note,
            condition: e.condition,
            count: 1,
            isMeta,
            isBridge: true,
            originalEdges: [e],
          };
          bridgeMap.set(bKey, rec);
          if (!bridgesByTarget.has(tgtEp.id)) bridgesByTarget.set(tgtEp.id, []);
          bridgesByTarget.get(tgtEp.id).push(rec);
        } else {
          const prev = bridgeMap.get(bKey);
          prev.count += 1;
          prev.originalEdges.push(e);
        }
      }
    }

    // 4. Compute column X coordinates and place cards inside each direction's swimlane!
    const COL_W = 246;
    const COL_GAP = 54;
    const FRONTIER_EXTRA_GAP = 26;
    const PAD_LEFT = 22;
    const PAD_TOP = 34;
    const PAD_RIGHT = 24;
    const PAD_BOTTOM = 22;
    const LANE_HEADER_H = 34;
    const LANE_PAD_X = 14;
    const LANE_PAD_TOP = 12;
    const LANE_PAD_BOTTOM = 14;
    const LANE_GAP_Y = 12;
    const CELL_GAP_Y = 10;

    const totalCols = Math.max(1, maxCol + 1);
    const colX = [];
    let curX = PAD_LEFT + LANE_PAD_X;
    for (let c = 0; c < totalCols; c++) {
      if (frontierIds.size > 0 && histColCount > 0 && c === frontierCol) {
        curX += FRONTIER_EXTRA_GAP;
      }
      colX.push(curX);
      curX += COL_W + COL_GAP;
    }
    const laneLeft = PAD_LEFT;
    const laneWidth = Math.max(600, curX - COL_GAP + LANE_PAD_X - laneLeft);

    // Map each rendered item (expanded history node, collapsed history card, or frontier node) to its column.
    const itemCol = new Map();
    const lanes = [];
    const activeDirections = data.directions.filter(
      (d) => (histByDir.get(d.id)?.length || 0) > 0 || (frontByDir.get(d.id)?.length || 0) > 0
    );

    // Determine collapsed history column per direction (right against frontier in Default; safe upstream column in Custom).
    for (const d of activeDirections) {
      const hNodes = histByDir.get(d.id) || [];
      if (collapsedSet.has(d.id) && hNodes.length > 0) {
        let c = Math.max(0, histColCount - 1);
        if (histColCount > 1) {
          // If this collapsed direction feeds any expanded history node by wire, keep it strictly left of the earliest target col.
          let earliestTarget = histColCount;
          for (const w of wireMap.values()) {
            if (w.source === `hist:${d.id}` && !frontierIds.has(w.target)) {
              const td = depthToHistCol.get(histDepthMemo.get(w.target) || 0);
              if (td !== undefined) earliestTarget = Math.min(earliestTarget, td);
            }
          }
          if (earliestTarget < histColCount) c = Math.max(0, earliestTarget - 1);
        }
        itemCol.set(`hist:${d.id}`, c);
      } else {
        for (const n of hNodes) {
          itemCol.set(n.id, depthToHistCol.get(histDepthMemo.get(n.id) || 0) || 0);
        }
      }
      for (const n of frontByDir.get(d.id) || []) {
        itemCol.set(n.id, getFrontCol(n.id));
      }
    }

    // Place lanes top-to-bottom and cards cleanly inside each (lane, col) cell.
    const placedNodes = new Map(); // id -> { x, y, width, height, kind, ... }
    const placedLanes = [];
    let curY = PAD_TOP;

    for (const d of activeDirections) {
      const hNodes = histByDir.get(d.id) || [];
      const fNodes = frontByDir.get(d.id) || [];
      const isHistCollapsed = collapsedSet.has(d.id);
      const isCompactCompletedLane = isHistCollapsed && fNodes.length === 0;

      if (isCompactCompletedLane) {
        const laneH = 44;
        const laneRect = {
          id: d.id,
          dir: d,
          x: laneLeft,
          y: curY,
          width: laneWidth,
          height: laneH,
          isCompact: true,
          isHistCollapsed: true,
          histIds: hNodes.map((n) => n.id),
          frontierStats: dirFrontierStats.get(d.id) || null,
        };
        placedLanes.push(laneRect);
        // Anchor `hist:D##` onto the left summary slice of the compact bar so hover bridge arcs land cleanly on it!
        placedNodes.set(`hist:${d.id}`, {
          id: `hist:${d.id}`,
          x: laneLeft + LANE_PAD_X,
          y: curY + 4,
          width: COL_W,
          height: laneH - 8,
          kind: "hist-compact-anchor",
          dir: d,
          memberIds: hNodes.map((n) => n.id),
        });
        curY += laneH + LANE_GAP_Y;
        continue;
      }

      // Collect items per column inside this lane.
      const cells = new Map();
      const addCellItem = (col, item) => {
        if (!cells.has(col)) cells.set(col, []);
        cells.get(col).push(item);
      };

      if (hNodes.length > 0) {
        if (isHistCollapsed) {
          const cid = `hist:${d.id}`;
          addCellItem(itemCol.get(cid) || 0, {
            id: cid,
            kind: "hist-card",
            dir: d,
            memberIds: hNodes.map((n) => n.id),
            frontierStats: dirFrontierStats.get(d.id) || null,
            width: COL_W,
            height: 92,
          });
        } else {
          for (const n of hNodes) {
            const isGhost = ghostIds.has(n.id);
            const bridges = bridgesByTarget.get(n.id) || [];
            addCellItem(itemCol.get(n.id) || 0, {
              id: n.id,
              kind: "node",
              node: n,
              isGhost,
              inFrontierBand: false,
              bridges,
              width: COL_W,
              height: cardHeightForNode(n, isGhost, bridges.length),
            });
          }
        }
      }

      for (const n of fNodes) {
        const bridges = bridgesByTarget.get(n.id) || [];
        addCellItem(itemCol.get(n.id) ?? frontierCol, {
          id: n.id,
          kind: "node",
          node: n,
          isGhost: false,
          inFrontierBand: frontierBandIds.has(n.id),
          bridges,
          width: COL_W,
          height: cardHeightForNode(n, false, bridges.length),
        });
      }

      // Check whether this lane has any same-lane skip-column wires (if so, reserve a clean 20px bottom wire channel).
      let hasSkipChannel = false;
      for (const w of wireMap.values()) {
        if (w.sourceDir === d.id && w.targetDir === d.id) {
          const sc = itemCol.get(w.source);
          const tc = itemCol.get(w.target);
          if (sc !== undefined && tc !== undefined && tc - sc > 1) {
            hasSkipChannel = true;
            break;
          }
        }
      }

      // Order items within each column to minimize crossings (push nodes linked to skip-channel history near bottom).
      let maxCellH = 92;
      for (const [col, items] of cells.entries()) {
        items.sort((a, b) => {
          const aHasSkip = [...wireMap.values()].some(
            (w) => w.target === a.id && w.sourceDir === d.id && (itemCol.get(w.source) ?? col) < col - 1
          );
          const bHasSkip = [...wireMap.values()].some(
            (w) => w.target === b.id && w.sourceDir === d.id && (itemCol.get(w.source) ?? col) < col - 1
          );
          if (aHasSkip !== bHasSkip) return aHasSkip ? 1 : -1;
          return a.id.localeCompare(b.id);
        });
        const totalH = items.reduce((acc, it) => acc + it.height, 0) + Math.max(0, items.length - 1) * CELL_GAP_Y;
        maxCellH = Math.max(maxCellH, totalH);
      }

      const bodyTop = curY + LANE_HEADER_H + LANE_PAD_TOP;
      const laneH = LANE_HEADER_H + LANE_PAD_TOP + maxCellH + LANE_PAD_BOTTOM + (hasSkipChannel ? 18 : 0);
      const laneBottom = curY + laneH;

      placedLanes.push({
        id: d.id,
        dir: d,
        x: laneLeft,
        y: curY,
        width: laneWidth,
        height: laneH,
        isCompact: false,
        isHistCollapsed,
        histIds: hNodes.map((n) => n.id),
        frontierStats: dirFrontierStats.get(d.id) || null,
        channelY: laneBottom - 10,
      });

      // Vertically center single-item cells within maxCellH for balanced alignment.
      for (const [col, items] of cells.entries()) {
        const stackH = items.reduce((acc, it) => acc + it.height, 0) + Math.max(0, items.length - 1) * CELL_GAP_Y;
        let iy = bodyTop + Math.max(0, (maxCellH - stackH) / 2);
        const ix = colX[col];
        for (const it of items) {
          placedNodes.set(it.id, { ...it, x: ix, y: iy, col, laneY: curY, laneBottom });
          iy += it.height + CELL_GAP_Y;
        }
      }

      curY += laneH + LANE_GAP_Y;
    }

    const totalWidth = Math.max(640, Math.ceil(laneLeft + laneWidth + PAD_RIGHT));
    const totalHeight = Math.max(420, Math.ceil(curY - LANE_GAP_Y + PAD_BOTTOM));

    const allEdgesList = [...wireMap.values(), ...bridgeMap.values()];
    const edgeMetaById = new Map(allEdgesList.map((e) => [e.id, e]));

    return {
      isSwimlane: true,
      width: totalWidth,
      height: totalHeight,
      lanes: placedLanes,
      placedNodes,
      wires: [...wireMap.values()],
      bridges: [...bridgeMap.values()],
      edgeMetaById,
      edgesList: allEdgesList,
      visibleNodeCount: allNodes.length,
      frontierColX: frontierIds.size > 0 && frontierCol < colX.length ? colX[frontierCol] : null,
      colW: COL_W,
      colGap: COL_GAP,
    };
  }

  function buildFoldedMacroElkGraph(readyRunIds) {
    const data = expState.data;
    const nodeMap = getNodeMap();
    const visibleNodes = data.nodes.filter(nodePassesFilter);
    const visibleIds = new Set(visibleNodes.map((n) => n.id));
    const dirFrontierStats = new Map();
    const membersByDir = new Map();
    for (const n of visibleNodes) {
      if (!membersByDir.has(n.direction)) membersByDir.set(n.direction, []);
      membersByDir.get(n.direction).push(n);
      if (isFrontierNode(n, readyRunIds)) {
        if (!dirFrontierStats.has(n.direction)) dirFrontierStats.set(n.direction, { ready: 0, running: 0, planned: 0 });
        const st = dirFrontierStats.get(n.direction);
        if (readyRunIds.has(n.id)) st.ready += 1;
        else if (n.status === "running") st.running += 1;
        else st.planned += 1;
      }
    }

    const children = [];
    for (const d of data.directions) {
      const members = membersByDir.get(d.id) || [];
      if (!members.length) continue;
      children.push({
        id: d.id,
        width: 272,
        height: 86,
        _kind: "direction-collapsed",
        _dir: d,
        _memberIds: members.map((m) => m.id),
        _frontierStats: dirFrontierStats.get(d.id) || null,
      });
    }

    const dedupEdges = new Map();
    for (const e of data.research_edges) {
      if (!visibleIds.has(e.source) || !visibleIds.has(e.target)) continue;
      const src = nodeMap.get(e.source)?.direction;
      const tgt = nodeMap.get(e.target)?.direction;
      if (!src || !tgt || src === tgt) continue;
      const key = `${src}->${tgt}`;
      if (!dedupEdges.has(key)) {
        dedupEdges.set(key, {
          id: `meta-${src}-${tgt}`,
          sources: [src],
          targets: [tgt],
          source: src,
          target: tgt,
          rel: e.rel,
          note: e.note,
          condition: e.condition,
          count: 1,
          isMeta: true,
          originalEdges: [e],
        });
      } else {
        const prev = dedupEdges.get(key);
        prev.count += 1;
        prev.originalEdges.push(e);
      }
    }

    const edges = [...dedupEdges.values()];
    return {
      isSwimlane: false,
      elkGraph: {
        id: "root",
        layoutOptions: {
          "elk.algorithm": "layered",
          "elk.direction": "RIGHT",
          "elk.edgeRouting": "ORTHOGONAL",
          "elk.layered.layering.strategy": "LONGEST_PATH_SOURCE",
          "elk.layered.crossingMinimization.strategy": "LAYER_SWEEP",
          "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
          "elk.spacing.nodeNode": "28",
          "elk.spacing.edgeEdge": "12",
          "elk.spacing.edgeNode": "16",
          "elk.layered.spacing.nodeNodeBetweenLayers": "72",
          "elk.padding": "[top=26,left=20,bottom=20,right=20]",
        },
        children,
        edges: edges.map((e) => ({ id: e.id, sources: e.sources, targets: e.targets })),
      },
      edgeMetaById: new Map(edges.map((e) => [e.id, e])),
      edgesList: edges,
      visibleNodeCount: visibleNodes.length,
    };
  }

  function buildResearchElkGraph(readyRunIds) {
    if (expState.foldMode === "folded") {
      return buildFoldedMacroElkGraph(readyRunIds);
    }
    return buildSwimlaneResearchLayout(readyRunIds);
  }

  function buildGenealogyElkGraph() {
    const data = expState.data;
    const weightNodes = data.nodes.filter((n) => {
      const hasWeights = n.kind === "base" || n.kind === "donor" || n.model_lineage !== null;
      if (!hasWeights) return false;
      if (!expState.showPlanned && (n.status === "planned" || n.status === "conditional")) return false;
      if (expState.modelFilter === "active") {
        if (n.kind === "base" && n.role === "reference") return false;
        if (n.root_base !== data.project.active_base && n.id !== data.project.active_base && n.kind !== "donor") {
          return false;
        }
      } else if (expState.modelFilter !== "all") {
        const target = expState.modelFilter;
        if (n.id !== target && n.root_base !== target && n.kind !== "donor") return false;
      }
      return true;
    });
    const visibleIds = new Set(weightNodes.map((n) => n.id));
    const edges = data.model_edges
      .filter((e) => visibleIds.has(e.source) && visibleIds.has(e.target))
      .map((e) => ({
        id: e.id,
        sources: [e.source],
        targets: [e.target],
        source: e.source,
        target: e.target,
        rel: e.relation,
        note: e.note || e.recipe || "",
        condition: null,
        count: 1,
        isMeta: false,
        originalEdges: [e],
      }));

    return {
      elkGraph: {
        id: "root",
        layoutOptions: {
          "elk.algorithm": "layered",
          "elk.direction": "RIGHT",
          "elk.edgeRouting": "ORTHOGONAL",
          "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
          "elk.spacing.nodeNode": "30",
          "elk.spacing.edgeEdge": "14",
          "elk.layered.spacing.nodeNodeBetweenLayers": "92",
          "elk.padding": "[top=24,left=24,bottom=24,right=24]",
        },
        children: weightNodes.map((n) => ({
          id: n.id,
          width: 256,
          height: cardHeightForNode(n, false),
          _kind: "node",
          _node: n,
          _ghost: false,
        })),
        edges: edges.map((e) => ({ id: e.id, sources: e.sources, targets: e.targets })),
      },
      edgeMetaById: new Map(edges.map((e) => [e.id, e])),
      edgesList: edges,
      visibleNodeCount: weightNodes.length,
    };
  }

  function roundedOrthogonalPath(section, offset) {
    const pts = [
      section.startPoint,
      ...(section.bendPoints || []),
      section.endPoint,
    ].map((p) => ({ x: p.x + offset.x, y: p.y + offset.y }));
    if (pts.length < 2) return "";
    let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
    const r = 6;
    for (let i = 1; i < pts.length - 1; i++) {
      const prev = pts[i - 1];
      const curr = pts[i];
      const next = pts[i + 1];
      const d1 = Math.hypot(curr.x - prev.x, curr.y - prev.y);
      const d2 = Math.hypot(next.x - curr.x, next.y - curr.y);
      const rad = Math.min(r, d1 / 2, d2 / 2);
      if (rad < 1) {
        d += ` L ${curr.x.toFixed(1)} ${curr.y.toFixed(1)}`;
        continue;
      }
      const p1x = curr.x - ((curr.x - prev.x) / d1) * rad;
      const p1y = curr.y - ((curr.y - prev.y) / d1) * rad;
      const p2x = curr.x + ((next.x - curr.x) / d2) * rad;
      const p2y = curr.y + ((next.y - curr.y) / d2) * rad;
      d += ` L ${p1x.toFixed(1)} ${p1y.toFixed(1)} Q ${curr.x.toFixed(1)} ${curr.y.toFixed(1)} ${p2x.toFixed(1)} ${p2y.toFixed(1)}`;
    }
    const last = pts[pts.length - 1];
    d += ` L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
    return d;
  }

  function sectionMidpoint(section, offset) {
    const pts = [
      section.startPoint,
      ...(section.bendPoints || []),
      section.endPoint,
    ].map((p) => ({ x: p.x + offset.x, y: p.y + offset.y }));
    // Pick the longest segment's midpoint so labels land cleanly in open channel space.
    let bestLen = -1;
    let bestMid = pts[0];
    for (let i = 0; i < pts.length - 1; i++) {
      const len = Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y);
      if (len > bestLen) {
        bestLen = len;
        bestMid = { x: (pts[i].x + pts[i + 1].x) / 2, y: (pts[i].y + pts[i + 1].y) / 2 };
      }
    }
    return bestMid;
  }

  function formatBridgeChipLabel(b) {
    const uniqSources = [...new Set((b.originalEdges || []).map((e) => e.source))];
    if (uniqSources.length === 1) {
      return `⇠ ${b.sourceDir}:${uniqSources[0]}`;
    }
    return `⇠ ${b.sourceDir}:${uniqSources[0]}+${uniqSources.length - 1}`;
  }

  function renderNodeCardHtml(node, isGhost, isGenealogy, readyRunIds, showDirTag = false, bridges = []) {
    const isSelected = expState.selection?.type === "node" && expState.selection.id === node.id;
    const isDimmed = expState.coneIds && !expState.coneIds.has(node.id);
    const isRunning = node.status === "running";
    const isPlanned = node.status === "planned" || node.status === "conditional";
    const isReadyRun = readyRunIds.has(node.id);
    const classes = [
      "exp-node",
      `ep-${node.epistemic}`,
      `kind-${node.kind}`,
      isRunning ? "is-running" : "",
      isPlanned ? "is-planned" : "",
      isReadyRun ? "is-ready-run" : "",
      isGhost ? "is-ghost" : "",
      node.is_frontier ? "is-frontier" : "",
      isSelected ? "is-selected" : "",
      isDimmed ? "is-dimmed" : "",
    ]
      .filter(Boolean)
      .join(" ");

    const statusGlyph = isRunning ? "◉" : isReadyRun ? "▶" : isPlanned ? "○" : "●";
    const dirObj = showDirTag ? getDirMap().get(node.direction) : null;
    const dirPill = showDirTag
      ? `<button class="exp-node-dir-pill mono" data-jump-dir="${esc(node.direction)}" type="button" title="${esc(
          dirObj ? `${dirObj.id}: ${dirObj.title}` : node.direction
        )}">${esc(node.direction)}</button>`
      : "";
    const aliasChip = node.aliases?.length
      ? `<span class="exp-alias mono">${esc(node.aliases[0])}</span>`
      : "";
    const primaryMetric = expState.data?.project?.primary_metric || "primary";
    const activeEv = expState.data?.project?.active_eval_version || "";
    const star = node.is_frontier
      ? `<span class="exp-star" title="Auto-starred: highest-scoring model on ${esc(primaryMetric)} (${esc(activeEv)}) for its base model">★</span>`
      : node.niche_badges?.length
        ? `<span class="exp-niche-pip" title="Auto-computed Niche Champion: ${esc(node.niche_badges.join(", "))}">◆</span>`
        : "";

    const preferredChips = [...(node.card_metrics || [])];
    if (expState.evalFilter !== "all") {
      preferredChips.sort((a, b) => {
        const am = a.eval_version === expState.evalFilter ? 0 : 1;
        const bm = b.eval_version === expState.evalFilter ? 0 : 1;
        return am - bm;
      });
    }

    const gateCond = (node.parents || []).find((e) => e.rel === "triggers_if" && e.condition)?.condition || "";
    const metricsHtml = isGhost
      ? `<div class="exp-node-ghost-note">transferred recipe (${esc(node.direction)})</div>`
      : preferredChips.length
        ? preferredChips
            .slice(0, 3)
            .map((m) => {
              const delta = m.delta_vs_control || m.delta_vs_base;
              const stale =
                expState.evalFilter !== "all" && m.eval_version !== expState.evalFilter
                  ? `<span class="exp-ev-tag" title="Measured under eval ${esc(m.eval_version)}">${esc(m.eval_version)}</span>`
                  : "";
              return `
                <span class="exp-metric-chip mono">
                  <span class="exp-m-lbl">${esc(m.label)}</span>
                  <strong>${esc(fmtMetricValue(m.value, m.fmt))}</strong>
                  ${fmtDeltaBadge(delta, m.fmt, m.higher_is_better !== false)}${stale}
                </span>`;
            })
            .join("")
        : gateCond
          ? `<div class="exp-node-gate" title="if ${esc(gateCond)}">Gate: ${esc(gateCond)}</div>`
          : `<span class="subtle-note">${esc(isRunning ? "running now" : isReadyRun ? "ready to run" : node.status)}</span>`;

    const bridgesHtml =
      bridges && bridges.length
        ? `<div class="exp-node-bridges">${bridges
            .map((b) => {
              const tip = (b.originalEdges || [])
                .map((oe) => `${oe.source} (${b.sourceDir}) [${oe.rel}]${oe.note ? `: ${oe.note}` : ""}`)
                .join("\n");
              return `<button class="exp-bridge-chip mono" data-bridge-id="${esc(b.id)}" data-bridge-src="${esc(b.source)}" type="button" title="${esc(
                `${tip}\nHover to trace bridge · Click to inspect`
              )}">${esc(formatBridgeChipLabel(b))}</button>`;
            })
            .join("")}</div>`
        : "";

    const verdictTag = isRunning
      ? `<span class="exp-ep-pill ep-running" title="Experiment is currently running">RUNNING</span>`
      : isReadyRun
        ? `<span class="exp-ep-pill ep-ready" title="All upstream dependencies are completed — ready to execute">READY</span>`
        : node.epistemic === "conditional_kill"
          ? `<span class="exp-ep-pill ep-conditional_kill">REVIVABLE</span>`
          : node.epistemic === "confounded"
            ? `<span class="exp-ep-pill ep-confounded">CONFOUNDED</span>`
            : node.epistemic === "falsified"
              ? `<span class="exp-ep-pill ep-falsified">FALSIFIED</span>`
              : isGenealogy && node.model_lineage
                ? `<span class="exp-ep-pill ep-open mono">${esc(node.model_lineage.relation.toUpperCase())}</span>`
                : `<span class="exp-kind-pill mono">${esc(node.kind.toUpperCase())}</span>`;

    return `
      <div class="${classes}" data-node-id="${esc(node.id)}">
        <div class="exp-node-head">
          <span class="exp-node-id-group mono">
            <span class="exp-status-dot ${isRunning ? "ep-running" : isReadyRun ? "ep-ready" : `ep-${esc(node.epistemic)}`}">${statusGlyph}</span>
            <strong>${esc(node.id)}</strong>
            ${star}
            ${dirPill}
            ${aliasChip}
          </span>
          ${verdictTag}
        </div>
        <div class="exp-node-title" title="${esc(node.title)}">${esc(node.title)}</div>
        <div class="exp-node-metrics">${metricsHtml}</div>
        ${bridgesHtml}
      </div>`;
  }

  function computeDefaultCollapsedDirs() {
    const collapsed = new Set();
    const data = expState.data;
    if (!data?.available) return collapsed;

    const readyIds = getReadyRunIds();
    const hasVisibleFrontier = data.nodes.some((n) => nodePassesFilter(n) && isFrontierNode(n, readyIds));
    if (hasVisibleFrontier) {
      // Collapse all completed direction histories on the left while Active Frontier nodes stay expanded & aligned on the right.
      for (const d of data.directions) collapsed.add(d.id);
      return collapsed;
    }

    // Fallback if no planned/ready/running nodes are visible: keep the active-base frontier direction open.
    const bestId = data.frontiers?.active_base?.best_node_id;
    const bestNode = bestId ? getNodeMap().get(bestId) : null;
    for (const d of data.directions) {
      if (!bestNode || d.id !== bestNode.direction) collapsed.add(d.id);
    }
    return collapsed;
  }

  function updateFoldModeButton() {
    const btn = $("exp-btn-fold-mode");
    if (!btn) return;
    const labels = {
      default: "Default",
      unfolded: "Unfolded",
      folded: "Folded",
      custom: "Custom",
    };
    const nextHint = {
      default: "Unfolded",
      unfolded: "Folded",
      folded: "Default",
      custom: "Default",
    };
    btn.textContent = labels[expState.foldMode] || "Default";
    btn.title = `Directions: ${labels[expState.foldMode]} (click for ${nextHint[expState.foldMode]}). Default folds completed history left of the Ready Frontier and aligns all Ready/Running tasks.`;
  }

  function applyFoldMode(mode, rerender = true) {
    expState.foldMode = mode;
    if (mode === "default") {
      expState.collapsedDirs = computeDefaultCollapsedDirs();
    } else if (mode === "unfolded") {
      expState.collapsedDirs = new Set();
    } else if (mode === "folded") {
      expState.collapsedDirs = new Set((expState.data?.directions || []).map((d) => d.id));
    }
    updateFoldModeButton();
    if (rerender && expState.view === "research") {
      renderGraphCanvas().then(fitGraphToViewport);
    }
  }

  function cycleFoldMode() {
    const order = { default: "unfolded", unfolded: "folded", folded: "default", custom: "default" };
    applyFoldMode(order[expState.foldMode] || "default", true);
  }

  function renderFrontierStatBadges(stats) {
    if (!stats) return "";
    const parts = [];
    if (stats.running > 0) parts.push(`<span class="exp-dir-fbadge is-running">◉ ${stats.running} run</span>`);
    if (stats.ready > 0) parts.push(`<span class="exp-dir-fbadge is-ready">▶ ${stats.ready} ready</span>`);
    if (stats.planned > 0) parts.push(`<span class="exp-dir-fbadge is-planned">+${stats.planned} plan</span>`);
    return parts.join("");
  }

  function renderDirectionHtml(dir, isCollapsed, frontierStats = null, isDimmed = false) {
    const isSelected = expState.selection?.type === "direction" && expState.selection.id === dir.id;
    const activeFrontierId = expState.data?.frontiers?.active_base?.best_node_id;
    const holdsActiveFrontier = Boolean(activeFrontierId && dir.frontier_node_id === activeFrontierId);
    const capStr =
      dir.budget_cap_usd !== null && dir.budget_cap_usd !== undefined
        ? `$${dir.spend_usd.toFixed(1)}/$${dir.budget_cap_usd.toFixed(0)}`
        : dir.spend_usd > 0
          ? `$${dir.spend_usd.toFixed(1)}`
          : "";
    const rescueTag =
      dir.rescue_count > 0
        ? `<span class="exp-rescue-pill" title="Human rescue override count on this direction (anti-sunk-cost tracker)">⚠ ${dir.rescue_count}</span>`
        : "";
    const frontierStr = dir.frontier_node_id
      ? `${holdsActiveFrontier ? "★ " : ""}${dir.frontier_node_id} (${(dir.frontier_score * 100).toFixed(1)}%)`
      : `${dir.completed_count}/${dir.node_count} done`;
    const firstDoc = dir.docs?.[0] || "";
    const fBadges = renderFrontierStatBadges(frontierStats);

    if (isCollapsed) {
      return `
        <div class="exp-dir-collapsed ${isSelected ? "is-selected" : ""} ${holdsActiveFrontier ? "has-frontier" : ""} ${isDimmed ? "is-dimmed" : ""} ${dir.scope_matches_active ? "" : "is-other-scope"}" data-dir-id="${esc(dir.id)}">
          <div class="exp-dir-head">
            <button class="exp-fold-btn mono" data-toggle-dir="${esc(dir.id)}" type="button" title="Expand ${esc(dir.id)} history">▸</button>
            <span class="exp-dir-id mono">${esc(dir.id)}</span>
            <span class="exp-dir-title" title="${esc(dir.title)}">${esc(dir.title)}</span>
          </div>
          <div class="exp-dir-collapsed-meta mono">
            <span>${esc(frontierStr)}</span>
            ${fBadges || `<span>· ${dir.insights.length} ins</span>`}
            ${!fBadges && capStr ? `<span>· ${esc(capStr)}</span>` : ""}
          </div>
        </div>`;
    }

    return `
      <div class="exp-dir-box ${isSelected ? "is-selected" : ""} ${dir.scope_matches_active ? "" : "is-other-scope"}" data-dir-id="${esc(dir.id)}">
        <div class="exp-dir-head">
          <button class="exp-fold-btn mono" data-toggle-dir="${esc(dir.id)}" type="button" title="Collapse ${esc(dir.id)}">▾</button>
          <span class="exp-dir-id mono">${esc(dir.id)}</span>
          <span class="exp-dir-title" title="${esc(dir.title)}">${esc(dir.title)}</span>
          <span class="exp-dir-meta mono">
            ${fBadges}
            ${capStr ? `<span class="exp-dir-tag">${esc(capStr)}</span>` : ""}
            ${rescueTag}
            <button class="exp-dir-btn" data-inspect-dir="${esc(dir.id)}" type="button" title="Inspect direction & insights">
              Insights (${dir.insights.length})
            </button>
            ${
              firstDoc
                ? `<button class="exp-dir-btn" data-open-doc="${esc(firstDoc)}" type="button" title="Open ${esc(firstDoc)}">Doc ↗</button>`
                : ""
            }
          </span>
        </div>
      </div>`;
  }

  function renderSwimlaneBandHtml(lane) {
    const dir = lane.dir;
    const isSelected = expState.selection?.type === "direction" && expState.selection.id === dir.id;
    const activeFrontierId = expState.data?.frontiers?.active_base?.best_node_id;
    const holdsActiveFrontier = Boolean(activeFrontierId && dir.frontier_node_id === activeFrontierId);
    const capStr =
      dir.budget_cap_usd !== null && dir.budget_cap_usd !== undefined
        ? `$${dir.spend_usd.toFixed(1)}/$${dir.budget_cap_usd.toFixed(0)}`
        : dir.spend_usd > 0
          ? `$${dir.spend_usd.toFixed(1)}`
          : "";
    const rescueTag =
      dir.rescue_count > 0
        ? `<span class="exp-rescue-pill" title="Human rescue override count on this direction">⚠ ${dir.rescue_count}</span>`
        : "";
    const frontierStr = dir.frontier_node_id
      ? `${holdsActiveFrontier ? "★ " : ""}${dir.frontier_node_id} (${(dir.frontier_score * 100).toFixed(1)}%)`
      : `${dir.completed_count}/${dir.node_count} done`;
    const firstDoc = dir.docs?.[0] || "";
    const fBadges = renderFrontierStatBadges(lane.frontierStats);
    const foldGlyph = lane.isHistCollapsed ? "▸" : "▾";
    const foldTitle = lane.isHistCollapsed
      ? `Expand ${dir.id} completed history (${lane.histIds.length})`
      : `Collapse ${dir.id} completed history`;
    const isDimmed =
      lane.isCompact && Boolean(expState.coneIds && !lane.histIds.some((id) => expState.coneIds.has(id)));

    return `
      <div class="exp-lane ${lane.isCompact ? "is-compact" : ""} ${holdsActiveFrontier ? "has-frontier" : ""} ${isSelected ? "is-selected" : ""} ${isDimmed ? "is-dimmed" : ""} ${dir.scope_matches_active ? "" : "is-other-scope"}" data-dir-id="${esc(dir.id)}" data-hist-anchor="hist:${esc(dir.id)}">
        <div class="exp-lane-head">
          <button class="exp-fold-btn mono" data-toggle-dir="${esc(dir.id)}" type="button" title="${esc(foldTitle)}">${foldGlyph}</button>
          <span class="exp-dir-id mono">${esc(dir.id)}</span>
          <span class="exp-dir-title" title="${esc(dir.title)}">${esc(dir.title)}</span>
          <span class="exp-dir-meta mono">
            <span class="exp-lane-stat">${esc(frontierStr)}</span>
            ${fBadges}
            ${capStr ? `<span class="exp-dir-tag">${esc(capStr)}</span>` : ""}
            ${rescueTag}
            <button class="exp-dir-btn" data-inspect-dir="${esc(dir.id)}" type="button" title="Inspect direction & insights">
              Insights (${dir.insights.length})
            </button>
            ${
              firstDoc
                ? `<button class="exp-dir-btn" data-open-doc="${esc(firstDoc)}" type="button" title="Open ${esc(firstDoc)}">Doc ↗</button>`
                : ""
            }
          </span>
        </div>
      </div>`;
  }

  function renderCollapsedHistoryCardHtml(item) {
    const dir = item.dir;
    const isSelected = expState.selection?.type === "direction" && expState.selection.id === dir.id;
    const activeFrontierId = expState.data?.frontiers?.active_base?.best_node_id;
    const holdsActiveFrontier = Boolean(activeFrontierId && dir.frontier_node_id === activeFrontierId);
    const isDimmed = Boolean(expState.coneIds && !(item.memberIds || []).some((id) => expState.coneIds.has(id)));
    const count = (item.memberIds || []).length;
    const bestStr = dir.frontier_node_id
      ? `${holdsActiveFrontier ? "★ " : ""}${dir.frontier_node_id} (${(dir.frontier_score * 100).toFixed(1)}%)`
      : count === 1
        ? getNodeMap().get(item.memberIds[0])?.title || `${count} completed`
        : `${count} completed`;
    const sampleIds = (item.memberIds || []).slice(0, 4).join(" · ");
    const more = (item.memberIds || []).length > 4 ? ` +${item.memberIds.length - 4}` : "";

    return `
      <div class="exp-hist-card ${holdsActiveFrontier ? "has-frontier" : ""} ${isSelected ? "is-selected" : ""} ${isDimmed ? "is-dimmed" : ""}" data-hist-card="${esc(dir.id)}" data-hist-anchor="hist:${esc(dir.id)}" title="Click ▸ to expand ${count} completed experiment(s) in ${esc(dir.id)}">
        <div class="exp-hist-head mono">
          <button class="exp-fold-btn mono" data-toggle-dir="${esc(dir.id)}" type="button" title="Expand ${esc(dir.id)} history">▸</button>
          <span class="exp-hist-count">${count} completed</span>
          <span class="exp-hist-ins">${dir.insights.length} ins</span>
        </div>
        <div class="exp-hist-best" title="${esc(bestStr)}">${esc(bestStr)}</div>
        <div class="exp-hist-ids mono">${esc(sampleIds + more)}</div>
      </div>`;
  }

  function roundedPointsPath(pts, radius = 8) {
    if (!pts || pts.length < 2) return "";
    let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
    for (let i = 1; i < pts.length - 1; i++) {
      const prev = pts[i - 1];
      const curr = pts[i];
      const next = pts[i + 1];
      const d1 = Math.hypot(curr.x - prev.x, curr.y - prev.y);
      const d2 = Math.hypot(next.x - curr.x, next.y - curr.y);
      const rad = Math.min(radius, d1 / 2, d2 / 2);
      if (rad < 1) {
        d += ` L ${curr.x.toFixed(1)} ${curr.y.toFixed(1)}`;
        continue;
      }
      const p1x = curr.x - ((curr.x - prev.x) / d1) * rad;
      const p1y = curr.y - ((curr.y - prev.y) / d1) * rad;
      const p2x = curr.x + ((next.x - curr.x) / d2) * rad;
      const p2y = curr.y + ((next.y - curr.y) / d2) * rad;
      d += ` L ${p1x.toFixed(1)} ${p1y.toFixed(1)} Q ${curr.x.toFixed(1)} ${curr.y.toFixed(1)} ${p2x.toFixed(1)} ${p2y.toFixed(1)}`;
    }
    const last = pts[pts.length - 1];
    d += ` L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
    return d;
  }

  function routeSwimlaneWire(wire, srcBox, tgtBox, laneMap, gutterIdx) {
    const sx = srcBox.x + srcBox.width;
    const sy = srcBox.y + srcBox.height / 2;
    const tx = tgtBox.x;
    const ty = tgtBox.y + tgtBox.height / 2;
    const sameLane = wire.sourceDir === wire.targetDir;
    const colSpan = (tgtBox.col ?? 1) - (srcBox.col ?? 0);

    // 1. Same lane, adjacent column: clean horizontal cubic S-curve.
    if (sameLane && colSpan <= 1) {
      const mx = (sx + tx) / 2;
      return {
        d: `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${mx.toFixed(1)} ${sy.toFixed(1)}, ${mx.toFixed(1)} ${ty.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`,
        mid: { x: mx, y: (sy + ty) / 2 },
      };
    }

    // 2. Same lane, skipping intermediate columns: route cleanly along the reserved bottom lane channel!
    if (sameLane && colSpan > 1) {
      const lane = laneMap.get(wire.sourceDir);
      const chY = lane?.channelY ?? Math.max(srcBox.y + srcBox.height, tgtBox.y + tgtBox.height) + 12;
      const pts = [
        { x: sx, y: sy },
        { x: sx + 14, y: sy },
        { x: sx + 14, y: chY },
        { x: tx - 18, y: chY },
        { x: tx - 18, y: ty },
        { x: tx, y: ty },
      ];
      return {
        d: roundedPointsPath(pts, 7),
        mid: { x: (sx + tx) / 2, y: chY },
      };
    }

    // 3. Cross-lane primary wire:
    //    - Adjacent column (colSpan <= 1): route cleanly down the center of the open inter-column gutter (clear of the Ready Frontier line).
    //    - Multi-column skip (colSpan > 1): exit into src's right gutter, glide through the open inter-lane gap (0 card intersections!),
    //      then turn cleanly into tgt's left gutter!
    const stagger = ((gutterIdx % 5) - 2) * 4;
    if (colSpan <= 1) {
      const gx = (sx + tx) / 2 + stagger;
      const pts = [
        { x: sx, y: sy },
        { x: gx, y: sy },
        { x: gx, y: ty },
        { x: tx, y: ty },
      ];
      return {
        d: roundedPointsPath(pts, 8),
        mid: { x: gx, y: (sy + ty) / 2 },
      };
    }

    const srcGutterX = sx + 22 + stagger;
    const tgtGutterX = tx - 22 + stagger;
    const tgtLane = laneMap.get(wire.targetDir);
    const movingDown = ty > sy;
    const railY = tgtLane
      ? movingDown
        ? tgtLane.y - 6
        : tgtLane.y + tgtLane.height + 6
      : (sy + ty) / 2;
    const pts = [
      { x: sx, y: sy },
      { x: srcGutterX, y: sy },
      { x: srcGutterX, y: railY },
      { x: tgtGutterX, y: railY },
      { x: tgtGutterX, y: ty },
      { x: tx, y: ty },
    ];
    return {
      d: roundedPointsPath(pts, 7),
      mid: { x: tgtGutterX, y: (railY + ty) / 2 },
    };
  }

  function routeBridgeArc(srcBox, tgtBox) {
    const sx = srcBox.x + srcBox.width;
    const sy = srcBox.y + srcBox.height / 2;
    const tx = tgtBox.x + 12;
    const ty = tgtBox.y + tgtBox.height - 10;
    const dx = Math.max(48, Math.abs(tx - sx) * 0.42);
    const c1x = sx + dx;
    const c2x = tx - dx;
    return `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${c1x.toFixed(1)} ${sy.toFixed(1)}, ${c2x.toFixed(1)} ${ty.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`;
  }

  function syncActiveBridgeArcs(hoveredBridgeId = null) {
    const labelSvg = $("exp-edge-labels-svg");
    if (!labelSvg) return;
    const sel = expState.selection;
    const coneEdgeIds = expState.coneEdgeIds;

    labelSvg.querySelectorAll(".exp-bridge-arc-group").forEach((g) => {
      const bid = g.dataset.bridgeArcId;
      const src = g.dataset.bridgeSrc;
      const tgt = g.dataset.bridgeTgt;
      const origIds = (g.dataset.origEdges || "").split(",").filter(Boolean);
      const inCone = Boolean(coneEdgeIds && origIds.some((oid) => coneEdgeIds.has(oid)));
      const matchesSel =
        (sel?.type === "edge" && sel.id === bid) ||
        (sel?.type === "node" && (sel.id === tgt || sel.id === src || origIds.some((oid) => oid.startsWith(`${sel.id}->`))));
      const isHovered = Boolean(hoveredBridgeId && bid === hoveredBridgeId);
      const active = isHovered || matchesSel || inCone;
      g.classList.toggle("is-visible", active);
      g.classList.toggle("is-hovered", isHovered);
    });

    const layer = $("exp-nodes-layer");
    if (layer) {
      layer.querySelectorAll(".is-bridge-target-hl").forEach((el) => el.classList.remove("is-bridge-target-hl"));
      if (hoveredBridgeId) {
        const arc = labelSvg.querySelector(`[data-bridge-arc-id="${CSS.escape(hoveredBridgeId)}"]`);
        const srcId = arc?.dataset.bridgeSrc;
        if (srcId) {
          const el =
            layer.querySelector(`[data-node-id="${CSS.escape(srcId)}"]`) ||
            layer.querySelector(`[data-hist-anchor="${CSS.escape(srcId)}"]`);
          if (el) el.classList.add("is-bridge-target-hl");
        }
      }
    }
  }

  function renderSwimlaneCanvas(built, readyRunIds) {
    const { width, height, lanes, placedNodes, wires, bridges } = built;
    expState.graphBounds = { width, height };
    expState.nodePositions = new Map();

    const laneMap = new Map(lanes.map((l) => [l.id, l]));
    const dirElements = [];
    const nodeElements = [];
    const frontierBandBoxes = [];
    let frontierHasReady = false;

    for (const lane of lanes) {
      expState.nodePositions.set(lane.id, { x: lane.x, y: lane.y, width: lane.width, height: lane.height });
      dirElements.push(
        `<div class="exp-abs" style="left:${lane.x}px;top:${lane.y}px;width:${lane.width}px;height:${lane.height}px;z-index:1;">${renderSwimlaneBandHtml(
          lane
        )}</div>`
      );
    }

    for (const item of placedNodes.values()) {
      expState.nodePositions.set(item.id, { x: item.x, y: item.y, width: item.width, height: item.height });
      if (item.kind === "hist-compact-anchor") continue;
      if (item.kind === "hist-card") {
        nodeElements.push(
          `<div class="exp-abs" style="left:${item.x}px;top:${item.y}px;width:${item.width}px;height:${item.height}px;z-index:3;">${renderCollapsedHistoryCardHtml(
            item
          )}</div>`
        );
      } else if (item.kind === "node") {
        if (item.inFrontierBand) {
          frontierBandBoxes.push({ x: item.x, y: item.y, width: item.width, height: item.height });
          if (readyRunIds.has(item.id)) frontierHasReady = true;
        }
        nodeElements.push(
          `<div class="exp-abs" style="left:${item.x}px;top:${item.y}px;width:${item.width}px;height:${item.height}px;z-index:3;">${renderNodeCardHtml(
            item.node,
            item.isGhost,
            false,
            readyRunIds,
            false,
            item.bridges || []
          )}</div>`
        );
      }
    }

    const svg = $("exp-edges-svg");
    const labelSvg = $("exp-edge-labels-svg");
    for (const s of [svg, labelSvg]) {
      s.setAttribute("width", String(width));
      s.setAttribute("height", String(height));
      s.setAttribute("viewBox", `0 0 ${width} ${height}`);
    }

    const defs = `
      <defs>
        <marker id="arr-default" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--ink-faint)"/>
        </marker>
        <marker id="arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--accent)"/>
        </marker>
        <marker id="arr-info" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--info)"/>
        </marker>
        <marker id="arr-warn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--warn)"/>
        </marker>
      </defs>`;

    const edgeSvgParts = [defs];
    const labelSvgParts = [
      `<defs><marker id="arr-bridge" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--info)"/></marker></defs>`,
    ];

    // Full-height ▼ READY FRONTIER column band + vertical dashed divider line!
    if (built.frontierColX !== null && frontierBandBoxes.length > 0) {
      const lineX = built.frontierColX - 14;
      const bandW = built.colW + 28;
      const guideLabel = frontierHasReady ? "▼ READY FRONTIER" : "▼ ACTIVE FRONTIER";
      const flagW = frontierHasReady ? 120 : 124;
      edgeSvgParts.push(
        `<rect class="exp-ready-guide-band" x="${lineX.toFixed(1)}" y="24" width="${bandW.toFixed(1)}" height="${Math.max(80, height - 34).toFixed(1)}" rx="6" />` +
          `<line class="exp-ready-guide-line" x1="${lineX.toFixed(1)}" y1="24" x2="${lineX.toFixed(1)}" y2="${(height - 10).toFixed(1)}" />`
      );
      labelSvgParts.push(
        `<g class="exp-ready-guide-flag">` +
          `<rect x="${(lineX - flagW / 2).toFixed(1)}" y="3" width="${flagW}" height="20" rx="4" />` +
          `<text class="mono" x="${lineX.toFixed(1)}" y="16.5" text-anchor="middle">${guideLabel}</text>` +
          `</g>`
      );
    }

    // Primary backbone wires
    let crossIdx = 0;
    for (const meta of wires) {
      const srcBox = placedNodes.get(meta.source);
      const tgtBox = placedNodes.get(meta.target);
      if (!srcBox || !tgtBox) continue;
      const isCross = meta.sourceDir !== meta.targetDir;
      const routed = routeSwimlaneWire(meta, srcBox, tgtBox, laneMap, isCross ? crossIdx++ : 0);

      const isSelected = expState.selection?.type === "edge" && expState.selection.id === meta.id;
      const isDimmed =
        expState.coneEdgeIds &&
        !expState.coneEdgeIds.has(meta.id) &&
        !(meta.originalEdges || []).some((oe) => expState.coneEdgeIds.has(oe.id));

      let marker = "url(#arr-default)";
      if (meta.rel === "reuses" || meta.rel === "merges" || meta.rel === "merge" || meta.rel === "slerp") {
        marker = "url(#arr-accent)";
      } else if (meta.rel === "transfers_method" || meta.rel === "transplant" || meta.rel === "fixes_confound") {
        marker = "url(#arr-info)";
      } else if (meta.rel === "triggers_if") {
        marker = "url(#arr-warn)";
      }

      const cls = [
        "exp-edge-path",
        `rel-${meta.rel}`,
        meta.isMeta ? "is-meta" : "",
        isSelected ? "is-selected" : "",
        isDimmed ? "is-dimmed" : "",
      ]
        .filter(Boolean)
        .join(" ");

      edgeSvgParts.push(
        `<g class="exp-edge-group ${isDimmed ? "is-dimmed" : ""}" data-edge-id="${esc(meta.id)}">` +
          `<path class="exp-edge-hit" d="${routed.d}" />` +
          `<path class="${cls}" d="${routed.d}" marker-end="${marker}" />` +
          `</g>`
      );

      const badgeText =
        meta.rel === "triggers_if"
          ? "if"
          : meta.rel === "transfers_method"
            ? "transfer"
            : meta.isMeta && meta.count > 1
              ? `×${meta.count}`
              : "";
      if (badgeText) {
        const mid = routed.mid;
        const w = Math.max(22, badgeText.length * 6.2 + 10);
        const tip = meta.condition ? `triggers_if: ${meta.condition}` : meta.note || meta.rel;
        labelSvgParts.push(
          `<g class="exp-edge-label-hit ${isDimmed ? "is-dimmed" : ""} ${meta.rel === "triggers_if" ? "is-gate" : ""}" data-edge-id="${esc(meta.id)}">` +
            `<title>${esc(tip)}</title>` +
            `<rect class="exp-edge-pill-bg" x="${(mid.x - w / 2).toFixed(1)}" y="${(mid.y - 9).toFixed(1)}" width="${w.toFixed(1)}" height="18" rx="3"/>` +
            `<text class="exp-edge-pill-txt mono" x="${mid.x.toFixed(1)}" y="${(mid.y + 3.5).toFixed(1)}" text-anchor="middle">${esc(badgeText)}</text>` +
            `</g>`
        );
      }
    }

    // Secondary cross-lane Bridge arcs (hidden until chip hover, node selection, bridge click, or causal cone!)
    for (const b of bridges) {
      const srcBox = placedNodes.get(b.source);
      const tgtBox = placedNodes.get(b.target);
      if (!srcBox || !tgtBox) continue;
      const d = routeBridgeArc(srcBox, tgtBox);
      const origIds = (b.originalEdges || []).map((oe) => oe.id).join(",");
      labelSvgParts.push(
        `<g class="exp-bridge-arc-group" data-bridge-arc-id="${esc(b.id)}" data-bridge-src="${esc(b.source)}" data-bridge-tgt="${esc(b.target)}" data-orig-edges="${esc(origIds)}" data-edge-id="${esc(b.id)}">` +
          `<path class="exp-bridge-arc-glow" d="${d}" />` +
          `<path class="exp-bridge-arc-path" d="${d}" marker-end="url(#arr-bridge)" />` +
          `</g>`
      );
    }

    svg.innerHTML = edgeSvgParts.join("");
    labelSvg.innerHTML = labelSvgParts.join("");

    const layer = $("exp-nodes-layer");
    layer.style.width = `${width}px`;
    layer.style.height = `${height}px`;
    layer.innerHTML = dirElements.join("") + nodeElements.join("");

    $("exp-canvas-meta").textContent = `${built.visibleNodeCount} nodes · ${wires.length} wires · ${bridges.length} bridges`;

    wireCanvasInteractions(built.edgeMetaById, built.edgesList);
    syncActiveBridgeArcs(null);
    renderLegend(false);
    applyCanvasTransform();
  }

  async function renderGraphCanvas() {
    const seq = ++expState.layoutSeq;
    const isGenealogy = expState.view === "genealogy";
    const readyRunIds = getReadyRunIds();
    const built = isGenealogy ? buildGenealogyElkGraph() : buildResearchElkGraph(readyRunIds);

    if (built.isSwimlane) {
      renderSwimlaneCanvas(built, readyRunIds);
      return;
    }

    let laidOut;
    try {
      laidOut = await getElk().layout(built.elkGraph);
    } catch (err) {
      $("exp-nodes-layer").innerHTML = `<div class="exp-err">ELK layout error: ${esc(String(err))}</div>`;
      return;
    }
    if (seq !== expState.layoutSeq) return;

    const width = Math.max(600, Math.ceil((laidOut.width || 800) + 36));
    const height = Math.max(420, Math.ceil((laidOut.height || 500) + 36));
    expState.graphBounds = { width, height };
    expState.nodePositions = new Map();

    const containerOffsets = new Map([["root", { x: 0, y: 0 }]]);
    const dirElements = [];
    const nodeElements = [];
    const frontierBandBoxes = [];
    let frontierHasReady = false;

    for (const child of laidOut.children || []) {
      const absX = child.x || 0;
      const absY = child.y || 0;
      expState.nodePositions.set(child.id, { x: absX, y: absY, width: child.width, height: child.height });
      containerOffsets.set(child.id, { x: absX, y: absY });

      if (child._kind === "direction-collapsed") {
        const memberIds = child._memberIds || [];
        const isDirDimmed = Boolean(expState.coneIds && !memberIds.some((id) => expState.coneIds.has(id)));
        dirElements.push(
          `<div class="exp-abs" style="left:${absX}px;top:${absY}px;width:${child.width}px;height:${child.height}px;z-index:2;">${renderDirectionHtml(
            child._dir,
            true,
            child._frontierStats || null,
            isDirDimmed
          )}</div>`
        );
      } else if (child._kind === "direction-expanded") {
        dirElements.push(
          `<div class="exp-abs" style="left:${absX}px;top:${absY}px;width:${child.width}px;height:${child.height}px;z-index:1;">${renderDirectionHtml(
            child._dir,
            false,
            child._frontierStats || null,
            false
          )}</div>`
        );
        for (const grand of child.children || []) {
          const gx = absX + (grand.x || 0);
          const gy = absY + (grand.y || 0);
          expState.nodePositions.set(grand.id, { x: gx, y: gy, width: grand.width, height: grand.height });
          if (grand._inFrontierBand || readyRunIds.has(grand.id)) {
            frontierBandBoxes.push({ x: gx, y: gy, width: grand.width, height: grand.height });
            if (readyRunIds.has(grand.id)) frontierHasReady = true;
          }
          nodeElements.push(
            `<div class="exp-abs" style="left:${gx}px;top:${gy}px;width:${grand.width}px;height:${grand.height}px;z-index:3;">${renderNodeCardHtml(
              grand._node,
              grand._ghost,
              false,
              readyRunIds,
              Boolean(grand._showDirTag)
            )}</div>`
          );
        }
      } else if (child._kind === "node") {
        if (child._inFrontierBand || (!isGenealogy && readyRunIds.has(child.id))) {
          frontierBandBoxes.push({ x: absX, y: absY, width: child.width, height: child.height });
          if (readyRunIds.has(child.id)) frontierHasReady = true;
        }
        nodeElements.push(
          `<div class="exp-abs" style="left:${absX}px;top:${absY}px;width:${child.width}px;height:${child.height}px;z-index:3;">${renderNodeCardHtml(
            child._node,
            child._ghost,
            isGenealogy,
            readyRunIds,
            Boolean(child._showDirTag)
          )}</div>`
        );
      }
    }

    const laidEdges = [];
    const collectEdges = (graphObj, parentId) => {
      for (const e of graphObj.edges || []) {
        laidEdges.push({ elkEdge: e, containerId: e.container || parentId });
      }
      for (const c of graphObj.children || []) {
        if (c.edges?.length || c.children?.length) collectEdges(c, c.id);
      }
    };
    collectEdges(laidOut, "root");

    const svg = $("exp-edges-svg");
    const labelSvg = $("exp-edge-labels-svg");
    for (const s of [svg, labelSvg]) {
      s.setAttribute("width", String(width));
      s.setAttribute("height", String(height));
      s.setAttribute("viewBox", `0 0 ${width} ${height}`);
    }

    const defs = `
      <defs>
        <marker id="arr-default" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--ink-faint)"/>
        </marker>
        <marker id="arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--accent)"/>
        </marker>
        <marker id="arr-info" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--info)"/>
        </marker>
        <marker id="arr-warn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--warn)"/>
        </marker>
      </defs>`;

    const edgeSvgParts = [defs];
    const labelSvgParts = [];

    // Vertical "Ready / Active Frontier" guide line + subtle column band framing Partition 1.
    if (!isGenealogy && frontierBandBoxes.length > 0) {
      const minX = Math.min(...frontierBandBoxes.map((b) => b.x));
      const maxX = Math.max(...frontierBandBoxes.map((b) => b.x));
      const maxRight = Math.max(...frontierBandBoxes.map((b) => b.x + b.width));
      if (maxX - minX <= 140) {
        const lineX = Math.max(8, minX - 14);
        const bandW = Math.max(120, maxRight - lineX + 14);
        const guideLabel = frontierHasReady ? "▼ READY FRONTIER" : "▼ ACTIVE FRONTIER";
        const flagW = frontierHasReady ? 118 : 122;
        edgeSvgParts.push(
          `<rect class="exp-ready-guide-band" x="${lineX.toFixed(1)}" y="24" width="${bandW.toFixed(1)}" height="${Math.max(80, height - 34).toFixed(1)}" rx="6" />` +
            `<line class="exp-ready-guide-line" x1="${lineX.toFixed(1)}" y1="24" x2="${lineX.toFixed(1)}" y2="${(height - 10).toFixed(1)}" />`
        );
        labelSvgParts.push(
          `<g class="exp-ready-guide-flag">` +
            `<rect x="${(lineX - flagW / 2).toFixed(1)}" y="3" width="${flagW}" height="20" rx="4" />` +
            `<text class="mono" x="${lineX.toFixed(1)}" y="16.5" text-anchor="middle">${guideLabel}</text>` +
            `</g>`
        );
      }
    }

    for (const { elkEdge, containerId } of laidEdges) {
      const meta = built.edgeMetaById.get(elkEdge.id);
      if (!meta || !elkEdge.sections?.length) continue;
      const offset = containerOffsets.get(containerId) || { x: 0, y: 0 };
      const isSelected = expState.selection?.type === "edge" && expState.selection.id === meta.id;
      const isDimmed =
        expState.coneEdgeIds &&
        !expState.coneEdgeIds.has(meta.id) &&
        !(meta.originalEdges || []).some((oe) => expState.coneEdgeIds.has(oe.id));

      let marker = "url(#arr-default)";
      if (meta.rel === "reuses" || meta.rel === "merges" || meta.rel === "merge" || meta.rel === "slerp") {
        marker = "url(#arr-accent)";
      } else if (meta.rel === "transfers_method" || meta.rel === "transplant" || meta.rel === "fixes_confound") {
        marker = "url(#arr-info)";
      } else if (meta.rel === "triggers_if") {
        marker = "url(#arr-warn)";
      }

      const cls = [
        "exp-edge-path",
        `rel-${meta.rel}`,
        meta.isMeta ? "is-meta" : "",
        isSelected ? "is-selected" : "",
        isDimmed ? "is-dimmed" : "",
      ]
        .filter(Boolean)
        .join(" ");

      for (const sec of elkEdge.sections) {
        const d = roundedOrthogonalPath(sec, offset);
        edgeSvgParts.push(
          `<g class="exp-edge-group ${isDimmed ? "is-dimmed" : ""}" data-edge-id="${esc(meta.id)}">` +
            `<path class="exp-edge-hit" d="${d}" />` +
            `<path class="${cls}" d="${d}" marker-end="${marker}" />` +
            `</g>`
        );

        const badgeText = meta.isMeta
          ? meta.count > 1
            ? `×${meta.count}`
            : ""
          : meta.rel === "triggers_if"
            ? "if"
            : isGenealogy
              ? meta.rel
              : meta.rel === "transfers_method"
                ? "transfer"
                : "";
        if (badgeText) {
          const mid = sectionMidpoint(sec, offset);
          const w = Math.max(24, badgeText.length * 6.2 + 10);
          const tip = meta.condition ? `triggers_if: ${meta.condition}` : meta.note || meta.rel;
          labelSvgParts.push(
            `<g class="exp-edge-label-hit ${isDimmed ? "is-dimmed" : ""} ${meta.rel === "triggers_if" ? "is-gate" : ""}" data-edge-id="${esc(meta.id)}">` +
              `<title>${esc(tip)}</title>` +
              `<rect class="exp-edge-pill-bg" x="${(mid.x - w / 2).toFixed(1)}" y="${(mid.y - 9).toFixed(1)}" width="${w.toFixed(1)}" height="18" rx="3"/>` +
              `<text class="exp-edge-pill-txt mono" x="${mid.x.toFixed(1)}" y="${(mid.y + 3.5).toFixed(1)}" text-anchor="middle">${esc(badgeText)}</text>` +
              `</g>`
          );
        }
      }
    }
    svg.innerHTML = edgeSvgParts.join("");
    labelSvg.innerHTML = labelSvgParts.join("");

    const layer = $("exp-nodes-layer");
    layer.style.width = `${width}px`;
    layer.style.height = `${height}px`;
    layer.innerHTML = dirElements.join("") + nodeElements.join("");

    $("exp-canvas-meta").textContent = `${built.visibleNodeCount} nodes · ${built.edgesList.length} edges`;

    wireCanvasInteractions(built.edgeMetaById, built.edgesList);
    renderLegend(isGenealogy);
    applyCanvasTransform();
  }

  function wireCanvasInteractions(edgeMetaById, edgesList) {
    const layer = $("exp-nodes-layer");
    layer.querySelectorAll("[data-node-id]").forEach((el) => {
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectEntity({ type: "node", id: el.dataset.nodeId }, edgesList);
      });
    });

    layer.querySelectorAll("[data-toggle-dir]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const dirId = btn.dataset.toggleDir;
        if (expState.collapsedDirs.has(dirId)) expState.collapsedDirs.delete(dirId);
        else expState.collapsedDirs.add(dirId);
        expState.foldMode = "custom";
        updateFoldModeButton();
        renderGraphCanvas().then(fitGraphToViewport);
      });
    });

    layer.querySelectorAll("[data-jump-dir]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectEntity({ type: "direction", id: btn.dataset.jumpDir }, edgesList);
      });
    });

    layer.querySelectorAll("[data-inspect-dir]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectEntity({ type: "direction", id: btn.dataset.inspectDir }, edgesList);
      });
    });

    layer.querySelectorAll("[data-open-doc]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        openDocDrawer(btn.dataset.openDoc);
      });
    });

    layer.querySelectorAll("[data-bridge-id]").forEach((btn) => {
      const bid = btn.dataset.bridgeId;
      btn.addEventListener("mouseenter", () => syncActiveBridgeArcs(bid));
      btn.addEventListener("mouseleave", () => syncActiveBridgeArcs(null));
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const meta = edgeMetaById.get(bid);
        if (meta) selectEntity({ type: "edge", id: meta.id, edgeObj: meta }, edgesList);
      });
    });

    layer.querySelectorAll(".exp-hist-card").forEach((el) => {
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectEntity({ type: "direction", id: el.dataset.histCard }, edgesList);
      });
    });

    layer.querySelectorAll(".exp-lane.is-compact").forEach((el) => {
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectEntity({ type: "direction", id: el.dataset.dirId }, edgesList);
      });
    });

    layer.querySelectorAll(".exp-dir-collapsed").forEach((el) => {
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectEntity({ type: "direction", id: el.dataset.dirId }, edgesList);
      });
    });

    const wireEdgeClicks = (root) => {
      root.querySelectorAll("[data-edge-id]").forEach((g) => {
        g.addEventListener("click", (ev) => {
          ev.stopPropagation();
          const meta = edgeMetaById.get(g.dataset.edgeId);
          if (meta) selectEntity({ type: "edge", id: meta.id, edgeObj: meta }, edgesList);
        });
      });
    };
    wireEdgeClicks($("exp-edges-svg"));
    wireEdgeClicks($("exp-edge-labels-svg"));
  }

  function renderLegend(isGenealogy) {
    const legend = $("exp-legend");
    const primary = expState.data?.project?.primary_metric || "primary_metric";
    const activeEv = expState.data?.project?.active_eval_version || "active";
    if (isGenealogy) {
      legend.innerHTML = `
        <span class="lg-item" title="Weight fine-tune derived directly from a single parent checkpoint"><i class="lg-line solid"></i> finetune</span>
        <span class="lg-item" title="Multi-parent weight-space merge (e.g. WiSE-FT, SLERP, TIES)"><i class="lg-line accent"></i> merge / slerp</span>
        <span class="lg-item" title="Cross-model component transplant (e.g. donor ViT + Procrustes) or LoRA adapter"><i class="lg-line info-dot"></i> transplant / adapter</span>
        <span class="lg-item" title="Auto-computed: highest-scoring non-confounded model on ${esc(primary)} (${esc(activeEv)}) per base model"><span class="exp-star">★</span> frontier</span>
        <span class="lg-item" title="Auto-computed MAP-Elites champion on a secondary capability niche (frontier_axes)"><span class="exp-niche-pip">◆</span> niche</span>`;
      return;
    }
    legend.innerHTML = `
      <span class="lg-item" title="Verified Win: beats control cleanly on primary metric + retention guardrails"><i class="lg-dot ep-verified_win"></i> verified_win</span>
      <span class="lg-item" title="Stepping Stone: loses overall or incomplete, but wins a diagnostic/capability niche worth preserving"><i class="lg-dot ep-stepping_stone"></i> stepping_stone</span>
      <span class="lg-item" title="Conditional Kill: failed under a named constraint (e.g. step budget) — revivable if protocol.revive_if holds"><i class="lg-dot ep-conditional_kill"></i> conditional_kill</span>
      <span class="lg-item" title="Confounded: bug, data flaw, or provider warp invalidated the test; does NOT count against the hypothesis"><i class="lg-dot ep-confounded"></i> confounded</span>
      <span class="lg-item" title="Falsified: clean null/regression under a verified unconfounded protocol or hard structural invariant"><i class="lg-dot ep-falsified"></i> falsified</span>
      <span class="lg-item" title="Currently Running: experiment active right now"><i class="lg-dot ep-running"></i> running</span>
      <span class="lg-item" title="Ready to Run: planned/conditional experiment whose upstream dependencies are all completed"><i class="lg-dot ep-ready"></i> ready</span>
      <span class="lg-item" title="Planned / Conditional: future experiment waiting on upstream runs or gate conditions"><i class="lg-dot is-planned"></i> planned</span>
      <span class="lg-item" title="Auto-computed Active-Base Frontier Champion on ${esc(primary)} (${esc(activeEv)})"><span class="exp-star">★</span> frontier</span>
      <span class="lg-item" title="Auto-computed Per-Niche MAP-Elites Champion (frontier_axes in project.yaml)"><span class="exp-niche-pip">◆</span> niche</span>
      <span class="lg-item" title="Reuses or merges methodology/weights from one or more parent experiments"><i class="lg-line accent"></i> reuses / merges</span>
      <span class="lg-item" title="Transfers a methodology/recipe discovered on another base model"><i class="lg-line info-dot"></i> transfer</span>
      <span class="lg-item" title="Conditional gate edge: downstream run unlocks only if the trigger condition holds"><i class="lg-line warn-dash"></i> triggers_if</span>
      <span class="lg-item" title="Secondary cross-lane citation (reuses, uses_data, fixes_confound): hover chip to trace bridge arc, click to inspect"><span class="exp-lg-bridge mono">⇠ D##</span> bridge</span>`;
  }

  /* ==================== PAN / ZOOM VIEWPORT ==================== */

  function applyCanvasTransform() {
    const stage = $("exp-canvas-stage");
    if (!stage) return;
    const { x, y, scale } = expState.transform;
    stage.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) scale(${scale.toFixed(3)})`;
  }

  function fitGraphToViewport() {
    const vp = $("exp-canvas-viewport");
    if (!vp) return;
    const vw = vp.clientWidth || 900;
    const vh = vp.clientHeight || 580;
    const gw = expState.graphBounds.width || 900;
    const gh = expState.graphBounds.height || 580;
    const scale = Math.max(0.26, Math.min(1.12, Math.min((vw - 24) / gw, (vh - 24) / gh)));
    const x = Math.max(12, (vw - gw * scale) / 2);
    const y = Math.max(12, (vh - gh * scale) / 2);
    expState.transform = { x, y, scale };
    applyCanvasTransform();
  }

  function centerOnEntity(id) {
    const box = expState.nodePositions.get(id);
    const vp = $("exp-canvas-viewport");
    if (!box || !vp) return;
    const vw = vp.clientWidth || 900;
    const vh = vp.clientHeight || 580;
    const scale = Math.max(0.75, Math.min(1.08, expState.transform.scale));
    expState.transform = {
      scale,
      x: vw / 2 - (box.x + box.width / 2) * scale,
      y: vh / 2 - (box.y + box.height / 2) * scale,
    };
    applyCanvasTransform();
  }

  function initPanZoom() {
    const vp = $("exp-canvas-viewport");
    if (!vp) return;
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let origX = 0;
    let origY = 0;

    vp.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;
      if (ev.target.closest(".exp-node, .exp-dir-collapsed, .exp-floating-tools, button")) return;
      dragging = true;
      startX = ev.clientX;
      startY = ev.clientY;
      origX = expState.transform.x;
      origY = expState.transform.y;
      vp.classList.add("is-dragging");
    });

    window.addEventListener("mousemove", (ev) => {
      if (!dragging) return;
      expState.transform.x = origX + (ev.clientX - startX);
      expState.transform.y = origY + (ev.clientY - startY);
      applyCanvasTransform();
    });

    window.addEventListener("mouseup", () => {
      if (!dragging) return;
      dragging = false;
      vp.classList.remove("is-dragging");
    });

    vp.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const rect = vp.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const factor = ev.deltaY < 0 ? 1.12 : 0.89;
        const oldScale = expState.transform.scale;
        const nextScale = Math.max(0.22, Math.min(2.2, oldScale * factor));
        expState.transform.x = mx - ((mx - expState.transform.x) / oldScale) * nextScale;
        expState.transform.y = my - ((my - expState.transform.y) / oldScale) * nextScale;
        expState.transform.scale = nextScale;
        applyCanvasTransform();
      },
      { passive: false }
    );
  }

  /* ==================== INSPECTOR PANEL ==================== */

  function selectEntity(sel, edgesList = null) {
    expState.selection = sel;
    if (sel.type === "node" || sel.type === "direction") {
      if (window.HaloDashboard) window.HaloDashboard.setExperimentHash(sel.id);
    }
    renderInspector();
    if (expState.view !== "state") {
      const layer = $("exp-nodes-layer");
      layer.querySelectorAll(".is-selected").forEach((el) => el.classList.remove("is-selected"));
      if (sel.type === "node") {
        const el = layer.querySelector(`[data-node-id="${CSS.escape(sel.id)}"]`);
        if (el) el.classList.add("is-selected");
      } else if (sel.type === "direction") {
        const el = layer.querySelector(`[data-dir-id="${CSS.escape(sel.id)}"]`);
        if (el) el.classList.add("is-selected");
      }
      $("exp-edges-svg")
        .querySelectorAll(".exp-edge-path.is-selected")
        .forEach((el) => el.classList.remove("is-selected"));
      if (sel.type === "edge") {
        const g = $("exp-edges-svg").querySelector(`[data-edge-id="${CSS.escape(sel.id)}"] .exp-edge-path`);
        if (g) g.classList.add("is-selected");
      }
      syncActiveBridgeArcs(null);
    }
    void edgesList;
  }

  function applyCausalCone(nodeId) {
    const edges = expState.view === "genealogy" ? expState.data.model_edges : expState.data.research_edges;
    const cone = computeCausalCone(nodeId, edges);
    expState.coneIds = cone.nodes;
    expState.coneEdgeIds = cone.edges;
    $("exp-btn-clear-focus").hidden = false;
    renderGraphCanvas().then(() => centerOnEntity(nodeId));
  }

  function clearCausalCone() {
    expState.coneIds = null;
    expState.coneEdgeIds = null;
    $("exp-btn-clear-focus").hidden = true;
    if (expState.view !== "state") renderGraphCanvas();
  }

  function renderInspector() {
    const panel = $("exp-inspector");
    const sel = expState.selection;
    if (!sel || !expState.data?.available) {
      panel.innerHTML = `<div class="exp-inspector-empty">Select a node, direction, or edge to inspect its hypothesis, protocol, bound metrics, and research notes.</div>`;
      return;
    }

    if (sel.type === "direction") {
      renderDirectionInspector(panel, getDirMap().get(sel.id));
      return;
    }
    if (sel.type === "edge") {
      renderEdgeInspector(panel, sel.edgeObj);
      return;
    }
    renderNodeInspector(panel, getNodeMap().get(sel.id));
  }

  function findCompareRunIdForNode(node, taskId) {
    const nodeMap = getNodeMap();
    const prefIds = [node.protocol?.control, node.root_base, expState.data.project.active_base].filter(Boolean);
    for (const refId of prefIds) {
      if (refId === node.id) continue;
      const refNode = nodeMap.get(refId);
      if (!refNode) continue;
      const m = refNode.metrics?.[taskId];
      if (m?.run_id) return m.run_id;
    }
    return null;
  }

  function renderNodeInspector(panel, node) {
    if (!node) return;
    const data = expState.data;
    const nodeMap = getNodeMap();
    const children = data.research_edges.filter((e) => e.source === node.id);
    const runIds = (node.eval_runs || []).map((r) => r.run_id);
    const overview = window.HaloDashboard?.getOverview();
    const validRunSet = new Set((overview?.runs || []).map((r) => r.run_id));
    const availableRuns = runIds.filter((id) => validRunSet.has(id));
    const isPinned = availableRuns.length > 0 && availableRuns.every((id) => window.HaloDashboard?.isRunVisible(id));

    const proto = node.protocol || {};
    const metricEntries = Object.values(node.metrics || {});
    const dir = getDirMap().get(node.direction);
    const showCtrlCol = Boolean(proto.control && proto.control !== node.root_base && metricEntries.some((m) => m.delta_vs_control));

    const actionsHtml = `
      <div class="exp-insp-actions">
        <button class="btn btn-secondary btn-xs" id="insp-btn-cone" type="button">Highlight Cone</button>
        ${
          availableRuns.length
            ? `<button class="btn btn-secondary btn-xs" id="insp-btn-overview" type="button">Compare in Overview →</button>
               <button class="btn btn-ghost btn-xs" id="insp-btn-pin" type="button">${isPinned ? "Unpin Overview" : "Pin in Overview"}</button>`
            : ""
        }
      </div>`;

    const verdictBanner = node.verdict_reason
      ? `<div class="exp-verdict-banner ep-${esc(node.epistemic)}"><strong>Verdict (${esc(node.epistemic)}):</strong> ${esc(node.verdict_reason)}</div>`
      : "";

    const protoRows = [
      proto.hypothesis ? `<div class="exp-kv"><span>Hypothesis</span><div>${esc(proto.hypothesis)}</div></div>` : "",
      proto.control
        ? `<div class="exp-kv"><span>Control</span><div><button class="exp-inline-ref mono" data-jump-id="${esc(proto.control)}" type="button">${esc(proto.control)}</button> ${esc(nodeMap.get(proto.control)?.title || "")}</div></div>`
        : "",
      proto.data_split ? `<div class="exp-kv"><span>Data / Split</span><div>${esc(proto.data_split)}</div></div>` : "",
      proto.primary_metric ? `<div class="exp-kv"><span>Primary Metric</span><div>${esc(proto.primary_metric)}</div></div>` : "",
      proto.decision_rule ? `<div class="exp-kv"><span>Decision Rule</span><div>${esc(proto.decision_rule)}</div></div>` : "",
      proto.revive_if
        ? `<div class="exp-kv is-warn-box"><span>Revive If</span><div>${esc(proto.revive_if)}</div></div>`
        : "",
      proto.rescue_attempt > 0
        ? `<div class="exp-kv is-crit-box"><span>Rescue Override</span><div>Attempt #${proto.rescue_attempt} (anti-sunk-cost audit active)</div></div>`
        : "",
      proto.confounder_risks?.length
        ? `<div class="exp-kv"><span>Confounder Risks</span><ul>${proto.confounder_risks.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>`
        : "",
      proto.choices?.length
        ? `<div class="exp-kv"><span>Choices Made</span><ul>${proto.choices.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>`
        : "",
    ]
      .filter(Boolean)
      .join("");

    const metricsTable = metricEntries.length
      ? `
        <div class="exp-insp-section">
          <h4>Bound Metrics (Auto-Parsed)</h4>
          <table class="exp-insp-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th style="text-align:right">Val</th>
                ${showCtrlCol ? `<th style="text-align:right" title="Delta vs Control ${esc(proto.control)}">Δ ${esc(proto.control)}</th>` : ""}
                <th style="text-align:right">Δ Base</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              ${metricEntries
                .map((m) => {
                  const canInspect = Boolean(m.task_id && m.run_id && validRunSet.has(m.run_id));
                  const inspectBtn = canInspect
                    ? `<button class="exp-mini-link" data-deepdive-task="${esc(m.task_id)}" data-deepdive-run="${esc(m.run_id)}" type="button">Deep-dive →</button>`
                    : `<span class="exp-src-tag mono" title="${esc(m.source)}">${m.external ? "ext" : esc(m.eval_version)}</span>`;
                  const hib = m.higher_is_better !== false;
                  const dirHint = hib ? "" : ` <span class="exp-src-tag" title="Lower is better">↓</span>`;
                  return `
                    <tr>
                      <td title="${esc(m.source)}">${esc(m.label)}${dirHint}</td>
                      <td class="mono" style="text-align:right">${esc(fmtMetricValue(m.value, m.fmt))}</td>
                      ${showCtrlCol ? `<td class="mono" style="text-align:right">${fmtDeltaBadge(m.delta_vs_control, m.fmt, hib) || "—"}</td>` : ""}
                      <td class="mono" style="text-align:right">${fmtDeltaBadge(m.delta_vs_base, m.fmt, hib) || "—"}</td>
                      <td style="text-align:right">${inspectBtn}</td>
                    </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>`
      : "";

    const ckptsHtml = node.checkpoints?.length
      ? `
        <div class="exp-insp-section">
          <h4>Intermediate Checkpoints</h4>
          <ul class="exp-rel-list">
            ${node.checkpoints
              .map((c) => {
                const kv = Object.entries(c.metrics || {})
                  .map(([k, v]) => `${k}=${typeof v === "number" ? v.toFixed(3) : v}`)
                  .join(" · ");
                return `<li><strong class="mono">${esc(c.label)}</strong>${c.step ? ` (step ${c.step})` : ""}${kv ? ` — <span class="mono">${esc(kv)}</span>` : ""}${c.note ? `<div class="subtle-note">${esc(c.note)}</div>` : ""}</li>`;
              })
              .join("")}
          </ul>
        </div>`
      : "";

    const lineageHtml = `
      <div class="exp-insp-section">
        <h4>Lineage</h4>
        ${
          node.parents?.length
            ? `<div class="exp-sub-lbl">Research Parents</div><ul class="exp-rel-list">${node.parents
                .map(
                  (e) =>
                    `<li><button class="exp-inline-ref mono" data-jump-id="${esc(e.id)}" type="button">${esc(e.id)}</button> <span class="exp-rel-pill mono">${esc(e.rel)}</span> ${esc(e.note || e.condition || "")}</li>`
                )
                .join("")}</ul>`
            : ""
        }
        ${
          children.length
            ? `<div class="exp-sub-lbl">Derived / Downstream</div><ul class="exp-rel-list">${children
                .map(
                  (e) =>
                    `<li><button class="exp-inline-ref mono" data-jump-id="${esc(e.target)}" type="button">${esc(e.target)}</button> <span class="exp-rel-pill mono">${esc(e.rel)}</span> ${esc(nodeMap.get(e.target)?.title || "")}</li>`
                )
                .join("")}</ul>`
            : ""
        }
        ${
          node.model_lineage
            ? `<div class="exp-sub-lbl">Model Weights (${esc(node.model_lineage.relation)})</div>
               <div class="exp-kv-inline mono">${(node.model_lineage.parents || [])
                 .map((p) => `<button class="exp-inline-ref mono" data-jump-id="${esc(p)}" type="button">${esc(p)}</button>`)
                 .join(" + ") || "root"}</div>
               ${node.model_lineage.recipe ? `<div class="subtle-note mono">recipe: ${esc(node.model_lineage.recipe)}</div>` : ""}
               ${node.model_lineage.checkpoint ? `<div class="subtle-note mono">ckpt: ${esc(node.model_lineage.checkpoint)}</div>` : ""}`
            : ""
        }
      </div>`;

    const allDocs = [...new Set([...(node.docs || []), ...(dir?.docs || [])])];
    const docsHtml = allDocs.length
      ? `
        <div class="exp-insp-section">
          <h4>Linked Research Notes</h4>
          <div class="exp-doc-links">
            ${allDocs
              .map(
                (doc) =>
                  `<button class="exp-doc-btn mono" data-open-doc="${esc(doc)}" type="button">📄 ${esc(doc)}</button>`
              )
              .join("")}
          </div>
        </div>`
      : "";

    panel.innerHTML = `
      <div class="exp-insp-head">
        <div class="exp-insp-id-row mono">
          <strong>${esc(node.id)}</strong>
          ${node.aliases?.map((a) => `<span class="exp-alias">${esc(a)}</span>`).join("") || ""}
          <button class="exp-inline-ref" data-jump-id="${esc(node.direction)}" type="button">${esc(node.direction)}</button>
        </div>
        <h3>${esc(node.title)}</h3>
        <div class="exp-insp-badges">
          <span class="badge mono">${esc(node.kind)}</span>
          <span class="badge mono">${esc(node.status)}</span>
          <span class="exp-ep-pill ep-${esc(node.epistemic)}">${esc(node.epistemic)}</span>
          <span class="badge mono">${esc(node.scope)}</span>
          ${node.cost_usd !== null && node.cost_usd !== undefined ? `<span class="badge mono">$${Number(node.cost_usd).toFixed(2)}</span>` : ""}
        </div>
      </div>
      ${verdictBanner}
      ${actionsHtml}
      ${metricsTable}
      ${protoRows ? `<div class="exp-insp-section"><h4>Protocol &amp; Hypothesis</h4>${protoRows}</div>` : ""}
      ${ckptsHtml}
      ${node.body ? `<div class="exp-insp-section"><h4>Notes</h4><div class="md-body exp-insp-md">${renderMarkdown(node.body)}</div></div>` : ""}
      ${lineageHtml}
      ${docsHtml}`;

    const coneBtn = $("insp-btn-cone");
    if (coneBtn) coneBtn.addEventListener("click", () => applyCausalCone(node.id));

    const ovBtn = $("insp-btn-overview");
    if (ovBtn) {
      ovBtn.addEventListener("click", () => {
        const compareBaseId = node.protocol?.control || node.root_base || data.project.active_base;
        const baseNode = compareBaseId ? nodeMap.get(compareBaseId) : null;
        const baseRuns = (baseNode?.eval_runs || []).map((r) => r.run_id).filter((id) => validRunSet.has(id));
        const selected = [...new Set([...baseRuns, ...availableRuns])];
        window.HaloDashboard?.openOverviewWithRuns(selected, baseRuns[0] || availableRuns[0]);
      });
    }

    const pinBtn = $("insp-btn-pin");
    if (pinBtn) {
      pinBtn.addEventListener("click", () => {
        const pinnedNow = window.HaloDashboard?.togglePinRuns(availableRuns);
        pinBtn.textContent = pinnedNow ? "Unpin Overview" : "Pin in Overview";
      });
    }

    panel.querySelectorAll("[data-deepdive-task]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const taskId = btn.dataset.deepdiveTask;
        const focusRun = btn.dataset.deepdiveRun;
        const compareRun = findCompareRunIdForNode(node, taskId);
        window.HaloDashboard?.openDatasetDeepDive(taskId, focusRun, compareRun);
      });
    });

    panel.querySelectorAll("[data-open-doc]").forEach((btn) => {
      btn.addEventListener("click", () => openDocDrawer(btn.dataset.openDoc));
    });
    wireMarkdownInteractiveLinks(panel);
  }

  function renderDirectionInspector(panel, dir) {
    if (!dir) return;
    const capPct =
      dir.budget_cap_usd && dir.budget_cap_usd > 0 ? Math.min(100, (dir.spend_usd / dir.budget_cap_usd) * 100) : null;
    const members = expState.data.nodes.filter((n) => n.direction === dir.id);

    panel.innerHTML = `
      <div class="exp-insp-head">
        <div class="exp-insp-id-row mono">
          <strong>${esc(dir.id)}</strong>
          <span class="badge">${esc(dir.status)}</span>
          <span class="badge">${esc(dir.scope)}</span>
        </div>
        <h3>${esc(dir.title)}</h3>
      </div>
      <div class="exp-insp-actions">
        <button class="btn btn-secondary btn-xs" id="insp-toggle-fold" type="button">
          ${expState.collapsedDirs.has(dir.id) ? "Expand Subgraph" : "Collapse Subgraph"}
        </button>
      </div>
      <div class="exp-insp-section">
        <h4>Budget &amp; Stop Guardrail</h4>
        <div class="exp-kv"><span>Spend</span><div class="mono">$${dir.spend_usd.toFixed(2)}${dir.budget_cap_usd !== null ? ` / $${dir.budget_cap_usd.toFixed(0)} cap` : ""} · ${dir.wins_count} wins · ${dir.stepping_stones_count} stepping stones · ${dir.rescue_count} rescue overrides</div></div>
        ${
          capPct !== null
            ? `<div class="exp-budget-bar"><div class="exp-budget-fill ${capPct >= 90 ? "is-high" : ""}" style="width:${capPct.toFixed(0)}%"></div></div>`
            : ""
        }
        ${dir.stop_if ? `<div class="exp-kv is-warn-box"><span>Stop / Change Mind If</span><div>${esc(dir.stop_if)}</div></div>` : ""}
      </div>
      <div class="exp-insp-section">
        <h4>Distilled Insights (${dir.insights.length})</h4>
        ${
          dir.insights.length
            ? `<ul class="exp-insight-list">${dir.insights
                .map(
                  (ins) => `
                  <li class="${ins.scope_matches_active ? "" : "is-other-scope"}">
                    <span class="exp-scope-pill mono">${esc(ins.scope)}</span>
                    ${esc(ins.text)}
                    <div class="exp-insight-refs">
                      ${ins.evidence.map((eid) => `<button class="exp-inline-ref mono" data-jump-id="${esc(eid)}" type="button">${esc(eid)}</button>`).join(" ")}
                      ${ins.doc ? `<button class="exp-mini-link mono" data-open-doc="${esc(ins.doc)}" type="button">Doc ↗</button>` : ""}
                    </div>
                  </li>`
                )
                .join("")}</ul>`
            : `<p class="subtle-note">No insights recorded yet.</p>`
        }
      </div>
      <div class="exp-insp-section">
        <h4>Research Notes (${dir.docs.length})</h4>
        <div class="exp-doc-links">
          ${dir.docs.map((doc) => `<button class="exp-doc-btn mono" data-open-doc="${esc(doc)}" type="button">📄 ${esc(doc)}</button>`).join("") || `<span class="subtle-note">None linked.</span>`}
        </div>
      </div>
      <div class="exp-insp-section">
        <h4>Nodes in ${esc(dir.id)} (${members.length})</h4>
        <ul class="exp-rel-list">
          ${members
            .map(
              (n) =>
                `<li><button class="exp-inline-ref mono" data-jump-id="${esc(n.id)}" type="button">${esc(n.id)}</button> <span class="exp-ep-pill ep-${esc(n.epistemic)}">${esc(n.epistemic)}</span> ${esc(n.title)}</li>`
            )
            .join("")}
        </ul>
      </div>`;

    $("insp-toggle-fold").addEventListener("click", () => {
      if (expState.collapsedDirs.has(dir.id)) expState.collapsedDirs.delete(dir.id);
      else expState.collapsedDirs.add(dir.id);
      expState.foldMode = "custom";
      updateFoldModeButton();
      renderGraphCanvas().then(fitGraphToViewport);
      renderDirectionInspector(panel, dir);
    });
    panel.querySelectorAll("[data-open-doc]").forEach((btn) => {
      btn.addEventListener("click", () => openDocDrawer(btn.dataset.openDoc));
    });
    wireMarkdownInteractiveLinks(panel);
  }

  function renderEdgeInspector(panel, meta) {
    if (!meta) return;
    const orig = meta.originalEdges || [];
    panel.innerHTML = `
      <div class="exp-insp-head">
        <div class="exp-insp-id-row mono">
          <button class="exp-inline-ref" data-jump-id="${esc(meta.source)}" type="button">${esc(meta.source)}</button>
          <span>→</span>
          <button class="exp-inline-ref" data-jump-id="${esc(meta.target)}" type="button">${esc(meta.target)}</button>
        </div>
        <h3>${meta.isMeta ? `Aggregated Links (×${meta.count})` : `Edge: ${esc(meta.rel)}`}</h3>
      </div>
      <div class="exp-insp-section">
        <h4>Hypothesis &amp; Methodology</h4>
        <ul class="exp-rel-list">
          ${orig
            .map(
              (e) =>
                `<li><button class="exp-inline-ref mono" data-jump-id="${esc(e.source)}" type="button">${esc(e.source)}</button> → <button class="exp-inline-ref mono" data-jump-id="${esc(e.target)}" type="button">${esc(e.target)}</button> <span class="exp-rel-pill mono">${esc(e.rel || e.relation)}</span>${e.condition ? `<div class="exp-kv is-warn-box"><span>Gate</span><div>if ${esc(e.condition)}</div></div>` : ""}${e.note ? `<div>${esc(e.note)}</div>` : ""}</li>`
            )
            .join("")}
        </ul>
      </div>`;
    wireMarkdownInteractiveLinks(panel);
  }

  /* ==================== PROJECT STATE VIEW, FOCUS MODE & SEARCH ==================== */

  function renderStateView() {
    const body = $("exp-state-body");
    if (!body || !expState.data?.available) return;
    body.innerHTML = renderMarkdown(expState.data.state_markdown || "");
    wireMarkdownInteractiveLinks(body);
  }

  async function openStateAtSection(sectionSlug) {
    await setView("state");
    requestAnimationFrame(() => {
      const wrap = $("exp-state-wrap");
      const heading = $("exp-state-body")?.querySelector(`#${CSS.escape(sectionSlug)}`);
      if (heading && wrap) {
        heading.scrollIntoView({ behavior: "smooth", block: "start" });
        heading.classList.remove("is-flash");
        void heading.offsetWidth;
        heading.classList.add("is-flash");
      }
    });
  }

  function toggleFocusMode(forceVal = null) {
    expState.focusMode = forceVal !== null ? Boolean(forceVal) : !expState.focusMode;
    document.body.classList.toggle("is-exp-focus", expState.focusMode);
    const btn = $("exp-btn-focus-mode");
    if (btn) {
      btn.textContent = expState.focusMode ? "✕ Exit Focus" : "⛶ Focus";
      btn.classList.toggle("is-active-focus", expState.focusMode);
    }
    if (expState.view !== "state") {
      requestAnimationFrame(() => fitGraphToViewport());
    }
  }

  async function setView(nextView) {
    expState.view = nextView;
    document.querySelectorAll(".exp-view-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.view === nextView);
    });
    const isState = nextView === "state";
    $("exp-graph-wrap").hidden = isState;
    $("exp-state-wrap").hidden = !isState;
    $("exp-btn-fold-mode").disabled = nextView !== "research";
    $("exp-btn-fit").disabled = isState;
    if (!isState) {
      await renderGraphCanvas();
      fitGraphToViewport();
    }
  }

  async function renderActiveView() {
    if (expState.view === "state") {
      renderStateView();
      return;
    }
    await renderGraphCanvas();
    fitGraphToViewport();
  }

  async function focusEntity(id, highlightCone = false) {
    if (!expState.data?.available || !id) return;
    const upper = id.toUpperCase();
    const dir = getDirMap().get(upper);
    if (dir) {
      if (expState.view === "state") await setView("research");
      selectEntity({ type: "direction", id: dir.id });
      centerOnEntity(dir.id);
      return;
    }
    const node = getNodeMap().get(upper);
    if (!node) return;
    if (expState.view === "state") {
      await setView("research");
    }
    // If the searched/jumped node is currently hidden by modelFilter, switch cleanly to All Models.
    if (!nodePassesFilter(node)) {
      expState.modelFilter = "all";
      $("exp-filter-model").value = "all";
      await renderGraphCanvas();
    }
    if (expState.view === "research" && !expState.nodePositions.has(node.id) && expState.collapsedDirs.has(node.direction)) {
      expState.collapsedDirs.delete(node.direction);
      expState.foldMode = "custom";
      updateFoldModeButton();
      await renderGraphCanvas();
    }
    selectEntity({ type: "node", id: node.id });
    if (highlightCone) {
      applyCausalCone(node.id);
    } else {
      centerOnEntity(node.id);
    }
  }

  function runSearch(query) {
    const box = $("exp-search-results");
    const q = query.trim().toLowerCase();
    if (!q || !expState.data?.available) {
      box.hidden = true;
      box.innerHTML = "";
      return;
    }
    const hits = [];
    for (const n of expState.data.nodes) {
      const hay = [
        n.id,
        ...(n.aliases || []),
        n.title,
        n.direction,
        n.protocol?.hypothesis || "",
        n.verdict_reason || "",
      ]
        .join(" ")
        .toLowerCase();
      if (hay.includes(q)) {
        hits.push({
          id: n.id,
          label: `${n.id}${n.aliases?.length ? ` (${n.aliases[0]})` : ""}`,
          sub: n.title,
          tag: n.epistemic,
        });
      }
    }
    for (const d of expState.data.directions) {
      const hay = [d.id, d.title, ...(d.insights || []).map((i) => i.text)].join(" ").toLowerCase();
      if (hay.includes(q)) {
        hits.push({ id: d.id, label: d.id, sub: d.title, tag: "direction" });
      }
    }
    if (!hits.length) {
      box.innerHTML = `<div class="exp-search-empty">No matching E### / D## / insight</div>`;
      box.hidden = false;
      return;
    }
    box.innerHTML = hits
      .slice(0, 12)
      .map(
        (h) => `
        <button class="exp-search-item" data-hit-id="${esc(h.id)}" type="button">
          <span class="mono"><strong>${esc(h.label)}</strong></span>
          <span class="exp-search-sub">${esc(h.sub)}</span>
          <span class="exp-kind-pill mono">${esc(h.tag)}</span>
        </button>`
      )
      .join("");
    box.hidden = false;
    box.querySelectorAll("[data-hit-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        box.hidden = true;
        $("exp-search-input").value = "";
        focusEntity(btn.dataset.hitId, true);
      });
    });
  }

  /* ==================== INIT & EVENT WIRING ==================== */

  function initEvents() {
    document.querySelectorAll(".exp-view-btn").forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.view));
    });

    $("exp-filter-model").addEventListener("change", (ev) => {
      expState.modelFilter = ev.target.value;
      clearCausalCone();
      renderActiveView();
    });

    $("exp-filter-eval").addEventListener("change", (ev) => {
      expState.evalFilter = ev.target.value;
      renderActiveView();
    });

    $("exp-toggle-planned").addEventListener("change", (ev) => {
      expState.showPlanned = ev.target.checked;
      if (expState.foldMode === "default") applyFoldMode("default", false);
      renderActiveView();
    });

    $("exp-toggle-probes").addEventListener("change", (ev) => {
      expState.showProbes = ev.target.checked;
      renderActiveView();
    });

    $("exp-btn-fold-mode").addEventListener("click", cycleFoldMode);
    $("exp-btn-fit").addEventListener("click", fitGraphToViewport);
    $("exp-btn-clear-focus").addEventListener("click", clearCausalCone);
    $("exp-btn-focus-mode").addEventListener("click", () => toggleFocusMode());

    $("exp-zoom-in").addEventListener("click", () => {
      expState.transform.scale = Math.min(2.2, expState.transform.scale * 1.2);
      applyCanvasTransform();
    });
    $("exp-zoom-out").addEventListener("click", () => {
      expState.transform.scale = Math.max(0.22, expState.transform.scale / 1.2);
      applyCanvasTransform();
    });
    $("exp-zoom-reset").addEventListener("click", fitGraphToViewport);

    const searchIn = $("exp-search-input");
    searchIn.addEventListener("input", (ev) => runSearch(ev.target.value));
    searchIn.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        const first = $("exp-search-results").querySelector("[data-hit-id]");
        if (first) first.click();
      } else if (ev.key === "Escape") {
        $("exp-search-results").hidden = true;
        searchIn.blur();
      }
    });

    $("doc-drawer-close").addEventListener("click", closeDocDrawer);
    $("doc-drawer-backdrop").addEventListener("click", closeDocDrawer);

    document.addEventListener("keydown", (ev) => {
      const pageExp = $("page-experiments");
      if (!pageExp || pageExp.hidden) return;
      const inInput = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName || "");
      if ((ev.key === "/" && !inInput) || ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k")) {
        ev.preventDefault();
        searchIn.focus();
        searchIn.select();
      } else if (ev.key.toLowerCase() === "f" && !inInput && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
        ev.preventDefault();
        toggleFocusMode();
      } else if (ev.key === "Escape") {
        if (!$("doc-drawer").hidden) {
          closeDocDrawer();
        } else if (!$("exp-search-results").hidden) {
          $("exp-search-results").hidden = true;
        } else if (expState.coneIds) {
          clearCausalCone();
        } else if (expState.focusMode) {
          toggleFocusMode(false);
        }
      }
    });

    document.addEventListener("click", (ev) => {
      if (!ev.target.closest(".exp-search-wrap")) {
        $("exp-search-results").hidden = true;
      }
    });

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      const pageExp = $("page-experiments");
      if (!pageExp || pageExp.hidden || expState.view === "state") return;
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => fitGraphToViewport(), 120);
    });

    initPanZoom();
  }

  window.HaloExperiments = {
    activate: async (targetId = null) => {
      await loadExperiments(false);
      if (targetId && expState.data?.available) {
        await focusEntity(targetId, false);
      } else if (expState.data?.available && expState.view !== "state") {
        requestAnimationFrame(() => fitGraphToViewport());
      }
    },
    reload: async () => {
      if (expState.loaded) {
        await loadExperiments(true);
        if (expState.selection) renderInspector();
      }
    },
    openDoc: openDocDrawer,
  };

  initEvents();
})();
