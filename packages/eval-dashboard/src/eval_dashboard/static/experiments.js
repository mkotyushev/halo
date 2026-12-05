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

  function cardHeightForNode(node, isGhost) {
    if (isGhost) return 78;
    const chipCount = (node.card_metrics || []).length;
    const hasGate = (node.parents || []).some((e) => e.rel === "triggers_if" && e.condition);
    if (chipCount >= 2 || hasGate) return 124;
    return 106;
  }

  function buildResearchElkGraph() {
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

    const nodesByDir = new Map();
    for (const n of allNodes) {
      if (!nodesByDir.has(n.direction)) nodesByDir.set(n.direction, []);
      nodesByDir.get(n.direction).push(n);
    }

    const children = [];
    const collapsedSet = expState.collapsedDirs;

    for (const d of data.directions) {
      const members = nodesByDir.get(d.id) || [];
      if (!members.length) continue;
      if (collapsedSet.has(d.id)) {
        children.push({
          id: d.id,
          width: 280,
          height: 86,
          _kind: "direction-collapsed",
          _dir: d,
        });
      } else {
        children.push({
          id: d.id,
          _kind: "direction-expanded",
          _dir: d,
          layoutOptions: {
            "elk.padding": "[top=46,left=16,bottom=16,right=16]",
            "elk.spacing.nodeNode": "22",
            "elk.layered.spacing.nodeNodeBetweenLayers": "78",
          },
          children: members.map((n) => {
            const isGhost = ghostIds.has(n.id);
            return {
              id: n.id,
              width: isGhost ? 210 : 256,
              height: cardHeightForNode(n, isGhost),
              _kind: "node",
              _node: n,
              _ghost: isGhost,
            };
          }),
        });
      }
    }

    const mapEndpoint = (nodeId) => {
      const node = nodeMap.get(nodeId);
      if (!node) return null;
      if (collapsedSet.has(node.direction)) return node.direction;
      return nodeId;
    };

    const dedupEdges = new Map();
    for (const e of data.research_edges) {
      if (!allIds.has(e.source) || !allIds.has(e.target)) continue;
      const src = mapEndpoint(e.source);
      const tgt = mapEndpoint(e.target);
      if (!src || !tgt || src === tgt) continue;
      const isMeta = collapsedSet.has(src) || collapsedSet.has(tgt);
      const key = isMeta ? `${src}->${tgt}` : `${src}->${tgt}:${e.rel}`;
      if (!dedupEdges.has(key)) {
        dedupEdges.set(key, {
          id: isMeta ? `meta-${src}-${tgt}` : e.id,
          sources: [src],
          targets: [tgt],
          source: src,
          target: tgt,
          rel: e.rel,
          note: e.note,
          condition: e.condition,
          count: 1,
          isMeta,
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
      elkGraph: {
        id: "root",
        layoutOptions: {
          "elk.algorithm": "layered",
          "elk.direction": "RIGHT",
          "elk.edgeRouting": "ORTHOGONAL",
          "elk.hierarchyHandling": "INCLUDE_CHILDREN",
          "elk.layered.crossingMinimization.strategy": "LAYER_SWEEP",
          "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
          "elk.spacing.nodeNode": "28",
          "elk.spacing.edgeEdge": "12",
          "elk.spacing.edgeNode": "18",
          "elk.layered.spacing.nodeNodeBetweenLayers": "76",
          "elk.padding": "[top=26,left=20,bottom=20,right=20]",
        },
        children,
        edges: edges.map((e) => ({ id: e.id, sources: e.sources, targets: e.targets })),
      },
      edgeMetaById: new Map(edges.map((e) => [e.id, e])),
      edgesList: edges,
      visibleNodeCount: allNodes.length,
    };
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

  function renderNodeCardHtml(node, isGhost, isGenealogy, readyRunIds) {
    const isSelected = expState.selection?.type === "node" && expState.selection.id === node.id;
    const isDimmed = expState.coneIds && !expState.coneIds.has(node.id);
    const isPlanned = node.status === "planned" || node.status === "conditional";
    const isReadyRun = readyRunIds.has(node.id);
    const classes = [
      "exp-node",
      `ep-${node.epistemic}`,
      `kind-${node.kind}`,
      isPlanned ? "is-planned" : "",
      isReadyRun ? "is-ready-run" : "",
      isGhost ? "is-ghost" : "",
      node.is_frontier ? "is-frontier" : "",
      isSelected ? "is-selected" : "",
      isDimmed ? "is-dimmed" : "",
    ]
      .filter(Boolean)
      .join(" ");

    const statusGlyph = isReadyRun ? "▶" : isPlanned ? "○" : "●";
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
          : `<span class="subtle-note">${esc(isReadyRun ? "ready to run" : node.status)}</span>`;

    const verdictTag = isReadyRun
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
            <span class="exp-status-dot ${isReadyRun ? "ep-ready" : `ep-${esc(node.epistemic)}`}">${statusGlyph}</span>
            <strong>${esc(node.id)}</strong>
            ${star}
            ${aliasChip}
          </span>
          ${verdictTag}
        </div>
        <div class="exp-node-title" title="${esc(node.title)}">${esc(node.title)}</div>
        <div class="exp-node-metrics">${metricsHtml}</div>
      </div>`;
  }

  function computeDefaultCollapsedDirs() {
    const collapsed = new Set();
    const data = expState.data;
    if (!data?.available) return collapsed;

    const readyIds = getReadyRunIds();
    const activeDirs = new Set();
    for (const n of data.nodes) {
      if (
        readyIds.has(n.id) ||
        n.status === "running" ||
        n.status === "planned" ||
        n.status === "conditional"
      ) {
        activeDirs.add(n.direction);
      }
    }
    // Fallback if no planned/ready/running directions exist: keep the active-base frontier direction open.
    if (!activeDirs.size) {
      const bestId = data.frontiers?.active_base?.best_node_id;
      const bestNode = bestId ? getNodeMap().get(bestId) : null;
      if (bestNode) activeDirs.add(bestNode.direction);
    }
    for (const d of data.directions) {
      if (!activeDirs.has(d.id)) collapsed.add(d.id);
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
    btn.title = `Directions: ${labels[expState.foldMode]} (click for ${nextHint[expState.foldMode]}). Default collapses completed directions upstream of the ready frontier.`;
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

  function renderDirectionHtml(dir, isCollapsed) {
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

    if (isCollapsed) {
      return `
        <div class="exp-dir-collapsed ${isSelected ? "is-selected" : ""} ${holdsActiveFrontier ? "has-frontier" : ""} ${dir.scope_matches_active ? "" : "is-other-scope"}" data-dir-id="${esc(dir.id)}">
          <div class="exp-dir-head">
            <button class="exp-fold-btn mono" data-toggle-dir="${esc(dir.id)}" type="button" title="Expand ${esc(dir.id)}">▸</button>
            <span class="exp-dir-id mono">${esc(dir.id)}</span>
            <span class="exp-dir-title" title="${esc(dir.title)}">${esc(dir.title)}</span>
          </div>
          <div class="exp-dir-collapsed-meta mono">
            <span>${esc(frontierStr)}</span>
            <span>· ${dir.insights.length} insights</span>
            ${capStr ? `<span>· ${esc(capStr)}</span>` : ""}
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

  async function renderGraphCanvas() {
    const seq = ++expState.layoutSeq;
    const isGenealogy = expState.view === "genealogy";
    const readyRunIds = getReadyRunIds();
    const built = isGenealogy ? buildGenealogyElkGraph() : buildResearchElkGraph();
    let laidOut;
    try {
      laidOut = await getElk().layout(built.elkGraph);
    } catch (err) {
      $("exp-nodes-layer").innerHTML = `<div class="exp-err">ELK layout error: ${esc(String(err))}</div>`;
      return;
    }
    if (seq !== expState.layoutSeq) return;

    const width = Math.max(600, Math.ceil((laidOut.width || 800) + 40));
    const height = Math.max(420, Math.ceil((laidOut.height || 500) + 40));
    expState.graphBounds = { width, height };
    expState.nodePositions = new Map();

    const containerOffsets = new Map([["root", { x: 0, y: 0 }]]);
    const dirElements = [];
    const nodeElements = [];
    const visibleReadyXs = [];

    for (const child of laidOut.children || []) {
      const absX = child.x || 0;
      const absY = child.y || 0;
      expState.nodePositions.set(child.id, { x: absX, y: absY, width: child.width, height: child.height });
      containerOffsets.set(child.id, { x: absX, y: absY });

      if (child._kind === "direction-collapsed") {
        dirElements.push(
          `<div class="exp-abs" style="left:${absX}px;top:${absY}px;width:${child.width}px;height:${child.height}px;z-index:2;">${renderDirectionHtml(
            child._dir,
            true
          )}</div>`
        );
      } else if (child._kind === "direction-expanded") {
        dirElements.push(
          `<div class="exp-abs" style="left:${absX}px;top:${absY}px;width:${child.width}px;height:${child.height}px;z-index:1;">${renderDirectionHtml(
            child._dir,
            false
          )}</div>`
        );
        for (const grand of child.children || []) {
          const gx = absX + (grand.x || 0);
          const gy = absY + (grand.y || 0);
          expState.nodePositions.set(grand.id, { x: gx, y: gy, width: grand.width, height: grand.height });
          if (readyRunIds.has(grand.id)) visibleReadyXs.push(gx);
          nodeElements.push(
            `<div class="exp-abs" style="left:${gx}px;top:${gy}px;width:${grand.width}px;height:${grand.height}px;z-index:3;">${renderNodeCardHtml(
              grand._node,
              grand._ghost,
              false,
              readyRunIds
            )}</div>`
          );
        }
      } else if (child._kind === "node") {
        if (readyRunIds.has(child.id)) visibleReadyXs.push(absX);
        nodeElements.push(
          `<div class="exp-abs" style="left:${absX}px;top:${absY}px;width:${child.width}px;height:${child.height}px;z-index:3;">${renderNodeCardHtml(
            child._node,
            child._ghost,
            isGenealogy,
            readyRunIds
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

    // Subtle vertical "Ready to Run" frontier guide line when ready nodes form a clean vertical band.
    if (!isGenealogy && visibleReadyXs.length > 0) {
      const minX = Math.min(...visibleReadyXs);
      const maxX = Math.max(...visibleReadyXs);
      if (maxX - minX <= 140) {
        const lineX = Math.max(8, minX - 14);
        edgeSvgParts.push(
          `<line class="exp-ready-guide-line" x1="${lineX.toFixed(1)}" y1="6" x2="${lineX.toFixed(1)}" y2="${(height - 8).toFixed(1)}" />`
        );
        labelSvgParts.push(
          `<g class="exp-ready-guide-flag">` +
            `<rect x="${(lineX - 46).toFixed(1)}" y="2" width="92" height="17" rx="3" />` +
            `<text class="mono" x="${lineX.toFixed(1)}" y="13.5" text-anchor="middle">▼ READY FRONTIER</text>` +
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
          ? `×${meta.count}`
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
      <span class="lg-item" title="Ready to Run: planned/conditional experiment whose upstream dependencies are all completed"><i class="lg-dot ep-ready"></i> ready</span>
      <span class="lg-item" title="Planned / Conditional: future experiment waiting on upstream runs or gate conditions"><i class="lg-dot is-planned"></i> planned</span>
      <span class="lg-item" title="Auto-computed Active-Base Frontier Champion on ${esc(primary)} (${esc(activeEv)})"><span class="exp-star">★</span> frontier</span>
      <span class="lg-item" title="Auto-computed Per-Niche MAP-Elites Champion (frontier_axes in project.yaml)"><span class="exp-niche-pip">◆</span> niche</span>
      <span class="lg-item" title="Reuses or merges methodology/weights from one or more parent experiments"><i class="lg-line accent"></i> reuses / merges</span>
      <span class="lg-item" title="Transfers a methodology/recipe discovered on another base model"><i class="lg-line info-dot"></i> transfer</span>
      <span class="lg-item" title="Conditional gate edge: downstream run unlocks only if the trigger condition holds"><i class="lg-line warn-dash"></i> triggers_if</span>`;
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
    if (expState.view === "research" && expState.collapsedDirs.has(node.direction)) {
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
