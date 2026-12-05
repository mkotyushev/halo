/* Two-page Halo Evaluation Dashboard SPA: Page 1 (Overview Bar Plots) + Page 2 (Dataset Failure Modes). */

(() => {
  "use strict";

  const state = {
    overview: null,
    page: "overview",
    activeTask: "refcoco_m",
    activeExperiment: null,
    visibleRunIds: new Set(),
    baselineId: null,
    focusRunId: null,
    compareRunId: null,
    showBarLabels: true,
    detailData: null,
    sampleFilters: {
      mode: "failures_only",
      stratum: "all",
      quadrant: "all",
      search: "",
      offset: 0,
      limit: 16,
    },
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(val, digits = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return `${(Number(val) * 100).toFixed(digits)}%`;
  }

  function fmtDelta(val, baseVal) {
    if (val === null || val === undefined || baseVal === null || baseVal === undefined) return "";
    const diff = (Number(val) - Number(baseVal)) * 100;
    if (Math.abs(diff) < 0.05) return `<span class="delta flat">0.0</span>`;
    const cls = diff > 0 ? "pos" : "neg";
    const sign = diff > 0 ? "+" : "";
    return `<span class="delta ${cls}">${sign}${diff.toFixed(1)}</span>`;
  }

  function fmtDuration(sec) {
    const s = Number(sec || 0);
    if (!s) return "—";
    if (s < 60) return `${s.toFixed(0)}s`;
    return `${(s / 60).toFixed(1)}m`;
  }

  function getVisibleRuns() {
    if (!state.overview) return [];
    return state.overview.runs.filter((r) => state.visibleRunIds.has(r.run_id));
  }

  function getBaselineRun() {
    if (!state.overview || !state.overview.runs.length) return null;
    return state.overview.runs.find((r) => r.run_id === state.baselineId) || state.overview.runs[0];
  }

  function getTaskPrimaryScore(run, task) {
    const t = (run.tasks || {})[task.id];
    if (!t || t[task.primary_metric] === undefined) return null;
    return Number(t[task.primary_metric]);
  }

  function syncUrlHash() {
    let hash = "#overview";
    if (state.page === "detail") {
      hash = `#detail/${state.activeTask}`;
    } else if (state.page === "experiments") {
      hash = state.activeExperiment ? `#experiments/${state.activeExperiment}` : "#experiments";
    }
    if (window.location.hash !== hash) {
      history.replaceState(null, "", hash);
    }
  }

  function readUrlHash() {
    const h = window.location.hash || "#overview";
    if (h.startsWith("#detail/")) {
      const taskId = h.slice("#detail/".length);
      state.page = "detail";
      if (taskId) state.activeTask = taskId;
    } else if (h === "#detail") {
      state.page = "detail";
    } else if (h.startsWith("#experiments/")) {
      state.page = "experiments";
      state.activeExperiment = h.slice("#experiments/".length) || null;
    } else if (h === "#experiments") {
      state.page = "experiments";
      state.activeExperiment = null;
    } else {
      state.page = "overview";
    }
  }

  function setPage(page, arg = null) {
    state.page = page;
    if (page === "detail" && arg) {
      state.activeTask = arg;
      state.sampleFilters.offset = 0;
      state.sampleFilters.stratum = "all";
      state.sampleFilters.quadrant = "all";
    } else if (page === "experiments" && arg !== undefined) {
      state.activeExperiment = arg;
    }
    $("nav-overview").classList.toggle("is-active", page === "overview");
    $("nav-detail").classList.toggle("is-active", page === "detail");
    const navExp = $("nav-experiments");
    if (navExp) navExp.classList.toggle("is-active", page === "experiments");
    $("page-overview").hidden = page !== "overview";
    $("page-detail").hidden = page !== "detail";
    const pageExp = $("page-experiments");
    if (pageExp) pageExp.hidden = page !== "experiments";
    document.body.classList.toggle("is-experiments-page", page === "experiments");
    if (page !== "experiments") {
      document.body.classList.remove("is-exp-focus");
    }
    syncUrlHash();
    if (page === "detail") {
      loadDatasetDetail();
    } else if (page === "experiments") {
      if (window.HaloExperiments) {
        window.HaloExperiments.activate(state.activeExperiment);
      }
    } else {
      renderOverview();
    }
  }

  async function loadOverview() {
    const resp = await fetch("/api/overview", { cache: "no-store" });
    const data = await resp.json();
    state.overview = data;

    const runs = data.runs || [];
    $("meta-runs-count").textContent = `${runs.length} run${runs.length === 1 ? "" : "s"} · ${data.tasks.length} datasets`;
    $("meta-runs-dir").textContent = data.runs_dir || "";

    const navExp = $("nav-experiments");
    if (navExp) navExp.hidden = !data.has_experiments;

    if (!runs.length && !data.has_experiments) {
      $("empty-state").hidden = false;
      $("page-overview").hidden = true;
      $("page-detail").hidden = true;
      const pageExp = $("page-experiments");
      if (pageExp) pageExp.hidden = true;
      return;
    }
    $("empty-state").hidden = true;

    // Preserve selections across reloads; initialize cleanly on first load.
    const validIds = new Set(runs.map((r) => r.run_id));
    if (!state.visibleRunIds.size) {
      const pinned = (data.pinned_run_ids || []).filter((id) => validIds.has(id));
      const initial = pinned.length ? pinned : runs.map((r) => r.run_id);
      initial.forEach((id) => state.visibleRunIds.add(id));
    } else {
      for (const id of [...state.visibleRunIds]) {
        if (!validIds.has(id)) state.visibleRunIds.delete(id);
      }
      if (!state.visibleRunIds.size) {
        runs.forEach((r) => state.visibleRunIds.add(r.run_id));
      }
    }
    if (runs.length) {
      if (!state.baselineId || !validIds.has(state.baselineId)) {
        state.baselineId = runs[0].run_id;
      }
      if (!state.focusRunId || !validIds.has(state.focusRunId)) {
        state.focusRunId = runs[0].run_id;
      }
      if (!state.compareRunId || !validIds.has(state.compareRunId) || state.compareRunId === state.focusRunId) {
        state.compareRunId = runs.length > 1 ? runs.find((r) => r.run_id !== state.focusRunId)?.run_id || "" : "";
      }
    }

    populateRunSelects();
    if (state.page === "experiments" && !data.has_experiments) {
      state.page = "overview";
    }
    const pageArg =
      state.page === "detail"
        ? state.activeTask
        : state.page === "experiments"
          ? state.activeExperiment
          : null;
    setPage(state.page, pageArg);
  }

  function populateRunSelects() {
    const runs = state.overview.runs;
    const baseSel = $("baseline-select");
    baseSel.innerHTML = runs
      .map((r) => `<option value="${esc(r.run_id)}">${esc(r.label)}</option>`)
      .join("");
    baseSel.value = state.baselineId;

    const focusSel = $("detail-focus-select");
    focusSel.innerHTML = runs
      .map((r) => `<option value="${esc(r.run_id)}">${esc(r.label)}</option>`)
      .join("");
    focusSel.value = state.focusRunId;

    const cmpSel = $("detail-compare-select");
    cmpSel.innerHTML =
      `<option value="">None</option>` +
      runs.map((r) => `<option value="${esc(r.run_id)}">${esc(r.label)}</option>`).join("");
    cmpSel.value = state.compareRunId || "";
  }

  /* ==================== PAGE 1: OVERVIEW ==================== */

  function renderOverview() {
    if (!state.overview || !state.overview.runs.length) return;
    renderModelPills();
    renderKpiStrip();
    renderOverviewBarChart();
    renderOverviewTable();
  }

  function renderModelPills() {
    const container = $("model-pills");
    const runToExp = (state.overview && state.overview.run_to_experiment) || {};
    container.innerHTML = state.overview.runs
      .map((r) => {
        const active = state.visibleRunIds.has(r.run_id);
        const thinkTag = r.thinking_enabled
          ? `<span class="pill-tag think-on">THINK${r.reasoning_effort ? ":" + esc(r.reasoning_effort) : ""}</span>`
          : `<span class="pill-tag">NO-THINK</span>`;
        const expInfo = runToExp[r.run_id];
        const expJump = expInfo
          ? `<span class="pill-tag pill-exp-jump mono" data-exp-id="${esc(expInfo.id)}" title="Open ${esc(expInfo.id)} in Experiments Graph">${esc(expInfo.id)} ↗</span>`
          : "";
        return `
          <button class="model-pill ${active ? "" : "is-muted"}" data-run-id="${esc(r.run_id)}" type="button">
            <span class="model-swatch" style="background:${esc(r.color)}"></span>
            <span>${esc(r.label)}</span>
            ${expJump}
            ${thinkTag}
            <span class="pill-tag">${esc(r.backend.toUpperCase())}</span>
            <span class="pill-tag mono">${fmtDuration(r.elapsed_seconds)}</span>
          </button>`;
      })
      .join("");

    container.querySelectorAll(".pill-exp-jump").forEach((el) => {
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setPage("experiments", el.dataset.expId);
      });
    });

    container.querySelectorAll(".model-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.runId;
        if (state.visibleRunIds.has(id) && state.visibleRunIds.size > 1) {
          state.visibleRunIds.delete(id);
        } else {
          state.visibleRunIds.add(id);
        }
        renderOverview();
      });
    });
  }

  function renderKpiStrip() {
    const visible = getVisibleRuns();
    const base = getBaselineRun();
    if (!visible.length || !base) return;
    // Highlight the highest-average visible challenger (or baseline if single model).
    const lead = visible.length > 1 ? visible[visible.length - 1] : visible[0];
    const compareBase = lead.run_id !== base.run_id ? base : null;

    const c = lead.composites || {};
    const bc = compareBase ? compareBase.composites || {} : {};
    const visionOverall = c.vision_overall ?? c.tier1_perception ?? 0;

    const cards = [
      {
        label: "Tier 1: Perception (5)",
        val: pct(c.tier1_perception),
        delta: compareBase ? fmtDelta(c.tier1_perception, bc.tier1_perception) : "",
        sub: `${lead.label}`,
      },
      {
        label: "Tier 2: Fresh 2026 (2)",
        val: pct(c.tier2_fresh),
        delta: compareBase ? fmtDelta(c.tier2_fresh, bc.tier2_fresh) : "",
        sub: "BEHAVIOR-Spatial (Oct 2026)",
      },
      {
        label: "Vision Overall (T1+T2)",
        val: pct(visionOverall),
        delta: compareBase ? fmtDelta(visionOverall, bc.vision_overall) : "",
        sub: "0.5 × Tier 1 + 0.5 × Tier 2",
      },
      {
        label: "General Retention (4)",
        val: pct(c.general_retention),
        delta: compareBase ? fmtDelta(c.general_retention, bc.general_retention) : "",
        sub: "MMMU · RWQA · MMLU-Pro · IFEval",
      },
      {
        label: `All-${state.overview.tasks.length} Average`,
        val: pct(c.all_tasks_avg),
        delta: compareBase ? fmtDelta(c.all_tasks_avg, bc.all_tasks_avg) : "",
        sub: "Unweighted macro mean",
      },
      {
        label: "Vision Headroom",
        val: pct(Math.max(0, 1 - visionOverall)),
        delta: "",
        sub: "Gap to 100% on T1+T2",
      },
    ];

    $("kpi-strip").innerHTML = cards
      .map(
        (k) => `
        <div class="kpi-cell">
          <div class="kpi-label">${esc(k.label)}</div>
          <div class="kpi-value-row">
            <span class="kpi-value mono">${k.val}</span>
            ${k.delta}
          </div>
          <div class="kpi-sub">${esc(k.sub)}</div>
        </div>`
      )
      .join("");
  }

  function renderOverviewBarChart() {
    const visible = getVisibleRuns();
    const base = getBaselineRun();
    const tasks = state.overview.tasks;

    $("chart-legend").innerHTML = visible
      .map(
        (r) => `
        <span class="legend-item">
          <span class="model-swatch" style="background:${esc(r.color)}"></span>
          <span>${esc(r.label)}</span>
        </span>`
      )
      .join("");

    // Exact column sequence:
    // [Tier 1: 5 datasets] [Tier 2: 2 datasets] [Retention: 4 datasets] | [Tier 1 Avg, Tier 2 Avg, Retention Avg] | [AVERAGE (rightmost)]
    const columns = [];
    tasks.forEach((t) => {
      columns.push({
        key: t.id,
        label: t.short_label,
        fullLabel: t.label,
        group: t.tier,
        isTask: true,
        task: t,
        getValue: (run) => getTaskPrimaryScore(run, t),
      });
    });
    columns.push({
      key: "tier1_perception",
      label: "Tier 1",
      fullLabel: "Tier 1: Perception Avg",
      group: "tier_summary",
      isTask: false,
      getValue: (run) => (run.composites || {}).tier1_perception ?? null,
    });
    columns.push({
      key: "tier2_fresh",
      label: "Tier 2",
      fullLabel: "Tier 2: Fresh (2026) Avg",
      group: "tier_summary",
      isTask: false,
      getValue: (run) => (run.composites || {}).tier2_fresh ?? null,
    });
    columns.push({
      key: "general_retention",
      label: "Retention",
      fullLabel: "General Retention Avg",
      group: "tier_summary",
      isTask: false,
      getValue: (run) => (run.composites || {}).general_retention ?? null,
    });
    columns.push({
      key: "all_tasks_avg",
      label: "AVERAGE",
      fullLabel: "Overall Average (All 11 Tasks)",
      group: "overall_avg",
      isTask: false,
      getValue: (run) => (run.composites || {}).all_tasks_avg ?? null,
    });

    const nCols = columns.length;
    const nRuns = Math.max(1, visible.length);
    const padL = 46;
    const padR = 20;
    const padT = 30;
    const padB = 64;
    const colW = Math.max(66, 22 + nRuns * 18);
    const groupGap = 14;

    // Extra spacing before Tier 2, Retention, Tier Groups, and Average.
    const extraOffsets = columns.map((c, idx) => {
      if (idx === 0) return 0;
      const prev = columns[idx - 1];
      if (prev.group !== c.group) return groupGap;
      return 0;
    });

    const colXs = [];
    let cursor = padL;
    for (let i = 0; i < nCols; i++) {
      cursor += extraOffsets[i];
      colXs.push(cursor);
      cursor += colW;
    }

    const svgW = Math.max(1120, cursor + padR);
    const plotH = 290;
    const svgH = padT + plotH + padB;
    const yOf = (v) => padT + plotH * (1 - Math.max(0, Math.min(1, v)));

    const gridLines = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
      .map((tick) => {
        const y = yOf(tick);
        return `
          <line x1="${padL}" y1="${y}" x2="${svgW - padR}" y2="${y}" stroke="var(--rule)" stroke-dasharray="${tick === 0 ? "" : "3,3"}" />
          <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" font-family="var(--font-mono)" fill="var(--ink-faint)">${Math.round(tick * 100)}%</text>`;
      })
      .join("");

    // Section bands & headers
    const groupRanges = [];
    let gStart = 0;
    for (let i = 1; i <= nCols; i++) {
      if (i === nCols || columns[i].group !== columns[gStart].group) {
        groupRanges.push({
          group: columns[gStart].group,
          x1: colXs[gStart] - 4,
          x2: colXs[i - 1] + colW + 4,
        });
        gStart = i;
      }
    }

    const groupNames = {
      tier1: "TIER 1 · PERCEPTION",
      tier2: "TIER 2 · FRESH",
      retention: "RETENTION",
      tier_summary: "TIER GROUPS",
      overall_avg: "AVG",
    };

    const bandsSvg = groupRanges
      .map((gr) => {
        const fill =
          gr.group === "overall_avg"
            ? "var(--avg-band)"
            : gr.group === "tier_summary" || gr.group === "tier2"
            ? "var(--tier-band)"
            : "transparent";
        const cx = (gr.x1 + gr.x2) / 2;
        const divider =
          gr.group === "tier_summary" || gr.group === "overall_avg"
            ? `<line x1="${gr.x1 - 3}" y1="${padT - 18}" x2="${gr.x1 - 3}" y2="${padT + plotH + 42}" stroke="var(--rule-strong)" stroke-width="${gr.group === "overall_avg" ? 1.5 : 1}" />`
            : "";
        return `
          ${divider}
          <rect x="${gr.x1}" y="${padT - 18}" width="${gr.x2 - gr.x1}" height="${plotH + 18}" rx="4" fill="${fill}" />
          <text x="${cx}" y="${padT - 6}" text-anchor="middle" font-size="10" font-weight="600" font-family="var(--font-mono)" fill="${gr.group === "overall_avg" ? "var(--accent)" : "var(--ink-faint)"}">${groupNames[gr.group] || ""}</text>`;
      })
      .join("");

    const barGap = 3;
    const innerPad = 8;
    const availW = colW - innerPad * 2;
    const barW = Math.min(28, Math.max(7, (availW - barGap * (nRuns - 1)) / nRuns));
    const totalBarsW = nRuns * barW + (nRuns - 1) * barGap;

    const barsSvg = columns
      .map((col, ci) => {
        const x0 = colXs[ci];
        const startX = x0 + (colW - totalBarsW) / 2;
        const rectParts = visible
          .map((run, ri) => {
            const val = col.getValue(run);
            if (val === null) return "";
            const bx = startX + ri * (barW + barGap);
            const by = yOf(val);
            const bh = Math.max(1.5, padT + plotH - by);
            const showLabel = state.showBarLabels && nRuns <= 4;
            const lbl = showLabel
              ? `<text x="${bx + barW / 2}" y="${Math.max(padT + 10, by - 4)}" text-anchor="middle" font-size="${nRuns > 2 ? 9 : 10}" font-weight="600" font-family="var(--font-mono)" fill="var(--ink)">${(val * 100).toFixed(0)}</text>`
              : "";
            return `
              <rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="2" fill="${esc(run.color)}" opacity="${col.group === "overall_avg" ? "1" : "0.92"}" />
              ${lbl}`;
          })
          .join("");

        const isAvg = col.group === "overall_avg";
        return `
          <g class="bar-group-hit" data-col-idx="${ci}">
            <rect class="bar-hover-bg" x="${x0}" y="${padT}" width="${colW}" height="${plotH}" rx="3" fill="var(--surface-inset)" />
            ${rectParts}
            <text x="${x0 + colW / 2}" y="${padT + plotH + 18}" text-anchor="middle" font-size="${isAvg ? 11.5 : 11}" font-weight="${isAvg || !col.isTask ? "700" : "500"}" fill="${isAvg ? "var(--accent)" : "var(--ink)"}">${esc(col.label)}</text>
            ${col.isTask ? `<text x="${x0 + colW / 2}" y="${padT + plotH + 32}" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" fill="var(--ink-faint)">${esc(col.task.primary_label)}</text>` : ""}
          </g>`;
      })
      .join("");

    $("overview-chart").innerHTML = `
      <svg viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="Benchmark scores grouped bar plot">
        ${bandsSvg}
        ${gridLines}
        ${barsSvg}
      </svg>`;

    const tooltip = $("chart-tooltip");
    $("overview-chart")
      .querySelectorAll(".bar-group-hit")
      .forEach((g) => {
        const ci = Number(g.dataset.colIdx);
        const col = columns[ci];
        g.addEventListener("mouseenter", (ev) => {
          const rows = visible
            .map((run) => {
              const v = col.getValue(run);
              const bv = base ? col.getValue(base) : null;
              const deltaHtml = base && run.run_id !== base.run_id ? fmtDelta(v, bv) : "";
              return `
                <div class="tooltip-row">
                  <span class="tooltip-name"><span class="model-swatch" style="background:${esc(run.color)}"></span>${esc(run.label)}</span>
                  <span class="mono"><strong>${pct(v, 2)}</strong> ${deltaHtml}</span>
                </div>`;
            })
            .join("");
          const hint = col.isTask ? `<div style="margin-top:6px;font-size:11px;color:var(--info)">Click to inspect failure modes →</div>` : "";
          tooltip.innerHTML = `<div class="tooltip-title">${esc(col.fullLabel)}</div>${rows}${hint}`;
          tooltip.hidden = false;
          positionTooltip(ev);
        });
        g.addEventListener("mousemove", positionTooltip);
        g.addEventListener("mouseleave", () => {
          tooltip.hidden = true;
        });
        if (col.isTask) {
          g.addEventListener("click", () => {
            tooltip.hidden = true;
            setPage("detail", col.key);
          });
        }
      });
  }

  function positionTooltip(ev) {
    const tooltip = $("chart-tooltip");
    const x = Math.min(window.innerWidth - 260, ev.clientX + 14);
    const y = Math.min(window.innerHeight - 160, ev.clientY + 14);
    tooltip.style.left = `${Math.max(8, x)}px`;
    tooltip.style.top = `${Math.max(8, y)}px`;
  }

  function renderOverviewTable() {
    const visible = getVisibleRuns();
    const base = getBaselineRun();
    const tasks = state.overview.tasks;

    const headCols = visible
      .map(
        (r) => `
        <th>
          <span class="model-swatch" style="background:${esc(r.color)};vertical-align:middle;margin-right:5px"></span>
          ${esc(r.label)}
        </th>`
      )
      .join("");

    const tiers = [
      { id: "tier1", title: "Tier 1 · Perception Benchmarks", compKey: "tier1_perception" },
      { id: "tier2", title: "Tier 2 · Post-Feb-2026 Fresh Benchmarks", compKey: "tier2_fresh" },
      { id: "retention", title: "General Capability Retention", compKey: "general_retention" },
    ];

    let bodyHtml = "";
    for (const tier of tiers) {
      const tierTasks = tasks.filter((t) => t.tier === tier.id);
      bodyHtml += `<tr class="tier-divider"><td colspan="${visible.length + 4}">${esc(tier.title)}</td></tr>`;

      for (const task of tierTasks) {
        const scores = visible.map((r) => getTaskPrimaryScore(r, task));
        const best = Math.max(0, ...scores.filter((s) => s !== null));
        const headroom = Math.max(0, 1 - best);
        const baseScore = base ? getTaskPrimaryScore(base, task) : null;

        const cells = visible
          .map((run) => {
            const val = getTaskPrimaryScore(run, task);
            const deltaHtml = base && run.run_id !== base.run_id ? fmtDelta(val, baseScore) : "";
            const tMetrics = (run.tasks || {})[task.id] || {};
            const secParts = (task.secondary_metrics || [])
              .slice(0, 2)
              .map(([k, lbl, fmt]) => {
                if (tMetrics[k] === undefined) return null;
                const formatted = fmt === "pct" ? pct(tMetrics[k], 1) : Number(tMetrics[k]).toFixed(2);
                return `${lbl}: ${formatted}`;
              })
              .filter(Boolean)
              .join(" · ");
            return `
              <td>
                <span class="score-cell mono"><strong>${pct(val, 2)}</strong>${deltaHtml}</span>
                ${secParts ? `<span class="sub-metric mono">${esc(secParts)}</span>` : ""}
              </td>`;
          })
          .join("");

        bodyHtml += `
          <tr>
            <td><strong>${esc(task.label)}</strong><span class="sub-metric">${esc(task.source)}</span></td>
            <td class="mono">${esc(task.primary_label)}</td>
            ${cells}
            <td class="mono">
              <span class="headroom-track"><span class="headroom-fill" style="width:${(headroom * 100).toFixed(0)}%"></span></span>
              ${pct(headroom, 1)}
            </td>
            <td><button class="link-btn" data-open-task="${esc(task.id)}" type="button">Inspect →</button></td>
          </tr>`;
      }

      const compCells = visible
        .map((run) => {
          const val = (run.composites || {})[tier.compKey] ?? null;
          const bVal = base ? (base.composites || {})[tier.compKey] ?? null : null;
          const deltaHtml = base && run.run_id !== base.run_id ? fmtDelta(val, bVal) : "";
          return `<td class="mono">${pct(val, 2)} ${deltaHtml}</td>`;
        })
        .join("");

      bodyHtml += `
        <tr class="summary-row">
          <td colspan="2">${esc(tier.title)} — Mean</td>
          ${compCells}
          <td colspan="2"></td>
        </tr>`;
    }

    // Final Vision Overall & Overall Average rows
    for (const [key, label] of [
      ["vision_overall", "Vision Overall (0.5×T1 + 0.5×T2)"],
      ["all_tasks_avg", `OVERALL AVERAGE (All ${tasks.length} Tasks)`],
    ]) {
      const cells = visible
        .map((run) => {
          const val = (run.composites || {})[key] ?? null;
          const bVal = base ? (base.composites || {})[key] ?? null : null;
          const deltaHtml = base && run.run_id !== base.run_id ? fmtDelta(val, bVal) : "";
          return `<td class="mono">${pct(val, 2)} ${deltaHtml}</td>`;
        })
        .join("");
      bodyHtml += `<tr class="summary-row"><td colspan="2">${esc(label)}</td>${cells}<td colspan="2"></td></tr>`;
    }

    $("overview-table").innerHTML = `
      <thead>
        <tr>
          <th>Dataset</th>
          <th>Metric</th>
          ${headCols}
          <th>Headroom</th>
          <th>Failures</th>
        </tr>
      </thead>
      <tbody>${bodyHtml}</tbody>`;

    $("overview-table")
      .querySelectorAll("[data-open-task]")
      .forEach((btn) => {
        btn.addEventListener("click", () => setPage("detail", btn.dataset.openTask));
      });
  }

  /* ==================== PAGE 2: DATASET DEEP-DIVE ==================== */

  function renderDatasetTabs() {
    const focusRun =
      state.overview.runs.find((r) => r.run_id === state.focusRunId) || state.overview.runs[0];
    $("dataset-tabs").innerHTML = state.overview.tasks
      .map((t) => {
        const val = focusRun ? getTaskPrimaryScore(focusRun, t) : null;
        return `
          <button class="ds-tab ${t.id === state.activeTask ? "is-active" : ""}" data-task-id="${esc(t.id)}" type="button" role="tab">
            <span class="tier-dot ${esc(t.tier)}"></span>
            <span>${esc(t.label)}</span>
            <span class="ds-tab-score">${val !== null ? pct(val, 0) : "—"}</span>
          </button>`;
      })
      .join("");

    $("dataset-tabs")
      .querySelectorAll(".ds-tab")
      .forEach((btn) => {
        btn.addEventListener("click", () => setPage("detail", btn.dataset.taskId));
      });
  }

  async function loadDatasetDetail() {
    if (!state.overview || !state.overview.runs.length) return;
    renderDatasetTabs();

    const params = new URLSearchParams();
    if (state.focusRunId) params.set("baseline", state.focusRunId);
    if (state.compareRunId) params.set("challenger", state.compareRunId);

    const resp = await fetch(`/api/dataset/${encodeURIComponent(state.activeTask)}?${params.toString()}`, {
      cache: "no-store",
    });
    const detail = await resp.json();
    state.detailData = detail;

    renderDetailHeader(detail);
    renderFailureModes(detail);
    renderOptimizationRoom(detail);
    renderDiagnosticChart(detail);
    renderDiffAndStrata(detail);
    populateSampleFilterControls(detail);
    await loadSamples();
  }

  function getFocusRunDetail(detail) {
    return detail.per_run.find((r) => r.run_id === state.focusRunId) || detail.per_run[0];
  }

  function renderDetailHeader(detail) {
    const t = detail.task;
    const focus = getFocusRunDetail(detail);
    $("detail-badges").innerHTML = `
      <span class="badge info">${esc(t.tier_label)}</span>
      <span class="badge">${esc(t.source)}</span>
      <span class="badge">Primary: ${esc(t.primary_label)}</span>
      ${detail.has_media ? `<span class="badge ok">Image Previews Ready</span>` : `<span class="badge">Text / No Thumbnails</span>`}
    `;
    $("detail-title").textContent = t.label;
    $("detail-desc").textContent = t.description;

    if (!focus) return;
    const kpis = [
      { lbl: t.primary_label, val: pct(focus.primary_score, 2) },
      { lbl: "Headroom to 100%", val: pct(focus.headroom, 1) },
      { lbl: "Items (n)", val: String(focus.n) },
    ];
    for (const [mKey, mLbl, fmt] of t.secondary_metrics || []) {
      if (focus.metrics && focus.metrics[mKey] !== undefined) {
        const val = fmt === "pct" ? pct(focus.metrics[mKey], 2) : Number(focus.metrics[mKey]).toFixed(3);
        kpis.push({ lbl: mLbl, val });
      }
    }
    if (focus.thinking_stats && focus.thinking_stats.avg_reasoning_chars > 0) {
      kpis.push({ lbl: "Avg Think Chars", val: String(Math.round(focus.thinking_stats.avg_reasoning_chars)) });
      kpis.push({ lbl: "Think Truncated", val: pct(focus.thinking_stats.truncated_rate, 1) });
      if (focus.thinking_stats.budget_forced_count > 0) {
        kpis.push({ lbl: "Budget Capped", val: pct(focus.thinking_stats.budget_forced_rate, 1) });
      }
    }

    $("detail-kpi-row").innerHTML = kpis
      .map((k) => `<div class="mini-kpi"><div class="k-lbl">${esc(k.lbl)}</div><div class="k-val mono">${esc(k.val)}</div></div>`)
      .join("");
  }

  function renderFailureModes(detail) {
    // Stacked horizontal distribution per run
    $("failure-modes-bars").innerHTML = detail.per_run
      .map((r) => {
        const segs = (r.failure_modes || [])
          .map(
            (m) =>
              `<div class="stacked-seg tone-${esc(m.tone)}" style="width:${m.pct.toFixed(2)}%" title="${esc(m.label)}: ${m.count} (${m.pct.toFixed(1)}%)"></div>`
          )
          .join("");
        return `
          <div>
            <div class="stacked-row-head">
              <span><span class="model-swatch" style="background:${esc(r.color)};vertical-align:middle;margin-right:6px"></span><strong>${esc(r.label)}</strong></span>
              <span class="mono">${pct(r.primary_score, 1)} (${r.n} items)</span>
            </div>
            <div class="stacked-track">${segs}</div>
          </div>`;
      })
      .join("");

    const focus = getFocusRunDetail(detail);
    if (!focus) return;
    $("failure-modes-table").innerHTML = (focus.failure_modes || [])
      .map(
        (m) => `
        <button class="mode-row ${state.sampleFilters.mode === m.id ? "is-selected" : ""}" data-mode-id="${esc(m.id)}" type="button">
          <span><span class="mode-dot ${esc(m.tone)}"></span>${esc(m.label)}</span>
          <span class="mono"><strong>${m.count}</strong> (${m.pct.toFixed(1)}%)</span>
        </button>`
      )
      .join("");

    $("failure-modes-table")
      .querySelectorAll(".mode-row")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          state.sampleFilters.mode = btn.dataset.modeId;
          state.sampleFilters.offset = 0;
          $("filter-mode").value = state.sampleFilters.mode;
          renderFailureModes(detail);
          loadSamples();
        });
      });
  }

  function renderOptimizationRoom(detail) {
    const focus = getFocusRunDetail(detail);
    const opps = (focus && focus.optimization_room) || [];
    if (!opps.length) {
      $("opt-room-list").innerHTML = `<div class="panel-subtitle">No major failure clusters remaining on this dataset.</div>`;
      return;
    }
    $("opt-room-list").innerHTML = opps
      .map(
        (o) => `
        <div class="opt-card sev-${esc(o.severity)}">
          <div class="opt-card-head">
            <span class="opt-card-title">${esc(o.title)}</span>
            <span class="opt-impact">+${Number(o.impact_pts).toFixed(1)} pts room</span>
          </div>
          <p class="opt-evidence">${esc(o.evidence)}</p>
          <div class="opt-lever"><strong>Lever:</strong> ${esc(o.lever)}</div>
        </div>`
      )
      .join("");
  }

  function renderSimpleSvgBarChart(container, rows, { valueKey = "score", isPct = true, barColor = "#1d4ed8", maxVal = null }) {
    if (!rows || !rows.length) {
      container.innerHTML = `<p class="panel-subtitle">No specialized diagnostic points available.</p>`;
      return;
    }
    const padL = 40;
    const padR = 14;
    const padT = 22;
    const padB = 42;
    const w = Math.max(460, rows.length * 56 + padL + padR);
    const plotH = 175;
    const h = padT + plotH + padB;
    const maxV = maxVal || Math.max(1, ...rows.map((r) => Number(r[valueKey] || 0)));
    const slotW = (w - padL - padR) / rows.length;
    const bw = Math.min(34, slotW * 0.65);

    const bars = rows
      .map((row, idx) => {
        const val = Number(row[valueKey] || 0);
        const bh = Math.max(1.5, (val / maxV) * plotH);
        const x = padL + idx * slotW + (slotW - bw) / 2;
        const y = padT + plotH - bh;
        const valTxt = isPct ? `${(val * 100).toFixed(0)}%` : String(val);
        return `
          <rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="2" fill="${barColor}" opacity="0.88" />
          <text x="${x + bw / 2}" y="${Math.max(14, y - 4)}" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="var(--ink)">${valTxt}</text>
          <text x="${x + bw / 2}" y="${padT + plotH + 15}" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="var(--ink-muted)">${esc(row.label)}</text>
          ${row.n !== undefined ? `<text x="${x + bw / 2}" y="${padT + plotH + 28}" text-anchor="middle" font-size="9" font-family="var(--font-mono)" fill="var(--ink-faint)">n=${row.n}</text>` : ""}`;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}">
        <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="var(--rule-strong)" />
        ${bars}
      </svg>`;
  }

  function renderDiagnosticChart(detail) {
    const focus = getFocusRunDetail(detail);
    const diag = (focus && focus.diagnostics) || { kind: "generic" };
    const badgesEl = $("diag-badges");
    const chartEl = $("diag-chart");
    badgesEl.innerHTML = "";

    if (diag.kind === "grounding") {
      $("diag-chart-title").textContent = "IoU Distribution & Coordinate Calibration";
      $("diag-chart-subtitle").textContent = "Detects grid-snapping (multiples of 50), box sizing bias, and near-miss mass.";
      badgesEl.innerHTML = `
        <span class="badge ${diag.coord_mult50_rate > 0.4 ? "crit" : "info"}">Coords %50: ${pct(diag.coord_mult50_rate, 0)}</span>
        <span class="badge info">Coords %10: ${pct(diag.coord_mult10_rate, 0)}</span>
        <span class="badge">Median Area Ratio: ${Number(diag.median_area_ratio).toFixed(2)}×</span>
        <span class="badge">Center Bias: dx=${diag.mean_dx}, dy=${diag.mean_dy}</span>
      `;
      renderSimpleSvgBarChart(chartEl, diag.iou_histogram, {
        valueKey: "count",
        isPct: false,
        barColor: focus.color,
      });
    } else if (diag.kind === "counting") {
      $("diag-chart-title").textContent = "Accuracy by Ground-Truth Count & Bias";
      $("diag-chart-subtitle").textContent = "Shows where exact-match collapses as object count grows.";
      badgesEl.innerHTML = `
        <span class="badge warn">Under-count: ${pct(diag.under_count_rate, 1)}</span>
        <span class="badge info">Over-count: ${pct(diag.over_count_rate, 1)}</span>
        <span class="badge">Mean Signed Err: ${diag.mean_signed_error}</span>
      `;
      renderSimpleSvgBarChart(chartEl, diag.by_gt_count, {
        valueKey: "score",
        isPct: true,
        barColor: focus.color,
        maxVal: 1.0,
      });
    } else if (diag.kind === "coco_det") {
      $("diag-chart-title").textContent = "Detection F1@0.5 by Instance Density";
      $("diag-chart-subtitle").textContent = "Single-object vs cluttered multi-instance performance.";
      badgesEl.innerHTML = `
        <span class="badge ${diag.coord_mult50_rate > 0.4 ? "crit" : "info"}">Coords %50: ${pct(diag.coord_mult50_rate, 0)}</span>
      `;
      renderSimpleSvgBarChart(chartEl, diag.by_instance_count, {
        valueKey: "score",
        isPct: true,
        barColor: focus.color,
        maxVal: 1.0,
      });
    } else if (diag.kind === "rf_odv2") {
      $("diag-chart-title").textContent = "RF-ODv2 F1@0.5 by Density & Axis-Aligned Collapse";
      $("diag-chart-subtitle").textContent = "Tracks dense-scene recall, tiny (<1%) objects, and coordinate-aligned loop collapse.";
      badgesEl.innerHTML = `
        <span class="badge ${diag.loop_collapse_rate > 0.05 ? "crit" : "ok"}">Loop Collapse: ${pct(diag.loop_collapse_rate, 1)}</span>
        <span class="badge ${diag.dup_box_rate > 0.05 ? "warn" : "info"}">Dup Boxes: ${pct(diag.dup_box_rate, 1)}</span>
        <span class="badge ${diag.early_stop_rate > 0.15 ? "crit" : "info"}">Early Stop: ${pct(diag.early_stop_rate, 1)}</span>
        <span class="badge info">Aligned F1: ${pct(diag.axis_aligned_f1, 1)} (n=${diag.axis_aligned_n}) vs Non: ${pct(diag.non_aligned_f1, 1)}</span>
        <span class="badge">Tiny &lt;1% Rec: ${pct(diag.recall_lt1, 1)}</span>
      `;
      renderSimpleSvgBarChart(chartEl, diag.by_count_bucket, {
        valueKey: "score",
        isPct: true,
        barColor: focus.color,
        maxVal: 1.0,
      });
    } else if (diag.kind === "mcq") {
      $("diag-chart-title").textContent = "Predicted Option Letter Distribution";
      $("diag-chart-subtitle").textContent = "Detects position/letter prior collapse (e.g., over-predicting A or B).";
      renderSimpleSvgBarChart(chartEl, diag.option_distribution, {
        valueKey: "pred_count",
        isPct: false,
        barColor: focus.color,
      });
    } else if (diag.kind === "ifeval") {
      $("diag-chart-title").textContent = "Weakest IFEval Constraint Types";
      $("diag-chart-subtitle").textContent = "Per-constraint pass rates sorted worst-to-best.";
      const rows = (diag.by_instruction || []).slice(0, 14);
      if (!rows.length) {
        chartEl.innerHTML = `<p class="panel-subtitle">Re-run with the updated OAI eval runner to record per-constraint breakdown.</p>`;
      } else {
        chartEl.innerHTML = `<div class="strata-list">${rows
          .map((r) => {
            const fillCls = r.score < 0.45 ? "low" : r.score < 0.75 ? "mid" : "";
            return `
              <div class="stratum-row">
                <span class="mono" style="overflow:hidden;text-overflow:ellipsis">${esc(r.label)}</span>
                <div class="stratum-bar-bg"><div class="stratum-bar-fill ${fillCls}" style="width:${(r.score * 100).toFixed(0)}%"></div></div>
                <span class="mono">${pct(r.score, 0)}</span>
                <span class="mono" style="color:var(--ink-faint)">n=${r.n}</span>
              </div>`;
          })
          .join("")}</div>`;
      }
    } else {
      $("diag-chart-title").textContent = "Stratum Accuracy Snapshot";
      $("diag-chart-subtitle").textContent = "Lowest-performing strata on this dataset.";
      const topStrata = (focus.strata || []).slice(0, 8).map((s) => ({
        label: s.label.length > 10 ? s.label.slice(0, 9) + "…" : s.label,
        score: s.score,
        n: s.n,
      }));
      renderSimpleSvgBarChart(chartEl, topStrata, {
        valueKey: "score",
        isPct: true,
        barColor: focus.color,
        maxVal: 1.0,
      });
    }
  }

  function renderDiffAndStrata(detail) {
    const diff = detail.diff;
    const diffEl = $("diff-quadrant-grid");
    if (!diff) {
      diffEl.innerHTML = `<div class="panel-subtitle" style="grid-column:1/-1">Select a second model in "Compare vs" to view item-level gains &amp; regressions.</div>`;
    } else {
      const quads = [
        { id: "challenger_only", lbl: `Gains (${diff.challenger_label})`, val: `+${diff.challenger_only}`, cls: "gain" },
        { id: "baseline_only", lbl: `Regressions (${diff.baseline_label} only)`, val: `-${diff.baseline_only}`, cls: "regress" },
        { id: "both_fail", lbl: "Both Failed (Shared Room)", val: String(diff.both_fail), cls: "" },
        { id: "both_pass", lbl: "Both Passed", val: String(diff.both_pass), cls: "" },
      ];
      diffEl.innerHTML = quads
        .map(
          (q) => `
          <button class="diff-card ${q.cls} ${state.sampleFilters.quadrant === q.id ? "is-active" : ""}" data-quad="${q.id}" type="button">
            <div class="d-lbl">${esc(q.lbl)}</div>
            <div class="d-val">${esc(q.val)}</div>
          </button>`
        )
        .join("");

      diffEl.querySelectorAll(".diff-card").forEach((btn) => {
        btn.addEventListener("click", () => {
          const q = btn.dataset.quad;
          state.sampleFilters.quadrant = state.sampleFilters.quadrant === q ? "all" : q;
          state.sampleFilters.mode = "all";
          state.sampleFilters.offset = 0;
          $("filter-quadrant").value = state.sampleFilters.quadrant;
          $("filter-mode").value = "all";
          renderDiffAndStrata(detail);
          loadSamples();
        });
      });
    }

    const focus = getFocusRunDetail(detail);
    const strata = (focus && focus.strata) || [];
    $("strata-list").innerHTML = strata
      .map((s) => {
        const fillCls = s.score < 0.35 ? "low" : s.score < 0.7 ? "mid" : "";
        const active = state.sampleFilters.stratum === s.label;
        return `
          <div class="stratum-row ${active ? "is-active" : ""}" data-stratum="${esc(s.label)}">
            <span title="${esc(s.label)}" style="overflow:hidden;text-overflow:ellipsis">${esc(s.label)}</span>
            <div class="stratum-bar-bg"><div class="stratum-bar-fill ${fillCls}" style="width:${(s.score * 100).toFixed(0)}%"></div></div>
            <span class="mono">${pct(s.score, 0)}</span>
            <span class="mono" style="color:var(--ink-faint)">n=${s.n}</span>
          </div>`;
      })
      .join("");

    $("strata-list")
      .querySelectorAll(".stratum-row")
      .forEach((row) => {
        row.addEventListener("click", () => {
          const s = row.dataset.stratum;
          state.sampleFilters.stratum = state.sampleFilters.stratum === s ? "all" : s;
          state.sampleFilters.offset = 0;
          $("filter-stratum").value = state.sampleFilters.stratum;
          renderDiffAndStrata(detail);
          loadSamples();
        });
      });
  }

  function populateSampleFilterControls(detail) {
    const focus = getFocusRunDetail(detail);
    const modes = (focus && focus.failure_modes) || [];
    const modeSel = $("filter-mode");
    modeSel.innerHTML =
      `<option value="failures_only">Mode: Failures Only</option>` +
      `<option value="all">Mode: All Items</option>` +
      modes.map((m) => `<option value="${esc(m.id)}">${esc(m.label)} (${m.count})</option>`).join("");
    if (![...modeSel.options].some((o) => o.value === state.sampleFilters.mode)) {
      state.sampleFilters.mode = "failures_only";
    }
    modeSel.value = state.sampleFilters.mode;

    const strata = (focus && focus.strata) || [];
    const stratSel = $("filter-stratum");
    stratSel.innerHTML =
      `<option value="all">Stratum: All (${strata.length})</option>` +
      strata.map((s) => `<option value="${esc(s.label)}">${esc(s.label)} (${pct(s.score, 0)}, n=${s.n})</option>`).join("");
    stratSel.value = state.sampleFilters.stratum;

    $("filter-quadrant").value = state.sampleFilters.quadrant;
    $("filter-search").value = state.sampleFilters.search;
  }

  async function loadSamples() {
    const f = state.sampleFilters;
    const params = new URLSearchParams({
      run: state.focusRunId || "",
      mode: f.mode,
      stratum: f.stratum,
      quadrant: f.quadrant,
      search: f.search,
      offset: String(f.offset),
      limit: String(f.limit),
    });
    if (state.focusRunId) params.set("baseline", state.focusRunId);
    if (state.compareRunId) params.set("challenger", state.compareRunId);

    const resp = await fetch(
      `/api/dataset/${encodeURIComponent(state.activeTask)}/samples?${params.toString()}`,
      { cache: "no-store" }
    );
    const payload = await resp.json();
    renderSamples(payload);
  }

  function buildSvgBoxOverlay(gtBoxes, outputs) {
    const totalPredBoxes = outputs.reduce((acc, o) => acc + ((o.pred_boxes && o.pred_boxes.length) || 0), 0);
    if (!gtBoxes.length && !totalPredBoxes) {
      return "";
    }
    const dense = gtBoxes.length + totalPredBoxes > 40;
    const strokeW = dense ? 2.5 : 6;
    const rects = [];
    gtBoxes.forEach((b, idx) => {
      const [x1, y1, x2, y2] = b;
      rects.push(`
        <rect x="${x1}" y="${y1}" width="${Math.max(1, x2 - x1)}" height="${Math.max(1, y2 - y1)}"
              fill="rgba(16,185,129,${dense ? 0.06 : 0.12})" stroke="#10b981" stroke-width="${strokeW}" stroke-dasharray="${dense ? "8,5" : "18,10"}" />
        ${dense ? "" : `<text x="${Math.min(940, x1 + 6)}" y="${Math.max(28, y1 + 26)}" fill="#10b981" font-size="26" font-weight="700" font-family="monospace">GT${gtBoxes.length > 1 ? idx + 1 : ""}</text>`}`);
    });
    outputs.forEach((o) => {
      (o.pred_boxes || []).forEach((b) => {
        const [x1, y1, x2, y2] = b;
        rects.push(`
          <rect x="${x1}" y="${y1}" width="${Math.max(1, x2 - x1)}" height="${Math.max(1, y2 - y1)}"
                fill="none" stroke="${esc(o.color)}" stroke-width="${strokeW}" />
          ${dense ? "" : `<text x="${Math.min(900, x1 + 6)}" y="${Math.min(990, y2 - 8)}" fill="${esc(o.color)}" font-size="24" font-weight="700" font-family="monospace">${esc(o.label.slice(0, 12))}</text>`}`);
      });
    });
    return `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">${rects.join("")}</svg>`;
  }

  function renderSamples(payload) {
    const { total, offset, limit, items } = payload;
    const start = total ? offset + 1 : 0;
    const end = Math.min(total, offset + items.length);
    $("samples-summary").textContent = `Showing ${start}–${end} of ${total} matched items (Green dashed box = GT · Colored solid box = Model prediction)`;
    $("pager-info").textContent = `${start}–${end} / ${total}`;
    $("btn-prev-page").disabled = offset <= 0;
    $("btn-next-page").disabled = offset + limit >= total;

    if (!items.length) {
      $("samples-grid").innerHTML = `<div class="panel-subtitle">No items match the current filters. Try switching Mode to "All Items".</div>`;
      return;
    }

    $("samples-grid").innerHTML = items
      .map((item) => {
        const firstImg = (item.images || [])[0];
        const mediaHtml = firstImg
          ? `
            <div class="sample-media-box">
              <div class="overlay-stage">
                <img src="/api/media/${encodeURIComponent(firstImg.path).replace(/%2F/g, "/")}" loading="lazy" alt="${esc(item.id)}" />
                ${buildSvgBoxOverlay(item.gt_boxes || [], item.outputs || [])}
              </div>
            </div>`
          : "";

        const targetStr =
          typeof item.target === "object" && item.target !== null
            ? JSON.stringify(item.target)
            : String(item.target ?? "—");

        const outputsHtml = (item.outputs || [])
          .map((o) => {
            const metricTags = [];
            if (o.metrics && o.metrics.iou !== undefined) metricTags.push(`IoU=${Number(o.metrics.iou).toFixed(3)}`);
            if (o.metrics && o.metrics.abs_error !== undefined) metricTags.push(`err=${o.metrics.abs_error}`);
            if (o.tp !== null && o.tp !== undefined) metricTags.push(`TP=${o.tp} FP=${o.fp} FN=${o.fn}`);
            if (o.num_gt !== null && o.num_gt !== undefined) metricTags.push(`Pred=${o.num_pred}/${o.num_gt}`);
            if (o.dup_box_rate !== null && o.dup_box_rate !== undefined && o.dup_box_rate > 0) {
              metricTags.push(`Dup=${pct(o.dup_box_rate, 0)}`);
            }
            if (o.absent_fp !== null && o.absent_fp !== undefined) metricTags.push(o.absent_fp > 0 ? "Hallucinated FP" : "Clean []");
            if (o.completion_tokens) metricTags.push(`${o.completion_tokens} tok`);

            const instHtml = (o.per_instruction || []).length
              ? `<div class="inst-pills">${o.per_instruction
                  .map(
                    (pi) =>
                      `<span class="badge ${pi.passed ? "ok" : "crit"}">${pi.passed ? "✓" : "✗"} ${esc(pi.instruction_id)}</span>`
                  )
                  .join("")}</div>`
              : "";

            const thinkFlags = [];
            if (o.thinking_truncated) thinkFlags.push("TRUNCATED");
            if (o.budget_forced) thinkFlags.push("BUDGET-CAPPED");
            const thinkSuffix = thinkFlags.length ? ` · ${thinkFlags.join(" · ")}` : "";
            const thinkHtml = o.reasoning
              ? `
                <details class="thinking-details">
                  <summary>Thinking trace (${o.reasoning.length} chars${thinkSuffix})</summary>
                  <pre class="thinking-pre">${esc(o.reasoning)}</pre>
                </details>`
              : o.thinking_truncated
              ? `<div class="badge crit" style="margin-top:5px">Truncated in thinking (no answer emitted)</div>`
              : "";

            return `
              <div class="output-box" style="border-left-color:${esc(o.color)}">
                <div class="output-box-head">
                  <span class="output-model-name">
                    <span class="model-swatch" style="background:${esc(o.color)}"></span>
                    ${esc(o.label)}
                  </span>
                  <span>
                    <span class="badge ${esc(o.mode_tone)}">${esc(o.mode_label)}</span>
                    ${metricTags.length ? `<span class="badge mono">${esc(metricTags.join(" · "))}</span>` : ""}
                  </span>
                </div>
                <div class="output-pred">${esc(o.prediction || "(empty output)")}</div>
                ${instHtml}
                ${thinkHtml}
              </div>`;
          })
          .join("");

        return `
          <article class="sample-card">
            <div class="sample-head">
              <span class="sample-id">${esc(item.id)}</span>
              <div>
                <span class="badge">${esc(item.stratum)}</span>
                ${item.is_absent ? `<span class="badge warn">Absent Query</span>` : ""}
              </div>
            </div>
            ${mediaHtml}
            ${item.prompt ? `<div class="sample-prompt">${esc(item.prompt)}</div>` : ""}
            <div class="sample-target mono"><strong>GT:</strong> ${esc(targetStr.slice(0, 260))}${targetStr.length > 260 ? "…" : ""}</div>
            <div class="output-list">${outputsHtml}</div>
          </article>`;
      })
      .join("");
  }

  /* ==================== EVENT WIRING ==================== */

  function initEvents() {
    $("nav-overview").addEventListener("click", () => setPage("overview"));
    $("nav-detail").addEventListener("click", () => setPage("detail", state.activeTask));
    const navExp = $("nav-experiments");
    if (navExp) {
      navExp.addEventListener("click", () => setPage("experiments", state.activeExperiment));
    }

    $("baseline-select").addEventListener("change", (ev) => {
      state.baselineId = ev.target.value;
      renderOverview();
    });

    $("toggle-bar-labels").addEventListener("change", (ev) => {
      state.showBarLabels = ev.target.checked;
      renderOverviewBarChart();
    });

    $("detail-focus-select").addEventListener("change", (ev) => {
      state.focusRunId = ev.target.value;
      state.sampleFilters.offset = 0;
      loadDatasetDetail();
    });

    $("detail-compare-select").addEventListener("change", (ev) => {
      state.compareRunId = ev.target.value;
      state.sampleFilters.offset = 0;
      loadDatasetDetail();
    });

    $("filter-mode").addEventListener("change", (ev) => {
      state.sampleFilters.mode = ev.target.value;
      state.sampleFilters.offset = 0;
      loadSamples();
    });
    $("filter-stratum").addEventListener("change", (ev) => {
      state.sampleFilters.stratum = ev.target.value;
      state.sampleFilters.offset = 0;
      loadSamples();
    });
    $("filter-quadrant").addEventListener("change", (ev) => {
      state.sampleFilters.quadrant = ev.target.value;
      state.sampleFilters.offset = 0;
      loadSamples();
    });

    let searchTimer = null;
    $("filter-search").addEventListener("input", (ev) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.sampleFilters.search = ev.target.value;
        state.sampleFilters.offset = 0;
        loadSamples();
      }, 220);
    });

    $("btn-clear-filters").addEventListener("click", () => {
      state.sampleFilters = {
        mode: "all",
        stratum: "all",
        quadrant: "all",
        search: "",
        offset: 0,
        limit: state.sampleFilters.limit,
      };
      if (state.detailData) {
        populateSampleFilterControls(state.detailData);
        renderFailureModes(state.detailData);
        renderDiffAndStrata(state.detailData);
      }
      loadSamples();
    });

    $("btn-prev-page").addEventListener("click", () => {
      state.sampleFilters.offset = Math.max(0, state.sampleFilters.offset - state.sampleFilters.limit);
      loadSamples();
    });
    $("btn-next-page").addEventListener("click", () => {
      state.sampleFilters.offset += state.sampleFilters.limit;
      loadSamples();
    });

    $("btn-reload").addEventListener("click", async () => {
      await fetch("/api/reload", { method: "POST" });
      await loadOverview();
      if (window.HaloExperiments) {
        await window.HaloExperiments.reload();
      }
    });

    const themeBtn = $("btn-theme");
    const savedTheme = localStorage.getItem("halo-eval-theme") || "paper";
    document.documentElement.setAttribute("data-theme", savedTheme);
    themeBtn.textContent = savedTheme === "slate" ? "Paper" : "Slate";
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "slate" ? "paper" : "slate";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("halo-eval-theme", next);
      themeBtn.textContent = next === "slate" ? "Paper" : "Slate";
    });

    window.addEventListener("hashchange", () => {
      readUrlHash();
      const arg =
        state.page === "detail"
          ? state.activeTask
          : state.page === "experiments"
            ? state.activeExperiment
            : null;
      setPage(state.page, arg);
    });
  }

  window.HaloDashboard = {
    getOverview: () => state.overview,
    isRunVisible: (runId) => state.visibleRunIds.has(runId),
    togglePinRuns: (runIds) => {
      if (!state.overview) return false;
      const valid = new Set(state.overview.runs.map((r) => r.run_id));
      const ids = runIds.filter((id) => valid.has(id));
      if (!ids.length) return false;
      const allActive = ids.every((id) => state.visibleRunIds.has(id));
      if (allActive && state.visibleRunIds.size > ids.length) {
        ids.forEach((id) => state.visibleRunIds.delete(id));
        return false;
      }
      ids.forEach((id) => state.visibleRunIds.add(id));
      return true;
    },
    openOverviewWithRuns: (runIds, baselineRunId = null) => {
      if (!state.overview) return;
      const valid = new Set(state.overview.runs.map((r) => r.run_id));
      const ids = runIds.filter((id) => valid.has(id));
      if (ids.length) {
        state.visibleRunIds = new Set(ids);
      }
      if (baselineRunId && valid.has(baselineRunId)) {
        state.baselineId = baselineRunId;
        state.visibleRunIds.add(baselineRunId);
      }
      populateRunSelects();
      setPage("overview");
    },
    openDatasetDeepDive: (taskId, focusRunId = null, compareRunId = null) => {
      if (!state.overview) return;
      const valid = new Set(state.overview.runs.map((r) => r.run_id));
      if (focusRunId && valid.has(focusRunId)) {
        state.focusRunId = focusRunId;
      }
      if (compareRunId && valid.has(compareRunId) && compareRunId !== state.focusRunId) {
        state.compareRunId = compareRunId;
      }
      populateRunSelects();
      setPage("detail", taskId);
    },
    setExperimentHash: (expId) => {
      state.activeExperiment = expId || null;
      if (state.page === "experiments") {
        syncUrlHash();
      }
    },
  };

  readUrlHash();
  initEvents();
  loadOverview();
})();
