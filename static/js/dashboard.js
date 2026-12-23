/* ==========================================================================
   AeroPulse Predictive Maintenance Dashboard — Frontend Controller
   Connects all 6 pages to Flask REST APIs using real model predictions
   and real NASA C-MAPSS FD001 sensor histories.
   ========================================================================== */

(() => {
  "use strict";

  const PAGE_META = {
    overview: {
      title: "Fleet Overview",
      subtitle: "Automated Remaining Useful Life (RUL) Monitoring Across NASA FD001 Fleet",
      path: "/",
    },
    engine: {
      title: "Engine Analysis",
      subtitle: "Individual Engine Telemetry, Causal Sensor Trends & Historical Cycle Simulation",
      path: "/engine",
    },
    maintenance: {
      title: "Maintenance Center",
      subtitle: "Priority Queue, Critical Alerts & Configurable Demonstration Thresholds",
      path: "/maintenance",
    },
    upload: {
      title: "Upload & Predict",
      subtitle: "Automated Validation & Multi-Engine RUL Inference from CSV / TXT Sensor Files",
      path: "/upload",
    },
    performance: {
      title: "Model Performance",
      subtitle: "Validation vs Independent Official NASA Test Analytics for the Deployed Model",
      path: "/performance",
    },
    project: {
      title: "Project Information",
      subtitle: "Predictive Analytics Problem Statement, Architecture, Methodology & Limitations",
      path: "/project",
    },
  };

  const COLORS = {
    cyan: "#2dd4bf",
    blue: "#3b82f6",
    indigo: "#7c6bf0",
    normal: "#22c57e",
    warning: "#f59e2d",
    critical: "#f03e4b",
    grid: "rgba(255, 255, 255, 0.065)",
    tick: "#8b95a5",
  };

  const state = {
    activePage: document.body.dataset.initialPage || "overview",
    selectedUnit: document.body.dataset.initialUnit
      ? parseInt(document.body.dataset.initialUnit, 10)
      : null,
    selectedSensor: "sensor_11",
    thresholds: {
      critical: 30,
      warning: 60,
    },
    fleetData: null,
    fleetQuery: {
      search: "",
      status: "all",
      sort: "predicted_rul",
      order: "asc",
    },
    engineList: [],
    engineDetail: null,
    simCycleIdx: 0,
    simTimer: null,
    performanceData: null,
    lastUploadResults: null,
    charts: {},
  };

  // =========================================================================
  // Utility Helpers
  // =========================================================================

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showGlobalError(msg) {
    const banner = document.getElementById("globalErrorBanner");
    const text = document.getElementById("globalErrorText");
    if (!msg) {
      banner.style.display = "none";
      return;
    }
    text.textContent = msg;
    banner.style.display = "flex";
  }

  async function apiGet(url) {
    const res = await fetch(url, { headers: { Accept: "application/json" } });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed with status ${res.status}`);
    }
    return data;
  }

  function statusBadgeHtml(statusKey, statusLabel) {
    const cls =
      statusKey === "critical"
        ? "badge-critical"
        : statusKey === "warning"
        ? "badge-warning"
        : "badge-normal";
    return `<span class="badge ${cls}">${escapeHtml(statusLabel)}</span>`;
  }

  function statusColor(statusKey) {
    if (statusKey === "critical") return COLORS.critical;
    if (statusKey === "warning") return COLORS.warning;
    return COLORS.normal;
  }

  function classifyClient(rul) {
    const val = Math.max(0, Number(rul));
    if (val <= state.thresholds.critical) {
      return {
        status: "Critical",
        status_key: "critical",
        urgency: "Immediate Action Required",
        action:
          "Schedule immediate borescope inspection and ground engine for priority overhaul; prepare replacement module before next dispatch.",
      };
    }
    if (val <= state.thresholds.warning) {
      return {
        status: "Warning",
        status_key: "warning",
        urgency: "Plan Maintenance Soon",
        action:
          "Schedule preventive maintenance at next planned shop visit and increase sensor trend inspection frequency.",
      };
    }
    return {
      status: "Normal",
      status_key: "normal",
      urgency: "Normal Monitoring",
      action:
        "Continue standard operational monitoring across upcoming cycles; no immediate maintenance intervention required.",
    };
  }

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      delete state.charts[key];
    }
  }

  function baseChartOptions(yTitle, xTitle) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 240 },
      plugins: {
        legend: {
          labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11.5 } },
        },
        tooltip: {
          backgroundColor: "#0c0e14",
          titleColor: "#f4f6fa",
          bodyColor: "#cbd5e1",
          borderColor: "rgba(255,255,255,0.16)",
          borderWidth: 1,
          padding: 10,
        },
      },
      scales: {
        x: {
          grid: { color: COLORS.grid },
          ticks: { color: COLORS.tick, font: { size: 11 } },
          title: xTitle
            ? { display: true, text: xTitle, color: COLORS.tick, font: { size: 11.5 } }
            : { display: false },
        },
        y: {
          grid: { color: COLORS.grid },
          ticks: { color: COLORS.tick, font: { size: 11 } },
          title: yTitle
            ? { display: true, text: yTitle, color: COLORS.tick, font: { size: 11.5 } }
            : { display: false },
        },
      },
    };
  }

  function updateTopbarThresholds() {
    const el = document.getElementById("topbarThresholdText");
    if (el) {
      el.innerHTML = `&le;${state.thresholds.critical} / &le;${state.thresholds.warning} cyc`;
    }
    const cInput = document.getElementById("inputCriticalThreshold");
    const wInput = document.getElementById("inputWarningThreshold");
    if (cInput) cInput.value = state.thresholds.critical;
    if (wInput) wInput.value = state.thresholds.warning;
  }

  // =========================================================================
  // Navigation & Layout Controls
  // =========================================================================

  function stopSimulation() {
    if (state.simTimer) {
      clearInterval(state.simTimer);
      state.simTimer = null;
      const btn = document.getElementById("simPlayBtn");
      if (btn) {
        btn.innerHTML = `<i data-lucide="play" style="width:13px;height:13px"></i><span>Play Simulation</span>`;
        lucide.createIcons();
      }
    }
  }

  function navigateTo(page, options = {}) {
    if (!PAGE_META[page]) page = "overview";
    stopSimulation();
    showGlobalError(null);

    state.activePage = page;
    if (options.unit) {
      state.selectedUnit = parseInt(options.unit, 10);
    }

    // Update URL without full page reload
    if (!options.skipHistory) {
      const targetUrl =
        page === "engine" && state.selectedUnit
          ? `/engine/${state.selectedUnit}`
          : PAGE_META[page].path;
      window.history.pushState({ page, unit: state.selectedUnit }, "", targetUrl);
    }

    // Update sidebar active state
    document.querySelectorAll(".nav-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.page === page);
    });

    // Switch visible section
    document.querySelectorAll(".page-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `page-${page}`);
    });

    // Close mobile sidebar if open
    document.getElementById("sidebar").classList.remove("mobile-open");
    document.getElementById("sidebarOverlay").classList.remove("active");

    // Update topbar titles
    document.getElementById("topbarTitle").textContent = PAGE_META[page].title;
    document.getElementById("topbarSubtitle").textContent = PAGE_META[page].subtitle;

    // Load page data
    if (page === "overview") loadOverview();
    else if (page === "engine") loadEnginePage();
    else if (page === "maintenance") loadMaintenancePage();
    else if (page === "performance") loadPerformancePage();
  }

  // =========================================================================
  // PAGE 1: FLEET OVERVIEW
  // =========================================================================

  async function loadOverview() {
    try {
      const params = new URLSearchParams({
        critical: state.thresholds.critical,
        warning: state.thresholds.warning,
        search: state.fleetQuery.search,
        status: state.fleetQuery.status,
        sort: state.fleetQuery.sort,
        order: state.fleetQuery.order,
      });

      const data = await apiGet(`/api/fleet?${params.toString()}`);
      state.fleetData = data;
      renderOverview(data);
    } catch (err) {
      showGlobalError(`Fleet overview error: ${err.message}`);
    }
  }

  function renderOverview(data) {
    const { kpis, status_distribution, lowest_rul_engines, priority_ranking, rul_distribution, all_engines_by_id, engines, thresholds, model_info } = data;

    if (model_info && model_info.selected_model) {
      document.getElementById("sidebarModelLabel").textContent = model_info.selected_model;
    }

    // KPI Cards
    document.getElementById("kpiTotalEngines").textContent = kpis.total_engines;
    document.getElementById("kpiCriticalEngines").textContent = kpis.critical_engines;
    document.getElementById("kpiWarningEngines").textContent = kpis.warning_engines;
    document.getElementById("kpiNormalEngines").textContent = kpis.normal_engines;
    document.getElementById("kpiAvgRul").textContent = `${kpis.average_predicted_rul.toFixed(1)}`;

    document.getElementById("kpiCriticalRule").innerHTML = `RUL &le; ${thresholds.critical} cycles`;
    document.getElementById("kpiWarningRule").innerHTML = `${thresholds.critical} &lt; RUL &le; ${thresholds.warning} cycles`;
    document.getElementById("kpiNormalRule").innerHTML = `RUL &gt; ${thresholds.warning} cycles`;

    const earliest = kpis.earliest_maintenance_engine;
    const earliestCard = document.getElementById("kpiEarliestCard");
    if (earliest) {
      document.getElementById("kpiEarliestEngine").textContent = `Engine #${earliest.unit}`;
      document.getElementById("kpiEarliestMeta").textContent = `Pred. RUL: ${earliest.predicted_rul.toFixed(1)} cycles (Click to inspect)`;
      earliestCard.onclick = () => navigateTo("engine", { unit: earliest.unit });
    }

    // Chart 1: Fleet RUL Comparison across all 100 engines
    destroyChart("fleetComparison");
    const ctxComp = document.getElementById("chartFleetComparison");
    state.charts.fleetComparison = new Chart(ctxComp, {
      type: "bar",
      data: {
        labels: all_engines_by_id.map((e) => `#${e.unit}`),
        datasets: [
          {
            label: "Predicted RUL (cycles)",
            data: all_engines_by_id.map((e) => e.predicted_rul),
            backgroundColor: all_engines_by_id.map((e) => statusColor(e.status_key)),
            borderRadius: 2,
          },
        ],
      },
      options: {
        ...baseChartOptions("Predicted RUL (cycles)", "Engine Unit ID"),
        plugins: {
          ...baseChartOptions().plugins,
          legend: { display: false },
          tooltip: {
            ...baseChartOptions().plugins.tooltip,
            callbacks: {
              title: (items) => `Engine ${items[0].label}`,
              label: (item) => {
                const e = all_engines_by_id[item.dataIndex];
                return [
                  `Predicted RUL: ${e.predicted_rul.toFixed(2)} cycles`,
                  `Latest Cycle: ${e.latest_cycle}`,
                  `Est. Failure Cycle: ${e.estimated_failure_cycle}`,
                  `Status: ${e.status}`,
                ];
              },
            },
          },
        },
        onClick: (_evt, elements) => {
          if (elements.length > 0) {
            const eng = all_engines_by_id[elements[0].index];
            navigateTo("engine", { unit: eng.unit });
          }
        },
      },
    });

    // Chart 2: Maintenance Status Distribution Doughnut
    destroyChart("statusDistribution");
    const ctxDist = document.getElementById("chartStatusDistribution");
    state.charts.statusDistribution = new Chart(ctxDist, {
      type: "doughnut",
      data: {
        labels: [
          `Critical (≤${thresholds.critical})`,
          `Warning (${thresholds.critical + 1}–${thresholds.warning})`,
          `Normal (>${thresholds.warning})`,
        ],
        datasets: [
          {
            data: [
              status_distribution.critical,
              status_distribution.warning,
              status_distribution.normal,
            ],
            backgroundColor: [COLORS.critical, COLORS.warning, COLORS.normal],
            borderColor: "#11141c",
            borderWidth: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "64%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: "#cbd5e1", padding: 14, boxWidth: 12, font: { size: 12 } },
          },
          tooltip: baseChartOptions().plugins.tooltip,
        },
      },
    });

    // Chart 3: Lowest RUL Horizontal Bar
    destroyChart("lowestRul");
    const ctxLow = document.getElementById("chartLowestRul");
    state.charts.lowestRul = new Chart(ctxLow, {
      type: "bar",
      data: {
        labels: lowest_rul_engines.map((e) => `Engine #${e.unit}`),
        datasets: [
          {
            label: "Predicted RUL",
            data: lowest_rul_engines.map((e) => e.predicted_rul),
            backgroundColor: lowest_rul_engines.map((e) => statusColor(e.status_key)),
            borderRadius: 4,
          },
        ],
      },
      options: {
        ...baseChartOptions(null, "Predicted RUL (cycles)"),
        indexAxis: "y",
        plugins: {
          ...baseChartOptions().plugins,
          legend: { display: false },
        },
        onClick: (_evt, elements) => {
          if (elements.length > 0) {
            const eng = lowest_rul_engines[elements[0].index];
            navigateTo("engine", { unit: eng.unit });
          }
        },
      },
    });

    // Chart 4: RUL Distribution Histogram
    destroyChart("rulHistogram");
    const ctxHist = document.getElementById("chartRulHistogram");
    state.charts.rulHistogram = new Chart(ctxHist, {
      type: "bar",
      data: {
        labels: rul_distribution.map((b) => b.label),
        datasets: [
          {
            label: "Engine Count",
            data: rul_distribution.map((b) => b.count),
            backgroundColor: rul_distribution.map((b) =>
              b.max <= thresholds.critical
                ? COLORS.critical
                : b.max <= thresholds.warning
                ? COLORS.warning
                : COLORS.cyan
            ),
            borderRadius: 4,
          },
        ],
      },
      options: {
        ...baseChartOptions("Engines", "Predicted RUL Bin (cycles)"),
        plugins: {
          ...baseChartOptions().plugins,
          legend: { display: false },
        },
      },
    });

    // Priority Ranking List
    const priorityEl = document.getElementById("overviewPriorityList");
    priorityEl.innerHTML = priority_ranking
      .map(
        (e, idx) => `
      <div class="priority-item" data-inspect-unit="${e.unit}">
        <div style="display:flex;align-items:center;gap:10px;min-width:0">
          <span class="mono" style="font-size:11.5px;color:var(--text-muted);width:22px">#${idx + 1}</span>
          <div>
            <div style="font-weight:600;font-size:13px">Engine #${e.unit}</div>
            <div style="font-size:11.5px;color:var(--text-secondary)">Cycle ${e.latest_cycle} &bull; Est. Fail: ${e.estimated_failure_cycle}</div>
          </div>
        </div>
        <div style="text-align:right">
          <div class="mono" style="font-weight:700;font-size:13px;color:${statusColor(e.status_key)}">${e.predicted_rul.toFixed(1)} cyc</div>
          ${statusBadgeHtml(e.status_key, e.status)}
        </div>
      </div>`
      )
      .join("");

    priorityEl.querySelectorAll("[data-inspect-unit]").forEach((el) => {
      el.addEventListener("click", () => {
        navigateTo("engine", { unit: parseInt(el.dataset.inspectUnit, 10) });
      });
    });

    // Interactive Fleet Table
    renderFleetTable(engines);
  }

  function renderFleetTable(engines) {
    const tbody = document.getElementById("fleetTableBody");
    document.getElementById("fleetTableCount").textContent = `Showing ${engines.length} engine(s)`;

    if (!engines.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-state">No engines match your current search or status filter.</td></tr>`;
      return;
    }

    tbody.innerHTML = engines
      .map(
        (e) => `
      <tr>
        <td class="mono" style="font-weight:600">Engine #${e.unit}</td>
        <td class="mono">${e.latest_cycle}</td>
        <td class="mono" style="font-weight:600;color:${statusColor(e.status_key)}">${e.predicted_rul.toFixed(2)}</td>
        <td class="mono">${e.estimated_failure_cycle.toFixed(1)}</td>
        <td>${statusBadgeHtml(e.status_key, e.status)}</td>
        <td>
          <button class="btn btn-sm btn-ghost" data-view-unit="${e.unit}">
            View Details
          </button>
        </td>
      </tr>`
      )
      .join("");

    tbody.querySelectorAll("[data-view-unit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        navigateTo("engine", { unit: parseInt(btn.dataset.viewUnit, 10) });
      });
    });
  }

  // =========================================================================
  // PAGE 2: ENGINE ANALYSIS + HISTORICAL SIMULATION
  // =========================================================================

  async function loadEnginePage() {
    try {
      // Load searchable engine selector list if not yet loaded or thresholds changed
      const listRes = await apiGet(
        `/api/engines?critical=${state.thresholds.critical}&warning=${state.thresholds.warning}`
      );
      state.engineList = listRes.engines || [];
      populateEngineSelector();

      if (!state.selectedUnit && state.engineList.length) {
        // Default to the earliest-maintenance engine for immediate analytical value
        const sorted = [...state.engineList].sort((a, b) => a.predicted_rul - b.predicted_rul);
        state.selectedUnit = sorted[0].unit;
      }

      document.getElementById("engineSelect").value = String(state.selectedUnit);
      await loadEngineDetail(state.selectedUnit);
    } catch (err) {
      showGlobalError(`Engine analysis error: ${err.message}`);
    }
  }

  function populateEngineSelector(filterText = "") {
    const select = document.getElementById("engineSelect");
    const q = filterText.trim().toLowerCase();
    const filtered = state.engineList.filter((e) => {
      if (!q) return true;
      return (
        String(e.unit).includes(q) ||
        `engine ${e.unit}`.includes(q) ||
        e.status.toLowerCase().includes(q)
      );
    });

    select.innerHTML = filtered
      .map(
        (e) =>
          `<option value="${e.unit}">Engine #${e.unit} — Latest Cycle ${e.latest_cycle} — RUL ${e.predicted_rul.toFixed(1)} (${e.status})</option>`
      )
      .join("");

    if (filtered.length && !filtered.some((e) => e.unit === state.selectedUnit)) {
      select.value = String(filtered[0].unit);
    } else if (state.selectedUnit) {
      select.value = String(state.selectedUnit);
    }
  }

  async function loadEngineDetail(unitId) {
    stopSimulation();
    try {
      const data = await apiGet(
        `/api/engine/${unitId}?critical=${state.thresholds.critical}&warning=${state.thresholds.warning}`
      );
      state.engineDetail = data;

      const cycles = data.history.cycles;
      state.simCycleIdx = cycles.length - 1; // default to latest available cycle

      // Populate cycle dropdown
      const cycleSelect = document.getElementById("cycleSelect");
      cycleSelect.innerHTML = cycles
        .map((c) => `<option value="${c}">Cycle ${c}${c === cycles[cycles.length - 1] ? " (Latest)" : ""}</option>`)
        .join("");
      cycleSelect.value = String(cycles[state.simCycleIdx]);

      // Configure simulation slider
      const slider = document.getElementById("simCycleSlider");
      slider.min = "0";
      slider.max = String(cycles.length - 1);
      slider.value = String(state.simCycleIdx);

      // Populate sensor selector
      const sensorSelect = document.getElementById("sensorSelect");
      sensorSelect.innerHTML = data.available_sensors
        .map(
          (s) =>
            `<option value="${s.id}">${s.id} — ${s.name} (${s.symbol}${s.unit ? ", " + s.unit : ""})</option>`
        )
        .join("");

      if (!data.history.sensors[state.selectedSensor]) {
        state.selectedSensor = data.available_sensors[0].id;
      }
      sensorSelect.value = state.selectedSensor;

      renderEngineAtCycleIndex(state.simCycleIdx);
    } catch (err) {
      showGlobalError(`Failed to load Engine #${unitId}: ${err.message}`);
    }
  }

  function renderEngineAtCycleIndex(idx) {
    const data = state.engineDetail;
    if (!data) return;

    const cycles = data.history.cycles;
    const clampedIdx = Math.max(0, Math.min(idx, cycles.length - 1));
    state.simCycleIdx = clampedIdx;

    const currentCycle = cycles[clampedIdx];
    const maxCycle = cycles[cycles.length - 1];
    const predRul = data.history.predicted_rul[clampedIdx];
    const estFailure = Number((currentCycle + predRul).toFixed(1));
    const maint = classifyClient(predRul);

    // Sync controls
    document.getElementById("simCycleSlider").value = String(clampedIdx);
    document.getElementById("cycleSelect").value = String(currentCycle);
    document.getElementById("simCycleLabel").textContent = `Cycle ${currentCycle} / ${maxCycle}`;

    // Update KPIs
    document.getElementById("engKpiUnit").textContent = `Engine #${data.engine.unit}`;
    document.getElementById("engKpiCycle").textContent = String(currentCycle);
    document.getElementById("engKpiMaxCycle").textContent = `Max recorded: ${maxCycle} cycles`;
    const rulEl = document.getElementById("engKpiRul");
    rulEl.textContent = `${predRul.toFixed(1)} cyc`;
    rulEl.style.color = statusColor(maint.status_key);
    document.getElementById("engKpiFailCycle").textContent = `Cycle ${estFailure.toFixed(1)}`;
    document.getElementById("engKpiStatusBadge").innerHTML = statusBadgeHtml(
      maint.status_key,
      maint.status
    );
    document.getElementById("engKpiUrgencyText").textContent = maint.urgency;

    const statusIcon = document.getElementById("engKpiStatusIcon");
    statusIcon.className = `kpi-icon ${maint.status_key}`;

    const callout = document.getElementById("engActionCallout");
    callout.className = `action-callout ${maint.status_key}`;
    document.getElementById("engActionText").textContent = maint.action;
    document.getElementById("engThresholdNote").textContent =
      `Demonstration thresholds: Critical ≤ ${state.thresholds.critical}, Warning ≤ ${state.thresholds.warning} cycles (non-certified).`;

    // Slice arrays up to current simulated cycle (strictly causal replay)
    const sliceEnd = clampedIdx + 1;
    const visCycles = cycles.slice(0, sliceEnd);
    const visRul = data.history.predicted_rul.slice(0, sliceEnd);

    // Chart 1: Predicted RUL vs Operating Cycles
    destroyChart("engineRul");
    const ctxRul = document.getElementById("chartEngineRul");
    state.charts.engineRul = new Chart(ctxRul, {
      type: "line",
      data: {
        labels: visCycles,
        datasets: [
          {
            label: "Predicted RUL (cycles)",
            data: visRul,
            borderColor: COLORS.cyan,
            backgroundColor: "rgba(45, 212, 191, 0.12)",
            fill: true,
            borderWidth: 2,
            pointRadius: visCycles.length <= 25 ? 3 : 0,
            pointHoverRadius: 5,
            tension: 0.15,
          },
          {
            label: `Critical Threshold (${state.thresholds.critical})`,
            data: visCycles.map(() => state.thresholds.critical),
            borderColor: COLORS.critical,
            borderDash: [6, 4],
            borderWidth: 1.5,
            pointRadius: 0,
          },
          {
            label: `Warning Threshold (${state.thresholds.warning})`,
            data: visCycles.map(() => state.thresholds.warning),
            borderColor: COLORS.warning,
            borderDash: [6, 4],
            borderWidth: 1.5,
            pointRadius: 0,
          },
        ],
      },
      options: {
        ...baseChartOptions("Predicted RUL (cycles)", "Operating Cycle"),
        animation: false,
      },
    });

    // Selected Sensor Charts
    const sensorKey = state.selectedSensor;
    const sensorObj = data.history.sensors[sensorKey];
    const sm = sensorObj.metadata;

    document.getElementById("sensorChartTitle").textContent =
      `${sensorKey} — ${sm.name} (${sm.symbol}) & Rolling Averages`;
    document.getElementById("sensorChartSubtitle").textContent =
      `${sm.description} [${sm.unit || "units"}] — Raw signal with 5-cycle & 15-cycle causal rolling means`;
    document.getElementById("trendChartTitle").textContent =
      `${sensorKey} (${sm.symbol}) — Recent Degradation Trend`;

    destroyChart("engineSensor");
    const ctxSens = document.getElementById("chartEngineSensor");
    state.charts.engineSensor = new Chart(ctxSens, {
      type: "line",
      data: {
        labels: visCycles,
        datasets: [
          {
            label: "Raw Sensor Reading",
            data: sensorObj.raw.slice(0, sliceEnd),
            borderColor: "rgba(148, 163, 184, 0.45)",
            borderWidth: 1.2,
            pointRadius: 0,
          },
          {
            label: "5-Cycle Rolling Mean",
            data: sensorObj.roll_mean_5.slice(0, sliceEnd),
            borderColor: COLORS.cyan,
            borderWidth: 2,
            pointRadius: 0,
          },
          {
            label: "15-Cycle Rolling Mean",
            data: sensorObj.roll_mean_15.slice(0, sliceEnd),
            borderColor: COLORS.warning,
            borderWidth: 2,
            pointRadius: 0,
          },
        ],
      },
      options: {
        ...baseChartOptions(sm.unit || sensorKey, "Operating Cycle"),
        animation: false,
      },
    });

    destroyChart("engineTrend");
    const ctxTrend = document.getElementById("chartEngineTrend");
    state.charts.engineTrend = new Chart(ctxTrend, {
      type: "line",
      data: {
        labels: visCycles,
        datasets: [
          {
            label: "Short-vs-Medium Trend (Roll5 − Roll15)",
            data: sensorObj.trend_5_15.slice(0, sliceEnd),
            borderColor: COLORS.indigo,
            borderWidth: 1.8,
            pointRadius: 0,
          },
          {
            label: "Shift From Engine Baseline (Roll5 − Expanding Mean)",
            data: sensorObj.delta_baseline.slice(0, sliceEnd),
            borderColor: COLORS.normal,
            borderWidth: 1.8,
            pointRadius: 0,
          },
        ],
      },
      options: {
        ...baseChartOptions("Delta from Trend/Baseline", "Operating Cycle"),
        animation: false,
      },
    });

    // Snapshot Grid at active cycle
    const snapSensors = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15", "sensor_20"];
    const snapEl = document.getElementById("engSnapshotGrid");
    snapEl.innerHTML = snapSensors
      .filter((k) => data.history.sensors[k])
      .map((k) => {
        const sInfo = data.history.sensors[k];
        const val = sInfo.raw[clampedIdx];
        const r5 = sInfo.roll_mean_5[clampedIdx];
        return `
        <div class="meta-kv">
          <div class="meta-kv-label">${k} &bull; ${escapeHtml(sInfo.metadata.symbol)} (${escapeHtml(sInfo.metadata.name)})</div>
          <div class="meta-kv-val mono">${val} <span style="font-size:11px;color:var(--text-muted);font-weight:400">${escapeHtml(sInfo.metadata.unit)} | 5-cyc avg: ${r5}</span></div>
        </div>`;
      })
      .join("");
  }

  // =========================================================================
  // PAGE 3: MAINTENANCE CENTER
  // =========================================================================

  async function loadMaintenancePage() {
    try {
      const data = await apiGet(
        `/api/maintenance?critical=${state.thresholds.critical}&warning=${state.thresholds.warning}`
      );
      renderMaintenancePage(data);
    } catch (err) {
      showGlobalError(`Maintenance center error: ${err.message}`);
    }
  }

  function renderMaintenancePage(data) {
    document.getElementById("maintCriticalBadge").textContent = `${data.summary.critical_count} Critical`;
    document.getElementById("maintWarningBadge").textContent = `${data.summary.warning_count} Warning`;
    document.getElementById("maintenanceMethodologyNote").textContent = data.methodology_note;

    const renderAlertList = (items, containerId, emptyMsg, isWarning) => {
      const el = document.getElementById(containerId);
      if (!items.length) {
        el.innerHTML = `<div class="empty-state">${escapeHtml(emptyMsg)}</div>`;
        return;
      }
      el.innerHTML = items
        .map(
          (e) => `
        <div class="alert-card ${isWarning ? "warning" : ""}">
          <div class="alert-card-top">
            <div>
              <strong class="mono">Engine #${e.unit}</strong>
              <span class="mono" style="margin-left:8px;font-size:12px;color:${statusColor(e.status_key)}">Pred. RUL: ${e.predicted_rul.toFixed(1)} cycles</span>
            </div>
            <button class="btn btn-sm btn-ghost" data-maint-unit="${e.unit}">Inspect</button>
          </div>
          <div style="font-size:12px;color:var(--text-muted)">Latest Cycle: ${e.latest_cycle} &bull; Est. Failure Cycle: ${e.estimated_failure_cycle.toFixed(1)}</div>
          <div class="alert-action">${escapeHtml(e.action)}</div>
        </div>`
        )
        .join("");

      el.querySelectorAll("[data-maint-unit]").forEach((btn) => {
        btn.addEventListener("click", () =>
          navigateTo("engine", { unit: parseInt(btn.dataset.maintUnit, 10) })
        );
      });
    };

    renderAlertList(
      data.critical_alerts,
      "criticalAlertsList",
      "No engines currently fall within the Critical threshold.",
      false
    );
    renderAlertList(
      data.warning_alerts,
      "warningAlertsList",
      "No engines currently fall within the Warning threshold.",
      true
    );

    const tbody = document.getElementById("maintenanceQueueBody");
    tbody.innerHTML = data.priority_queue
      .map(
        (e, idx) => `
      <tr>
        <td class="mono" style="color:var(--text-muted)">#${idx + 1}</td>
        <td class="mono" style="font-weight:600">Engine #${e.unit}</td>
        <td class="mono">${e.latest_cycle}</td>
        <td class="mono" style="font-weight:700;color:${statusColor(e.status_key)}">${e.predicted_rul.toFixed(2)} cyc</td>
        <td class="mono">${e.estimated_failure_cycle.toFixed(1)}</td>
        <td>${statusBadgeHtml(e.status_key, e.status)}</td>
        <td style="font-size:12.5px;color:var(--text-secondary);max-width:340px">${escapeHtml(e.action)}</td>
        <td><button class="btn btn-sm btn-ghost" data-queue-unit="${e.unit}">Inspect</button></td>
      </tr>`
      )
      .join("");

    tbody.querySelectorAll("[data-queue-unit]").forEach((btn) => {
      btn.addEventListener("click", () =>
        navigateTo("engine", { unit: parseInt(btn.dataset.queueUnit, 10) })
      );
    });
  }

  // =========================================================================
  // PAGE 4: UPLOAD & PREDICT
  // =========================================================================

  async function handleFileUpload(file) {
    if (!file) return;

    const loadingEl = document.getElementById("uploadLoadingState");
    const errBox = document.getElementById("uploadErrorBox");
    const errText = document.getElementById("uploadErrorText");
    const valBox = document.getElementById("uploadValidationBox");
    const resultsSec = document.getElementById("uploadResultsSection");

    errBox.style.display = "none";
    valBox.style.display = "none";
    resultsSec.style.display = "none";
    loadingEl.style.display = "block";

    try {
      const formData = new FormData();
      formData.append("file", file);

      const url = `/api/upload?critical=${state.thresholds.critical}&warning=${state.thresholds.warning}`;
      const res = await fetch(url, { method: "POST", body: formData });
      const data = await res.json().catch(() => ({}));

      loadingEl.style.display = "none";

      if (!res.ok) {
        errText.innerHTML = `<strong>File Validation Failed:</strong> ${escapeHtml(data.error || "Invalid upload file.")}`;
        errBox.style.display = "flex";
        return;
      }

      state.lastUploadResults = data;
      renderUploadResults(data);
    } catch (err) {
      loadingEl.style.display = "none";
      errText.textContent = `Upload request failed: ${err.message}`;
      errBox.style.display = "flex";
    }
  }

  function renderUploadResults(data) {
    const { validation, summary, predictions } = data;
    const valBox = document.getElementById("uploadValidationBox");

    const warningsHtml =
      validation.warnings && validation.warnings.length
        ? `<ul style="margin:8px 0 0;padding-left:18px;color:#fde68a;font-size:12px">${validation.warnings
            .map((w) => `<li>${escapeHtml(w)}</li>`)
            .join("")}</ul>`
        : "";

    valBox.innerHTML = `
      <div class="notice-banner" style="margin-bottom:0;border-color:rgba(16,185,129,0.35);background:rgba(16,185,129,0.08)">
        <i data-lucide="check-circle-2" style="color:var(--status-normal)"></i>
        <div>
          <strong style="color:#6ee7b7">Validation Passed: ${escapeHtml(validation.filename)}</strong>
          <div style="font-size:12px;color:#cbd5e1;margin-top:3px">
            Format: ${escapeHtml(validation.detected_format)} &bull;
            Rows: <span class="mono">${validation.rows_parsed}</span> &bull;
            Engines: <span class="mono">${validation.engines_detected}</span> &bull;
            Required Base Features Verified: <span class="mono">${validation.required_features_verified}/19</span>
          </div>
          ${warningsHtml}
        </div>
      </div>`;
    valBox.style.display = "block";
    lucide.createIcons();

    document.getElementById("uploadSummaryKpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Engines Predicted</div><div class="kpi-value">${summary.total_engines}</div></div>
      <div class="kpi-card"><div class="kpi-label">Critical</div><div class="kpi-value critical">${summary.critical_engines}</div></div>
      <div class="kpi-card"><div class="kpi-label">Warning</div><div class="kpi-value warning">${summary.warning_engines}</div></div>
      <div class="kpi-card"><div class="kpi-label">Normal</div><div class="kpi-value normal">${summary.normal_engines}</div></div>
      <div class="kpi-card"><div class="kpi-label">Mean Predicted RUL</div><div class="kpi-value accent">${summary.average_predicted_rul.toFixed(1)}</div></div>
    `;

    const tbody = document.getElementById("uploadResultsBody");
    tbody.innerHTML = predictions
      .map(
        (r) => `
      <tr>
        <td class="mono" style="font-weight:600">Engine #${r.unit}</td>
        <td class="mono">${r.observations_count}</td>
        <td class="mono">${r.latest_cycle}</td>
        <td class="mono" style="font-weight:700;color:${statusColor(r.status_key)}">${r.predicted_rul.toFixed(2)}</td>
        <td class="mono">${r.estimated_failure_cycle.toFixed(1)}</td>
        <td>${statusBadgeHtml(r.status_key, r.status)}</td>
        <td style="font-size:12px;color:var(--text-secondary)">${escapeHtml(r.action)}</td>
      </tr>`
      )
      .join("");

    document.getElementById("uploadResultsSection").style.display = "block";
  }

  function downloadUploadCsv() {
    if (!state.lastUploadResults || !state.lastUploadResults.predictions) return;
    const rows = state.lastUploadResults.predictions;
    const headers = [
      "unit",
      "observations_count",
      "latest_cycle",
      "predicted_rul_cycles",
      "estimated_failure_cycle",
      "maintenance_status",
      "urgency",
      "suggested_action",
    ];
    const csvLines = [
      headers.join(","),
      ...rows.map((r) =>
        [
          r.unit,
          r.observations_count,
          r.latest_cycle,
          r.predicted_rul,
          r.estimated_failure_cycle,
          `"${r.status}"`,
          `"${r.urgency}"`,
          `"${r.action.replace(/"/g, '""')}"`,
        ].join(",")
      ),
    ];

    const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "predictive_maintenance_rul_predictions.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  // =========================================================================
  // PAGE 5: MODEL PERFORMANCE
  // =========================================================================

  async function loadPerformancePage() {
    try {
      const data = await apiGet("/api/performance");
      state.performanceData = data;
      renderPerformancePage(data);
    } catch (err) {
      showGlobalError(`Model performance error: ${err.message}`);
    }
  }

  function renderPerformancePage(data) {
    const val = data.validation_metrics;
    const test = data.official_test_metrics;
    const ds = data.dataset_statistics;

    document.getElementById("perfFeatureBadge").textContent =
      data.feature_set === "time_aware"
        ? `Time-Aware (${data.num_features} features)`
        : `Baseline (${data.num_features} features)`;

    const paramsStr = Object.entries(data.best_parameters || {})
      .map(([k, v]) => `${k.replace("model__", "")}=${v}`)
      .join(", ");

    document.getElementById("perfModelSpecs").innerHTML = `
      <div class="meta-kv"><div class="meta-kv-label">Selected Model</div><div class="meta-kv-val">${escapeHtml(data.selected_model)}</div></div>
      <div class="meta-kv"><div class="meta-kv-label">Cross-Validation Strategy</div><div class="meta-kv-val">${escapeHtml(data.cross_validation.strategy)}</div></div>
      <div class="meta-kv"><div class="meta-kv-label">Tuned Best Parameters</div><div class="meta-kv-val mono" style="font-size:12px">${escapeHtml(paramsStr || "Default")}</div></div>
      <div class="meta-kv"><div class="meta-kv-label">Feature Engineering</div><div class="meta-kv-val">${data.feature_set === "time_aware" ? `Causal Rolling (${data.rolling_windows.short} & ${data.rolling_windows.long} cyc), Diff, Trends` : "Static 19 Features"}</div></div>
    `;

    document.getElementById("perfDatasetStats").innerHTML = `
      <div class="meta-kv"><div class="meta-kv-label">Training Split</div><div class="meta-kv-val mono">${ds.train_engines} engines (${ds.train_rows.toLocaleString()} rows)</div></div>
      <div class="meta-kv"><div class="meta-kv-label">Validation Split</div><div class="meta-kv-val mono">${ds.validation_engines} engines (${ds.validation_rows.toLocaleString()} rows)</div></div>
      <div class="meta-kv"><div class="meta-kv-label">Official NASA Test Set</div><div class="meta-kv-val mono">${ds.official_test_engines} engines (${ds.official_test_rows.toLocaleString()} rows)</div></div>
      <div class="meta-kv"><div class="meta-kv-label">Split Policy</div><div class="meta-kv-val" style="font-size:12px">${escapeHtml(ds.split_policy)}</div></div>
    `;

    // Validation KPIs
    document.getElementById("perfValKpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Tuned CV MAE</div><div class="kpi-value accent">${data.cross_validation.tuned_cv_mae.toFixed(2)}</div><div class="kpi-meta">5-fold GroupKFold</div></div>
      <div class="kpi-card"><div class="kpi-label">Validation MAE</div><div class="kpi-value">${val.mae.toFixed(2)}</div><div class="kpi-meta">cycles</div></div>
      <div class="kpi-card"><div class="kpi-label">Validation RMSE</div><div class="kpi-value">${val.rmse.toFixed(2)}</div><div class="kpi-meta">cycles</div></div>
      <div class="kpi-card"><div class="kpi-label">Validation R&sup2;</div><div class="kpi-value normal">${val.r2.toFixed(4)}</div><div class="kpi-meta">variance explained</div></div>
    `;

    // Official Test KPIs
    document.getElementById("perfTestKpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Official Test MAE</div><div class="kpi-value accent">${test.mae.toFixed(2)}</div><div class="kpi-meta">100 unseen engines</div></div>
      <div class="kpi-card"><div class="kpi-label">Official Test RMSE</div><div class="kpi-value">${test.rmse.toFixed(2)}</div><div class="kpi-meta">cycles</div></div>
      <div class="kpi-card"><div class="kpi-label">Official Test R&sup2;</div><div class="kpi-value normal">${test.r2.toFixed(4)}</div><div class="kpi-meta">test fit</div></div>
      <div class="kpi-card"><div class="kpi-label">Missed Critical</div><div class="kpi-value ${test.critical_detection.missed_critical_engines > 5 ? "warning" : "normal"}">${test.critical_detection.missed_critical_engines} / ${test.critical_detection.actual_critical_count}</div><div class="kpi-meta">RUL &le; 30 cyc</div></div>
    `;

    // Critical Maintenance Detection Helper
    const renderCritBlock = (crit, metricsId, cmId) => {
      document.getElementById(metricsId).innerHTML = `
        <div class="meta-kv"><div class="meta-kv-label">Critical Precision</div><div class="meta-kv-val mono">${(crit.precision * 100).toFixed(1)}%</div></div>
        <div class="meta-kv"><div class="meta-kv-label">Critical Recall</div><div class="meta-kv-val mono">${(crit.recall * 100).toFixed(1)}%</div></div>
        <div class="meta-kv"><div class="meta-kv-label">Critical F1 Score</div><div class="meta-kv-val mono">${(crit.f1_score * 100).toFixed(1)}%</div></div>
        <div class="meta-kv"><div class="meta-kv-label">3-Tier Category Accuracy</div><div class="meta-kv-val mono">${(crit.tier_accuracy * 100).toFixed(1)}%</div></div>
      `;
      document.getElementById(cmId).innerHTML = `
        <div></div>
        <div style="text-align:center;font-size:11px;color:var(--text-muted)">Pred: Critical (&le;30)</div>
        <div style="text-align:center;font-size:11px;color:var(--text-muted)">Pred: Non-Critical (&gt;30)</div>
        <div style="font-size:11px;color:var(--text-muted)">Actual Critical</div>
        <div class="cm-cell tp"><div class="cm-num" style="color:var(--status-normal)">${crit.true_positives}</div><div class="cm-lbl">True Positives</div></div>
        <div class="cm-cell fn"><div class="cm-num" style="color:var(--status-critical)">${crit.missed_critical_engines}</div><div class="cm-lbl">Missed Critical (FN)</div></div>
        <div style="font-size:11px;color:var(--text-muted)">Actual Non-Crit</div>
        <div class="cm-cell fp"><div class="cm-num" style="color:var(--status-warning)">${crit.false_positives}</div><div class="cm-lbl">False Alarms (FP)</div></div>
        <div class="cm-cell"><div class="cm-num">${crit.true_negatives}</div><div class="cm-lbl">True Negatives</div></div>
      `;
    };

    renderCritBlock(test.critical_detection, "perfCritTestMetrics", "perfCritTestCM");
    renderCritBlock(val.critical_detection, "perfCritValMetrics", "perfCritValCM");

    // Model Comparison Chart
    const comp = data.model_comparison || [];
    destroyChart("modelComparison");
    state.charts.modelComparison = new Chart(document.getElementById("chartModelComparison"), {
      type: "bar",
      data: {
        labels: comp.map((m) => m.model),
        datasets: [
          {
            label: "5-Fold GroupKFold CV MAE",
            data: comp.map((m) => m.cv_MAE),
            backgroundColor: COLORS.cyan,
            borderRadius: 4,
          },
          {
            label: "Validation MAE (20 Engines)",
            data: comp.map((m) => m.validation_MAE),
            backgroundColor: COLORS.indigo,
            borderRadius: 4,
          },
        ],
      },
      options: {
        ...baseChartOptions(null, "MAE (operating cycles — lower is better)"),
        indexAxis: "y",
      },
    });

    // Comparison Table
    document.getElementById("perfComparisonBody").innerHTML = comp
      .map(
        (m, idx) => `
      <tr class="${idx === 0 ? "highlight-row" : ""}">
        <td style="font-weight:${idx === 0 ? "600" : "400"}">${escapeHtml(m.model)}${idx === 0 ? ' <span class="badge badge-info" style="margin-left:6px">Best CV</span>' : ""}</td>
        <td>${m.feature_set === "time_aware" ? "Time-Aware" : "Baseline"}</td>
        <td class="mono">${m.num_features}</td>
        <td class="mono" style="font-weight:600">${Number(m.cv_MAE).toFixed(4)}</td>
        <td class="mono">${Number(m.cv_RMSE).toFixed(4)}</td>
        <td class="mono">${Number(m.validation_MAE).toFixed(4)}</td>
        <td class="mono">${Number(m.validation_RMSE).toFixed(4)}</td>
        <td class="mono">${Number(m.validation_R2).toFixed(4)}</td>
      </tr>`
      )
      .join("");

    // Feature Importance Chart (Top 15)
    const fi = (data.feature_importance || []).slice(0, 15);
    const fiMethodLabel =
      data.feature_importance_method === "native_impurity_importance"
        ? "Tree impurity-based importance (top 15)"
        : "Validation permutation importance on MAE (top 15)";
    document.getElementById("perfImportanceSubtitle").textContent = fiMethodLabel;

    destroyChart("featureImportance");
    state.charts.featureImportance = new Chart(document.getElementById("chartFeatureImportance"), {
      type: "bar",
      data: {
        labels: fi.map((f) => f.feature),
        datasets: [
          {
            label: "Relative Importance (%)",
            data: fi.map((f) => f.importance_pct),
            backgroundColor: COLORS.cyan,
            borderRadius: 4,
          },
        ],
      },
      options: {
        ...baseChartOptions(null, "Relative Importance (%)"),
        indexAxis: "y",
        plugins: {
          ...baseChartOptions().plugins,
          legend: { display: false },
        },
      },
    });

    // Actual vs Predicted Scatter Plot (100 Official Test Engines)
    const preds = data.official_test_predictions || [];
    const maxAxis = Math.ceil(
      Math.max(
        150,
        ...preds.map((p) => Math.max(p.actual_RUL, p.predicted_RUL))
      ) / 10
    ) * 10;

    destroyChart("actualVsPred");
    state.charts.actualVsPred = new Chart(document.getElementById("chartActualVsPred"), {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "Official Test Engines (n=100)",
            data: preds.map((p) => ({
              x: p.actual_RUL,
              y: p.predicted_RUL,
              unit: p.unit,
            })),
            backgroundColor: "rgba(45, 212, 191, 0.82)",
            borderColor: "#2dd4bf",
            pointRadius: 4.5,
            pointHoverRadius: 6,
          },
          {
            label: "Ideal Prediction (y = x)",
            type: "line",
            data: [
              { x: 0, y: 0 },
              { x: maxAxis, y: maxAxis },
            ],
            borderColor: COLORS.normal,
            borderDash: [6, 4],
            borderWidth: 1.5,
            pointRadius: 0,
          },
        ],
      },
      options: {
        ...baseChartOptions("Predicted RUL (cycles)", "Actual RUL from RUL_FD001.txt (cycles)"),
        plugins: {
          ...baseChartOptions().plugins,
          tooltip: {
            ...baseChartOptions().plugins.tooltip,
            callbacks: {
              label: (ctx) => {
                if (ctx.datasetIndex === 1) return "Ideal y = x";
                const pt = ctx.raw;
                return `Engine #${pt.unit}: Actual ${pt.x} | Predicted ${pt.y}`;
              },
            },
          },
        },
      },
    });

    // Residual Distribution Histogram
    const hist = data.residual_histogram || [];
    destroyChart("residuals");
    state.charts.residuals = new Chart(document.getElementById("chartResiduals"), {
      type: "bar",
      data: {
        labels: hist.map((b) => b.label),
        datasets: [
          {
            label: "Test Engines",
            data: hist.map((b) => b.count),
            backgroundColor: hist.map((b) =>
              b.min >= -15 && b.max <= 15
                ? COLORS.normal
                : b.max <= 0
                ? COLORS.cyan
                : COLORS.warning
            ),
            borderRadius: 4,
          },
        ],
      },
      options: {
        ...baseChartOptions("Engine Count", "Residual = Predicted − Actual (cycles)"),
        plugins: {
          ...baseChartOptions().plugins,
          legend: { display: false },
        },
      },
    });
  }

  // =========================================================================
  // Event Binding & Initialization
  // =========================================================================

  function bindEvents() {
    // Sidebar navigation
    document.querySelectorAll(".nav-item").forEach((el) => {
      el.addEventListener("click", (evt) => {
        evt.preventDefault();
        navigateTo(el.dataset.page);
      });
    });

    // Browser back/forward
    window.addEventListener("popstate", (evt) => {
      const page = evt.state?.page || "overview";
      const unit = evt.state?.unit || null;
      navigateTo(page, { unit, skipHistory: true });
    });

    // Desktop sidebar collapse
    document.getElementById("sidebarCollapseBtn").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("collapsed");
    });

    // Mobile drawer
    const openMobile = () => {
      document.getElementById("sidebar").classList.add("mobile-open");
      document.getElementById("sidebarOverlay").classList.add("active");
    };
    const closeMobile = () => {
      document.getElementById("sidebar").classList.remove("mobile-open");
      document.getElementById("sidebarOverlay").classList.remove("active");
    };
    document.getElementById("mobileMenuBtn").addEventListener("click", openMobile);
    document.getElementById("sidebarOverlay").addEventListener("click", closeMobile);

    // Quick engine jump
    document.getElementById("quickJumpInput").addEventListener("keydown", (evt) => {
      if (evt.key === "Enter") {
        const val = parseInt(evt.target.value, 10);
        if (val >= 1 && val <= 100) {
          evt.target.value = "";
          navigateTo("engine", { unit: val });
        }
      }
    });

    // Refresh button
    document.getElementById("refreshCurrentBtn").addEventListener("click", () => {
      navigateTo(state.activePage, { skipHistory: true });
    });

    // Overview KPI status card clicks
    document.querySelectorAll("[data-filter-click]").forEach((card) => {
      card.addEventListener("click", () => {
        state.fleetQuery.status = card.dataset.filterClick;
        document.querySelectorAll("#fleetStatusPills .filter-pill").forEach((p) => {
          p.classList.toggle("active", p.dataset.status === state.fleetQuery.status);
        });
        loadOverview();
      });
    });

    // Overview search, filter, sort
    let searchTimer = null;
    document.getElementById("fleetSearchInput").addEventListener("input", (evt) => {
      state.fleetQuery.search = evt.target.value;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadOverview, 180);
    });

    document.querySelectorAll("#fleetStatusPills .filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.fleetQuery.status = pill.dataset.status;
        document
          .querySelectorAll("#fleetStatusPills .filter-pill")
          .forEach((p) => p.classList.toggle("active", p === pill));
        loadOverview();
      });
    });

    document.querySelectorAll("#fleetTable th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.fleetQuery.sort === key) {
          state.fleetQuery.order = state.fleetQuery.order === "asc" ? "desc" : "asc";
        } else {
          state.fleetQuery.sort = key;
          state.fleetQuery.order = "asc";
        }
        loadOverview();
      });
    });

    // Engine Analysis controls
    document.getElementById("engineSearchFilter").addEventListener("input", (evt) => {
      populateEngineSelector(evt.target.value);
    });

    document.getElementById("engineSelect").addEventListener("change", (evt) => {
      const unitId = parseInt(evt.target.value, 10);
      if (!isNaN(unitId)) {
        state.selectedUnit = unitId;
        window.history.replaceState({ page: "engine", unit: unitId }, "", `/engine/${unitId}`);
        loadEngineDetail(unitId);
      }
    });

    document.getElementById("cycleSelect").addEventListener("change", (evt) => {
      if (!state.engineDetail) return;
      stopSimulation();
      const targetCycle = parseInt(evt.target.value, 10);
      const idx = state.engineDetail.history.cycles.indexOf(targetCycle);
      if (idx >= 0) renderEngineAtCycleIndex(idx);
    });

    document.getElementById("sensorSelect").addEventListener("change", (evt) => {
      state.selectedSensor = evt.target.value;
      renderEngineAtCycleIndex(state.simCycleIdx);
    });

    // Historical Simulation playback controls
    document.getElementById("simCycleSlider").addEventListener("input", (evt) => {
      stopSimulation();
      renderEngineAtCycleIndex(parseInt(evt.target.value, 10));
    });

    document.getElementById("simStepBackBtn").addEventListener("click", () => {
      stopSimulation();
      renderEngineAtCycleIndex(state.simCycleIdx - 1);
    });

    document.getElementById("simStepFwdBtn").addEventListener("click", () => {
      stopSimulation();
      renderEngineAtCycleIndex(state.simCycleIdx + 1);
    });

    document.getElementById("simLatestBtn").addEventListener("click", () => {
      stopSimulation();
      if (state.engineDetail) {
        renderEngineAtCycleIndex(state.engineDetail.history.cycles.length - 1);
      }
    });

    document.getElementById("simPlayBtn").addEventListener("click", () => {
      if (!state.engineDetail) return;
      if (state.simTimer) {
        stopSimulation();
        return;
      }

      const total = state.engineDetail.history.cycles.length;
      if (state.simCycleIdx >= total - 1) {
        state.simCycleIdx = 0;
        renderEngineAtCycleIndex(0);
      }

      const btn = document.getElementById("simPlayBtn");
      btn.innerHTML = `<i data-lucide="pause" style="width:13px;height:13px"></i><span>Pause</span>`;
      lucide.createIcons();

      const intervalMs = parseInt(document.getElementById("simSpeedSelect").value, 10) || 120;
      state.simTimer = setInterval(() => {
        if (state.simCycleIdx >= total - 1) {
          stopSimulation();
          return;
        }
        renderEngineAtCycleIndex(state.simCycleIdx + 1);
      }, intervalMs);
    });

    // Maintenance Center threshold controls
    const applyThresholds = () => {
      const crit = Number(document.getElementById("inputCriticalThreshold").value);
      const warn = Number(document.getElementById("inputWarningThreshold").value);
      const errEl = document.getElementById("thresholdValidationError");

      if (isNaN(crit) || isNaN(warn) || crit < 1 || crit > 200 || warn <= crit || warn > 300) {
        errEl.textContent =
          "Invalid thresholds: Critical must be 1–200 cycles and Warning must be greater than Critical (up to 300 cycles).";
        errEl.style.display = "flex";
        return;
      }

      errEl.style.display = "none";
      state.thresholds.critical = crit;
      state.thresholds.warning = warn;
      updateTopbarThresholds();
      loadMaintenancePage();
    };

    document.getElementById("applyThresholdsBtn").addEventListener("click", applyThresholds);
    document.getElementById("resetThresholdsBtn").addEventListener("click", () => {
      state.thresholds.critical = 30;
      state.thresholds.warning = 60;
      updateTopbarThresholds();
      document.getElementById("thresholdValidationError").style.display = "none";
      loadMaintenancePage();
    });

    // Upload drag-and-drop & click
    const dropzone = document.getElementById("uploadDropzone");
    const fileInput = document.getElementById("uploadFileInput");

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter" || evt.key === " ") {
        evt.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", (evt) => {
      if (evt.target.files && evt.target.files[0]) {
        handleFileUpload(evt.target.files[0]);
        fileInput.value = "";
      }
    });
    dropzone.addEventListener("dragover", (evt) => {
      evt.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (evt) => {
      evt.preventDefault();
      dropzone.classList.remove("dragover");
      if (evt.dataTransfer.files && evt.dataTransfer.files[0]) {
        handleFileUpload(evt.dataTransfer.files[0]);
      }
    });

    document.getElementById("downloadUploadCsvBtn").addEventListener("click", downloadUploadCsv);
  }

  async function init() {
    lucide.createIcons();
    updateTopbarThresholds();
    bindEvents();

    // Fetch deployed model label for sidebar footer
    try {
      const health = await apiGet("/api/health");
      if (health.selected_model) {
        document.getElementById("sidebarModelLabel").textContent = health.selected_model;
      }
    } catch (_) {
      document.getElementById("sidebarModelLabel").textContent = "Model check failed";
    }

    navigateTo(state.activePage, {
      unit: state.selectedUnit,
      skipHistory: true,
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
