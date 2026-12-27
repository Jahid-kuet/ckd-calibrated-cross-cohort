(() => {
  const $ = (id) => document.getElementById(id);

  let presets = [];
  let evidenceData = null;
  let activeFilter = "ALL";
  let activePresetLabel = "Interactive Patient";

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[c]));
  }

  function colorForRisk(p) {
    if (p >= 0.35) return "bar-red";
    if (p >= 0.1667) return "bar-amber";
    return "bar-green";
  }

  function renderShapChart(shapMap) {
    const entries = Object.entries(shapMap)
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 8);
    const maxAbs = Math.max(0.25, ...entries.map((e) => Math.abs(e[1])));
    const rowH = 30;
    const width = 620;
    const padL = 138;
    const padR = 54;
    const padT = 10;
    const chartW = width - padL - padR;
    const zeroX = padL + chartW / 2;
    const height = padT + entries.length * rowH + 18;

    let bars = `<line x1="${zeroX}" y1="${padT}" x2="${zeroX}" y2="${height - 16}" stroke="#334155" stroke-width="1.2" />`;
    entries.forEach(([feat, val], i) => {
      const y = padT + i * rowH + 6;
      const bw = (Math.abs(val) / maxAbs) * (chartW / 2 - 4);
      const x = val >= 0 ? zeroX : zeroX - bw;
      const col = val >= 0 ? "#c0392b" : "#1f6fb2";
      const txtX = val >= 0 ? x + bw + 6 : x - 6;
      const anchor = val >= 0 ? "start" : "end";
      const sign = val >= 0 ? "+" : "";
      bars += `
        <text x="${padL - 10}" y="${y + 13}" text-anchor="end" font-size="12" fill="#2c3e50" font-weight="600">${escapeHtml(feat)}</text>
        <rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(2, bw).toFixed(1)}" height="18" rx="3" fill="${col}" opacity="0.9"></rect>
        <text x="${txtX.toFixed(1)}" y="${y + 13}" text-anchor="${anchor}" font-size="11" fill="#334155" font-weight="600">${sign}${val.toFixed(3)}</text>
      `;
    });

    $("shap-chart").innerHTML = `<svg viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="Local TreeSHAP log-odds contributions">${bars}</svg>`;
  }

  function renderPrediction(data) {
    $("res-patient-label").textContent = data.patient_label || activePresetLabel;
    const q0 = data.conformal_thresholds.q0;
    const q1 = data.conformal_thresholds.q1;
    $("res-meta").textContent = `Age band ${data.age_band} · 90% GC-MCP thresholds: q₀=${q0.toFixed(3)}, q₁=${q1.toFixed(3)} · Set: {${data.conformal_set_90.join(", ")}}`;

    const badge = $("res-triage-badge");
    const hero = $("hero-card");
    hero.classList.remove("state-skip", "state-refer", "state-priority");
    badge.classList.remove("badge-neutral", "badge-skip", "badge-refer", "badge-priority");

    if (data.triage_decision === "SKIP_LAB") {
      badge.classList.add("badge-skip"); hero.classList.add("state-skip");
    } else if (data.triage_decision === "PRIORITY_REFER") {
      badge.classList.add("badge-priority"); hero.classList.add("state-priority");
    } else {
      badge.classList.add("badge-refer"); hero.classList.add("state-refer");
    }
    badge.textContent = data.triage_decision;
    $("res-recommendation").textContent = data.recommendation;

    const chips = [
      `<span class="info-chip">First Test: ${escapeHtml(data.primary_confirmatory_test)}</span>`,
      `<span class="info-chip">Conformal Set (90%): {${data.conformal_set_90.join(", ")}}</span>`,
    ];
    if (data.missing_labs_mode) {
      chips.push(`<span class="info-chip warn">Zero-Lab Mode ($0): median-imputed HbA1c &amp; Cholesterol</span>`);
    } else if (data.missing_fields && data.missing_fields.length > 0) {
      chips.push(`<span class="info-chip warn">Imputed: ${escapeHtml(data.missing_fields.join(", "))}</span>`);
    }
    $("res-chips").innerHTML = chips.join("");

    const sc = data.bang_scored_comparison;
    $("res-scored-chip").textContent = `Mod. Partial SCORED: ${sc.points_from_tier1_items} pts (${sc.high_risk_flag_ge_4 ? "≥4 High" : "<4 Low"})`;

    const gauges = [
      ["Any KDIGO CKD (Global Platt)", data.risk_any_ckd_global_platt],
      ["Any CKD (Race-Aware Multical)", data.risk_any_ckd_multicalibrated],
      ["Stage 3–5 (eGFR < 60)", data.risk_stage35_egfr],
      ["KDIGO High / Very-High Risk", data.risk_kdigo_high_risk],
    ];
    $("risk-gauges").innerHTML = gauges.map(([lbl, p]) => {
      const pct = Math.min(100, Math.max(0, p * 100));
      return `
        <div class="gauge-box">
          <div class="gauge-top">
            <span class="gauge-lbl">${escapeHtml(lbl)}</span>
            <span class="gauge-val">${pct.toFixed(1)}%</span>
          </div>
          <div class="bar-track"><div class="bar-fill ${colorForRisk(p)}" style="width:${pct.toFixed(1)}%"></div></div>
        </div>
      `;
    }).join("");

    const pe = data.risk_stage35_egfr * 100;
    const pa = data.risk_albuminuria_uacr * 100;
    $("val-egfr").textContent = `${pe.toFixed(1)}%`;
    $("val-uacr").textContent = `${pa.toFixed(1)}%`;
    $("bar-egfr").style.width = `${Math.min(100, pe).toFixed(1)}%`;
    $("bar-uacr").style.width = `${Math.min(100, pa).toFixed(1)}%`;
    $("res-primary-test").textContent = `Order First: ${data.primary_confirmatory_test}`;
    $("pheno-egfr").classList.toggle("primary", data.primary_confirmatory_test.includes("eGFR"));
    $("pheno-uacr").classList.toggle("primary", data.primary_confirmatory_test.includes("ACR"));

    renderShapChart(data.local_shap_log_odds);
  }

  function applyPreset(p, btnEl) {
    activePresetLabel = p.label;
    $("age").value = p.age;
    $("sex_female").value = String(p.sex_female);
    $("bmi").value = p.bmi;
    $("sbp").value = p.sbp;
    $("dbp").value = p.dbp;
    $("diabetes_hx").checked = Boolean(p.diabetes_hx);
    $("hypertension_hx").checked = Boolean(p.hypertension_hx);
    $("smoking_hx").checked = Boolean(p.smoking_hx);
    $("race_ethnicity").value = p.race_ethnicity;

    const noLabs = p.hba1c === null && p.total_chol_mmol === null;
    $("zero-lab-toggle").checked = noLabs;
    $("hba1c").disabled = noLabs;
    $("total_chol_mmol").disabled = noLabs;
    $("hba1c").value = p.hba1c === null || p.hba1c === undefined ? "" : p.hba1c;
    $("total_chol_mmol").value = p.total_chol_mmol === null || p.total_chol_mmol === undefined ? "" : p.total_chol_mmol;

    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    if (btnEl) btnEl.classList.add("active");
    submitPrediction();
  }

  function readPayload() {
    const zeroLab = $("zero-lab-toggle").checked;
    const hVal = $("hba1c").value.trim();
    const cVal = $("total_chol_mmol").value.trim();
    return {
      label: activePresetLabel,
      age: Number($("age").value),
      sex_female: Number($("sex_female").value),
      bmi: Number($("bmi").value),
      sbp: Number($("sbp").value),
      dbp: Number($("dbp").value),
      diabetes_hx: $("diabetes_hx").checked ? 1 : 0,
      hypertension_hx: $("hypertension_hx").checked ? 1 : 0,
      smoking_hx: $("smoking_hx").checked ? 1 : 0,
      race_ethnicity: $("race_ethnicity").value,
      hba1c: zeroLab || hVal === "" ? null : Number(hVal),
      total_chol_mmol: zeroLab || cVal === "" ? null : Number(cVal),
    };
  }

  async function submitPrediction() {
    const errEl = $("form-error");
    errEl.classList.add("hidden");
    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readPayload()),
      });
      const json = await resp.json();
      if (!resp.ok) {
        errEl.textContent = json.error || "Prediction request failed.";
        errEl.classList.remove("hidden");
        return;
      }
      renderPrediction(json);
    } catch (err) {
      errEl.textContent = `Network error: ${err.message}`;
      errEl.classList.remove("hidden");
    }
  }

  function renderEvidence() {
    if (!evidenceData) return;
    $("evidence-kpis").innerHTML = evidenceData.headline_metrics.map((m) => `
      <div class="kpi-card">
        <span class="kpi-tag">${escapeHtml(m.tag)}</span>
        <div class="kpi-label">${escapeHtml(m.label)}</div>
        <div class="kpi-value">${escapeHtml(m.value)}</div>
        <div class="kpi-detail">${escapeHtml(m.detail)}</div>
      </div>
    `).join("");

    const figs = evidenceData.figures.filter((f) => activeFilter === "ALL" || f.milestone === activeFilter);
    $("fig-gallery").innerHTML = figs.map((f) => `
      <div class="fig-card" data-src="/figures/${encodeURIComponent(f.file)}" data-title="${escapeHtml(f.title)}">
        <img src="/figures/${encodeURIComponent(f.file)}" alt="${escapeHtml(f.title)}" loading="lazy" />
        <div class="fig-cap">
          <span>${escapeHtml(f.title)}</span>
          <span class="ms-tag">${escapeHtml(f.milestone)}</span>
        </div>
      </div>
    `).join("");

    document.querySelectorAll(".fig-card").forEach((card) => {
      card.addEventListener("click", () => {
        $("lightbox-img").src = card.dataset.src;
        $("lightbox-img").alt = card.dataset.title;
        $("lightbox-caption").textContent = card.dataset.title;
        $("lightbox").classList.remove("hidden");
      });
    });
  }

  function setupEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
        if (target === "evidence" && !evidenceData) {
          fetch("/api/evidence").then((r) => r.json()).then((d) => {
            evidenceData = d;
            renderEvidence();
          });
        }
      });
    });

    $("zero-lab-toggle").addEventListener("change", (e) => {
      const checked = e.target.checked;
      $("hba1c").disabled = checked;
      $("total_chol_mmol").disabled = checked;
      if (checked) {
        $("hba1c").value = "";
        $("total_chol_mmol").value = "";
      }
      submitPrediction();
    });

    $("patient-form").addEventListener("submit", (e) => {
      e.preventDefault();
      activePresetLabel = "Custom Patient Input";
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      submitPrediction();
    });

    document.querySelectorAll(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeFilter = btn.dataset.filter;
        document.querySelectorAll(".filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderEvidence();
      });
    });

    $("lightbox-close").addEventListener("click", () => $("lightbox").classList.add("hidden"));
    $("lightbox").addEventListener("click", (e) => {
      if (e.target === $("lightbox")) $("lightbox").classList.add("hidden");
    });
  }

  async function init() {
    setupEvents();
    const health = await fetch("/api/health").then((r) => r.json());
    $("health-pill").textContent = `Engine v${health.engine_version} Ready`;

    const presetResp = await fetch("/api/presets").then((r) => r.json());
    $("race_ethnicity").innerHTML = presetResp.race_options
      .map((r) => `<option value="${escapeHtml(r)}">${escapeHtml(r)}</option>`).join("");

    presets = presetResp.presets;
    const btnContainer = $("preset-buttons");
    presets.forEach((p, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.textContent = p.label.replace(/^Case \d+:\s*/, "");
      btn.addEventListener("click", () => applyPreset(p, btn));
      btnContainer.appendChild(btn);
      if (idx === 1) applyPreset(p, btn); // Default: Case 2 DM/HTN NH Black
    });
  }

  init().catch((err) => {
    $("health-pill").textContent = "Server Error";
    $("form-error").textContent = err.message;
    $("form-error").classList.remove("hidden");
  });
})();
