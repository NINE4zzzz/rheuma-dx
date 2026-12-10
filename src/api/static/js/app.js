/* rheuma-dx interface logic: form, prediction, model info and EN/RU switching. */
(function () {
  "use strict";

  const I18N = window.RHEUMA_I18N || { en: {}, ru: {} };
  const STORAGE_KEY = "rheumadx.lang";

  const FIELD_GROUPS = [
    {
      id: "demographics",
      fields: [
        { name: "age", type: "number", label: "field.age", unit: "unit.years", min: 18, max: 100, step: 1, required: true, example: 45 },
        {
          name: "gender", type: "select", label: "field.gender", required: true,
          options: [["Male", "option.male"], ["Female", "option.female"]]
        }
      ]
    },
    {
      id: "inflammation",
      fields: [
        { name: "esr", type: "number", label: "field.esr", unit: "unit.mm_h", min: 0, max: 150, step: 0.1, example: 38 },
        { name: "crp", type: "number", label: "field.crp", unit: "unit.mg_l", min: 0, max: 400, step: 0.1, example: 21.5 }
      ]
    },
    {
      id: "serology",
      fields: [
        { name: "rf", type: "number", label: "field.rf", unit: "unit.iu_ml", min: 0, max: 1000, step: 0.1, example: 32 },
        { name: "anti_ccp", type: "number", label: "field.anti_ccp", unit: "unit.u_ml", min: 0, max: 1000, step: 0.1, example: 30 }
      ]
    },
    {
      id: "autoantibodies",
      fields: [
        { name: "hla_b27", type: "binary", label: "field.hla_b27" },
        { name: "ana", type: "binary", label: "field.ana" },
        { name: "anti_ro", type: "binary", label: "field.anti_ro" },
        { name: "anti_la", type: "binary", label: "field.anti_la" },
        { name: "anti_dsdna", type: "binary", label: "field.anti_dsdna" },
        { name: "anti_sm", type: "binary", label: "field.anti_sm" }
      ]
    },
    {
      id: "complement",
      fields: [
        { name: "c3", type: "number", label: "field.c3", unit: "unit.mg_dl", min: 10, max: 300, step: 0.1, example: 120 },
        { name: "c4", type: "number", label: "field.c4", unit: "unit.mg_dl", min: 1, max: 100, step: 0.1, example: 40 }
      ]
    }
  ];

  const ALL_FIELDS = FIELD_GROUPS.flatMap((group) => group.fields);

  const EXAMPLES = {
    ra: {
      age: 52, gender: "Female", esr: 42, crp: 18.5, rf: 32, anti_ccp: 30,
      hla_b27: "Negative", ana: "Positive", anti_ro: "Negative", anti_la: "Negative",
      anti_dsdna: "Negative", anti_sm: "Negative", c3: 110, c4: 28
    },
    sle: {
      age: 34, gender: "Female", esr: 45, crp: 12, rf: 8, anti_ccp: 2,
      hla_b27: "Negative", ana: "Positive", anti_ro: "Positive", anti_la: "Positive",
      anti_dsdna: "Positive", anti_sm: "Positive", c3: 62, c4: 9
    },
    control: {
      age: 29, gender: "Male", esr: 8, crp: 1.2, rf: 4, anti_ccp: 1,
      hla_b27: "Negative", ana: "Negative", anti_ro: "Negative", anti_la: "Negative",
      anti_dsdna: "Negative", anti_sm: "Negative", c3: 150, c4: 32
    }
  };

  const DISEASE_COLORS = {
    rheumatoid_arthritis: "#0e7490",
    ankylosing_spondylitis: "#4f46e5",
    sjogren_syndrome: "#c026d3",
    psoriatic_arthritis: "#ea580c",
    systemic_lupus_erythematosus: "#be123c",
    reactive_arthritis: "#0284c7",
    control: "#667085"
  };

  const EN_DISPLAY_TO_ID = {
    "Rheumatoid Arthritis": "rheumatoid_arthritis",
    "Ankylosing Spondylitis": "ankylosing_spondylitis",
    "Sjögren Syndrome": "sjogren_syndrome",
    "Sjogren Syndrome": "sjogren_syndrome",
    "Psoriatic Arthritis": "psoriatic_arthritis",
    "Systemic Lupus Erythematosus": "systemic_lupus_erythematosus",
    "Reactive Arthritis": "reactive_arthritis",
    "Control": "control",
    "Normal": "control"
  };

  let lang = "en";
  let lastPrediction = null;
  let lastPayload = null;
  let modelInfo = null;
  let batchPatients = [];
  let batchErrors = [];
  let batchResults = [];
  let batchFileName = "";
  let statusState = { kind: "muted", key: "status.checking", detail: "" };
  let toastTimer = null;

  const $ = (selector, root) => (root || document).querySelector(selector);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  function t(key, vars) {
    const dict = I18N[lang] || I18N.en || {};
    const fallback = (I18N.en || {})[key];
    let value = dict[key] != null ? dict[key] : fallback != null ? fallback : key;
    if (vars) {
      Object.keys(vars).forEach((name) => {
        value = value.replace(new RegExp("\\{" + name + "\\}", "g"), String(vars[name]));
      });
    }
    return value;
  }

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function formatPercent(value) {
    const p = Number(value) || 0;
    // Keep tiny differential probabilities informative instead of rounding them to 0%.
    const maxFractionDigits = p > 0 && p < 0.01 ? 3 : p < 0.1 ? 2 : p >= 0.99 && p < 1 ? 2 : 1;
    return new Intl.NumberFormat(lang === "ru" ? "ru-RU" : "en-US", {
      style: "percent", maximumFractionDigits: maxFractionDigits
    }).format(p);
  }

  function formatNumber(value, digits) {
    if (value == null || Number.isNaN(Number(value))) return "n/a";
    const n = Number(value);
    const d = digits != null ? digits : Math.abs(n) > 10 ? 1 : 3;
    return new Intl.NumberFormat(lang === "ru" ? "ru-RU" : "en-US", {
      maximumFractionDigits: d, minimumFractionDigits: 0
    }).format(n);
  }

  function diseaseName(item) {
    const id = item && (item.class_id || item);
    if (id && t("disease." + id) !== "disease." + id) return t("disease." + id);
    return (item && item.disease) || String(id || "");
  }

  function diseaseFromEnglish(name) {
    const id = EN_DISPLAY_TO_ID[name];
    return id ? t("disease." + id) : name;
  }

  function featureName(feature) {
    const key = "feat." + feature;
    return t(key) !== key ? t(key) : feature;
  }

  /* ---------------- language ---------------- */
  function setLanguage(next, persist) {
    lang = next === "ru" ? "ru" : "en";
    if (persist !== false) {
      try { localStorage.setItem(STORAGE_KEY, lang); } catch (err) { /* storage may be blocked */ }
    }
    applyLanguage();
  }

  function applyLanguage() {
    document.documentElement.lang = lang;
    $$("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
    $$("[data-i18n-ph]").forEach((el) => {
      el.placeholder = t(el.dataset.i18nPh, { v: el.dataset.phExample || "" });
    });
    $$("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); });
    $$(".lang-switch button").forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.dataset.lang === lang));
    });
    renderStatus();
    if (lastPrediction) renderResult(lastPrediction);
    if (modelInfo) renderModelInfo(modelInfo);
    renderBatchPreview();
    renderBatchResults();
  }

  /* ---------------- status ---------------- */
  function setStatus(kind, key, detail) {
    statusState = { kind: kind, key: key, detail: detail || "" };
    renderStatus();
  }

  function renderStatus() {
    const pill = $("#statusPill");
    if (!pill) return;
    const text = $("#statusText");
    pill.className = "status-pill " + (statusState.kind === "ok" ? "is-ok" : statusState.kind === "bad" ? "is-bad" : "is-muted");
    pill.title = statusState.detail || "";
    if (text) text.textContent = t(statusState.key);
  }

  async function checkHealth() {
    try {
      const res = await fetch("/health", { headers: { Accept: "application/json" } });
      const data = await res.json();
      if (data.status === "ok") {
        setStatus("ok", "status.online", data.model_version ? "v" + data.model_version : "");
      } else {
        setStatus("bad", "status.degraded", data.detail || "");
      }
    } catch (err) {
      setStatus("bad", "status.offline", "");
    }
  }

  /* ---------------- toast ---------------- */
  function showToast(message, isError) {
    const toast = $("#toast");
    if (!toast) return;
    toast.textContent = message;
    toast.classList.toggle("is-error", Boolean(isError));
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.hidden = true; }, 4200);
  }

  /* ---------------- form ---------------- */
  function renderFormFields() {
    const container = $("#formFields");
    if (!container) return;
    container.innerHTML = "";
    FIELD_GROUPS.forEach((group) => {
      const fieldset = document.createElement("fieldset");
      fieldset.className = "field-group";
      const legend = document.createElement("legend");
      legend.dataset.i18n = "group." + group.id;
      legend.textContent = t(legend.dataset.i18n);
      fieldset.appendChild(legend);

      const grid = document.createElement("div");
      grid.className = "field-grid";
      group.fields.forEach((field) => grid.appendChild(buildField(field)));
      fieldset.appendChild(grid);
      container.appendChild(fieldset);
    });
  }

  function buildField(field) {
    const wrap = document.createElement("div");
    wrap.className = "field";
    wrap.dataset.field = field.name;

    const label = document.createElement("label");
    label.className = "field-label";
    label.htmlFor = "f_" + field.name;

    const labelText = document.createElement("span");
    labelText.dataset.i18n = field.label;
    labelText.textContent = t(field.label);
    if (field.required) {
      const req = document.createElement("span");
      req.className = "req";
      req.textContent = " *";
      req.setAttribute("aria-hidden", "true");
      labelText.appendChild(req);
    }
    label.appendChild(labelText);

    if (field.unit) {
      const unit = document.createElement("span");
      unit.className = "field-unit";
      unit.dataset.i18n = field.unit;
      unit.textContent = t(field.unit);
      label.appendChild(unit);
    }

    let control;
    if (field.type === "select" || field.type === "binary") {
      control = document.createElement("select");
      control.id = "f_" + field.name;
      control.name = field.name;
      if (field.required) control.required = true;

      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.dataset.i18n = field.type === "binary" ? "option.empty" : "option.select";
      placeholder.textContent = t(placeholder.dataset.i18n);
      control.appendChild(placeholder);

      const options = field.type === "binary"
        ? [["Positive", "option.positive"], ["Negative", "option.negative"]]
        : field.options;
      options.forEach(([value, key]) => {
        const option = document.createElement("option");
        option.value = value;
        option.dataset.i18n = key;
        option.textContent = t(key);
        control.appendChild(option);
      });
    } else {
      control = document.createElement("input");
      control.id = "f_" + field.name;
      control.name = field.name;
      control.type = "number";
      control.inputMode = "decimal";
      if (field.min != null) control.min = field.min;
      if (field.max != null) control.max = field.max;
      if (field.step != null) control.step = field.step;
      if (field.required) control.required = true;
      control.dataset.i18nPh = "ph.number";
      control.dataset.phExample = String(field.example != null ? field.example : "");
      control.placeholder = t("ph.number", { v: control.dataset.phExample });
    }

    const error = document.createElement("div");
    error.className = "field-error";
    error.id = "err_" + field.name;

    wrap.appendChild(label);
    wrap.appendChild(control);
    wrap.appendChild(error);
    return wrap;
  }

  function clearErrors() {
    $$(".field.is-invalid").forEach((el) => el.classList.remove("is-invalid"));
    $$(".field-error").forEach((el) => { el.textContent = ""; });
  }

  function setFieldError(name, message) {
    const wrap = $('.field[data-field="' + name + '"]');
    const error = $("#err_" + name);
    if (wrap) wrap.classList.add("is-invalid");
    if (error) error.textContent = message;
  }

  function validateForm(form) {
    clearErrors();
    let ok = true;
    let firstInvalid = null;

    ALL_FIELDS.forEach((field) => {
      const el = form.elements[field.name];
      if (!el) return;
      const raw = String(el.value == null ? "" : el.value).trim();

      if (field.required && raw === "") {
        setFieldError(field.name, t("error.required"));
        ok = false;
        firstInvalid = firstInvalid || el;
        return;
      }
      if (raw === "") return;

      if (field.type === "number") {
        const value = Number(raw);
        if (!Number.isFinite(value)) {
          setFieldError(field.name, t("error.number"));
          ok = false;
          firstInvalid = firstInvalid || el;
        } else if ((field.min != null && value < field.min) || (field.max != null && value > field.max)) {
          setFieldError(field.name, t("error.range", { min: field.min, max: field.max }));
          ok = false;
          firstInvalid = firstInvalid || el;
        }
      }
    });

    if (firstInvalid) firstInvalid.focus();
    return ok;
  }

  function collectPayload(form) {
    const payload = {};
    ALL_FIELDS.forEach((field) => {
      const el = form.elements[field.name];
      if (!el) return;
      const raw = String(el.value == null ? "" : el.value).trim();
      if (raw === "") return;
      payload[field.name] = field.type === "number" ? Number(raw) : raw;
    });
    return payload;
  }

  function setLoading(isLoading) {
    const btn = $("#predictBtn");
    if (!btn) return;
    const label = $(".btn-label", btn);
    const spinner = $(".spinner", btn);
    btn.disabled = isLoading;
    btn.setAttribute("aria-busy", String(isLoading));
    if (label) label.textContent = isLoading ? t("form.submitting") : t("form.submit");
    if (spinner) spinner.hidden = !isLoading;
  }

  async function runPrediction(event) {
    event.preventDefault();
    const form = $("#patientForm");
    if (!form || !validateForm(form)) return;

    setLoading(true);
    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(collectPayload(form))
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        console.error("Prediction failed", res.status, data);
        throw new Error("api");
      }
      lastPrediction = data;
      lastPayload = collectPayload(form);
      renderResult(data);
      const results = $("#results");
      if (results && window.matchMedia("(max-width: 1020px)").matches) {
        results.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch (err) {
      const isNetwork = err instanceof TypeError;
      showToast(isNetwork ? t("toast.networkError") : t("toast.apiError"), true);
    } finally {
      setLoading(false);
    }
  }

  function loadExample(kind) {
    const values = EXAMPLES[kind] || EXAMPLES.ra;
    const form = $("#patientForm");
    if (!form) return;
    clearErrors();
    ALL_FIELDS.forEach((field) => {
      const el = form.elements[field.name];
      if (!el) return;
      el.value = values[field.name] == null ? "" : String(values[field.name]);
    });
    const workspace = $("#workspace");
    if (workspace) workspace.scrollIntoView({ behavior: "smooth", block: "start" });
    showToast(t("toast.exampleLoaded"));
  }

  function resetResults() {
    lastPrediction = null;
    lastPayload = null;
    const body = $("#resultBody");
    const empty = $("#resultEmpty");
    const stamp = $("#resultStamp");
    if (body) body.hidden = true;
    if (empty) empty.hidden = false;
    if (stamp) stamp.hidden = true;
  }

  /* ---------------- results ---------------- */
  function translateUrgency(reason) {
    if (!reason) return "";
    if (lang === "en") return reason;
    return reason.split("; ").map((part) => {
      let match = part.match(/^high model confidence ([\d.]+) for (.+)$/);
      if (match) {
        return t("urgency.confidence", { p: formatPercent(Number(match[1])), disease: diseaseFromEnglish(match[2]) });
      }
      match = part.match(/^(.+) probability ([\d.]+)$/);
      if (match) {
        return t("urgency.probability", { disease: diseaseFromEnglish(match[1]), p: formatPercent(Number(match[2])) });
      }
      return part;
    }).join(" · ");
  }

  function renderResult(data) {
    if (!data) return;
    const body = $("#resultBody");
    const empty = $("#resultEmpty");
    const stamp = $("#resultStamp");
    if (!body) return;

    const top = (data.top3 && data.top3[0]) || { class_id: data.predicted_class, disease: data.predicted_disease, probability: data.probability };
    const probability = Number(data.probability != null ? data.probability : top.probability) || 0;

    const urgency = $("#urgency");
    if (urgency) {
      urgency.className = "urgency " + (data.urgent ? "is-urgent" : "is-calm");
      const icon = $(".urgency-icon", urgency);
      if (icon) icon.textContent = data.urgent ? "!" : "✓";
      const title = $("#urgencyTitle");
      const reason = $("#urgencyReason");
      if (title) title.textContent = t(data.urgent ? "urgency.urgentTitle" : "urgency.calmTitle");
      if (reason) reason.textContent = data.urgent ? translateUrgency(data.urgent_reason) : t("urgency.calmReason");
    }

    const reviewBanner = $("#reviewBanner");
    if (reviewBanner) {
      reviewBanner.hidden = !data.requires_review;
      if (data.review_reason) reviewBanner.title = data.review_reason;
    }

    const oodBanner = $("#oodBanner");
    if (oodBanner) {
      oodBanner.hidden = !data.outside_reference_range;
      if (!oodBanner.hidden) {
        const chips = $("#oodChips");
        if (chips) {
          chips.innerHTML = (data.ood_features || []).map((issue) =>
            '<span class="conformal-chip">' + escapeHtml(featureName(issue.feature)) + "</span>"
          ).join("");
        }
        if (data.ood_warning) oodBanner.title = data.ood_warning;
      }
    }

    const conformalBlock = $("#conformalBlock");
    if (conformalBlock) {
      const predSet = data.prediction_set || [];
      conformalBlock.hidden = predSet.length === 0;
      const chips = $("#conformalChips");
      const alpha = $("#conformalAlpha");
      if (chips) {
        chips.innerHTML = predSet.map((id) =>
          '<span class="conformal-chip' + (id === top.class_id ? " is-current" : "") + '">' +
          escapeHtml(diseaseName(id)) + "</span>"
        ).join("");
      }
      if (alpha) {
        alpha.textContent = data.conformal_alpha != null
          ? t("results.conformalAlpha", { a: formatPercent(1 - Number(data.conformal_alpha)) })
          : "";
      }
    }

    const primaryName = $("#primaryName");
    const primaryProb = $("#primaryProbability");
    const primaryBar = $("#primaryBar");
    if (primaryName) primaryName.textContent = diseaseName(top);
    if (primaryProb) primaryProb.textContent = formatPercent(probability);
    if (primaryBar) primaryBar.style.width = Math.max(2, Math.min(100, probability * 100)) + "%";

    const ranked = $("#rankedList");
    if (ranked) {
      ranked.innerHTML = "";
      const items = data.top3 || [];
      const maxP = Math.max.apply(null, items.map((item) => Number(item.probability) || 0).concat([0.0001]));
      items.forEach((item, index) => {
        const li = document.createElement("li");
        li.className = "ranked-row";
        li.innerHTML =
          '<span class="rank-badge">' + (index + 1) + "</span>" +
          '<span class="ranked-main">' +
            '<span class="ranked-name">' + escapeHtml(diseaseName(item)) + "</span>" +
            '<span class="ranked-track"><i style="width:' + Math.max(3, ((Number(item.probability) || 0) / maxP) * 100) + '%"></i></span>' +
          "</span>" +
          '<span class="ranked-prob">' + formatPercent(item.probability) + "</span>";
        ranked.appendChild(li);
      });
    }

    const shapList = $("#shapList");
    if (shapList) {
      shapList.innerHTML = "";
      const features = (data.shap_top_features || []).slice(0, 7);
      const maxAbs = Math.max.apply(null, features.map((item) => Math.abs(Number(item.shap_value) || 0)).concat([0.0001]));
      features.forEach((item) => {
        const li = document.createElement("li");
        li.className = "shap-row";
        const value = Number(item.shap_value) || 0;
        const width = Math.max(3, (Math.abs(value) / maxAbs) * 100);
        const sign = value > 0 ? "+" : "";
        li.innerHTML =
          '<span class="shap-name" title="' + escapeHtml(item.feature) + '">' + escapeHtml(featureName(item.feature)) + "</span>" +
          '<span class="shap-bar-wrap">' +
            '<span class="shap-bar"><i class="' + (value >= 0 ? "pos" : "neg") + '" style="width:' + width + '%"></i></span>' +
            '<span class="shap-val">' + sign + value.toFixed(2) + "</span>" +
          "</span>";
        shapList.appendChild(li);
      });
    }

    const metaLatency = $("#metaLatency");
    const metaVersion = $("#metaVersion");
    const metaRequest = $("#metaRequest");
    if (metaLatency) metaLatency.textContent = formatNumber(data.latency_ms, 1) + " " + t("stats.ms");
    if (metaVersion) metaVersion.textContent = "v" + (data.model_version || "—");
    if (metaRequest) {
      const id = String(data.request_id || "—");
      metaRequest.textContent = id.length > 12 ? id.slice(0, 8) + "…" : id;
      metaRequest.title = id;
    }

    if (stamp) {
      stamp.hidden = false;
      stamp.textContent = "v" + (data.model_version || "—");
    }
    if (empty) empty.hidden = true;
    body.hidden = false;
  }

  /* ---------------- model card ---------------- */
  function deepGet(obj, path) {
    return path.split(".").reduce((acc, key) => (acc && acc[key] != null ? acc[key] : undefined), obj);
  }

  function renderModelError() {
    const grid = $("#metricGrid");
    if (grid) grid.innerHTML = '<p class="model-meta">' + escapeHtml(t("model.loadError")) + "</p>";
  }

  function metricValue(metrics, nestedPath, flatKey) {
    const nested = deepGet(metrics, nestedPath);
    return nested != null ? nested : metrics[flatKey];
  }

  function renderModelInfo(info) {
    const metrics = info.metrics || {};
    const defs = [
      { key: "metric.macroRecall", value: metricValue(metrics, "test.macro_recall", "test_macro_recall"), digits: 3 },
      { key: "metric.macroF1", value: metricValue(metrics, "test.macro_f1", "test_macro_f1"), digits: 3 },
      { key: "metric.top3", value: metricValue(metrics, "test.macro_top3_recall", "test_macro_top3_recall"), digits: 4 },
      { key: "metric.auc", value: metricValue(metrics, "test.roc_auc_ovr_macro", "test_roc_auc_ovr_macro"), digits: 3 },
      { key: "metric.fpr", value: metricValue(metrics, "test.macro_fpr_ovr", "test_macro_fpr"), digits: 3 },
      { key: "metric.latency", value: metricValue(metrics, "latency.p95_ms", "test_p95_latency_ms"), suffix: " " + t("stats.ms"), digits: 1 },
      { key: "metric.conformal", value: metricValue(metrics, "conformal.empirical_coverage", "test_conformal_coverage"), digits: 3 }
    ].filter((def) => def.value != null);

    const grid = $("#metricGrid");
    if (grid) {
      grid.innerHTML = defs.map((def) =>
        '<div class="metric"><span>' + escapeHtml(t(def.key)) + "</span><b>" +
        (def.value == null ? escapeHtml(t("model.notAvailable")) : escapeHtml(formatNumber(def.value, def.digits)) + (def.suffix || "")) +
        "</b></div>"
      ).join("");
    }

    const meta = $("#modelMeta");
    if (meta) {
      const lines = [];
      lines.push("<div><b>" + escapeHtml(t("model.version")) + ":</b> " + escapeHtml(info.model_version || "—") + "</div>");
      lines.push("<div><b>" + escapeHtml(t("model.trainedAt")) + ":</b> " + escapeHtml(info.trained_at || t("model.notAvailable")) + "</div>");
      if (info.dataset_sha256) {
        lines.push("<div><b>" + escapeHtml(t("model.dataset")) + ":</b> " + escapeHtml(String(info.dataset_sha256).slice(0, 16)) + "…</div>");
      }
      const libs = Object.entries(info.library_versions || {}).map(([name, version]) => name + " " + version).join(" · ");
      if (libs) lines.push("<div><b>" + escapeHtml(t("model.libraries")) + ":</b> " + escapeHtml(libs) + "</div>");
      meta.innerHTML = lines.join("");
    }

    const classList = $("#classList");
    if (classList) {
      classList.innerHTML = (info.class_order || []).map((id) =>
        '<li><span class="class-dot" style="background:' + (DISEASE_COLORS[id] || "#667085") + '"></span>' + escapeHtml(diseaseName(id)) + "</li>"
      ).join("");
    }

    const thresholdList = $("#thresholdList");
    if (thresholdList) {
      const entries = Object.entries(info.thresholds || {}).sort((a, b) => a[1] - b[1]);
      thresholdList.innerHTML = entries.length
        ? entries.map(([id, value]) =>
            "<li><span>" + escapeHtml(diseaseName(id)) + "</span><b>" +
            (Number(value) > 1 ? escapeHtml(t("model.thresholdOff")) : "≥ " + escapeHtml(formatNumber(value, 2))) +
            "</b></li>"
          ).join("")
        : '<li><span>' + escapeHtml(t("model.noThresholds")) + "</span></li>";
    }
  }

  async function loadModelInfo(notify) {
    try {
      const res = await fetch("/model/info", { headers: { Accept: "application/json" } });
      if (!res.ok) throw new Error("model info");
      modelInfo = await res.json();
      renderModelInfo(modelInfo);
      if (notify) showToast(t("toast.modelRefreshed"));
    } catch (err) {
      renderModelError();
    }
  }

  /* ---------------- batch ---------------- */
  const NUMERIC_FIELDS = new Set(ALL_FIELDS.filter((f) => f.type === "number").map((f) => f.name));
  const BINARY_FIELDS = new Set(ALL_FIELDS.filter((f) => f.type === "binary").map((f) => f.name));
  let batchTotalRows = 0;

  function normaliseHeader(value) {
    return String(value || "")
      .replace(/^\ufeff/, "")
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "");
  }

  function normaliseGender(value) {
    const raw = String(value || "").trim().toLowerCase();
    if (["male", "m", "мужской", "муж", "м"].includes(raw)) return "Male";
    if (["female", "f", "женский", "жен", "ж"].includes(raw)) return "Female";
    return null;
  }

  function normaliseBinary(value) {
    const raw = String(value || "").trim().toLowerCase();
    if (["positive", "pos", "1", "+", "положительный", "положительно"].includes(raw)) return "Positive";
    if (["negative", "neg", "0", "-", "отрицательный", "отрицательно"].includes(raw)) return "Negative";
    return null;
  }

  function parseCsv(text) {
    const rows = [];
    let row = [];
    let field = "";
    let inQuotes = false;
    for (let i = 0; i < text.length; i += 1) {
      const char = text[i];
      if (inQuotes) {
        if (char === '"') {
          if (text[i + 1] === '"') {
            field += '"';
            i += 1;
          } else {
            inQuotes = false;
          }
        } else {
          field += char;
        }
      } else if (char === '"') {
        inQuotes = true;
      } else if (char === ",") {
        row.push(field);
        field = "";
      } else if (char === "\n") {
        row.push(field);
        rows.push(row);
        row = [];
        field = "";
      } else if (char !== "\r") {
        field += char;
      }
    }
    if (field !== "" || row.length) {
      row.push(field);
      rows.push(row);
    }
    return rows.filter((values) => values.some((value) => String(value).trim() !== ""));
  }

  function parseBatch(text) {
    const rows = parseCsv(text);
    batchPatients = [];
    batchErrors = [];
    batchTotalRows = Math.max(0, rows.length - 1);
    if (rows.length < 2) {
      batchErrors.push(t("batch.empty"));
      renderBatchPreview();
      return;
    }
    const header = rows[0].map(normaliseHeader);
    const known = new Set(ALL_FIELDS.map((field) => field.name));
    const index = {};
    header.forEach((name, position) => {
      if (known.has(name)) index[name] = position;
    });
    if (Object.keys(index).length === 0) {
      batchErrors.push(t("batch.noColumns"));
      renderBatchPreview();
      return;
    }

    rows.slice(1).forEach((row, rowIndex) => {
      const line = rowIndex + 2;
      const patient = {};
      let rowError = false;
      ALL_FIELDS.forEach((field) => {
        const position = index[field.name];
        const raw = position == null ? "" : String(row[position] == null ? "" : row[position]).trim();
        if (!raw) return;
        if (field.name === "gender") {
          const gender = normaliseGender(raw);
          if (gender) patient.gender = gender;
          else {
            batchErrors.push(t("batch.badGender", { row: line }));
            rowError = true;
          }
        } else if (BINARY_FIELDS.has(field.name)) {
          const binary = normaliseBinary(raw);
          if (binary) patient[field.name] = binary;
          else {
            batchErrors.push(t("batch.badBinary", { row: line, field: t(field.label) }));
            rowError = true;
          }
        } else {
          const numeric = Number(raw.replace(",", "."));
          if (Number.isFinite(numeric)) patient[field.name] = numeric;
          else {
            batchErrors.push(t("batch.badNumber", { row: line, field: t(field.label) }));
            rowError = true;
          }
        }
      });
      if (patient.age == null || !patient.gender) {
        batchErrors.push(t("batch.missingRequired", { row: line }));
        rowError = true;
      }
      if (!rowError) batchPatients.push(patient);
    });

    if (batchPatients.length > 100) {
      batchErrors.push(t("batch.tooMany"));
      batchPatients = batchPatients.slice(0, 100);
    }
    renderBatchPreview();
  }

  function renderBatchPreview() {
    const errorsBox = $("#batchErrors");
    const previewWrap = $("#batchPreviewWrap");
    const preview = $("#batchPreview");
    const count = $("#batchCount");
    const run = $("#batchRun");
    if (errorsBox) {
      errorsBox.hidden = batchErrors.length === 0;
      const shown = batchErrors.slice(0, 12).map((message) => "<li>" + escapeHtml(message) + "</li>").join("");
      errorsBox.innerHTML = batchErrors.length
        ? "<strong>" + escapeHtml(t("batch.fileErrors")) + "</strong><ul>" + shown + "</ul>"
        : "";
    }
    if (previewWrap) previewWrap.hidden = batchPatients.length === 0;
    if (count) count.textContent = t("batch.rows", { n: batchTotalRows, valid: batchPatients.length });
    if (preview) {
      preview.innerHTML =
        "<thead><tr><th>" + escapeHtml(t("batch.tableRow")) + "</th><th>" + escapeHtml(t("field.age")) +
        "</th><th>" + escapeHtml(t("field.gender")) + "</th><th>" + escapeHtml(t("field.esr")) +
        "</th><th>" + escapeHtml(t("field.crp")) + "</th><th>" + escapeHtml(t("field.hla_b27")) +
        "</th></tr></thead><tbody>" +
        batchPatients.slice(0, 5).map((patient, index) =>
          "<tr><td>" + (index + 1) + "</td><td>" + escapeHtml(String(patient.age ?? "—")) +
          "</td><td>" + escapeHtml(patient.gender ? t(patient.gender === "Male" ? "option.male" : "option.female") : "—") +
          "</td><td>" + escapeHtml(String(patient.esr ?? "—")) + "</td><td>" + escapeHtml(String(patient.crp ?? "—")) +
          "</td><td>" + escapeHtml(patient.hla_b27 ? t(patient.hla_b27 === "Positive" ? "option.positive" : "option.negative") : "—") +
          "</td></tr>"
        ).join("") + "</tbody>";
    }
    if (run) run.disabled = batchPatients.length === 0;
  }

  function setBatchLoading(loading) {
    const button = $("#batchRun");
    if (!button) return;
    const label = $(".btn-label", button);
    const spinner = $(".spinner", button);
    button.disabled = loading || batchPatients.length === 0;
    if (label) label.textContent = loading ? t("batch.running") : t("batch.run");
    if (spinner) spinner.hidden = !loading;
  }

  async function runBatch() {
    if (!batchPatients.length) {
      showToast(t("batch.noFile"), true);
      return;
    }
    setBatchLoading(true);
    try {
      const response = await fetch("/predict/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ patients: batchPatients }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        console.error("Batch failed", response.status, data);
        throw new Error("api");
      }
      batchResults = Array.isArray(data) ? data : [];
      renderBatchResults();
      showToast(t("batch.done", { n: batchResults.length }));
    } catch (err) {
      showToast(err instanceof TypeError ? t("batch.networkError") : t("batch.error"), true);
    } finally {
      setBatchLoading(false);
    }
  }

  function flagsHtml(item) {
    const flags = [];
    if (item.urgent) flags.push('<span class="flag is-urgent">' + escapeHtml(t("batch.urgent")) + "</span>");
    if (item.requires_review) flags.push('<span class="flag is-review">' + escapeHtml(t("batch.review")) + "</span>");
    if (item.outside_reference_range) flags.push('<span class="flag is-ood">' + escapeHtml(t("batch.ood")) + "</span>");
    return flags.length ? flags.join("") : '<span class="flag is-calm">OK</span>';
  }

  function renderBatchResults() {
    const container = $("#batchResults");
    const exportJson = $("#batchExportJson");
    const exportCsv = $("#batchExportCsv");
    if (!container) return;
    if (!batchResults.length) {
      container.innerHTML = "";
      if (exportJson) exportJson.hidden = true;
      if (exportCsv) exportCsv.hidden = true;
      return;
    }
    container.innerHTML =
      '<div class="table-wrap"><table class="data-table"><thead><tr><th>' +
      escapeHtml(t("batch.tableRow")) + "</th><th>" + escapeHtml(t("batch.tableDiagnosis")) +
      "</th><th>" + escapeHtml(t("batch.tableProbability")) + "</th><th>" + escapeHtml(t("batch.tableFlags")) +
      "</th><th>" + escapeHtml(t("batch.tableSet")) + "</th></tr></thead><tbody>" +
      batchResults.map((item, index) => {
        const predictionSet = (item.prediction_set || [item.predicted_class]).map((id) => diseaseName(id)).join(" · ");
        return (
          "<tr><td>" + (index + 1) + "</td><td>" + escapeHtml(diseaseName(item.predicted_class)) +
          "</td><td>" + escapeHtml(formatPercent(item.probability)) + "</td><td>" + flagsHtml(item) +
          "</td><td>" + escapeHtml(predictionSet) + "</td></tr>"
        );
      }).join("") + "</tbody></table></div>";
    if (exportJson) exportJson.hidden = false;
    if (exportCsv) exportCsv.hidden = false;
  }

  function clearBatch() {
    const input = $("#batchFile");
    const name = $("#batchFileName");
    const results = $("#batchResults");
    const preview = $("#batchPreviewWrap");
    const errors = $("#batchErrors");
    if (input) input.value = "";
    if (name) { name.hidden = true; name.textContent = ""; }
    if (results) results.innerHTML = "";
    if (preview) preview.hidden = true;
    if (errors) errors.hidden = true;
    batchPatients = [];
    batchErrors = [];
    batchResults = [];
    batchFileName = "";
    setBatchLoading(false);
    renderBatchResults();
    const run = $("#batchRun");
    if (run) run.disabled = true;
  }

  async function handleBatchFile(file) {
    if (!file) return;
    batchFileName = file.name;
    const name = $("#batchFileName");
    if (name) { name.hidden = false; name.textContent = file.name; }
    const text = await file.text();
    parseBatch(text);
  }

  function downloadFile(filename, content, type) {
    const blob = content instanceof Blob ? content : new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
  }

  function exportBatchJson() {
    if (batchResults.length) downloadFile("rheuma-batch.json", JSON.stringify(batchResults, null, 2), "application/json");
  }

  function csvCell(value) {
    const text = String(value == null ? "" : value);
    return /[",\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
  }

  function exportBatchCsv() {
    if (!batchResults.length) return;
    const header = ["row", "predicted_class", "probability", "urgent", "requires_review", "outside_reference_range", "prediction_set"];
    const rows = batchResults.map((item, index) => [
      index + 1,
      item.predicted_class,
      item.probability,
      Boolean(item.urgent),
      Boolean(item.requires_review),
      Boolean(item.outside_reference_range),
      (item.prediction_set || []).join("|"),
    ]);
    const csv = [header, ...rows].map((row) => row.map(csvCell).join(",")).join("\n");
    downloadFile("rheuma-batch.csv", csv, "text/csv;charset=utf-8");
  }

  function buildFhirBundle(prediction, payload) {
    const requestId = String(prediction.request_id || "unknown");
    const suffix = requestId.replace(/[^a-zA-Z0-9]/g, "").slice(0, 12);
    const patientId = "patient-" + suffix;
    const issued = new Date().toISOString();
    const top3 = prediction.top3 || [];
    const conclusion = top3
      .map((item) => diseaseName(item) + " (" + formatPercent(item.probability) + ")")
      .join("; ");
    const extensions = [
      { url: "http://rheuma-dx.local/fhir/StructureDefinition/model-version", valueString: String(prediction.model_version || "") },
      { url: "http://rheuma-dx.local/fhir/StructureDefinition/abstain", valueBoolean: Boolean(prediction.abstain) },
      { url: "http://rheuma-dx.local/fhir/StructureDefinition/requires-review", valueBoolean: Boolean(prediction.requires_review) },
      { url: "http://rheuma-dx.local/fhir/StructureDefinition/out-of-distribution", valueBoolean: Boolean(prediction.out_of_distribution) },
    ];
    if (prediction.conformal_alpha != null) {
      extensions.push({
        url: "http://rheuma-dx.local/fhir/StructureDefinition/conformal-alpha",
        valueDecimal: Number(prediction.conformal_alpha),
      });
    }
    const patient = {
      resourceType: "Patient",
      id: patientId,
      gender: payload && payload.gender === "Male" ? "male" : "female",
    };
    if (payload && payload.age != null) {
      patient.extension = [
        { url: "http://rheuma-dx.local/fhir/StructureDefinition/age", valueInteger: Number(payload.age) },
      ];
    }
    return {
      resourceType: "Bundle",
      type: "collection",
      timestamp: issued,
      entry: [
        { resource: patient },
        {
          resource: {
            resourceType: "DiagnosticReport",
            id: "diagnostic-report-" + suffix,
            status: "preliminary",
            code: { coding: [{ system: "http://loinc.org", code: "11488-4", display: "Consult note" }] },
            subject: { reference: "Patient/" + patientId },
            issued: issued,
            conclusion: conclusion,
            extension: extensions,
          },
        },
      ],
    };
  }

  function exportFhir() {
    if (!lastPrediction) return;
    const bundle = buildFhirBundle(lastPrediction, lastPayload || {});
    const suffix = String(lastPrediction.request_id || "result").replace(/[^a-zA-Z0-9]/g, "").slice(0, 8);
    downloadFile("rheuma-fhir-" + suffix + ".json", JSON.stringify(bundle, null, 2), "application/fhir+json");
  }

  async function downloadReport() {
    if (!lastPrediction || !lastPayload) return;
    try {
      const response = await fetch("/report?lang=" + encodeURIComponent(lang), {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/pdf" },
        body: JSON.stringify(lastPayload),
      });
      if (!response.ok) throw new Error("report");
      const suffix = String(lastPrediction.request_id || "result").replace(/[^a-zA-Z0-9]/g, "").slice(0, 8);
      downloadFile("rheuma-report-" + suffix + ".pdf", await response.blob(), "application/pdf");
    } catch (err) {
      showToast(t("toast.apiError"), true);
    }
  }

  async function importFhir(file) {
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      const resources = data.resourceType === "Bundle"
        ? (data.entry || []).map((entry) => entry.resource).filter(Boolean)
        : [data];
      const patient = resources.find((resource) => resource.resourceType === "Patient");
      if (!patient) throw new Error("no Patient resource");
      const form = $("#patientForm");
      if (patient.gender && form) {
        form.elements.gender.value = String(patient.gender).toLowerCase() === "male" ? "Male" : "Female";
      }
      const ageExtension = (patient.extension || []).find((item) => String(item.url || "").endsWith("/age"));
      if (ageExtension && ageExtension.valueInteger != null && form) {
        form.elements.age.value = ageExtension.valueInteger;
      } else if (patient.birthDate && form) {
        const birth = new Date(patient.birthDate);
        let age = new Date().getFullYear() - birth.getFullYear();
        const monthDiff = new Date().getMonth() - birth.getMonth();
        if (monthDiff < 0 || (monthDiff === 0 && new Date().getDate() < birth.getDate())) age -= 1;
        form.elements.age.value = age;
      }
      showToast(t("toast.fhirImported"));
    } catch (err) {
      console.error("FHIR import failed", err);
      showToast(t("toast.fhirError"), true);
    }
  }

  const SESSION_TIMEOUT_MS = 30 * 60 * 1000;
  let sessionTimer = null;

  function resetSessionTimer() {
    if (sessionTimer) clearTimeout(sessionTimer);
    sessionTimer = setTimeout(() => {
      const form = $("#patientForm");
      if (form) form.reset();
      resetResults();
      clearBatch();
      showToast(t("toast.sessionExpired"));
    }, SESSION_TIMEOUT_MS);
  }

  /* ---------------- wiring ---------------- */
  function bindEvents() {
    const form = $("#patientForm");
    if (form) {
      form.addEventListener("submit", runPrediction);
      form.addEventListener("reset", () => { setTimeout(resetResults, 0); });
    }
    $$(".lang-switch button").forEach((btn) => {
      btn.addEventListener("click", () => setLanguage(btn.dataset.lang));
    });
    const heroExample = $("#heroExample");
    const emptyExample = $("#emptyExample");
    if (heroExample) heroExample.addEventListener("click", () => loadExample("ra"));
    if (emptyExample) emptyExample.addEventListener("click", () => loadExample("ra"));
    $$(".example-chip").forEach((chip) => {
      chip.addEventListener("click", () => loadExample(chip.dataset.example));
    });
    const refresh = $("#refreshModel");
    if (refresh) refresh.addEventListener("click", () => loadModelInfo(true));

    const batchChoose = $("#batchChoose");
    const batchInput = $("#batchFile");
    if (batchChoose && batchInput) batchChoose.addEventListener("click", () => batchInput.click());
    if (batchInput) {
      batchInput.addEventListener("change", () => {
        if (batchInput.files && batchInput.files[0]) handleBatchFile(batchInput.files[0]);
      });
    }
    const drop = $(".batch-drop");
    if (drop) {
      ["dragenter", "dragover"].forEach((eventName) => {
        drop.addEventListener(eventName, (event) => {
          event.preventDefault();
          drop.classList.add("is-dragover");
        });
      });
      ["dragleave", "drop"].forEach((eventName) => {
        drop.addEventListener(eventName, (event) => {
          event.preventDefault();
          drop.classList.remove("is-dragover");
        });
      });
      drop.addEventListener("drop", (event) => {
        const file = event.dataTransfer && event.dataTransfer.files[0];
        if (file) handleBatchFile(file);
      });
    }
    const batchRun = $("#batchRun");
    const batchClear = $("#batchClear");
    const batchExportJson = $("#batchExportJson");
    const batchExportCsv = $("#batchExportCsv");
    if (batchRun) batchRun.addEventListener("click", runBatch);
    if (batchClear) batchClear.addEventListener("click", clearBatch);
    if (batchExportJson) batchExportJson.addEventListener("click", exportBatchJson);
    if (batchExportCsv) batchExportCsv.addEventListener("click", exportBatchCsv);

    const downloadReportButton = $("#downloadReport");
    const exportFhirButton = $("#exportFhir");
    if (downloadReportButton) downloadReportButton.addEventListener("click", downloadReport);
    if (exportFhirButton) exportFhirButton.addEventListener("click", exportFhir);

    const fhirImport = $("#fhirImport");
    const fhirFile = $("#fhirFile");
    if (fhirImport && fhirFile) {
      fhirImport.addEventListener("click", () => fhirFile.click());
      fhirFile.addEventListener("change", () => {
        if (fhirFile.files && fhirFile.files[0]) importFhir(fhirFile.files[0]);
      });
    }

    ["click", "keydown", "input"].forEach((eventName) => {
      document.addEventListener(eventName, resetSessionTimer, { passive: true });
    });
    resetSessionTimer();
  }

  document.addEventListener("DOMContentLoaded", () => {
    let stored = null;
    try { stored = localStorage.getItem(STORAGE_KEY); } catch (err) { stored = null; }
    const browserLang = (navigator.language || "en").toLowerCase().indexOf("ru") === 0 ? "ru" : "en";
    lang = stored === "ru" || stored === "en" ? stored : browserLang;

    renderFormFields();
    bindEvents();
    applyLanguage();
    checkHealth();
    loadModelInfo(false);
  });
})();
