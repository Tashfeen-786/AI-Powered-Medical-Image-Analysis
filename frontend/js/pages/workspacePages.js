import { icons } from "../icons.js";
import { api } from "../api.js";
import { drawHistogram, drawSplitBars } from "../charts.js";
import { esc, fmtNum, fmtPct, showToast, state } from "../state.js";
import { disclaimerBlock } from "./publicPages.js";

// ---------- 1. MAIN DASHBOARD ----------
export function renderDashboardPage() {
  const d = state.dashboard;
  if (!d) return `<div class="card"><div class="spinner"></div> Loading live dashboard metrics...</div>`;
  const tm = d.active_model.test_metrics;
  const act = d.session_activity;
  const recent = d.recent_predictions || [];

  return `
    ${disclaimerBlock()}
    <div style="height:14px;"></div>

    <div class="grid grid-4" style="margin-bottom:16px;">
      <div class="kpi-card">
        <div class="kpi-label">Active Production Model</div>
        <div class="kpi-value" style="font-size:1.15rem;color:var(--teal);">${esc(d.active_model.display_name)}</div>
        <div class="kpi-foot">v${esc(d.active_model.version)} · ${d.active_model.model_size_mb} MB · thr ${d.active_model.selected_threshold}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Held-Out Test ROC-AUC</div>
        <div class="kpi-value text-sky">${fmtNum(tm.roc_auc, 4)}</div>
        <div class="kpi-foot">Official test split (n = ${tm.sample_count})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Sensitivity / Specificity</div>
        <div class="kpi-value" style="font-size:1.35rem;">${fmtPct(tm.recall_sensitivity, 1)} / ${fmtPct(tm.specificity, 1)}</div>
        <div class="kpi-foot">TP ${tm.confusion_matrix.tp} · FN ${tm.confusion_matrix.fn} · FP ${tm.confusion_matrix.fp}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Processed (This Session)</div>
        <div class="kpi-value text-teal">${act.total}</div>
        <div class="kpi-foot">Samples available: ${d.dataset_overview.sample_library_count} public scans</div>
      </div>
    </div>

    <div class="grid grid-2" style="margin-bottom:16px;">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Virtual Simulation Quick Actions</h2>
            <div class="card-sub">Task: ${esc(d.task)}</div>
          </div>
          <span class="badge badge-teal">No Hospital System Required</span>
        </div>
        <div class="grid grid-2" style="gap:10px;">
          <button class="btn btn-primary" data-nav="/upload">${icons.upload} Upload / Pick Sample</button>
          <button class="btn btn-secondary" data-nav="/preprocessing">${icons.layers} Preprocessing Lab</button>
          <button class="btn btn-secondary" data-nav="/explainability">${icons.eye} Grad-CAM Explorer</button>
          <button class="btn btn-secondary" data-nav="/comparison">${icons.compare} Model Comparison</button>
        </div>
        <div style="margin-top:16px;padding-top:12px;border-top:1px solid var(--border);display:grid;grid-template-columns:repeat(3,1fr);gap:10px;font-size:0.84rem;">
          <div><span class="muted">Accuracy</span><div style="font-weight:800;">${fmtPct(tm.accuracy)}</div></div>
          <div><span class="muted">Precision</span><div style="font-weight:800;">${fmtPct(tm.precision)}</div></div>
          <div><span class="muted">F1-Score</span><div style="font-weight:800;">${fmtNum(tm.f1_score, 4)}</div></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Dataset Split Distribution (Leakage-Mitigated)</h2>
            <div class="card-sub">${esc(d.dataset_overview.name)} · ${esc(d.dataset_overview.license)}</div>
          </div>
        </div>
        <canvas id="dash-split-chart" style="width:100%;height:230px;"></canvas>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Recent Demonstration Results (Anonymized Metadata Only)</h2>
          <div class="card-sub">Real predictions executed in this session via Flask /api/predict</div>
        </div>
        <button class="btn btn-sm btn-secondary" data-nav="/history">View Full History</button>
      </div>
      ${recent.length ? `
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Timestamp (UTC)</th><th>Image</th><th>Model</th><th>Result</th><th>p(PNEUMONIA)</th><th>Threshold</th><th>Latency</th></tr></thead>
            <tbody>
              ${recent.map((r) => `
                <tr>
                  <td class="mono" style="font-size:0.78rem;">${esc(r.created_at)}</td>
                  <td>${esc(r.image_label)}</td>
                  <td>${esc(r.model_name)}</td>
                  <td><span class="badge ${r.predicted_class === "PNEUMONIA" ? "badge-danger" : "badge-teal"}">${esc(r.predicted_class)}</span></td>
                  <td class="mono">${fmtNum(r.pneumonia_probability, 4)}</td>
                  <td class="mono">${fmtNum(r.threshold_used, 3)}</td>
                  <td class="mono">${Number(r.processing_time_ms).toFixed(1)} ms</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      ` : `
        <div class="empty-state">
          ${icons.scan}
          <p style="margin:4px 0 12px;">No radiographs analyzed in this session yet.</p>
          <button class="btn btn-primary btn-sm" data-nav="/upload">Analyze a Public Sample X-Ray</button>
        </div>
      `}
    </div>
  `;
}

export function bindDashboardEvents() {
  const sp = state.dashboard?.dataset_overview?.splits;
  if (sp) {
    const c = document.getElementById("dash-split-chart");
    drawSplitBars(
      c,
      ["Train Sub", "Val Sub", "Off. Val", "Held-Out Test"],
      [sp.train_sub.NORMAL, sp.val_sub.NORMAL, sp.official_val.NORMAL, sp.test.NORMAL],
      [sp.train_sub.PNEUMONIA, sp.val_sub.PNEUMONIA, sp.official_val.PNEUMONIA, sp.test.PNEUMONIA],
    );
  }
}

// ---------- 2. IMAGE UPLOAD & SAMPLE LIBRARY ----------
export function renderUploadPage() {
  const samples = state.samples || [];
  const defaultModel = state.settings.default_model_key || "mobilenetv2_224";
  const showGc = state.settings.show_gradcam !== false;
  const hc = state.settings.high_contrast_viewer ? "high-contrast" : "";

  return `
    ${disclaimerBlock()}
    <div style="height:14px;"></div>

    <div class="grid grid-2" style="align-items:start;margin-bottom:18px;">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Upload Medical Image</h2>
            <div class="card-sub">JPG, JPEG, PNG · Max 10 MB · Content-validated (not extension-only)</div>
          </div>
          <span class="badge badge-slate">In-Memory Processing</span>
        </div>

        <div class="dropzone" id="upload-dropzone" tabindex="0" role="button" aria-label="Upload chest X-ray image">
          ${icons.upload}
          <div style="font-weight:700;margin-bottom:4px;">Drag &amp; drop a chest X-ray image here</div>
          <div class="muted" style="font-size:0.84rem;">or click to browse from your computer</div>
          <input type="file" id="upload-file-input" accept=".jpg,.jpeg,.png,image/jpeg,image/png" hidden />
        </div>

        <div id="upload-validation-box" style="margin-top:12px;"></div>

        <div style="margin-top:16px;padding-top:14px;border-top:1px solid var(--border);">
          <div class="grid grid-2" style="gap:12px;">
            <div class="form-group" style="margin-bottom:0;">
              <label class="form-label" for="sel-model">Classification Model</label>
              <select id="sel-model" class="form-select">
                <option value="mobilenetv2_224" ${defaultModel === "mobilenetv2_224" ? "selected" : ""}>MobileNetV2 (0.9599 AUC)</option>
                <option value="custom_cnn_256" ${defaultModel === "custom_cnn_256" ? "selected" : ""}>Custom CNN 256×256 (0.9458 AUC)</option>
              </select>
            </div>
            <div class="form-group" style="margin-bottom:0;">
              <label class="form-label" for="inp-threshold">Decision Threshold (<span id="thr-val" class="mono">Model default</span>)</label>
              <input id="inp-threshold" type="range" min="0.10" max="0.90" step="0.01" value="0.55" style="width:100%;accent-color:var(--teal);" />
              <label class="toggle-switch" style="font-size:0.78rem;color:var(--ink-muted);">
                <input type="checkbox" id="chk-use-custom-thr" /> Override model's val-tuned threshold
              </label>
            </div>
          </div>
          <div style="display:flex;gap:16px;margin:12px 0 16px;flex-wrap:wrap;">
            <label class="toggle-switch"><input type="checkbox" id="chk-gradcam" ${showGc ? "checked" : ""} /> Generate Grad-CAM heatmap</label>
            <label class="toggle-switch"><input type="checkbox" id="chk-preprocess" checked /> Compute preprocessing stages</label>
          </div>
          <div style="display:flex;gap:10px;flex-wrap:wrap;">
            <button class="btn btn-primary btn-lg" id="btn-run-predict" disabled>${icons.scan} Run AI Analysis</button>
            <button class="btn btn-secondary" id="btn-run-preprocess" disabled>${icons.layers} Preview Preprocessing Only</button>
          </div>
        </div>
      </div>

      <div class="xray-viewport">
        <div class="xray-viewport-bar">
          <span id="preview-meta">IMAGE PREVIEW · NO IMAGE SELECTED</span>
          <label style="cursor:pointer;display:flex;align-items:center;gap:5px;font-size:0.76rem;">
            <input type="checkbox" id="chk-hc" ${hc ? "checked" : ""} /> High Contrast
          </label>
        </div>
        <div class="xray-frame ${hc}" id="preview-frame">
          <div style="text-align:center;color:#64748b;padding:40px;">
            ${icons.scan}
            <div style="margin-top:8px;font-size:0.86rem;">Upload a file or choose a public sample below</div>
          </div>
        </div>
        <div style="margin-top:10px;font-size:0.75rem;color:#94a3b8;">
          Privacy: Uploaded image bytes are decoded in RAM, analyzed, and discarded immediately.
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Public Sample Radiograph Library (${samples.length} Anonymized Scans)</h2>
          <div class="card-sub">Unseen test-split images from Kermany et al. (2018), CC BY 4.0 — safe educational demonstration images</div>
        </div>
        <div style="display:flex;gap:6px;">
          <button class="btn btn-sm btn-secondary sample-filter active" data-filter="ALL">All (${samples.length})</button>
          <button class="btn btn-sm btn-secondary sample-filter" data-filter="NORMAL">Normal</button>
          <button class="btn btn-sm btn-secondary sample-filter" data-filter="PNEUMONIA">Pneumonia</button>
        </div>
      </div>
      <div class="sample-grid" id="sample-library-grid">
        ${samples.map((s) => `
          <div class="sample-card ${state.selectedSampleId === s.id ? "selected" : ""}" data-sample-id="${esc(s.id)}" data-label="${esc(s.true_label)}">
            <img src="${esc(s.image_url)}" alt="${esc(s.filename)}" loading="lazy" />
            <div class="sample-card-body">
              <div style="font-weight:700;font-size:0.74rem;">${esc(s.filename.replace(".jpg", ""))}</div>
              <div style="display:flex;justify-content:space-between;align-items:center;margin-top:3px;">
                <span class="badge ${s.true_label === "NORMAL" ? "badge-teal" : "badge-danger"}" style="padding:1px 6px;font-size:0.68rem;">${esc(s.true_label)}</span>
                <span class="muted" style="font-size:0.68rem;">${esc(s.original_resolution)}</span>
              </div>
            </div>
          </div>
        `).join("")}
      </div>
    </div>
  `;
}

export function bindUploadEvents(ctx) {
  let selectedFile = null;
  let selectedSample = state.selectedSampleId ? state.samples.find((s) => s.id === state.selectedSampleId) : null;

  const dz = document.getElementById("upload-dropzone");
  const fileInp = document.getElementById("upload-file-input");
  const btnPred = document.getElementById("btn-run-predict");
  const btnPrep = document.getElementById("btn-run-preprocess");
  const valBox = document.getElementById("upload-validation-box");
  const frame = document.getElementById("preview-frame");
  const meta = document.getElementById("preview-meta");
  const thrSlider = document.getElementById("inp-threshold");
  const thrCheck = document.getElementById("chk-use-custom-thr");
  const thrVal = document.getElementById("thr-val");

  const updateThrLabel = () => {
    thrVal.textContent = thrCheck.checked ? Number(thrSlider.value).toFixed(2) : "Model default";
  };
  thrSlider.addEventListener("input", () => { thrCheck.checked = true; updateThrLabel(); });
  thrCheck.addEventListener("change", updateThrLabel);

  document.getElementById("chk-hc")?.addEventListener("change", (e) => {
    frame.classList.toggle("high-contrast", e.target.checked);
  });

  const showPreviewUrl = (url, label, infoHtml = "") => {
    frame.innerHTML = `<img src="${url}" alt="Selected radiograph preview" />`;
    meta.textContent = `PREVIEW · ${label}`;
    btnPred.disabled = false;
    btnPrep.disabled = false;
    valBox.innerHTML = infoHtml;
  };

  const handleFile = (file) => {
    if (!file) return;
    selectedSample = null;
    state.selectedSampleId = null;
    document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("selected"));

    const okExt = /\.(jpe?g|png)$/i.test(file.name);
    if (!okExt) {
      selectedFile = null;
      btnPred.disabled = true;
      btnPrep.disabled = true;
      valBox.innerHTML = `<div class="alert alert-error">Unsupported format '${esc(file.name)}'. Please upload JPG, JPEG, or PNG.</div>`;
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      selectedFile = null;
      btnPred.disabled = true;
      btnPrep.disabled = true;
      valBox.innerHTML = `<div class="alert alert-error">File exceeds 10 MB limit (${(file.size / 1048576).toFixed(2)} MB).</div>`;
      return;
    }
    selectedFile = file;
    const url = URL.createObjectURL(file);
    showPreviewUrl(
      url,
      file.name.toUpperCase(),
      `<div class="alert alert-success"><div><strong>Ready for analysis:</strong> ${esc(file.name)} (${(file.size / 1024).toFixed(1)} KB). Full magic-byte &amp; decode validation runs on the Flask server.</div></div>`,
    );
  };

  if (selectedSample) {
    showPreviewUrl(
      selectedSample.image_url,
      selectedSample.filename,
      `<div class="alert alert-info"><div><strong>Public sample selected:</strong> ${esc(selectedSample.filename)} · ${esc(selectedSample.subtype_note)} (${esc(selectedSample.license)})</div></div>`,
    );
  }

  dz.addEventListener("click", () => fileInp.click());
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") fileInp.click(); });
  fileInp.addEventListener("change", () => handleFile(fileInp.files?.[0]));
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("dragover"); handleFile(e.dataTransfer?.files?.[0]); });

  document.querySelectorAll(".sample-card").forEach((card) => {
    card.addEventListener("click", () => {
      const sid = card.dataset.sampleId;
      selectedFile = null;
      selectedSample = state.samples.find((s) => s.id === sid);
      state.selectedSampleId = sid;
      document.querySelectorAll(".sample-card").forEach((c) => c.classList.toggle("selected", c.dataset.sampleId === sid));
      if (selectedSample) {
        showPreviewUrl(
          selectedSample.image_url,
          selectedSample.filename,
          `<div class="alert alert-info"><div><strong>Public sample selected:</strong> ${esc(selectedSample.filename)} · ${esc(selectedSample.subtype_note)} · Held-out test split</div></div>`,
        );
      }
    });
  });

  document.querySelectorAll(".sample-filter").forEach((btn) => {
    btn.addEventListener("click", () => {
      const flt = btn.dataset.filter;
      document.querySelectorAll(".sample-filter").forEach((b) => b.classList.toggle("btn-primary", b === btn));
      document.querySelectorAll(".sample-card").forEach((c) => {
        c.style.display = (flt === "ALL" || c.dataset.label === flt) ? "" : "none";
      });
    });
  });

  const runAction = async (mode) => {
    const model_key = document.getElementById("sel-model").value;
    const include_gradcam = document.getElementById("chk-gradcam").checked;
    const include_preprocessing = document.getElementById("chk-preprocess").checked;
    const threshold = thrCheck.checked ? Number(thrSlider.value) : null;

    const btn = mode === "predict" ? btnPred : btnPrep;
    const origHtml = btn.innerHTML;
    btn.disabled = true;
    btnPred.disabled = true;
    btnPrep.disabled = true;
    btn.innerHTML = `<span class="spinner spinner-white"></span> ${mode === "predict" ? "Running Model..." : "Preprocessing..."}`;
    valBox.innerHTML = "";

    try {
      if (mode === "predict") {
        let res;
        if (selectedFile) {
          const fd = new FormData();
          fd.append("image", selectedFile);
          fd.append("model_key", model_key);
          fd.append("include_gradcam", String(include_gradcam));
          fd.append("include_preprocessing", String(include_preprocessing));
          if (threshold !== null) fd.append("threshold", String(threshold));
          res = await api.predictFile(fd);
        } else if (selectedSample) {
          res = await api.predictSample({
            sample_id: selectedSample.id,
            model_key,
            include_gradcam,
            include_preprocessing,
            threshold,
          });
        }
        state.lastPrediction = res;
        if (res.preprocessing) state.lastPreprocess = { preprocessing: res.preprocessing, validation: res.validation, label: selectedFile ? selectedFile.name : selectedSample.filename };
        await ctx.refreshDashboard();
        showToast(`Analysis complete: ${res.predicted_class} (${res.processing_time_ms} ms)`);
        ctx.navigate("/predict");
      } else {
        let res;
        if (selectedFile) {
          const fd = new FormData();
          fd.append("image", selectedFile);
          res = await api.preprocessPreviewFile(fd);
          res.label = selectedFile.name;
        } else if (selectedSample) {
          res = await api.preprocessPreviewSample(selectedSample.id);
          res.label = selectedSample.filename;
        }
        state.lastPreprocess = res;
        showToast("Preprocessing steps generated.");
        ctx.navigate("/preprocessing");
      }
    } catch (err) {
      valBox.innerHTML = `<div class="alert alert-error"><div><strong>Processing Error:</strong> ${esc(err.message)}</div></div>`;
      showToast(err.message, "error");
    } finally {
      btn.innerHTML = origHtml;
      btnPred.disabled = false;
      btnPrep.disabled = false;
    }
  };

  btnPred.addEventListener("click", () => runAction("predict"));
  btnPrep.addEventListener("click", () => runAction("preprocess"));
}

// ---------- 3. PREDICTION RESULTS VIEW ----------
export function renderPredictionResultPage() {
  const r = state.lastPrediction;
  if (!r) {
    return `
      ${disclaimerBlock()}
      <div class="card empty-state" style="margin-top:16px;">
        ${icons.scan}
        <h2 class="h3">No Prediction Yet</h2>
        <p class="muted">Upload a chest X-ray image or choose a public research sample to run live inference with the saved TensorFlow/Keras model.</p>
        <button class="btn btn-primary" data-nav="/upload">Go to Upload &amp; Sample Library</button>
      </div>
    `;
  }

  const isPneum = r.predicted_class === "PNEUMONIA";
  const pPct = (r.pneumonia_probability * 100).toFixed(2);
  const nPct = (r.normal_probability * 100).toFixed(2);
  const thrPct = (r.threshold_used * 100).toFixed(1);
  const hasGc = r.gradcam && r.gradcam.overlay_png;
  const warnings = r.validation?.warnings || [];

  return `
    ${disclaimerBlock()}
    <div style="height:14px;"></div>

    <div class="card" style="margin-bottom:16px;border-left:5px solid ${isPneum ? "var(--danger)" : "var(--teal)"};">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;">
        <div>
          <div style="font-size:0.78rem;text-transform:uppercase;letter-spacing:0.06em;font-weight:700;color:var(--ink-muted);">
            ${esc(r.classification_label)}
          </div>
          <div style="display:flex;align-items:center;gap:12px;margin-top:4px;flex-wrap:wrap;">
            <span style="font-size:1.85rem;font-weight:850;color:${isPneum ? "var(--danger)" : "var(--teal)"};">
              ${esc(r.predicted_class)}
            </span>
            <span class="badge ${isPneum ? "badge-danger" : "badge-teal"}">Model Score: ${(r.predicted_class_score * 100).toFixed(2)}%</span>
            ${r.sample_meta ? `<span class="badge badge-slate">Dataset Label: ${esc(r.sample_meta.true_label)}</span>` : ""}
          </div>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;">
          <button class="btn btn-secondary" data-nav="/upload">Analyze Another Image</button>
          <button class="btn btn-primary" id="btn-export-res-report">${icons.file} Save Demo Report</button>
        </div>
      </div>

      ${warnings.length ? `
        <div class="alert alert-warn" style="margin-top:12px;">
          <div><strong>Input Warnings:</strong><ul style="margin:4px 0 0;padding-left:18px;">${warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul></div>
        </div>
      ` : ""}
    </div>

    <div class="grid grid-2" style="margin-bottom:16px;">
      <div class="xray-viewport">
        <div class="xray-viewport-bar">
          <span>RADIOLOGY VIEWPORT · ${hasGc ? "ORIGINAL / GRAD-CAM OVERLAY" : "PREPROCESSED 256×256"}</span>
          ${hasGc ? `
            <div style="display:flex;gap:6px;">
              <button class="btn btn-sm btn-secondary" style="padding:3px 9px;" data-gc-view="overlay">Overlay</button>
              <button class="btn btn-sm btn-secondary" style="padding:3px 9px;" data-gc-view="heatmap">Heatmap</button>
              <button class="btn btn-sm btn-secondary" style="padding:3px 9px;" data-gc-view="original">Original</button>
            </div>
          ` : ""}
        </div>
        <div class="xray-frame" style="position:relative;">
          <img id="res-main-img" src="${hasGc ? r.gradcam.overlay_png : r.preview_image}" alt="Analyzed chest X-ray" />
        </div>
        ${hasGc ? `
          <div style="margin-top:10px;font-size:0.76rem;color:#cbd5e1;">
            <strong>Grad-CAM Notice:</strong> ${esc(r.gradcam.limitation_notice)}
          </div>
        ` : ""}
      </div>

      <div class="card">
        <h2 class="card-title" style="margin-bottom:12px;">Probability Breakdown &amp; Inference Details</h2>
        <div style="margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;font-size:0.86rem;margin-bottom:4px;">
            <strong>PNEUMONIA (index 1)</strong><span class="mono">${pPct}% (p = ${fmtNum(r.pneumonia_probability, 4)})</span>
          </div>
          <div class="prob-bar-track">
            <div class="prob-bar-fill" style="width:${pPct}%;background:var(--danger);"></div>
            <div class="prob-marker" style="left:${thrPct}%;" title="Threshold ${r.threshold_used}"></div>
          </div>
          <div class="muted" style="font-size:0.74rem;margin-top:3px;">Black marker = decision threshold (${r.threshold_used}). Values ≥ threshold classify as PNEUMONIA.</div>
        </div>
        <div style="margin-bottom:18px;">
          <div style="display:flex;justify-content:space-between;font-size:0.86rem;margin-bottom:4px;">
            <strong>NORMAL (index 0)</strong><span class="mono">${nPct}% (1 − p = ${fmtNum(r.normal_probability, 4)})</span>
          </div>
          <div class="prob-bar-track">
            <div class="prob-bar-fill" style="width:${nPct}%;background:var(--teal);"></div>
          </div>
        </div>

        <table class="data-table" style="font-size:0.84rem;">
          <tbody>
            <tr><td class="muted">Model Name</td><td><strong>${esc(r.model_name)}</strong> (v${esc(r.model_version)})</td></tr>
            <tr><td class="muted">Input Tensor</td><td class="mono">[1, ${r.input_shape.join(", ")}] · ${esc(r.channel_format)}</td></tr>
            <tr><td class="muted">Preprocessing</td><td class="mono">${esc(r.preprocessing_method)}</td></tr>
            <tr><td class="muted">Original Dimensions</td><td class="mono">${r.validation.width} × ${r.validation.height} px (${esc(r.validation.format)})</td></tr>
            <tr><td class="muted">Threshold Used</td><td class="mono">${r.threshold_used} (default: ${r.model_default_threshold})</td></tr>
            <tr><td class="muted">Total Latency</td><td class="mono">${r.processing_time_ms} ms (CPU)</td></tr>
            <tr><td class="muted">Privacy Status</td><td>Processed in memory · raw image discarded</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    ${hasGc ? `
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Side-by-Side Grad-CAM Explanation</h2>
            <div class="card-sub">Target class: ${esc(r.gradcam.target_class_name)} · Feature map resolution: ${r.gradcam.heatmap_resolution.join("×")} · Peak activation: ${r.gradcam.peak_activation}</div>
          </div>
        </div>
        <div class="grid grid-3">
          <div class="xray-viewport"><div class="xray-viewport-bar"><span>1. INPUT (256×256)</span></div><div class="xray-frame"><img src="${r.gradcam.original_png}" alt="Original" /></div></div>
          <div class="xray-viewport"><div class="xray-viewport-bar"><span>2. GRAD-CAM HEATMAP</span></div><div class="xray-frame"><img src="${r.gradcam.heatmap_png}" alt="Heatmap" /></div></div>
          <div class="xray-viewport"><div class="xray-viewport-bar"><span>3. OVERLAY (α=0.42)</span></div><div class="xray-frame"><img src="${r.gradcam.overlay_png}" alt="Overlay" /></div></div>
        </div>
      </div>
    ` : ""}
  `;
}

export function bindPredictionResultEvents(ctx) {
  const r = state.lastPrediction;
  if (!r) return;
  const img = document.getElementById("res-main-img");
  document.querySelectorAll("[data-gc-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.dataset.gcView;
      if (m === "overlay") img.src = r.gradcam.overlay_png;
      if (m === "heatmap") img.src = r.gradcam.heatmap_png;
      if (m === "original") img.src = r.gradcam.original_png;
    });
  });
  document.getElementById("btn-export-res-report")?.addEventListener("click", async () => {
    try {
      await api.generateReport({ title: `Chest X-Ray Analysis Report — ${r.predicted_class}`, report_type: "prediction_session" });
      showToast("Demonstration report saved under Reports!");
      ctx.navigate("/reports");
    } catch (e) {
      showToast(e.message, "error");
    }
  });
}

// ---------- 4. PREPROCESSING LAB ----------
export function renderPreprocessingPage() {
  const pp = state.lastPreprocess;
  const steps = pp?.preprocessing;
  const samples = state.samples || [];

  return `
    <div class="card" style="margin-bottom:16px;">
      <div class="card-header">
        <div>
          <h2 class="card-title">Interactive Medical Image Preprocessing Lab</h2>
          <div class="card-sub">Inspect resizing (256×256), grayscale conversion, normalization [0, 1], CLAHE reference, and pixel histogram</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <select id="pp-sample-select" class="form-select" style="width:auto;">
            ${samples.slice(0, 10).map((s) => `<option value="${esc(s.id)}">${esc(s.filename)} (${esc(s.true_label)})</option>`).join("")}
          </select>
          <button class="btn btn-primary btn-sm" id="btn-pp-load">${icons.layers} Inspect Sample</button>
        </div>
      </div>

      ${steps ? `
        <div class="grid grid-3" style="margin-bottom:16px;">
          <div class="xray-viewport">
            <div class="xray-viewport-bar"><span>1. GRAYSCALE 256×256</span><span>uint8 [0–255]</span></div>
            <div class="xray-frame"><img src="${steps.images.grayscale_resized}" alt="Grayscale resized" /></div>
          </div>
          <div class="xray-viewport">
            <div class="xray-viewport-bar"><span>2. NORMALIZED TENSOR</span><span>float32 [0.0–1.0]</span></div>
            <div class="xray-frame"><img src="${steps.images.normalized_view}" alt="Normalized" /></div>
          </div>
          <div class="xray-viewport">
            <div class="xray-viewport-bar"><span>3. CLAHE (VISUAL ONLY)</span><span>Not fed to model</span></div>
            <div class="xray-frame"><img src="${steps.images.contrast_reference_clahe}" alt="CLAHE preview" /></div>
          </div>
        </div>
        <div class="grid grid-2" style="align-items:center;">
          <canvas id="pp-hist-canvas" style="width:100%;height:210px;"></canvas>
          <table class="data-table">
            <tbody>
              <tr><td class="muted">Active Sample</td><td><strong>${esc(pp.label || "Uploaded image")}</strong></td></tr>
              <tr><td class="muted">Original Shape</td><td class="mono">${steps.original_shape.join(" × ")} px</td></tr>
              <tr><td class="muted">CNN Tensor Shape</td><td class="mono">(${steps.grayscale_shape.join(", ")})</td></tr>
              <tr><td class="muted">MobileNetV2 Shape</td><td class="mono">(${steps.mobilenet_shape.join(", ")}) scaled [-1, 1]</td></tr>
              <tr><td class="muted">Raw Mean / Std</td><td class="mono">${steps.stats.raw_mean} / ${steps.stats.raw_std} (range ${steps.stats.raw_min}–${steps.stats.raw_max})</td></tr>
              <tr><td class="muted">Normalized Mean / Std</td><td class="mono">${steps.stats.norm_mean} / ${steps.stats.norm_std}</td></tr>
            </tbody>
          </table>
        </div>
      ` : `
        <div class="empty-state">
          <p>Select a public sample above and click <strong>Inspect Sample</strong> (or upload from the Upload page) to generate live preprocessing stages.</p>
        </div>
      `}
    </div>

    <div class="grid grid-2">
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Training Pipeline Visualization (Real Dataset Sample)</h3>
        <img class="chart-img" src="/api/artifacts/visualizations/preprocessing_pipeline.png" alt="Preprocessing pipeline stages" />
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Training-Only Conservative Data Augmentation</h3>
        <img class="chart-img" src="/api/artifacts/visualizations/augmentation_examples.png" alt="Augmentation examples" />
        <p class="muted" style="font-size:0.82rem;margin:8px 0 0;">
          Applied <strong>only to training batches</strong> (rotation ±8°, shift ±6%, zoom ±8%, brightness ±8%).
          <strong>Horizontal flip is disabled</strong> to preserve AP thoracic laterality (cardiac silhouette on the left, liver dome on the right).
        </p>
      </div>
    </div>
  `;
}

export function bindPreprocessingEvents(ctx) {
  const hist = state.lastPreprocess?.preprocessing?.histogram?.counts;
  if (hist) drawHistogram(document.getElementById("pp-hist-canvas"), hist);

  document.getElementById("btn-pp-load")?.addEventListener("click", async () => {
    const sid = document.getElementById("pp-sample-select").value;
    try {
      const res = await api.preprocessPreviewSample(sid);
      const sm = state.samples.find((s) => s.id === sid);
      res.label = sm?.filename || sid;
      state.lastPreprocess = res;
      ctx.renderCurrent();
    } catch (e) {
      showToast(e.message, "error");
    }
  });
}
