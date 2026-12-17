import { icons } from "../icons.js";
import { api } from "../api.js";
import { esc, fmtNum, fmtPct, showToast, state } from "../state.js";

// ---------- 1. DATASET INFORMATION ----------
export function renderDatasetPage() {
  const rep = state.dataset;
  if (!rep) return `<div class="card"><div class="spinner"></div> Loading dataset audit report...</div>`;
  const ds = rep.dataset;
  const off = rep.official_splits;
  const aud = rep.integrity_and_leakage_audit;
  const sp = rep.splits_after_leakage_mitigation;
  const mit = aud.mitigation_applied;

  return `
    <div class="grid grid-4" style="margin-bottom:16px;">
      <div class="kpi-card"><div class="kpi-label">Total Audited Images</div><div class="kpi-value text-teal">${off.total_images.toLocaleString()}</div><div class="kpi-foot">0 missing · 0 corrupted</div></div>
      <div class="kpi-card"><div class="kpi-label">Label Mismatches</div><div class="kpi-value text-teal">${aud.label_filename_mismatches}</div><div class="kpi-foot">Verified across all splits</div></div>
      <div class="kpi-card"><div class="kpi-label">Train–Test SHA Overlap</div><div class="kpi-value text-sky">${aud.train_test_exact_sha256_overlap}</div><div class="kpi-foot">pHash identical matches: ${aud.train_test_identical_phash_matches}</div></div>
      <div class="kpi-card"><div class="kpi-label">Leakage Mitigated</div><div class="kpi-value text-amber">${mit.excluded_from_train_patient_test_overlap + mit.excluded_from_train_intra_duplicates}</div><div class="kpi-foot">${mit.excluded_from_train_patient_test_overlap} PID + ${mit.excluded_from_train_intra_duplicates} dup removed</div></div>
    </div>

    <div class="grid grid-2" style="margin-bottom:16px;">
      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Dataset Source &amp; Licensing</h2>
        <table class="data-table">
          <tbody>
            <tr><td class="muted">Dataset Name</td><td><strong>${esc(ds.name)}</strong></td></tr>
            <tr><td class="muted">License</td><td><span class="badge badge-teal">${esc(ds.license)}</span></td></tr>
            <tr><td class="muted">DOI</td><td class="mono">${esc(ds.doi)}</td></tr>
            <tr><td class="muted">Source Mirror</td><td><a href="${esc(ds.source_repository)}" target="_blank" rel="noopener">Hugging Face Dataset Card</a></td></tr>
            <tr><td class="muted">Original Record</td><td><a href="${esc(ds.original_source_url)}" target="_blank" rel="noopener">Mendeley Data V2</a></td></tr>
            <tr><td class="muted">Modality</td><td>${esc(ds.modality)}</td></tr>
            <tr><td class="muted">Cohort</td><td>${esc(ds.cohort)}</td></tr>
            <tr><td class="muted">Download Date</td><td class="mono">${esc(ds.download_date)}</td></tr>
          </tbody>
        </table>
      </div>

      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Patient-Level Split &amp; Leakage Audit</h2>
        <table class="data-table">
          <thead><tr><th>Split</th><th>NORMAL</th><th>PNEUMONIA</th><th>Total</th></tr></thead>
          <tbody>
            <tr><td><strong>Train Sub</strong> (patient-grouped)</td><td>${sp.train_sub.NORMAL}</td><td>${sp.train_sub.PNEUMONIA}</td><td><strong>${sp.train_sub.total}</strong></td></tr>
            <tr><td><strong>Val Sub</strong> (patient-grouped)</td><td>${sp.val_sub.NORMAL}</td><td>${sp.val_sub.PNEUMONIA}</td><td><strong>${sp.val_sub.total}</strong></td></tr>
            <tr><td>Official Val (source)</td><td>${sp.official_val.NORMAL}</td><td>${sp.official_val.PNEUMONIA}</td><td>${sp.official_val.total}</td></tr>
            <tr><td><strong>Held-Out Test</strong> (strictly untouched)</td><td>${sp.test.NORMAL}</td><td>${sp.test.PNEUMONIA}</td><td><strong>${sp.test.total}</strong></td></tr>
          </tbody>
        </table>
        <div class="alert alert-info" style="margin-top:12px;font-size:0.8rem;">
          <div><strong>Verification:</strong> Train_sub vs Val_sub patient-ID overlap = <strong>${sp.split_verification.train_val_patient_overlap}</strong> · Exact SHA-256 overlap = <strong>${sp.split_verification.train_val_exact_hash_overlap}</strong>. ${esc(aud.patient_id_limitation_note)}</div>
        </div>
      </div>
    </div>

    <div class="grid grid-2" style="margin-bottom:16px;">
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Class Distribution Across Splits</h3>
        <img class="chart-img" src="/api/artifacts/visualizations/class_distribution.png" alt="Class distribution chart" />
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Sample Dataset Radiographs (256×256 Grayscale)</h3>
        <img class="chart-img" src="/api/artifacts/visualizations/sample_dataset_grid.png" alt="Sample chest X-ray grid" />
      </div>
    </div>

    <div class="card">
      <h2 class="card-title" style="margin-bottom:8px;">Documented Dataset Limitations</h2>
      <ul style="margin:0;padding-left:18px;color:var(--ink-2);display:grid;gap:6px;font-size:0.88rem;">
        ${ds.limitations.map((l) => `<li>${esc(l)}</li>`).join("")}
      </ul>
    </div>
  `;
}

// ---------- 2. MODEL INFORMATION ----------
export function renderModelsPage() {
  const comp = state.comparison;
  if (!comp) return `<div class="card"><div class="spinner"></div> Loading model metadata...</div>`;

  return `
    <div class="grid grid-2" style="margin-bottom:16px;">
      ${comp.models.map((m) => `
        <div class="card" style="${m.model_key === comp.selected_model_key ? "border-top:4px solid var(--teal);" : "border-top:4px solid var(--sky);"}">
          <div class="card-header">
            <div>
              <h2 class="card-title">${esc(m.display_name)}</h2>
              <div class="card-sub">${esc(m.approach)}</div>
            </div>
            <span class="badge ${m.model_key === comp.selected_model_key ? "badge-teal" : "badge-sky"}">
              ${m.model_key === comp.selected_model_key ? "SELECTED PRODUCTION" : "BASELINE TRAINED"}
            </span>
          </div>
          <table class="data-table">
            <tbody>
              <tr><td class="muted">Input Shape</td><td class="mono">(${m.input_shape.join(", ")})</td></tr>
              <tr><td class="muted">Total Parameters</td><td class="mono">${m.total_params.toLocaleString()} (${m.trainable_params.toLocaleString()} trainable)</td></tr>
              <tr><td class="muted">Saved Artifact Size</td><td class="mono">${m.model_size_mb} MB (.keras)</td></tr>
              <tr><td class="muted">Epochs Executed</td><td class="mono">${m.epochs_run} (EarlyStopping on val_loss)</td></tr>
              <tr><td class="muted">Training Time (CPU)</td><td class="mono">${m.total_training_time_s} s</td></tr>
              <tr><td class="muted">Avg Inference (CPU)</td><td class="mono">${m.avg_inference_ms_cpu} ms / image</td></tr>
              <tr><td class="muted">Val-Tuned Threshold</td><td class="mono">${m.selected_threshold}</td></tr>
              <tr><td class="muted">Grad-CAM Support</td><td><span class="badge badge-teal">Enabled</span></td></tr>
            </tbody>
          </table>
        </div>
      `).join("")}
    </div>

    <div class="card">
      <h2 class="card-title" style="margin-bottom:10px;">Three Technical Approaches Evaluated (Honest Implementation Ledger)</h2>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Model / Approach</th><th>Option</th><th>Implemented</th><th>Trained</th><th>Evaluated</th><th>Selected</th><th>Rationale</th></tr></thead>
          <tbody>
            ${comp.models_considered.map((mc) => `
              <tr>
                <td><strong>${esc(mc.name)}</strong></td>
                <td><span class="badge badge-slate">${esc(mc.option)}</span></td>
                <td>${mc.implemented ? '<span class="badge badge-teal">Yes</span>' : '<span class="badge badge-slate">No</span>'}</td>
                <td>${mc.trained ? '<span class="badge badge-teal">Yes</span>' : '<span class="badge badge-slate">No</span>'}</td>
                <td>${mc.evaluated ? '<span class="badge badge-teal">Yes</span>' : '<span class="badge badge-slate">No</span>'}</td>
                <td>${mc.selected ? '<span class="badge badge-teal">Final</span>' : "—"}</td>
                <td style="font-size:0.83rem;color:var(--ink-2);">${esc(mc.reason)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;
}

// ---------- 3. MODEL EVALUATION & CONFUSION MATRIX ----------
let activeEvalModel = "mobilenetv2_224";

export function renderEvaluationPage() {
  const comp = state.comparison;
  if (!comp) return `<div class="card"><div class="spinner"></div> Loading evaluation metrics...</div>`;
  const m = comp.models.find((x) => x.model_key === activeEvalModel) || comp.models[0];
  const tm = m.test_metrics;
  const t05 = m.test_metrics_threshold_0_5;
  const vm = m.validation_metrics;
  const cm = tm.confusion_matrix;
  const prefix = m.model_key === "mobilenetv2_224" ? "mobilenetv2" : "custom_cnn";
  const tot = cm.tn + cm.fp + cm.fn + cm.tp;

  return `
    <div class="tabs">
      ${comp.models.map((x) => `
        <button class="tab-btn ${x.model_key === m.model_key ? "active" : ""}" data-eval-tab="${esc(x.model_key)}">
          ${esc(x.display_name)}
        </button>
      `).join("")}
    </div>

    <div class="grid grid-4" style="margin-bottom:16px;">
      <div class="kpi-card"><div class="kpi-label">Accuracy (Test)</div><div class="kpi-value text-teal">${fmtPct(tm.accuracy)}</div><div class="kpi-foot">@0.50: ${fmtPct(t05.accuracy)} · thr=${m.selected_threshold}</div></div>
      <div class="kpi-card"><div class="kpi-label">ROC-AUC (Test)</div><div class="kpi-value text-sky">${fmtNum(tm.roc_auc, 4)}</div><div class="kpi-foot">PR-AUC: ${fmtNum(tm.pr_auc, 4)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Sensitivity (Recall)</div><div class="kpi-value text-teal">${fmtPct(tm.recall_sensitivity)}</div><div class="kpi-foot">FN = ${cm.fn} of ${cm.tp + cm.fn} positive</div></div>
      <div class="kpi-card"><div class="kpi-label">Specificity (TNR)</div><div class="kpi-value text-amber">${fmtPct(tm.specificity)}</div><div class="kpi-foot">FP = ${cm.fp} of ${cm.tn + cm.fp} negative</div></div>
    </div>

    <div class="grid grid-2" style="margin-bottom:16px;">
      <div class="card">
        <h2 class="card-title" style="margin-bottom:12px;">Interactive Confusion Matrix (Held-Out Test, n = ${tot})</h2>
        <div class="cm-grid" style="margin-bottom:14px;">
          <div></div>
          <div class="cm-head">Predicted: NORMAL</div>
          <div class="cm-head">Predicted: PNEUMONIA</div>
          <div class="cm-head">True:<br/>NORMAL</div>
          <div class="cm-cell cm-tn"><div class="tag">TN</div><div class="val">${cm.tn}</div><div class="pct">${((cm.tn / Math.max(cm.tn + cm.fp, 1)) * 100).toFixed(1)}%</div></div>
          <div class="cm-cell cm-fp"><div class="tag">FP</div><div class="val">${cm.fp}</div><div class="pct">${((cm.fp / Math.max(cm.tn + cm.fp, 1)) * 100).toFixed(1)}%</div></div>
          <div class="cm-head">True:<br/>PNEUMONIA</div>
          <div class="cm-cell cm-fn"><div class="tag">FN</div><div class="val">${cm.fn}</div><div class="pct">${((cm.fn / Math.max(cm.tp + cm.fn, 1)) * 100).toFixed(1)}%</div></div>
          <div class="cm-cell cm-tp"><div class="tag">TP</div><div class="val">${cm.tp}</div><div class="pct">${((cm.tp / Math.max(cm.tp + cm.fn, 1)) * 100).toFixed(1)}%</div></div>
        </div>
        <div style="font-size:0.83rem;display:grid;gap:8px;">
          <div class="alert alert-warn"><div><strong>False Positives (${cm.fp}):</strong> ${esc(tm.error_analysis.fp_note)}</div></div>
          <div class="alert alert-error"><div><strong>False Negatives (${cm.fn}):</strong> ${esc(tm.error_analysis.fn_note)}</div></div>
        </div>
      </div>

      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Validation vs Held-Out Test Metrics</h2>
        <table class="data-table">
          <thead><tr><th>Metric</th><th>Val Sub (n=${vm.sample_count})</th><th>Test (thr=${m.selected_threshold})</th><th>Test (thr=0.50)</th></tr></thead>
          <tbody>
            <tr><td>Accuracy</td><td class="mono">${fmtPct(vm.accuracy)}</td><td class="mono"><strong>${fmtPct(tm.accuracy)}</strong></td><td class="mono">${fmtPct(t05.accuracy)}</td></tr>
            <tr><td>Precision</td><td class="mono">${fmtPct(vm.precision)}</td><td class="mono">${fmtPct(tm.precision)}</td><td class="mono">${fmtPct(t05.precision)}</td></tr>
            <tr><td>Recall / Sensitivity</td><td class="mono">${fmtPct(vm.recall_sensitivity)}</td><td class="mono">${fmtPct(tm.recall_sensitivity)}</td><td class="mono">${fmtPct(t05.recall_sensitivity)}</td></tr>
            <tr><td>Specificity</td><td class="mono">${fmtPct(vm.specificity)}</td><td class="mono">${fmtPct(tm.specificity)}</td><td class="mono">${fmtPct(t05.specificity)}</td></tr>
            <tr><td>NPV</td><td class="mono">${fmtPct(vm.npv)}</td><td class="mono">${fmtPct(tm.npv)}</td><td class="mono">${fmtPct(t05.npv)}</td></tr>
            <tr><td>F1-Score</td><td class="mono">${fmtNum(vm.f1_score, 4)}</td><td class="mono"><strong>${fmtNum(tm.f1_score, 4)}</strong></td><td class="mono">${fmtNum(t05.f1_score, 4)}</td></tr>
            <tr><td>ROC-AUC</td><td class="mono">${fmtNum(vm.roc_auc, 4)}</td><td class="mono"><strong>${fmtNum(tm.roc_auc, 4)}</strong></td><td class="mono">${fmtNum(t05.roc_auc, 4)}</td></tr>
            <tr><td>PR-AUC</td><td class="mono">${fmtNum(vm.pr_auc, 4)}</td><td class="mono">${fmtNum(tm.pr_auc, 4)}</td><td class="mono">${fmtNum(t05.pr_auc, 4)}</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid grid-2" style="margin-bottom:16px;">
      <div class="card"><h3 class="card-title" style="margin-bottom:8px;">Training vs Validation Accuracy</h3><img class="chart-img" src="/api/artifacts/charts/${prefix}_accuracy.png" alt="Accuracy curve" /></div>
      <div class="card"><h3 class="card-title" style="margin-bottom:8px;">Training vs Validation Loss</h3><img class="chart-img" src="/api/artifacts/charts/${prefix}_loss.png" alt="Loss curve" /></div>
    </div>

    <div class="grid grid-2" style="margin-bottom:16px;">
      <div class="card"><h3 class="card-title" style="margin-bottom:8px;">ROC Curve (Both Models)</h3><img class="chart-img" src="/api/artifacts/charts/roc_curve_comparison.png" alt="ROC curve comparison" /></div>
      <div class="card"><h3 class="card-title" style="margin-bottom:8px;">Precision-Recall Curve (Both Models)</h3><img class="chart-img" src="/api/artifacts/charts/pr_curve_comparison.png" alt="PR curve comparison" /></div>
    </div>

    <div class="card">
      <h3 class="card-title" style="margin-bottom:8px;">Real Held-Out Test Prediction Examples (Correct vs Misclassified)</h3>
      <img class="chart-img" src="/api/artifacts/charts/${prefix}_prediction_examples.png" alt="Prediction examples grid" />
    </div>
  `;
}

export function bindEvaluationEvents(ctx) {
  document.querySelectorAll("[data-eval-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeEvalModel = btn.dataset.evalTab;
      ctx.renderCurrent();
    });
  });
}

// ---------- 4. MODEL COMPARISON ----------
export function renderComparisonPage() {
  const comp = state.comparison;
  if (!comp) return `<div class="card"><div class="spinner"></div> Loading comparison data...</div>`;

  return `
    <div class="card" style="margin-bottom:16px;border-left:4px solid var(--teal);">
      <div class="badge badge-teal" style="margin-bottom:6px;">Final Selection: ${esc(comp.selected_model_name)}</div>
      <p style="margin:0;color:var(--ink-2);font-size:0.9rem;">${esc(comp.selection_rationale)}</p>
    </div>

    <div class="card" style="margin-bottom:16px;">
      <h2 class="card-title" style="margin-bottom:10px;">Side-by-Side Metrics Table (Same 624 Held-Out Test Images)</h2>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Model</th><th>Threshold</th><th>Accuracy</th><th>Precision</th><th>Sensitivity</th><th>Specificity</th><th>F1-Score</th><th>ROC-AUC</th><th>PR-AUC</th><th>Size</th><th>Latency</th></tr></thead>
          <tbody>
            ${comp.models.map((m) => `
              <tr>
                <td><strong>${esc(m.display_name)}</strong> ${m.model_key === comp.selected_model_key ? '<span class="badge badge-teal">Selected</span>' : ""}</td>
                <td class="mono">${m.selected_threshold}</td>
                <td class="mono">${fmtPct(m.test_metrics.accuracy)}</td>
                <td class="mono">${fmtPct(m.test_metrics.precision)}</td>
                <td class="mono">${fmtPct(m.test_metrics.recall_sensitivity)}</td>
                <td class="mono">${fmtPct(m.test_metrics.specificity)}</td>
                <td class="mono"><strong>${fmtNum(m.test_metrics.f1_score, 4)}</strong></td>
                <td class="mono"><strong>${fmtNum(m.test_metrics.roc_auc, 4)}</strong></td>
                <td class="mono">${fmtNum(m.test_metrics.pr_auc, 4)}</td>
                <td class="mono">${m.model_size_mb} MB</td>
                <td class="mono">${m.avg_inference_ms_cpu} ms</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
      <div class="alert alert-info" style="margin-top:12px;font-size:0.83rem;">
        <div><strong>Distribution &amp; Threshold Shift Note:</strong> ${esc(comp.threshold_shift_note)}</div>
      </div>
    </div>

    <div class="grid grid-2">
      <div class="card"><h3 class="card-title" style="margin-bottom:8px;">Visual Metric Comparison</h3><img class="chart-img" src="/api/artifacts/charts/model_comparison_bars.png" alt="Model comparison bars" /></div>
      <div class="card"><h3 class="card-title" style="margin-bottom:8px;">ROC Curves Compared</h3><img class="chart-img" src="/api/artifacts/charts/roc_curve_comparison.png" alt="ROC curve comparison" /></div>
    </div>
  `;
}

// ---------- 5. EXPLAINABILITY (GRAD-CAM) ----------
export function renderExplainabilityPage() {
  const samples = state.samples || [];
  return `
    <div class="alert alert-warn" style="margin-bottom:16px;">
      ${icons.alert}
      <div><strong>Explainability Safety Limitation:</strong> Grad-CAM heatmaps visualize which pixels most influenced the model's numerical score. Highlighted regions are <strong>NOT proof of disease</strong>, can occasionally emphasize edges or radiographic markers (e.g., an "R" orientation stamp), and must never replace a radiologist's clinical interpretation.</div>
    </div>

    <div class="card" style="margin-bottom:16px;">
      <div class="card-header">
        <div>
          <h2 class="card-title">Generate Live Grad-CAM Heatmap</h2>
          <div class="card-sub">Runs real TensorFlow GradientTape backpropagation through the saved model on demand</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <select id="gc-sample-sel" class="form-select" style="width:auto;">
            ${samples.map((s) => `<option value="${esc(s.id)}">${esc(s.filename)} (${esc(s.true_label)})</option>`).join("")}
          </select>
          <select id="gc-model-sel" class="form-select" style="width:auto;">
            <option value="mobilenetv2_224">MobileNetV2 (7×7 out_relu)</option>
            <option value="custom_cnn_256">Custom CNN (16×16 conv4)</option>
          </select>
          <button class="btn btn-primary btn-sm" id="btn-run-gc">${icons.eye} Compute Grad-CAM</button>
        </div>
      </div>
      <div id="gc-live-output">
        <div class="muted" style="font-size:0.86rem;">Select a sample and model above, then click <strong>Compute Grad-CAM</strong> to generate a live attention overlay.</div>
      </div>
    </div>

    <div class="grid grid-2">
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Precomputed Sample — PNEUMONIA Label (MobileNetV2)</h3>
        <img class="chart-img" src="/api/artifacts/gradcam/sample_gradcam_pneumonia.png" alt="Grad-CAM pneumonia example" />
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Precomputed Sample — NORMAL Label (MobileNetV2)</h3>
        <img class="chart-img" src="/api/artifacts/gradcam/sample_gradcam_normal.png" alt="Grad-CAM normal example" />
      </div>
    </div>
  `;
}

export function bindExplainabilityEvents() {
  document.getElementById("btn-run-gc")?.addEventListener("click", async () => {
    const out = document.getElementById("gc-live-output");
    const btn = document.getElementById("btn-run-gc");
    btn.disabled = true;
    out.innerHTML = `<div style="padding:18px;"><span class="spinner"></span> Computing real Grad-CAM gradients...</div>`;
    try {
      const sample_id = document.getElementById("gc-sample-sel").value;
      const model_key = document.getElementById("gc-model-sel").value;
      const res = await api.predictSample({ sample_id, model_key, include_gradcam: true, include_preprocessing: false });
      const gc = res.gradcam;
      out.innerHTML = `
        <div style="margin-bottom:10px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:0.86rem;">
          <span class="badge ${res.predicted_class === "PNEUMONIA" ? "badge-danger" : "badge-teal"}">Pred: ${esc(res.predicted_class)}</span>
          <span class="mono">p(PNEUMONIA) = ${fmtNum(res.pneumonia_probability, 4)}</span>
          <span class="muted">· Model: ${esc(res.model_name)} · Map: ${gc.heatmap_resolution.join("×")} · ${res.processing_time_ms} ms</span>
        </div>
        <div class="grid grid-3">
          <div class="xray-viewport"><div class="xray-viewport-bar"><span>1. INPUT</span></div><div class="xray-frame"><img src="${gc.original_png}" alt="Original" /></div></div>
          <div class="xray-viewport"><div class="xray-viewport-bar"><span>2. HEATMAP</span></div><div class="xray-frame"><img src="${gc.heatmap_png}" alt="Heatmap" /></div></div>
          <div class="xray-viewport"><div class="xray-viewport-bar"><span>3. OVERLAY</span></div><div class="xray-frame"><img src="${gc.overlay_png}" alt="Overlay" /></div></div>
        </div>
      `;
    } catch (e) {
      out.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
      showToast(e.message, "error");
    } finally {
      btn.disabled = false;
    }
  });
}
