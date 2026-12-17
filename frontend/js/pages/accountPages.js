import { icons } from "../icons.js";
import { api } from "../api.js";
import { DEVELOPER_CREDIT, esc, fmtNum, showToast, state } from "../state.js";

// ---------- 1. REPORTS ----------
export function renderReportsPage(reports = []) {
  return `
    <div class="card" style="margin-bottom:16px;">
      <div class="card-header">
        <div>
          <h2 class="card-title">Generate Demonstration Report</h2>
          <div class="card-sub">Packages active model metrics, comparison summary, and your anonymized session predictions</div>
        </div>
      </div>
      <form id="gen-report-form" style="display:flex;gap:10px;flex-wrap:wrap;align-items:end;">
        <div class="form-group" style="flex:1;min-width:240px;margin-bottom:0;">
          <label class="form-label" for="rep-title">Report Title</label>
          <input id="rep-title" class="form-input" value="Chest X-Ray AI Demonstration Report" required />
        </div>
        <button type="submit" class="btn btn-primary">${icons.file} Generate &amp; Save Report</button>
      </form>
    </div>

    <div class="card">
      <div class="card-header">
        <h2 class="card-title">Saved Reports (${reports.length})</h2>
      </div>
      ${reports.length ? `
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>ID</th><th>Title</th><th>Model</th><th>Created (UTC)</th><th>Download</th></tr></thead>
            <tbody>
              ${reports.map((r) => `
                <tr>
                  <td class="mono">#${r.id}</td>
                  <td><strong>${esc(r.title)}</strong></td>
                  <td class="mono">${esc(r.model_key)}</td>
                  <td class="mono" style="font-size:0.8rem;">${esc(r.created_at)}</td>
                  <td style="display:flex;gap:6px;">
                    <a class="btn btn-sm btn-secondary" href="/api/reports/${r.id}/download?format=html" target="_blank">${icons.download} HTML</a>
                    <a class="btn btn-sm btn-secondary" href="/api/reports/${r.id}/download?format=json" target="_blank">JSON</a>
                  </td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      ` : `
        <div class="empty-state">
          ${icons.file}
          <p>No reports generated yet. Click <strong>Generate &amp; Save Report</strong> above to create a downloadable HTML/JSON summary.</p>
        </div>
      `}
    </div>
  `;
}

export function bindReportsEvents(ctx) {
  document.getElementById("gen-report-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const title = document.getElementById("rep-title").value.trim() || "Demonstration Report";
      await api.generateReport({ title, report_type: "session_summary" });
      showToast("Report generated and saved!");
      ctx.renderCurrent();
    } catch (err) {
      showToast(err.message, "error");
    }
  });
}

// ---------- 2. PREDICTION HISTORY ----------
export function renderHistoryPage(histData) {
  const items = histData?.items || [];
  const counts = histData?.counts || { total: 0, normal: 0, pneumonia: 0 };

  return `
    <div class="grid grid-3" style="margin-bottom:16px;">
      <div class="kpi-card"><div class="kpi-label">Total Logged</div><div class="kpi-value text-teal">${counts.total}</div><div class="kpi-foot">Current session / account</div></div>
      <div class="kpi-card"><div class="kpi-label">NORMAL Predictions</div><div class="kpi-value text-teal">${counts.normal}</div><div class="kpi-foot">Model category 0</div></div>
      <div class="kpi-card"><div class="kpi-label">PNEUMONIA Predictions</div><div class="kpi-value text-danger">${counts.pneumonia}</div><div class="kpi-foot">Model category 1</div></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Prediction History (Metadata Only)</h2>
          <div class="card-sub">Privacy-first: zero raw uploaded pixel data stored in the database</div>
        </div>
        ${items.length ? `<button class="btn btn-sm btn-danger" id="btn-clear-hist">${icons.trash} Clear All</button>` : ""}
      </div>
      ${items.length ? `
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Time (UTC)</th><th>Image</th><th>Source</th><th>Model</th><th>Result</th><th>p(PNEUM)</th><th>Thr</th><th>Latency</th><th>Action</th></tr></thead>
            <tbody>
              ${items.map((r) => `
                <tr>
                  <td class="mono" style="font-size:0.77rem;">${esc(r.created_at)}</td>
                  <td>${esc(r.image_label)}</td>
                  <td><span class="badge badge-slate">${esc(r.source_type)}</span></td>
                  <td style="font-size:0.8rem;">${esc(r.model_name)}</td>
                  <td><span class="badge ${r.predicted_class === "PNEUMONIA" ? "badge-danger" : "badge-teal"}">${esc(r.predicted_class)}</span></td>
                  <td class="mono">${fmtNum(r.pneumonia_probability, 4)}</td>
                  <td class="mono">${fmtNum(r.threshold_used, 3)}</td>
                  <td class="mono">${Number(r.processing_time_ms).toFixed(1)} ms</td>
                  <td><button class="btn btn-sm btn-ghost" data-del-id="${r.id}" title="Delete entry">${icons.trash}</button></td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      ` : `
        <div class="empty-state">
          ${icons.history}
          <p>No predictions logged yet.</p>
          <button class="btn btn-primary btn-sm" data-nav="/upload">Run Your First Prediction</button>
        </div>
      `}
    </div>
  `;
}

export function bindHistoryEvents(ctx) {
  document.getElementById("btn-clear-hist")?.addEventListener("click", async () => {
    try {
      await api.clearHistory();
      showToast("Session history cleared.");
      await ctx.refreshDashboard();
      ctx.renderCurrent();
    } catch (e) { showToast(e.message, "error"); }
  });
  document.querySelectorAll("[data-del-id]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await api.deleteHistoryItem(btn.dataset.delId);
        showToast("Entry removed.");
        await ctx.refreshDashboard();
        ctx.renderCurrent();
      } catch (e) { showToast(e.message, "error"); }
    });
  });
}

// ---------- 3. USER PROFILE ----------
export function renderProfilePage() {
  const s = state.session;
  const isGuest = !s || s.is_guest;
  const u = s?.user;
  const vb = state.verificationBanner;

  return `
    ${vb && !u?.email_verified ? `
      <div class="alert alert-warn" style="margin-bottom:16px;">
        <div>
          <strong>Local Demo Email Verification Fallback:</strong> ${esc(vb.message)}
          <div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <code style="background:#fff;padding:4px 8px;border-radius:4px;border:1px solid var(--amber-border);">${esc(vb.demo_verification_token)}</code>
            <button class="btn btn-sm btn-primary" id="btn-verify-demo" data-token="${esc(vb.demo_verification_token)}">Verify Now (Demo Mode)</button>
          </div>
        </div>
      </div>
    ` : ""}

    <div class="grid grid-2">
      <div class="card">
        <div style="display:flex;align-items:center;gap:14px;margin-bottom:16px;">
          <div class="user-avatar" style="width:52px;height:52px;font-size:1.15rem;">${esc((s?.display_name || "MT").split(" ").map((x) => x[0]).join("").slice(0, 2))}</div>
          <div>
            <h2 class="h3" style="margin:0;">${esc(s?.display_name || "Mohammad Tashfeen")}</h2>
            <div class="muted" style="font-size:0.84rem;">${isGuest ? "Guest Demonstration Session" : esc(u?.email || "")}</div>
            <div style="margin-top:4px;">
              ${isGuest
                ? '<span class="badge badge-sky">Guest Access</span>'
                : (u?.email_verified ? '<span class="badge badge-teal">Verified (Local Demo)</span>' : '<span class="badge badge-amber">Unverified</span>')}
            </div>
          </div>
        </div>
        ${isGuest ? `
          <div class="alert alert-info">
            <div>You are exploring in <strong>Guest Mode</strong> as <strong>Mohammad Tashfeen</strong>. Private account editing is disabled for guest sessions. <a href="/signup" data-nav="/signup">Create a local account</a> to customize profile details.</div>
          </div>
        ` : `
          <form id="profile-form">
            <div class="form-group"><label class="form-label">Full Name</label><input id="pf-name" class="form-input" value="${esc(u?.full_name || "")}" required /></div>
            <div class="form-group"><label class="form-label">Role</label><input id="pf-role" class="form-input" value="${esc(u?.role || "")}" /></div>
            <div class="form-group"><label class="form-label">Organization</label><input id="pf-org" class="form-input" value="${esc(u?.organization || "")}" /></div>
            <button type="submit" class="btn btn-primary">Save Profile</button>
          </form>
        `}
      </div>

      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Authentication Provider Status</h2>
        <table class="data-table">
          <tbody>
            <tr><td>Email / Password Auth</td><td><span class="badge badge-teal">Active (SQLite + Werkzeug Hash)</span></td></tr>
            <tr><td>Continue as Guest</td><td><span class="badge badge-teal">Active (Mohammad Tashfeen)</span></td></tr>
            <tr><td>Google OAuth 2.0</td><td><span class="badge badge-amber">Unconfigured (Requires .env keys)</span></td></tr>
            <tr><td>SMTP Email Delivery</td><td><span class="badge badge-amber">Unconfigured (Local Demo Fallback)</span></td></tr>
          </tbody>
        </table>
      </div>
    </div>
  `;
}

export function bindProfileEvents(ctx) {
  document.getElementById("btn-verify-demo")?.addEventListener("click", async (e) => {
    const token = e.currentTarget.dataset.token;
    try {
      await api.verifyEmail(token);
      state.verificationBanner = null;
      await ctx.refreshAuth();
      showToast("Email marked as verified (local demo mode).");
      ctx.renderCurrent();
    } catch (err) { showToast(err.message, "error"); }
  });

  document.getElementById("profile-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api.updateProfile({
        full_name: document.getElementById("pf-name").value.trim(),
        role: document.getElementById("pf-role").value.trim(),
        organization: document.getElementById("pf-org").value.trim(),
      });
      await ctx.refreshAuth();
      showToast("Profile updated.");
      ctx.renderCurrent();
    } catch (err) { showToast(err.message, "error"); }
  });
}

// ---------- 4. ACCOUNT SETTINGS ----------
export function renderSettingsPage() {
  const st = state.settings;
  return `
    <div class="grid grid-2">
      <div class="card">
        <h2 class="card-title" style="margin-bottom:12px;">Inference &amp; Viewer Preferences</h2>
        <form id="settings-form">
          <div class="form-group">
            <label class="form-label" for="set-model">Default Model for Upload &amp; Demo</label>
            <select id="set-model" class="form-select">
              <option value="mobilenetv2_224" ${st.default_model_key === "mobilenetv2_224" ? "selected" : ""}>MobileNetV2 (Transfer Learning)</option>
              <option value="custom_cnn_256" ${st.default_model_key === "custom_cnn_256" ? "selected" : ""}>Custom Grayscale CNN (256×256)</option>
            </select>
          </div>
          <div style="display:grid;gap:10px;margin:14px 0 18px;">
            <label class="toggle-switch"><input type="checkbox" id="set-gc" ${st.show_gradcam ? "checked" : ""} /> Auto-generate Grad-CAM attention heatmap</label>
            <label class="toggle-switch"><input type="checkbox" id="set-pp" ${st.include_preprocessing ? "checked" : ""} /> Compute preprocessing stage previews</label>
            <label class="toggle-switch"><input type="checkbox" id="set-hc" ${st.high_contrast_viewer ? "checked" : ""} /> Enable high-contrast radiograph viewport by default</label>
          </div>
          <button type="submit" class="btn btn-primary">Save Preferences</button>
        </form>
      </div>

      <div class="card">
        <h2 class="card-title" style="margin-bottom:10px;">Privacy &amp; Data Retention Policy</h2>
        <ul style="margin:0;padding-left:18px;color:var(--ink-2);display:grid;gap:7px;font-size:0.87rem;">
          <li>Uploaded radiograph files are validated and decoded purely in memory — <strong>never persisted to disk or database</strong>.</li>
          <li>Only anonymized prediction metadata (timestamp, model version, numerical score, dimensions) is logged for session history.</li>
          <li>Built solely on de-identified public research data (Kermany et al., 2018, CC BY 4.0).</li>
          <li>Sessions use <code>HttpOnly</code>, <code>SameSite=Lax</code> cookies; local passwords are salted &amp; hashed with Werkzeug.</li>
        </ul>
      </div>
    </div>
  `;
}

export function bindSettingsEvents(ctx) {
  document.getElementById("settings-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const payload = {
        default_model_key: document.getElementById("set-model").value,
        show_gradcam: document.getElementById("set-gc").checked,
        include_preprocessing: document.getElementById("set-pp").checked,
        high_contrast_viewer: document.getElementById("set-hc").checked,
      };
      const res = await api.updateSettings(payload);
      state.settings = res.settings;
      showToast("Settings saved!");
    } catch (err) {
      showToast(err.message, "error");
    }
  });
}

// ---------- 5. HELP & DOCUMENTATION ----------
export function renderHelpPage() {
  return `
    <div class="card" style="margin-bottom:16px;">
      <h2 class="card-title" style="margin-bottom:8px;">Getting Started (Beginner-Friendly Guide)</h2>
      <ol style="margin:0;padding-left:20px;color:var(--ink-2);display:grid;gap:6px;font-size:0.9rem;">
        <li>Click <strong>Continue as Guest</strong> (enters as <strong>Mohammad Tashfeen</strong>) — zero login setup required.</li>
        <li>Open <strong>Upload &amp; Sample Library</strong> and click any public pediatric chest X-ray (or drag-and-drop your own JPG/PNG scan).</li>
        <li>Choose <strong>MobileNetV2 (Transfer Learning)</strong> or <strong>Custom Grayscale CNN (256×256)</strong> and click <strong>Run AI Analysis</strong>.</li>
        <li>Review the predicted dataset category, probability bars, validation-tuned decision threshold, and Grad-CAM overlay.</li>
        <li>Inspect full leakage checks on <strong>Dataset Info</strong>, compare models on <strong>Model Comparison</strong>, and download reports on <strong>Reports</strong>.</li>
      </ol>
    </div>

    <div class="card" style="margin-bottom:16px;">
      <h2 class="card-title" style="margin-bottom:8px;">Flask REST API Reference</h2>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Endpoint</th><th>Method</th><th>Purpose</th></tr></thead>
          <tbody>
            <tr><td class="mono">/health (or /api/health)</td><td><span class="badge badge-teal">GET</span></td><td>Service &amp; model availability health check</td></tr>
            <tr><td class="mono">/model-info?model_key=...</td><td><span class="badge badge-teal">GET</span></td><td>Architecture, input tensor shape, preprocessing method, threshold, params</td></tr>
            <tr><td class="mono">/metrics?model_key=...</td><td><span class="badge badge-teal">GET</span></td><td>Complete training history, validation &amp; held-out test metrics</td></tr>
            <tr><td class="mono">/predict (or /api/predict)</td><td><span class="badge badge-sky">POST</span></td><td>Accepts multipart <code>image</code> upload or JSON <code>{"sample_id": "..."}</code></td></tr>
            <tr><td class="mono">/api/comparison</td><td><span class="badge badge-teal">GET</span></td><td>Model comparison ledger &amp; selection rationale</td></tr>
            <tr><td class="mono">/api/dataset-info</td><td><span class="badge badge-teal">GET</span></td><td>Full dataset integrity &amp; patient-level leakage audit</td></tr>
            <tr><td class="mono">/api/samples</td><td><span class="badge badge-teal">GET</span></td><td>List 20 anonymized public chest X-ray demo samples</td></tr>
          </tbody>
        </table>
      </div>
      <pre class="code-block">curl -X POST http://localhost:5000/predict -F "image=@data/sample/PNEUMONIA/SAMPLE_PNEUMONIA_01.jpg" -F "model_key=mobilenetv2_224"</pre>
    </div>

    <div class="card">
      <h2 class="card-title" style="margin-bottom:6px;">Attribution &amp; Developer Info</h2>
      <p style="margin:0;color:var(--ink-2);font-size:0.89rem;">
        <strong>${esc(DEVELOPER_CREDIT)}</strong><br/>
        Dataset: Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), <em>Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification</em>, Mendeley Data V2 (<span class="mono">doi:10.17632/rscbjbr9sj.2</span>), License: <strong>CC BY 4.0</strong>.
      </p>
    </div>
  `;
}
