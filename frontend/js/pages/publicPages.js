import { icons } from "../icons.js";
import { api } from "../api.js";
import { DEVELOPER_CREDIT, MEDICAL_DISCLAIMER, esc, fmtNum, fmtPct, showToast, state } from "../state.js";

export function renderPublicNavbar(navigate) {
  return `
    <header class="pub-nav">
      <div class="pub-nav-inner">
        <a href="/" class="brand-credit" data-nav="/">
          <span class="brand-mark">${icons.pulse}</span>
          <span>${esc(DEVELOPER_CREDIT)}</span>
        </a>
        <nav class="pub-nav-links">
          <a href="#overview">Overview</a>
          <a href="#workflow">Workflow</a>
          <a href="#evaluation">Evaluation</a>
          <a href="/help" data-nav="/help">Docs</a>
        </nav>
        <div class="pub-nav-actions">
          <button class="btn btn-ghost btn-sm" data-nav="/login">Sign In</button>
          <button class="btn btn-secondary btn-sm" data-nav="/signup">Sign Up</button>
          <button class="btn btn-primary btn-sm" id="nav-guest-btn">Continue as Guest</button>
        </div>
      </div>
    </header>
  `;
}

export function renderFooter(navigate) {
  return `
    <footer class="site-footer">
      <div class="site-footer-inner">
        <div>
          <span class="footer-credit">${esc(DEVELOPER_CREDIT)}</span>
          <span class="muted"> · AI-Powered Medical Image Analysis · Educational Research Portfolio Demonstration</span>
        </div>
        <div class="muted">
          Dataset: Kermany et al. (2018), CC BY 4.0 · Not a medical diagnostic device ·
          <a href="/help" data-nav="/help">Safety &amp; API Docs</a>
        </div>
      </div>
    </footer>
  `;
}

export function disclaimerBlock() {
  return `
    <div class="disclaimer-banner" role="note">
      ${icons.alert}
      <div><strong>Medical Safety Notice:</strong> ${esc(MEDICAL_DISCLAIMER)}</div>
    </div>
  `;
}

export function renderHomePage(ctx) {
  const dash = state.dashboard;
  const mb = dash?.active_model?.test_metrics;
  const totalImgs = dash?.dataset_overview?.total_images ?? 5856;
  const aucTxt = mb ? fmtNum(mb.roc_auc, 4) : "0.9599";
  const sensTxt = mb ? fmtPct(mb.recall_sensitivity, 1) : "99.7%";
  const latTxt = dash?.active_model?.avg_inference_ms_cpu ? `${Math.round(dash.active_model.avg_inference_ms_cpu)} ms` : "90 ms";

  const workflow = [
    ["01", "Public Dataset", "Kermany et al. (2018) AP Chest X-Rays (CC BY 4.0)"],
    ["02", "Integrity Audit", "SHA-256, pHash & patient-ID leakage removal"],
    ["03", "Preprocessing", "OpenCV grayscale, 256×256 resize & normalization"],
    ["04", "Augmentation", "Training-only rotation, zoom & shift (no H-flip)"],
    ["05", "Model Training", "Custom CNN & MobileNetV2 transfer learning"],
    ["06", "Evaluation", "ROC-AUC, PR-AUC, F1, sensitivity & specificity"],
    ["07", "Explainability", "Grad-CAM attention heatmaps & limitations"],
    ["08", "Flask API & UI", "Real-time /predict endpoint & web workspace"],
  ];

  const useCases = [
    { icon: icons.scan, title: "Chest Radiograph Research", desc: "Educational Normal vs Pneumonia binary classification using labeled public pediatric AP chest X-rays." },
    { icon: icons.layers, title: "Multi-Modality Concepts", desc: "Project scope references X-rays, brain MRI, and CT workflows — scoped honestly to chest X-ray classification here." },
    { icon: icons.eye, title: "Explainable Vision AI", desc: "Grad-CAM highlights image regions influencing the numerical score while clearly warning against clinical over-interpretation." },
    { icon: icons.shield, title: "Privacy-First Deployment", desc: "In-memory image processing with immediate discard; zero real hospital systems or sensitive patient records required." },
  ];

  const stack = [
    ["Deep Learning", "TensorFlow 2.22, Keras 3.16, Custom CNN, MobileNetV2 (ImageNet)"],
    ["Image Processing", "OpenCV 4.11, NumPy 2.3, Pillow 13, imagehash (pHash)"],
    ["Evaluation & Viz", "scikit-learn 1.6, Matplotlib 3.11, Grad-CAM, ROC/PR curves"],
    ["Backend & API", "Flask 3.1 REST API, SQLite, Werkzeug password hashing, CORS"],
    ["Frontend UI", "Responsive Modular ES6 SPA, PACS-style dark viewport, Canvas charts"],
    ["QA & Docs", "pytest automated tests, Playwright live captures, python-pptx deck"],
  ];

  return `
    ${renderPublicNavbar(ctx.navigate)}
    <main>
      <section class="hero">
        <div class="hero-inner">
          <div>
            <div class="hero-eyebrow">${icons.pulse} <span>${esc(DEVELOPER_CREDIT)}</span></div>
            <h1 class="h1">AI-Powered Medical<br/>Image Analysis</h1>
            <p class="hero-desc">
              An end-to-end computer vision and deep-learning demonstration analyzing public chest X-ray
              radiographs (<strong>Normal vs Pneumonia</strong>) with strict patient-level leakage auditing,
              genuine TensorFlow/Keras models, Grad-CAM visualization, a Flask REST API, and an interactive
              virtual simulation workspace.
            </p>
            <div class="hero-cta">
              <button class="btn btn-primary btn-lg" id="hero-guest-btn">
                ${icons.scan} Continue as Guest
              </button>
              <button class="btn btn-secondary btn-lg" data-nav="/login">Sign In</button>
              <button class="btn btn-ghost btn-lg" data-nav="/evaluation">View Real Metrics</button>
            </div>
            <div class="hero-stats">
              <div class="hero-stat"><div class="num">${totalImgs.toLocaleString()}</div><div class="lbl">Audited Radiographs</div></div>
              <div class="hero-stat"><div class="num">${aucTxt}</div><div class="lbl">Held-Out Test ROC-AUC</div></div>
              <div class="hero-stat"><div class="num">${sensTxt}</div><div class="lbl">Test Sensitivity</div></div>
              <div class="hero-stat"><div class="num">${latTxt}</div><div class="lbl">CPU Inference Latency</div></div>
            </div>
          </div>
          <div class="hero-visual">
            <div class="hero-visual-header">
              <span>VIRTUAL RADIOLOGY DEMO · PUBLIC CC BY 4.0 SAMPLES</span>
              <span class="badge badge-teal" style="background:rgba(20,184,166,0.18);color:#5eead4;border-color:rgba(94,234,212,0.3);">MobileNetV2 v1.0</span>
            </div>
            <div class="hero-visual-pair">
              <div class="hero-scan">
                <img src="/api/samples/normal_01/image" alt="Sample public normal pediatric chest X-ray" />
                <div class="hero-scan-cap"><span>NORMAL_01</span><span style="color:#5eead4;font-weight:700;">NORMAL</span></div>
              </div>
              <div class="hero-scan">
                <img src="/api/samples/pneumonia_01/image" alt="Sample public pneumonia pediatric chest X-ray" />
                <div class="hero-scan-cap"><span>PNEUM_01</span><span style="color:#fca5a5;font-weight:700;">PNEUMONIA</span></div>
              </div>
            </div>
            <div style="margin-top:12px;font-size:0.75rem;color:#94a3b8;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
              <span>Zero patient PHI · Held-out test split</span>
              <span>Educational demonstration only</span>
            </div>
          </div>
        </div>
      </section>

      <div class="section" style="padding-bottom:0;padding-top:24px;">
        ${disclaimerBlock()}
      </div>

      <section class="section" id="overview">
        <div class="grid grid-2" style="gap:24px;">
          <div class="card">
            <div class="section-kicker">Problem Statement</div>
            <h2 class="h2">Why Medical Imaging Needs Careful AI Research</h2>
            <p class="muted" style="margin:0;">
              Medical imaging workflows generate large volumes of radiographs requiring expert interpretation.
              Manual review is time-consuming and subject to visual fatigue and inter-observer variability.
              This educational project demonstrates how convolutional neural networks and transfer learning
              can learn visual patterns from labeled public research datasets—while explicitly evaluating
              false positives, false negatives, distribution shift, and clinical safety limits.
            </p>
          </div>
          <div class="card">
            <div class="section-kicker">Project Objectives</div>
            <h2 class="h2">Engineering Goals &amp; Scope</h2>
            <ul style="margin:0;padding-left:18px;color:var(--ink-2);display:grid;gap:6px;">
              <li>Audit and validate a legitimate public chest X-ray dataset (patient-ID &amp; duplicate checks).</li>
              <li>Build a reproducible OpenCV/NumPy preprocessing and conservative augmentation pipeline.</li>
              <li>Train and compare a <strong>Custom Grayscale CNN</strong> against <strong>MobileNetV2</strong> transfer learning.</li>
              <li>Report clinically relevant metrics: accuracy, precision, sensitivity, specificity, F1, ROC-AUC, PR-AUC.</li>
              <li>Deploy real inference + Grad-CAM through a validated Flask REST API and interactive website.</li>
            </ul>
          </div>
        </div>
      </section>

      <section class="section-alt">
        <div class="section" id="workflow">
          <div class="section-head">
            <div class="section-kicker">End-to-End Architecture</div>
            <h2 class="h2">Complete AI Implementation Workflow</h2>
            <p class="muted" style="margin:0;">Every stage below runs as genuine working Python code backed by real model files and real metrics.</p>
          </div>
          <div class="workflow-strip">
            ${workflow.map(([n, t, d]) => `
              <div class="wf-step">
                <div class="num">STAGE ${n}</div>
                <div class="ttl">${esc(t)}</div>
                <div class="muted" style="font-size:0.79rem;">${esc(d)}</div>
              </div>
            `).join("")}
          </div>
        </div>
      </section>

      <section class="section">
        <div class="section-head">
          <div class="section-kicker">Capabilities</div>
          <h2 class="h2">Medical Imaging Use Cases &amp; Safety Principles</h2>
        </div>
        <div class="grid grid-4">
          ${useCases.map((u) => `
            <div class="card">
              <div style="width:36px;height:36px;border-radius:8px;background:var(--sky-soft);color:var(--sky);display:flex;align-items:center;justify-content:center;margin-bottom:10px;">
                ${u.icon}
              </div>
              <h3 class="h3">${esc(u.title)}</h3>
              <p class="muted" style="margin:0;font-size:0.85rem;">${esc(u.desc)}</p>
            </div>
          `).join("")}
        </div>
      </section>

      <section class="section-alt">
        <div class="section" id="evaluation">
          <div class="grid grid-2" style="align-items:center;gap:28px;">
            <div>
              <div class="section-kicker">Verified Evaluation Preview</div>
              <h2 class="h2">Real Held-Out Test Performance (n = 624)</h2>
              <p class="muted">
                Both models were evaluated on the strictly held-out official test split after removing
                intra-train duplicates and scoped patient-ID overlaps. Thresholds were tuned on the
                patient-grouped validation split only—never on test data.
              </p>
              <div class="grid grid-2" style="margin:14px 0;">
                <div class="kpi-card"><div class="kpi-label">MobileNetV2 ROC-AUC</div><div class="kpi-value text-teal">0.9599</div><div class="kpi-foot">vs 0.9458 Custom CNN</div></div>
                <div class="kpi-card"><div class="kpi-label">MobileNetV2 F1-Score</div><div class="kpi-value text-sky">0.8811</div><div class="kpi-foot">Sensitivity 99.7% · FN = 1</div></div>
              </div>
              <div style="display:flex;gap:10px;flex-wrap:wrap;">
                <button class="btn btn-primary" data-nav="/comparison">Compare Both Models</button>
                <button class="btn btn-secondary" data-nav="/dataset">Inspect Leakage Audit</button>
              </div>
            </div>
            <div>
              <img class="chart-img" src="/api/artifacts/charts/model_comparison_bars.png" alt="Real model comparison chart on 624 held-out chest X-rays" />
            </div>
          </div>
        </div>
      </section>

      <section class="section">
        <div class="section-head">
          <div class="section-kicker">Technology Stack</div>
          <h2 class="h2">Tools &amp; Libraries Preserved from Project Specification</h2>
        </div>
        <div class="grid grid-3">
          ${stack.map(([k, v]) => `
            <div class="card" style="padding:16px;">
              <div class="badge badge-teal" style="margin-bottom:8px;">${esc(k)}</div>
              <div style="font-size:0.88rem;color:var(--ink-2);font-weight:550;">${esc(v)}</div>
            </div>
          `).join("")}
        </div>
        <div class="card" style="margin-top:24px;background:linear-gradient(135deg,#0b1220 0%,#0f3542 100%);color:#fff;border:none;display:flex;align-items:center;justify-content:space-between;gap:20px;flex-wrap:wrap;">
          <div>
            <h2 class="h2" style="color:#fff;margin-bottom:4px;">Launch the Interactive Virtual Simulation</h2>
            <p style="margin:0;color:#cbd5e1;">No registration or hospital credentials required. Enter immediately as <strong>Mohammad Tashfeen</strong> (Guest Mode).</p>
          </div>
          <div style="display:flex;gap:10px;flex-wrap:wrap;">
            <button class="btn btn-lg" style="background:#14b8a6;color:#052e2b;font-weight:800;" id="cta-guest-btn">Continue as Guest</button>
            <button class="btn btn-lg btn-secondary" style="background:transparent;color:#fff;border-color:rgba(255,255,255,0.35);" data-nav="/signup">Create Account</button>
          </div>
        </div>
      </section>
    </main>
    ${renderFooter(ctx.navigate)}
  `;
}

export function bindHomeEvents(ctx) {
  ["nav-guest-btn", "hero-guest-btn", "cta-guest-btn"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("click", () => ctx.enterGuest());
  });
}

export function renderLoginPage(ctx) {
  return `
    ${renderPublicNavbar(ctx.navigate)}
    <div class="auth-wrap">
      <div class="auth-card">
        <div style="text-align:center;margin-bottom:18px;">
          <div class="brand-mark" style="margin:0 auto 10px;width:42px;height:42px;">${icons.pulse}</div>
          <h1 class="h2" style="margin:0;">Sign In</h1>
          <p class="muted" style="margin:4px 0 0;font-size:0.86rem;">Access the Medical Image Analysis Workspace</p>
        </div>
        <div id="auth-msg"></div>
        <form id="login-form">
          <div class="form-group">
            <label class="form-label" for="login-email">Email Address</label>
            <input id="login-email" type="email" class="form-input" placeholder="you@example.com" required />
          </div>
          <div class="form-group">
            <label class="form-label" for="login-password">Password</label>
            <input id="login-password" type="password" class="form-input" placeholder="Enter your password" required />
          </div>
          <button type="submit" class="btn btn-primary btn-block btn-lg" id="login-submit">Sign In</button>
        </form>
        <div class="divider-text">OR</div>
        <button class="btn btn-sky btn-block" id="login-guest-btn">${icons.scan} Continue as Guest (Mohammad Tashfeen)</button>
        <button class="btn btn-secondary btn-block" id="google-btn" style="margin-top:10px;">
          Google Sign-In (Check Configuration Status)
        </button>
        <div id="google-status-box" style="margin-top:10px;"></div>
        <p style="text-align:center;margin:16px 0 0;font-size:0.85rem;" class="muted">
          Don't have an account? <a href="/signup" data-nav="/signup">Create one</a>
        </p>
      </div>
    </div>
    ${renderFooter(ctx.navigate)}
  `;
}

export function bindLoginEvents(ctx) {
  document.getElementById("nav-guest-btn")?.addEventListener("click", () => ctx.enterGuest());
  document.getElementById("login-guest-btn")?.addEventListener("click", () => ctx.enterGuest());
  document.getElementById("google-btn")?.addEventListener("click", async () => {
    const box = document.getElementById("google-status-box");
    try {
      const s = await api.googleStatus();
      box.innerHTML = `<div class="alert alert-info"><div><strong>${esc(s.provider)} Status:</strong> ${esc(s.message)}<div class="mono" style="margin-top:4px;font-size:0.76rem;">Required: ${esc(s.required_env_vars.join(", "))}</div></div></div>`;
    } catch (e) {
      box.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
    }
  });
  document.getElementById("login-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = document.getElementById("auth-msg");
    const btn = document.getElementById("login-submit");
    btn.disabled = true;
    msg.innerHTML = "";
    try {
      const email = document.getElementById("login-email").value.trim();
      const password = document.getElementById("login-password").value;
      await api.login({ email, password });
      await ctx.refreshAuth();
      showToast("Signed in successfully.");
      ctx.navigate("/dashboard");
    } catch (err) {
      msg.innerHTML = `<div class="alert alert-error" style="margin-bottom:12px;">${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  });
}

export function renderSignupPage(ctx) {
  return `
    ${renderPublicNavbar(ctx.navigate)}
    <div class="auth-wrap">
      <div class="auth-card">
        <div style="text-align:center;margin-bottom:18px;">
          <div class="brand-mark" style="margin:0 auto 10px;width:42px;height:42px;">${icons.user}</div>
          <h1 class="h2" style="margin:0;">Create Account</h1>
          <p class="muted" style="margin:4px 0 0;font-size:0.86rem;">Local SQLite account with hashed password storage</p>
        </div>
        <div id="signup-msg"></div>
        <form id="signup-form">
          <div class="form-group">
            <label class="form-label" for="su-name">Full Name</label>
            <input id="su-name" type="text" class="form-input" placeholder="Your name" minlength="2" required />
          </div>
          <div class="form-group">
            <label class="form-label" for="su-email">Email Address</label>
            <input id="su-email" type="email" class="form-input" placeholder="you@example.com" required />
          </div>
          <div class="form-group">
            <label class="form-label" for="su-pass">Password (minimum 8 characters)</label>
            <input id="su-pass" type="password" class="form-input" placeholder="Create a strong password" minlength="8" required />
          </div>
          <button type="submit" class="btn btn-primary btn-block btn-lg" id="su-submit">Create Account</button>
        </form>
        <div class="alert alert-info" style="margin-top:14px;font-size:0.8rem;">
          <div><strong>Email Verification Note:</strong> When SMTP credentials are not configured in <code>.env</code>, no real email is sent—a clearly labeled local demo verification token is provided so you can test the flow honestly.</div>
        </div>
        <div class="divider-text">OR</div>
        <button class="btn btn-secondary btn-block" id="su-guest-btn">${icons.scan} Continue as Guest (Mohammad Tashfeen)</button>
        <p style="text-align:center;margin:14px 0 0;font-size:0.85rem;" class="muted">
          Already registered? <a href="/login" data-nav="/login">Sign in</a>
        </p>
      </div>
    </div>
    ${renderFooter(ctx.navigate)}
  `;
}

export function bindSignupEvents(ctx) {
  document.getElementById("nav-guest-btn")?.addEventListener("click", () => ctx.enterGuest());
  document.getElementById("su-guest-btn")?.addEventListener("click", () => ctx.enterGuest());
  document.getElementById("signup-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = document.getElementById("signup-msg");
    const btn = document.getElementById("su-submit");
    btn.disabled = true;
    msg.innerHTML = "";
    try {
      const res = await api.signup({
        full_name: document.getElementById("su-name").value.trim(),
        email: document.getElementById("su-email").value.trim(),
        password: document.getElementById("su-pass").value,
      });
      state.verificationBanner = res.email_verification || null;
      await ctx.refreshAuth();
      showToast("Account created! Complete local demo verification on Profile if desired.");
      ctx.navigate("/profile");
    } catch (err) {
      msg.innerHTML = `<div class="alert alert-error" style="margin-bottom:12px;">${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  });
}

export function renderGuestPage(ctx) {
  return `
    ${renderPublicNavbar(ctx.navigate)}
    <div class="auth-wrap">
      <div class="auth-card" style="max-width:520px;text-align:center;">
        <div class="brand-mark" style="margin:0 auto 12px;width:48px;height:48px;">${icons.scan}</div>
        <h1 class="h2">Continue as Guest</h1>
        <p class="muted" style="margin:8px 0 16px;">
          Enter immediately with display name <strong>Mohammad Tashfeen</strong> — no registration,
          Google OAuth credentials, or email service required.
        </p>
        <div style="text-align:left;background:var(--surface-alt);border:1px solid var(--border);border-radius:8px;padding:14px;margin-bottom:18px;font-size:0.86rem;">
          <strong>Guest Access Includes:</strong>
          <ul style="margin:6px 0 0;padding-left:18px;color:var(--ink-2);">
            <li>Main dashboard &amp; live model KPIs</li>
            <li>20 public anonymized sample chest X-rays</li>
            <li>Drag-and-drop image upload &amp; real validation</li>
            <li>Live preprocessing &amp; real TensorFlow/Keras predictions</li>
            <li>Grad-CAM attention heatmaps, confusion matrix &amp; model comparison</li>
            <li>Session prediction history &amp; downloadable HTML/JSON reports</li>
          </ul>
        </div>
        <button class="btn btn-primary btn-lg btn-block" id="guest-enter-btn">${icons.check} Enter Workspace as Mohammad Tashfeen</button>
        <p class="muted" style="font-size:0.78rem;margin:12px 0 0;">Private account profile editing requires a registered local account.</p>
      </div>
    </div>
    ${renderFooter(ctx.navigate)}
  `;
}

export function bindGuestEvents(ctx) {
  document.getElementById("nav-guest-btn")?.addEventListener("click", () => ctx.enterGuest());
  document.getElementById("guest-enter-btn")?.addEventListener("click", () => ctx.enterGuest());
}
