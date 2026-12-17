import { api } from "./api.js";
import { icons } from "./icons.js";
import { DEVELOPER_CREDIT, esc, showToast, state } from "./state.js";
import {
  bindGuestEvents,
  bindHomeEvents,
  bindLoginEvents,
  bindSignupEvents,
  renderFooter,
  renderGuestPage,
  renderHomePage,
  renderLoginPage,
  renderSignupPage,
} from "./pages/publicPages.js";
import {
  bindDashboardEvents,
  bindPredictionResultEvents,
  bindPreprocessingEvents,
  bindUploadEvents,
  renderDashboardPage,
  renderPredictionResultPage,
  renderPreprocessingPage,
  renderUploadPage,
} from "./pages/workspacePages.js";
import {
  bindEvaluationEvents,
  bindExplainabilityEvents,
  renderComparisonPage,
  renderDatasetPage,
  renderEvaluationPage,
  renderExplainabilityPage,
  renderModelsPage,
} from "./pages/analyticsPages.js";
import {
  bindHistoryEvents,
  bindProfileEvents,
  bindReportsEvents,
  bindSettingsEvents,
  renderHelpPage,
  renderHistoryPage,
  renderProfilePage,
  renderReportsPage,
  renderSettingsPage,
} from "./pages/accountPages.js";

const ROUTE_META = {
  "/": { title: "Home", public: true },
  "/login": { title: "Sign In", public: true },
  "/signup": { title: "Create Account", public: true },
  "/guest": { title: "Guest Access", public: true },
  "/dashboard": { title: "Main Dashboard" },
  "/upload": { title: "Image Upload & Sample Library" },
  "/predict": { title: "Prediction Results" },
  "/preprocessing": { title: "Image Preprocessing Lab" },
  "/dataset": { title: "Dataset Information & Audit" },
  "/models": { title: "Model Architectures" },
  "/evaluation": { title: "Model Evaluation & Confusion Matrix" },
  "/comparison": { title: "Model Comparison" },
  "/explainability": { title: "Explainability (Grad-CAM)" },
  "/reports": { title: "Reports" },
  "/history": { title: "Prediction History" },
  "/profile": { title: "User Profile" },
  "/settings": { title: "Account Settings" },
  "/help": { title: "Help & Documentation" },
};

const NAV_GROUPS = [
  {
    label: "Workspace",
    items: [
      { path: "/dashboard", icon: icons.dashboard, label: "Dashboard" },
      { path: "/upload", icon: icons.upload, label: "Upload & Samples" },
      { path: "/predict", icon: icons.scan, label: "Prediction Result" },
      { path: "/preprocessing", icon: icons.layers, label: "Preprocessing Lab" },
    ],
  },
  {
    label: "AI Analysis",
    items: [
      { path: "/dataset", icon: icons.database, label: "Dataset & Audit" },
      { path: "/models", icon: icons.cpu, label: "Model Info" },
      { path: "/evaluation", icon: icons.chart, label: "Evaluation & CM" },
      { path: "/comparison", icon: icons.compare, label: "Model Comparison" },
      { path: "/explainability", icon: icons.eye, label: "Grad-CAM" },
    ],
  },
  {
    label: "Records & Account",
    items: [
      { path: "/reports", icon: icons.file, label: "Reports" },
      { path: "/history", icon: icons.history, label: "History" },
      { path: "/profile", icon: icons.user, label: "Profile" },
      { path: "/settings", icon: icons.settings, label: "Settings" },
      { path: "/help", icon: icons.help, label: "Help & API Docs" },
    ],
  },
];

const appEl = document.getElementById("app");
let currentPath = window.location.pathname || "/";
if (!ROUTE_META[currentPath]) currentPath = "/";

const ctx = {
  navigate(path) {
    if (!ROUTE_META[path]) path = "/";
    state.sidebarOpen = false;
    if (window.location.pathname !== path) {
      window.history.pushState({}, "", path);
    }
    currentPath = path;
    window.scrollTo({ top: 0, behavior: "instant" });
    ctx.renderCurrent();
  },
  async refreshAuth() {
    try {
      const me = await api.me();
      state.authenticated = Boolean(me.authenticated);
      state.session = me.session || null;
      if (me.settings) state.settings = me.settings;
    } catch {
      state.authenticated = false;
      state.session = null;
    }
  },
  async refreshDashboard() {
    try {
      state.dashboard = await api.dashboardSummary();
    } catch (e) {
      console.error("Dashboard load error:", e);
    }
  },
  async ensureSharedData() {
    const jobs = [];
    if (!state.dashboard) jobs.push(ctx.refreshDashboard());
    if (!state.samples.length) jobs.push(api.samples().then((r) => { state.samples = r.samples || []; }).catch(() => {}));
    if (!state.dataset) jobs.push(api.datasetInfo().then((r) => { state.dataset = r.dataset_report; }).catch(() => {}));
    if (!state.comparison) jobs.push(api.comparison().then((r) => { state.comparison = r.comparison; }).catch(() => {}));
    if (jobs.length) await Promise.all(jobs);
  },
  async enterGuest() {
    try {
      await api.guest();
      await ctx.refreshAuth();
      await ctx.refreshDashboard();
      showToast("Entered as Guest: Mohammad Tashfeen");
      ctx.navigate("/dashboard");
    } catch (e) {
      showToast(e.message, "error");
    }
  },
  async renderCurrent() {
    const meta = ROUTE_META[currentPath] || ROUTE_META["/"];

    // If user accesses public homepage/auth routes, render full-width public layout
    if (meta.public) {
      if (currentPath === "/" && !state.dashboard) {
        await ctx.refreshDashboard();
      }
      if (currentPath === "/") {
        appEl.innerHTML = renderHomePage(ctx);
        bindHomeEvents(ctx);
      } else if (currentPath === "/login") {
        appEl.innerHTML = renderLoginPage(ctx);
        bindLoginEvents(ctx);
      } else if (currentPath === "/signup") {
        appEl.innerHTML = renderSignupPage(ctx);
        bindSignupEvents(ctx);
      } else if (currentPath === "/guest") {
        appEl.innerHTML = renderGuestPage(ctx);
        bindGuestEvents(ctx);
      }
      bindNavLinks();
      return;
    }

    // Workspace routes: load shared data + route-specific live data
    await ctx.ensureSharedData();

    let extraData = null;
    if (currentPath === "/history") {
      try { extraData = await api.history(); } catch { extraData = { items: [], counts: { total: 0, normal: 0, pneumonia: 0 } }; }
    } else if (currentPath === "/reports") {
      try { extraData = (await api.reports()).reports || []; } catch { extraData = []; }
    } else if (currentPath === "/dashboard") {
      await ctx.refreshDashboard();
    }

    let bodyHtml = "";
    switch (currentPath) {
      case "/dashboard": bodyHtml = renderDashboardPage(); break;
      case "/upload": bodyHtml = renderUploadPage(); break;
      case "/predict": bodyHtml = renderPredictionResultPage(); break;
      case "/preprocessing": bodyHtml = renderPreprocessingPage(); break;
      case "/dataset": bodyHtml = renderDatasetPage(); break;
      case "/models": bodyHtml = renderModelsPage(); break;
      case "/evaluation": bodyHtml = renderEvaluationPage(); break;
      case "/comparison": bodyHtml = renderComparisonPage(); break;
      case "/explainability": bodyHtml = renderExplainabilityPage(); break;
      case "/reports": bodyHtml = renderReportsPage(extraData); break;
      case "/history": bodyHtml = renderHistoryPage(extraData); break;
      case "/profile": bodyHtml = renderProfilePage(); break;
      case "/settings": bodyHtml = renderSettingsPage(); break;
      case "/help": bodyHtml = renderHelpPage(); break;
      default: bodyHtml = renderDashboardPage();
    }

    const displayName = state.session?.display_name || "Mohammad Tashfeen";
    const isGuest = !state.session || state.session.is_guest;
    const initials = displayName.split(" ").map((x) => x[0]).join("").slice(0, 2).toUpperCase();

    appEl.innerHTML = `
      <div class="app-shell">
        <div class="sidebar-backdrop ${state.sidebarOpen ? "open" : ""}" id="sidebar-backdrop"></div>
        <aside class="sidebar ${state.sidebarOpen ? "open" : ""}" id="sidebar">
          <div class="sidebar-brand">
            <a href="/" data-nav="/" style="display:flex;align-items:center;gap:10px;text-decoration:none;">
              <span class="brand-mark">${icons.pulse}</span>
              <div>
                <div class="brand-text">Medical Image AI</div>
                <div class="brand-sub">${esc(DEVELOPER_CREDIT)}</div>
              </div>
            </a>
          </div>
          <nav class="sidebar-nav" aria-label="Primary workspace navigation">
            ${NAV_GROUPS.map((grp) => `
              <div class="nav-group-label">${esc(grp.label)}</div>
              ${grp.items.map((it) => `
                <button class="nav-item ${currentPath === it.path ? "active" : ""}" data-nav="${it.path}">
                  ${it.icon} <span>${esc(it.label)}</span>
                </button>
              `).join("")}
            `).join("")}
          </nav>
          <div class="sidebar-footer">
            <div class="user-chip">
              <div class="user-avatar">${esc(initials)}</div>
              <div style="min-width:0;">
                <div class="user-name">${esc(displayName)}</div>
                <div class="user-role">${isGuest ? "Guest Mode" : "Registered Account"}</div>
              </div>
            </div>
            <div style="display:flex;gap:6px;">
              <button class="btn btn-sm btn-secondary" style="flex:1;background:#17233a;border-color:#293956;color:#e2e8f0;" data-nav="/">${icons.home} Home</button>
              ${state.authenticated
                ? `<button class="btn btn-sm btn-secondary" id="btn-logout" style="flex:1;background:#17233a;border-color:#293956;color:#fca5a5;">${icons.logout} Sign Out</button>`
                : `<button class="btn btn-sm btn-primary" style="flex:1;" data-nav="/login">Sign In</button>`}
            </div>
          </div>
        </aside>

        <div class="main-area">
          <header class="topbar">
            <div class="topbar-left">
              <button class="mobile-menu-btn" id="mobile-menu-btn" aria-label="Toggle navigation">${icons.menu}</button>
              <div class="topbar-title">${esc(meta.title)}</div>
            </div>
            <div class="topbar-right">
              <span class="badge badge-teal">MobileNetV2 v1.0 · CPU Live</span>
              <span class="badge badge-slate">${esc(displayName)}</span>
              ${currentPath !== "/upload" ? `<button class="btn btn-sm btn-primary" data-nav="/upload">${icons.upload} Analyze X-Ray</button>` : ""}
            </div>
          </header>
          <main class="page-content">
            ${bodyHtml}
          </main>
          ${renderFooter(ctx.navigate)}
        </div>
      </div>
    `;

    bindNavLinks();
    document.getElementById("mobile-menu-btn")?.addEventListener("click", () => {
      document.getElementById("sidebar")?.classList.toggle("open");
      document.getElementById("sidebar-backdrop")?.classList.toggle("open");
    });
    document.getElementById("sidebar-backdrop")?.addEventListener("click", () => {
      document.getElementById("sidebar")?.classList.remove("open");
      document.getElementById("sidebar-backdrop")?.classList.remove("open");
    });
    document.getElementById("btn-logout")?.addEventListener("click", async () => {
      await api.logout();
      state.authenticated = false;
      state.session = null;
      showToast("Signed out.");
      ctx.navigate("/");
    });

    // Bind page-specific events
    if (currentPath === "/dashboard") bindDashboardEvents();
    if (currentPath === "/upload") bindUploadEvents(ctx);
    if (currentPath === "/predict") bindPredictionResultEvents(ctx);
    if (currentPath === "/preprocessing") bindPreprocessingEvents(ctx);
    if (currentPath === "/evaluation") bindEvaluationEvents(ctx);
    if (currentPath === "/explainability") bindExplainabilityEvents();
    if (currentPath === "/reports") bindReportsEvents(ctx);
    if (currentPath === "/history") bindHistoryEvents(ctx);
    if (currentPath === "/profile") bindProfileEvents(ctx);
    if (currentPath === "/settings") bindSettingsEvents(ctx);
  },
};

function bindNavLinks() {
  document.querySelectorAll("[data-nav]").forEach((el) => {
    el.addEventListener("click", (e) => {
      const target = el.getAttribute("data-nav");
      if (target) {
        e.preventDefault();
        ctx.navigate(target);
      }
    });
  });
}

window.addEventListener("popstate", () => {
  currentPath = window.location.pathname || "/";
  if (!ROUTE_META[currentPath]) currentPath = "/";
  ctx.renderCurrent();
});

// Bootstrap
(async () => {
  await ctx.refreshAuth();
  await ctx.refreshDashboard();
  await ctx.renderCurrent();
})();
