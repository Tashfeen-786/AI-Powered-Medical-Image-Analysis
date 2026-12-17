// Shared client state & safe DOM helpers

export const DEVELOPER_CREDIT = "Developed by Mohammad Tashfeen";
export const MEDICAL_DISCLAIMER =
  "Educational AI demonstration only. This model is not a medical diagnostic tool and must not be used to make medical decisions. Results are generated from a public research dataset and require independent clinical evaluation. Consult a qualified healthcare professional for medical concerns.";

export const state = {
  authenticated: false,
  session: null,
  settings: {
    default_model_key: "mobilenetv2_224",
    show_gradcam: true,
    include_preprocessing: true,
    high_contrast_viewer: false,
  },
  samples: [],
  dashboard: null,
  dataset: null,
  comparison: null,
  lastPrediction: null,
  lastPreprocess: null,
  selectedSampleId: null,
  verificationBanner: null,
  sidebarOpen: false,
};

export function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function fmtPct(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return `${(Number(v) * 100).toFixed(digits)}%`;
}

export function fmtNum(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

export function showToast(message, type = "info") {
  const c = document.getElementById("toast-container");
  if (!c) return;
  const el = document.createElement("div");
  el.className = `toast ${type === "error" ? "error" : ""}`;
  el.textContent = message;
  c.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}
