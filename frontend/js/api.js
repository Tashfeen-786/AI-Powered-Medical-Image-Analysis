// Lightweight REST API client using relative URLs (compatible with live preview proxy & local deployments)

async function request(path, options = {}) {
  const opts = {
    credentials: "include",
    headers: {},
    ...options,
  };
  if (opts.body && !(opts.body instanceof FormData) && typeof opts.body === "object") {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.body);
  }
  const resp = await fetch(path, opts);
  const contentType = resp.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await resp.json() : await resp.text();
  if (!resp.ok) {
    const msg = (data && typeof data === "object" && (data.message || data.error)) || `Request failed (${resp.status})`;
    const err = new Error(msg);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

export const api = {
  health: () => request("/api/health"),
  modelInfo: (key) => request(`/api/model-info${key ? `?model_key=${encodeURIComponent(key)}` : ""}`),
  metrics: (key) => request(`/api/metrics${key ? `?model_key=${encodeURIComponent(key)}` : ""}`),
  comparison: () => request("/api/comparison"),
  datasetInfo: () => request("/api/dataset-info"),
  samples: () => request("/api/samples"),
  dashboardSummary: () => request("/api/dashboard-summary"),
  preprocessPreviewFile: (formData) => request("/api/preprocess-preview", { method: "POST", body: formData }),
  preprocessPreviewSample: (sample_id) => request("/api/preprocess-preview", { method: "POST", body: { sample_id } }),
  predictFile: (formData) => request("/api/predict", { method: "POST", body: formData }),
  predictSample: (payload) => request("/api/predict", { method: "POST", body: payload }),

  me: () => request("/api/auth/me"),
  login: (body) => request("/api/auth/login", { method: "POST", body }),
  signup: (body) => request("/api/auth/signup", { method: "POST", body }),
  verifyEmail: (token) => request("/api/auth/verify-email", { method: "POST", body: { token } }),
  guest: () => request("/api/auth/guest", { method: "POST" }),
  logout: () => request("/api/auth/logout", { method: "POST" }),
  googleStatus: () => request("/api/auth/google/status"),
  updateProfile: (body) => request("/api/auth/profile", { method: "PUT", body }),
  updateSettings: (body) => request("/api/auth/settings", { method: "PUT", body }),

  history: () => request("/api/history"),
  deleteHistoryItem: (id) => request(`/api/history/${id}`, { method: "DELETE" }),
  clearHistory: () => request("/api/history", { method: "DELETE" }),

  reports: () => request("/api/reports"),
  generateReport: (body) => request("/api/reports/generate", { method: "POST", body }),
};
