// Crisp dependency-free HTML5 Canvas chart helpers (zero CDN dependencies)

export function drawHistogram(canvas, counts, title = "Pixel Intensity Distribution (0–255)") {
  if (!canvas || !counts || !counts.length) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 480;
  const h = 210;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const pad = { top: 28, right: 16, bottom: 30, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const maxVal = Math.max(...counts, 1);

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 12px system-ui, sans-serif";
  ctx.fillText(title, pad.left, 18);

  // gridlines
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const gy = pad.top + (ph * g) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, gy);
    ctx.lineTo(w - pad.right, gy);
    ctx.stroke();
    ctx.fillStyle = "#64748b";
    ctx.font = "10px system-ui, sans-serif";
    const lbl = Math.round(maxVal * (1 - g / 4));
    ctx.textAlign = "right";
    ctx.fillText(lbl.toLocaleString(), pad.left - 6, gy + 3);
  }

  const bw = pw / counts.length;
  counts.forEach((v, i) => {
    const bh = (v / maxVal) * ph;
    const x = pad.left + i * bw + 1;
    const y = pad.top + ph - bh;
    const shade = Math.round((i / counts.length) * 160);
    ctx.fillStyle = `rgb(${2 + Math.round(shade * 0.08)}, ${132 - Math.round(shade * 0.2)}, ${199 - Math.round(shade * 0.25)})`;
    ctx.fillRect(x, y, Math.max(bw - 2, 1), bh);
  });

  ctx.fillStyle = "#475569";
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "center";
  ["0", "64", "128", "192", "255"].forEach((t, idx) => {
    ctx.fillText(t, pad.left + (pw * idx) / 4, h - 10);
  });
}

export function drawSplitBars(canvas, labels, normalVals, pneumoniaVals) {
  if (!canvas || !labels.length) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 500;
  const h = 230;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const pad = { top: 32, right: 16, bottom: 38, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const maxVal = Math.max(...normalVals, ...pneumoniaVals, 1) * 1.15;

  // Legend
  ctx.fillStyle = "#0d9488";
  ctx.fillRect(pad.left, 10, 12, 10);
  ctx.fillStyle = "#0f172a";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("NORMAL", pad.left + 16, 19);
  ctx.fillStyle = "#b91c1c";
  ctx.fillRect(pad.left + 84, 10, 12, 10);
  ctx.fillStyle = "#0f172a";
  ctx.fillText("PNEUMONIA", pad.left + 100, 19);

  // grid
  ctx.strokeStyle = "#e2e8f0";
  for (let g = 0; g <= 4; g++) {
    const gy = pad.top + (ph * g) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, gy);
    ctx.lineTo(w - pad.right, gy);
    ctx.stroke();
    ctx.fillStyle = "#64748b";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(Math.round(maxVal * (1 - g / 4)).toLocaleString(), pad.left - 6, gy + 3);
  }

  const groupW = pw / labels.length;
  const bw = Math.min(groupW * 0.34, 42);
  labels.forEach((lbl, i) => {
    const cx = pad.left + i * groupW + groupW / 2;
    const nh = (normalVals[i] / maxVal) * ph;
    const ph2 = (pneumoniaVals[i] / maxVal) * ph;
    ctx.fillStyle = "#0d9488";
    ctx.fillRect(cx - bw - 2, pad.top + ph - nh, bw, nh);
    ctx.fillStyle = "#b91c1c";
    ctx.fillRect(cx + 2, pad.top + ph - ph2, bw, ph2);

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 9.5px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(String(normalVals[i]), cx - bw / 2 - 2, pad.top + ph - nh - 4);
    ctx.fillText(String(pneumoniaVals[i]), cx + bw / 2 + 2, pad.top + ph - ph2 - 4);

    ctx.fillStyle = "#475569";
    ctx.font = "10.5px system-ui, sans-serif";
    ctx.fillText(lbl, cx, h - 14);
  });
}
