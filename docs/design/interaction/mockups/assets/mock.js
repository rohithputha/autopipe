/* AutoPipe mockups: screen switching, synthetic CCTV frames, sparklines. Vanilla JS, no dependencies. */
(function () {
  "use strict";

  /* ---------- screens ---------- */
  // data-screen may hold several space-separated state ids for one element (e.g. "board steer");
  // the current state id is also set on <body data-state> so CSS can vary details per state.
  function screens() { return Array.from(document.querySelectorAll("[data-screen]")); }
  function ids(s) { return s.dataset.screen.split(/\s+/); }
  function allIds() { return screens().flatMap(ids); }
  function go(id, push) {
    const all = screens();
    if (!allIds().includes(id)) id = allIds()[0];
    all.forEach((s) => s.classList.toggle("on", ids(s).includes(id)));
    document.body.dataset.state = id;
    document.querySelectorAll("[data-go]").forEach((b) => {
      if (b.closest(".mockbar") || b.classList.contains("nav")) b.classList.toggle("on", b.dataset.go === id);
    });
    if (push !== false) history.replaceState(null, "", "#" + id);
    window.scrollTo(0, 0);
  }
  window.mockGo = go;
  document.addEventListener("click", (e) => {
    const g = e.target.closest("[data-go]");
    if (g) { e.preventDefault(); go(g.dataset.go); return; }
    const t = e.target.closest("[data-toast]");
    if (t) { e.preventDefault(); toast(t.dataset.toast); }
    const o = e.target.closest(".q .opt");
    if (o && !o.dataset.go) { o.parentElement.querySelectorAll(".opt").forEach((x) => x.classList.remove("sel")); o.classList.add("sel"); }
    const tog = e.target.closest("[data-toggle]");
    if (tog) { const el = document.getElementById(tog.dataset.toggle); if (el) el.hidden = !el.hidden; }
  });
  function toast(text) {
    let el = document.querySelector(".toast");
    if (!el) { el = document.createElement("div"); el.className = "toast"; document.body.appendChild(el); }
    el.textContent = text; el.classList.add("on");
    clearTimeout(el._t); el._t = setTimeout(() => el.classList.remove("on"), 2200);
  }

  /* ---------- synthetic CCTV frame ---------- */
  // data-scene: day|night|yard ; data-dist: metres (string shown) ; data-alert: present => red line
  // data-fx / data-px: forklift / person x position (0..1) ; data-cam, data-ts: overlay text ; data-op: operator only
  function rnd(seed) { let s = seed; return () => { s = (s * 9301 + 49297) % 233280; return s / 233280; }; }
  function frameSVG(el) {
    const d = el.dataset;
    const scene = d.scene || "day";
    const night = scene === "night";
    const yard = scene === "yard";
    const r = rnd(parseInt(d.seed || "7", 10));
    const W = 320, H = 180;
    const bgTop = night ? "#1d2621" : yard ? "#9aa3a8" : "#c9ccc8";
    const bgBot = night ? "#0e1411" : yard ? "#6f777b" : "#8f948f";
    const floor = night ? "#18211c" : yard ? "#7b8285" : "#a7aba5";
    const rack = night ? "#28332c" : "#5b6168";
    const ink = night ? "#9fdcb8" : "#ffffff";
    let s = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">`;
    s += `<defs><linearGradient id="g${d.seed}${scene}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${bgTop}"/><stop offset="1" stop-color="${bgBot}"/></linearGradient></defs>`;
    s += `<rect width="${W}" height="${H}" fill="url(#g${d.seed}${scene})"/>`;
    s += `<polygon points="0,${H} ${W},${H} ${W * 0.72},70 ${W * 0.28},70" fill="${floor}" opacity=".8"/>`;
    // racks
    if (!yard) {
      for (let i = 0; i < 4; i++) {
        const x = 6 + i * 16, h = 110 - i * 14;
        s += `<rect x="${x}" y="${68 - i * 2}" width="12" height="${h}" fill="${rack}" opacity="${0.95 - i * 0.12}"/>`;
        s += `<rect x="${W - 18 - i * 16}" y="${68 - i * 2}" width="12" height="${h}" fill="${rack}" opacity="${0.95 - i * 0.12}"/>`;
      }
      for (let k = 0; k < 4; k++) s += `<line x1="4" y1="${80 + k * 22}" x2="70" y2="${78 + k * 18}" stroke="${night ? "#3a4a40" : "#c08a2a"}" stroke-width="2"/>`;
    } else {
      s += `<rect x="0" y="40" width="${W}" height="30" fill="#8a9093"/>`;
      if (d.rain) for (let k = 0; k < 40; k++) { const x = r() * W, y = r() * H; s += `<line x1="${x}" y1="${y}" x2="${x - 3}" y2="${y + 9}" stroke="#dfe6ea" stroke-width=".6" opacity=".6"/>`; }
    }
    // lane markings
    s += `<line x1="${W * 0.38}" y1="70" x2="${W * 0.18}" y2="${H}" stroke="${night ? "#4f6b55" : "#e2c341"}" stroke-width="2" ${d.lane ? 'stroke-width="4"' : ""}/>`;
    s += `<line x1="${W * 0.62}" y1="70" x2="${W * 0.82}" y2="${H}" stroke="${night ? "#4f6b55" : "#e2c341"}" stroke-width="2"/>`;
    if (d.lane) s += `<path d="M${W * 0.38} 70 L${W * 0.62} 70 L${W * 0.82} ${H} L${W * 0.18} ${H} Z" fill="#3b5bdb" opacity=".18" stroke="#3b5bdb" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    if (d.glare) s += `<ellipse cx="${W * 0.55}" cy="${H * 0.78}" rx="50" ry="10" fill="#fff" opacity=".45"/>`;
    // forklift
    const fx = parseFloat(d.fx || (0.3 + r() * 0.15)) * W, fy = parseFloat(d.fy || 0.72) * H;
    const fs = parseFloat(d.fs || 1);
    const fw = 54 * fs, fh = 48 * fs;
    s += `<g transform="translate(${fx - fw / 2},${fy - fh})">`;
    s += `<rect x="${fw * 0.08}" y="${fh * 0.35}" width="${fw * 0.62}" height="${fh * 0.5}" rx="3" fill="${night ? "#7c8f6d" : "#e0a21a"}"/>`;
    s += `<rect x="${fw * 0.2}" y="${fh * 0.05}" width="${fw * 0.36}" height="${fh * 0.34}" fill="none" stroke="${night ? "#7c8f6d" : "#33302a"}" stroke-width="2"/>`;
    s += `<rect x="${fw * 0.72}" y="0" width="${fw * 0.05}" height="${fh * 0.9}" fill="${night ? "#5a6a50" : "#33302a"}"/>`;
    s += `<rect x="${fw * 0.72}" y="${fh * 0.82}" width="${fw * 0.3}" height="${fh * 0.05}" fill="${night ? "#5a6a50" : "#33302a"}"/>`;
    s += `<circle cx="${fw * 0.2}" cy="${fh * 0.88}" r="${fh * 0.1}" fill="#222"/><circle cx="${fw * 0.58}" cy="${fh * 0.88}" r="${fh * 0.1}" fill="#222"/>`;
    if (d.op !== undefined) s += `<circle cx="${fw * 0.38}" cy="${fh * 0.2}" r="${fh * 0.07}" fill="${night ? "#c7d6c0" : "#3a3a3a"}"/>`;
    s += `</g>`;
    // person
    const hasPerson = d.person !== "none";
    const px = parseFloat(d.px || (0.55 + r() * 0.15)) * W, py = parseFloat(d.py || 0.78) * H;
    const ps = parseFloat(d.ps || 1);
    if (hasPerson) {
      const ph = 40 * ps;
      s += `<g transform="translate(${px},${py - ph})">`;
      s += `<circle cx="0" cy="${ph * 0.1}" r="${ph * 0.1}" fill="${night ? "#d8e8d0" : "#2a2a2a"}"/>`;
      s += `<rect x="${-ph * 0.11}" y="${ph * 0.2}" width="${ph * 0.22}" height="${ph * 0.42}" rx="2" fill="${night ? "#d8e8d0" : "#e8662a"}"/>`;
      s += `<rect x="${-ph * 0.1}" y="${ph * 0.6}" width="${ph * 0.08}" height="${ph * 0.4}" fill="${night ? "#c0d0b8" : "#2d3a55"}"/><rect x="${ph * 0.02}" y="${ph * 0.6}" width="${ph * 0.08}" height="${ph * 0.4}" fill="${night ? "#c0d0b8" : "#2d3a55"}"/>`;
      s += `</g>`;
    }
    if (d.occl !== undefined) { s += `<rect x="${px - 16}" y="${py - 20}" width="32" height="22" fill="${night ? "#3d4a3a" : "#9a7444"}"/>`; s += `<line x1="${px - 16}" y1="${py - 12}" x2="${px + 16}" y2="${py - 12}" stroke="${night ? "#2c372b" : "#7a5a30"}" stroke-width="2"/>`; }
    // boxes
    if (d.boxes !== "none") {
      const fb = night ? "#ffd36a" : "#ffcf3f";
      s += `<rect x="${fx - fw / 2 - 3}" y="${fy - fh - 3}" width="${fw + 6}" height="${fh + 6}" fill="none" stroke="${fb}" stroke-width="1.5"/>`;
      s += `<rect x="${fx - fw / 2 - 3}" y="${fy - fh - 14}" width="68" height="11" fill="${fb}"/><text x="${fx - fw / 2}" y="${fy - fh - 5.5}" font-family="monospace" font-size="8" fill="#222">forklift ${d.fc || "0.93"}</text>`;
      if (hasPerson) {
        const ph = 40 * ps;
        s += `<rect x="${px - 10 * ps}" y="${py - ph - 2}" width="${20 * ps}" height="${ph + 4}" fill="none" stroke="#5cc8ff" stroke-width="1.5"/>`;
        s += `<rect x="${px - 10 * ps}" y="${py - ph - 13}" width="56" height="11" fill="#5cc8ff"/><text x="${px - 10 * ps + 2}" y="${py - ph - 4.5}" font-family="monospace" font-size="8" fill="#062033">person ${d.pc || "0.88"}</text>`;
      }
    }
    // distance
    if (d.dist && hasPerson) {
      const alert = d.alert !== undefined;
      const col = alert ? "#ff4d4d" : "#7fe38f";
      const x1 = fx + fw / 2 + 2, y1 = fy;
      s += `<line x1="${x1}" y1="${y1}" x2="${px}" y2="${py}" stroke="${col}" stroke-width="2" stroke-dasharray="4 2"/>`;
      const mx = (x1 + px) / 2, my = (y1 + py) / 2 + 12;
      s += `<rect x="${mx - 17}" y="${my - 9}" width="34" height="13" rx="3" fill="${col}"/><text x="${mx}" y="${my + 1}" text-anchor="middle" font-family="monospace" font-size="9" font-weight="700" fill="#111">${d.dist} m</text>`;
    }
    // overlay
    s += `<rect x="0" y="0" width="${W}" height="14" fill="rgba(0,0,0,.45)"/>`;
    s += `<text x="5" y="10" font-family="monospace" font-size="8" fill="${ink}">${(d.cam || "cam1").toUpperCase()} ${d.camname ? "· " + d.camname : ""}</text>`;
    s += `<text x="${W - 5}" y="10" text-anchor="end" font-family="monospace" font-size="8" fill="${ink}">${d.ts || "2026-11-18 14:02:31"}</text>`;
    if (night) s += `<text x="5" y="${H - 5}" font-family="monospace" font-size="7" fill="#9fdcb8" opacity=".8">IR</text>`;
    s += `</svg>`;
    return s;
  }

  /* ---------- sparkline / multi-line ---------- */
  // <svg class="spark" data-values="0.5,0.6" data-w="120" data-h="28" data-color="#..." data-min data-max data-ref="0.75">
  function sparkSVG(el) {
    const d = el.dataset;
    const series = (d.series ? d.series.split("|") : [d.values]).map((v) => v.split(",").map(Number));
    const colors = (d.colors || d.color || "#3b5bdb").split("|");
    const W = parseFloat(d.w || 120), H = parseFloat(d.h || 28), pad = 3;
    const all = series.flat();
    const min = d.min !== undefined ? parseFloat(d.min) : Math.min(...all);
    const max = d.max !== undefined ? parseFloat(d.max) : Math.max(...all);
    const n = Math.max(...series.map((s) => s.length));
    const X = (i, len) => pad + (i / Math.max(1, (d.xn ? parseInt(d.xn, 10) : n) - 1)) * (W - pad * 2);
    const Y = (v) => H - pad - ((v - min) / (max - min || 1)) * (H - pad * 2);
    let out = "";
    if (d.ref) { const y = Y(parseFloat(d.ref)); out += `<line x1="0" x2="${W}" y1="${y}" y2="${y}" stroke="#8b8a84" stroke-dasharray="2 3" stroke-width="1"/>`; if (d.reflabel) out += `<text x="${W - 2}" y="${y - 3}" text-anchor="end" font-size="9" fill="#8b8a84" font-family="sans-serif">${d.reflabel}</text>`; }
    series.forEach((s, k) => {
      const pts = s.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
      out += `<polyline fill="none" stroke="${colors[k % colors.length]}" stroke-width="${d.sw || 2}" stroke-linejoin="round" stroke-linecap="round" points="${pts}"/>`;
      const li = s.length - 1;
      out += `<circle cx="${X(li)}" cy="${Y(s[li])}" r="${d.r || 2.6}" fill="${colors[k % colors.length]}" stroke="#fff" stroke-width="1.5"/>`;
    });
    el.setAttribute("viewBox", `0 0 ${W} ${H}`);
    el.setAttribute("width", W); el.setAttribute("height", H);
    el.innerHTML = out;
  }

  function render() {
    document.querySelectorAll(".frame[data-scene]").forEach((el) => {
      const extra = el.innerHTML; el.innerHTML = frameSVG(el) + extra;
    });
    document.querySelectorAll("svg.spark").forEach(sparkSVG);
  }

  function buildMockbar() {
    const bar = document.querySelector(".mockbar .tabs");
    if (!bar) return;
    screens().forEach((s) => {
      const titles = (s.dataset.title || s.dataset.screen).split("|");
      ids(s).forEach((id, i) => {
        const b = document.createElement("button");
        b.dataset.go = id; b.textContent = titles[i] || id;
        bar.appendChild(b);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    render(); buildMockbar();
    go((location.hash || "").slice(1), false);
  });
})();
