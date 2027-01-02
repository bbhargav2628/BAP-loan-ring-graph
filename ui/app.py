#!/usr/bin/env python3
"""30-Second Analyst "Ring View" local web dashboard (Node 28).

Zero external dependencies (Python stdlib http.server + offline HTML/SVG/JS).
Reads applications.csv + scores.csv (via src/explainer.py) and serves a clean
single-screen fraud ring investigation UI on http://127.0.0.1:8501.

Usage:
    python ui/app.py --input testcases/applications.csv --scores scores.csv
"""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import sys
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import clustering  # noqa: E402
import explainer  # noqa: E402
import run as pipeline_run  # noqa: E402

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PS-02 Analyst Ring View</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --card: #0b1220;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --danger: #fb7185;
    --warn: #fbbf24;
    --ok: #34d399;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    padding: 14px 22px; background: #020617; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
  }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; }
  .top-stats { display: flex; gap: 18px; font-size: 13px; color: var(--muted); }
  .top-stats b { color: var(--text); font-size: 14px; }
  .layout { display: grid; grid-template-columns: 280px 1fr; flex: 1; min-height: 0; }
  aside {
    background: var(--panel); border-right: 1px solid var(--border);
    overflow-y: auto; padding: 12px;
  }
  aside input, aside select {
    width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--card); color: var(--text); margin-bottom: 8px; font-size: 13px;
  }
  .action-pill {
    display: inline-block; padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }
  .action-escalate { background: rgba(251, 113, 133, 0.2); color: var(--danger); border: 1px solid rgba(251, 113, 133, 0.5); }
  .action-hold { background: rgba(251, 191, 36, 0.16); color: var(--warn); border: 1px solid rgba(251, 191, 36, 0.45); }
  .counter-box {
    margin-top: 10px; padding: 8px 11px; border-radius: 8px; font-size: 12px;
    background: rgba(251, 191, 36, 0.08); border: 1px solid rgba(251, 191, 36, 0.35); color: #fde68a;
  }
  details.er-rules {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 12px; font-size: 12px; color: var(--muted);
  }
  details.er-rules summary { cursor: pointer; color: var(--accent); font-weight: 600; }
  .ring-item {
    padding: 10px 12px; border-radius: 8px; margin-bottom: 8px; cursor: pointer;
    border: 1px solid var(--border); background: var(--card); transition: 0.15s;
  }
  .ring-item:hover, .ring-item.active { border-color: var(--accent); background: #132238; }
  .ring-item .row { display: flex; justify-content: space-between; align-items: center; }
  .ring-item .id { font-weight: 700; font-size: 14px; }
  .ring-item .amt { color: var(--danger); font-weight: 600; font-size: 13px; }
  .ring-item .meta { font-size: 11px; color: var(--muted); margin-top: 4px; }
  main { overflow-y: auto; padding: 18px 22px; display: flex; flex-direction: column; gap: 16px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }
  .kpi .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: rgba(251, 113, 133, 0.16); color: var(--danger); border: 1px solid rgba(251, 113, 133, 0.4);
  }
  .split { display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }
  .box {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }
  .box h2 { margin: 0 0 10px; font-size: 14px; color: #e2e8f0; display: flex; justify-content: space-between; }
  ul.reasons { margin: 0; padding-left: 18px; line-height: 1.55; font-size: 13px; color: #e2e8f0; }
  ul.reasons li { margin-bottom: 6px; }
  .svg-wrap { overflow-x: auto; background: var(--card); border-radius: 8px; border: 1px solid var(--border); }
  svg#graph { display: block; min-width: 100%; height: 340px; }
  svg#timeline { width: 100%; height: 140px; background: var(--card); border-radius: 8px; border: 1px solid var(--border); }
  .legend { display: flex; gap: 12px; font-size: 11px; color: var(--muted); margin-top: 8px; flex-wrap: wrap; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  .empty { color: var(--muted); padding: 40px; text-align: center; }
</style>
</head>
<body>
<header>
  <h1>PS-02 Analyst Ring View &middot; <span style="color:var(--accent)">30-Second Investigation</span></h1>
  <div class="top-stats" id="topStats">Loading...</div>
</header>
<div class="layout">
  <aside>
    <input id="search" placeholder="Filter ring ID or pattern...">
    <select id="sortBy" aria-label="Sort rings">
      <option value="risk">Sort: Risk score (default)</option>
      <option value="exposure">Sort: ₹ Exposure</option>
    </select>
    <div id="ringList"></div>
  </aside>
  <main>
    <details class="er-rules">
      <summary>Entity-Resolution &amp; Pruning Rules (11 compliant fields only — no contacts, call logs, or SMS)</summary>
      <div style="margin-top:6px;line-height:1.5;">
        <b>Hard links:</b> Exact shared <code>device_id</code>, <code>sim_hash</code>, or <code>payout_account_hash</code> (placeholders/sentinels nulled).<br>
        <b>Soft links:</b> Indian phonetic + typo match (<code>name+dob+pin</code>, edit dist &le; 2, |DOB gap| &le; 45d); rare cross-PIN exact-DOB + equal phonetic name (IDF &ge; 2.5); coordinated <code>PIN+IFSC+amount</code> burst within 120m.<br>
        <b>Kiosk guard:</b> Prunes large (&ge; 12 apps), slow (&gt; 14d), local PIN-3 (&ge; 60%) shared devices with distinct identities/payouts; <b>never</b> prunes shared payout accounts.
      </div>
    </details>
    <div id="detail"><div class="empty">Select a ring to inspect evidence.</div></div>
  </main>
</div>

<script>
const DATA = __PAYLOAD__;
let activeId = DATA.rings.length ? DATA.rings[0].ring_id : null;

const COLOR = { app: "#38bdf8", device: "#fbbf24", sim: "#a78bfa", payout: "#fb7185" };

function fmtINR(n) { return "₹" + Math.round(Number(n) || 0).toLocaleString("en-IN"); }

function escHtml(v) {
  return String(v == null ? "" : v)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

document.getElementById("topStats").innerHTML =
  `<span>Apps: <b>${DATA.total_applications.toLocaleString()}</b></span>` +
  `<span>Flagged Rings: <b>${DATA.total_rings}</b></span>` +
  `<span>Flagged Apps: <b>${DATA.total_flagged_apps}</b></span>` +
  `<span>Exposure: <b style="color:var(--danger)">${fmtINR(DATA.total_exposure_inr)}</b></span>`;

function getSortedRings() {
  const mode = (document.getElementById("sortBy") || {}).value || "risk";
  const arr = [...DATA.rings];
  if (mode === "exposure") {
    arr.sort((a, b) => (b.total_amount_inr - a.total_amount_inr) || (b.median_score - a.median_score) || a.ring_id.localeCompare(b.ring_id));
  } else {
    arr.sort((a, b) => (b.median_score - a.median_score) || (b.max_score - a.max_score) || (b.total_amount_inr - a.total_amount_inr) || a.ring_id.localeCompare(b.ring_id));
  }
  return arr;
}

function renderList() {
  const q = (document.getElementById("search").value || "").toLowerCase();
  const list = document.getElementById("ringList");
  const filtered = getSortedRings().filter(r =>
    r.ring_id.toLowerCase().includes(q) || r.pattern.toLowerCase().includes(q) || (r.headline || "").toLowerCase().includes(q)
  );
  if (!filtered.length) {
    list.innerHTML = `<div class="empty">No matching rings.</div>`;
    return;
  }
  list.innerHTML = filtered.map(r => `
    <div class="ring-item ${r.ring_id === activeId ? 'active' : ''}" data-ring-id="${escHtml(r.ring_id)}">
      <div class="row">
        <span class="id">${escHtml(r.ring_id)}</span>
        <span class="amt">${fmtINR(r.total_amount_inr)}</span>
      </div>
      <div class="meta">${escHtml(r.headline || (Number(r.size) + ' apps'))}</div>
      <div class="meta">Risk: ${Number(r.median_score).toFixed(3)} &middot; ${escHtml(r.recommended_action || 'Hold for review')}</div>
    </div>
  `).join("");
}

function selectRing(rid) {
  activeId = rid;
  renderList();
  const r = DATA.rings.find(x => x.ring_id === rid);
  if (!r) return;
  const action = r.recommended_action || "Hold for review";
  const actionCls = action === "Escalate" ? "action-escalate" : "action-hold";
  document.getElementById("detail").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
      <div>
        <h2 style="margin:0;font-size:21px;">${escHtml(r.ring_id)} &mdash; <span style="color:var(--accent)">${escHtml(r.headline || r.pattern)}</span></h2>
        <div style="margin-top:5px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <span class="badge">${escHtml(r.pattern)}</span>
          <span style="color:var(--muted);font-size:12px;">${escHtml(r.time_start_iso)} &rarr; ${escHtml(r.time_end_iso)}</span>
        </div>
      </div>
      <div style="text-align:right;">
        <span class="action-pill ${actionCls}">Suggested: ${escHtml(action)}</span>
        <div style="font-size:11px;color:var(--muted);margin-top:3px;">Analyst suggestion (not auto-blocked)</div>
      </div>
    </div>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Ring Size</div><div class="val">${Number(r.size)}</div></div>
      <div class="kpi"><div class="lbl">₹ at Risk</div><div class="val" style="color:var(--danger)">${fmtINR(r.total_amount_inr)}</div></div>
      <div class="kpi"><div class="lbl">Median Score</div><div class="val" style="color:var(--warn)">${Number(r.median_score).toFixed(3)}</div></div>
      <div class="kpi"><div class="lbl">Span (Hours)</div><div class="val">${Number(r.span_hours)}h</div></div>
      <div class="kpi"><div class="lbl">Peak in 24h</div><div class="val" style="color:var(--ok)">${Number(r.peak_24h_count)}</div></div>
    </div>
    <div class="split">
      <div class="box">
        <h2><span>Bipartite Entity Graph</span><span style="color:var(--muted);font-weight:400;font-size:11px;">Strongest hub highlighted</span></h2>
        <div class="svg-wrap"><svg id="graph" viewBox="0 0 640 340"></svg></div>
        <div class="legend">
          <span><i class="dot" style="background:${COLOR.app}"></i>Application</span>
          <span><i class="dot" style="background:${COLOR.device}"></i>Shared Device</span>
          <span><i class="dot" style="background:${COLOR.sim}"></i>Shared SIM</span>
          <span><i class="dot" style="background:${COLOR.payout}"></i>Shared Payout</span>
          <span>&mdash; Solid: Hard Link</span>
          <span>- - Dashed: Soft Link</span>
        </div>
      </div>
      <div class="box">
        <h2>Why Was This Ring Flagged?</h2>
        <ul class="reasons">${r.top_reasons.map(t => `<li>${escHtml(t)}</li>`).join("")}</ul>
        ${r.counter_signal ? `<div class="counter-box"><b>Counter-signal to check:</b> ${escHtml(r.counter_signal)}</div>` : ""}
        <h2 style="margin-top:16px;">Submission Burst Timeline</h2>
        <svg id="timeline" viewBox="0 0 420 140"></svg>
      </div>
    </div>
    <div class="box">
      <h2>Ring Applications (${Number(r.size)})</h2>
      <table>
        <thead><tr><th>App ID</th><th>Timestamp (UTC)</th><th>Amount</th><th>Score</th><th>PIN</th><th>IFSC</th><th>Channel</th></tr></thead>
        <tbody>
          ${r.timeline.map(t => `
            <tr>
              <td><b>${escHtml(t.application_id)}</b></td>
              <td>${escHtml(t.ts_iso)}</td>
              <td>${fmtINR(t.amount)}</td>
              <td>${Number(t.score).toFixed(4)}</td>
              <td>${escHtml(t.pin_code)}</td>
              <td>${escHtml(t.ifsc)}</td>
              <td>${escHtml(t.channel)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
  drawGraph(r);
  drawTimeline(r);
}

function drawGraph(r) {
  const svg = document.getElementById("graph");
  const apps = r.nodes.filter(n => n.type === "app");
  const ents = r.nodes.filter(n => n.type !== "app");
  const W = Math.max(640, apps.length * 46, ents.length * 100);
  const H = 340;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.style.width = `${W}px`;
  const pos = {};

  const appY = ents.length ? 85 : 170;
  apps.forEach((n, i) => {
    const x = apps.length === 1 ? W / 2 : 55 + (i * (W - 110)) / (apps.length - 1);
    pos[n.id] = { x, y: appY + (i % 2 === 0 ? -16 : 16) };
  });
  ents.forEach((n, i) => {
    const x = ents.length === 1 ? W / 2 : 95 + (i * (W - 190)) / (ents.length - 1);
    pos[n.id] = { x, y: 248 + (i % 2 === 0 ? 12 : -12) };
  });

  const strongId = r.strongest_entity_id || "";
  let html = "";
  r.edges.forEach(e => {
    const a = pos[e.source], b = pos[e.target];
    if (!a || !b) return;
    const touchesStrong = strongId && (e.source === strongId || e.target === strongId);
    const dim = strongId && !touchesStrong;
    const stroke = touchesStrong ? "#f8fafc" : (e.kind === "hard" ? "#64748b" : "#fbbf24");
    const op = dim ? 0.25 : 0.95;
    const sw = touchesStrong ? 2.4 : (e.kind === "hard" ? 1.8 : 1.5);
    const dash = e.kind === "soft" ? 'stroke-dasharray="5,4"' : "";
    html += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="${stroke}" stroke-opacity="${op}" stroke-width="${sw}" ${dash}><title>${escHtml(e.label)} (w=${Number(e.weight)})</title></line>`;
  });
  r.nodes.forEach(n => {
    const p = pos[n.id];
    const isStrong = strongId && n.id === strongId;
    const isDimEnt = strongId && n.type !== "app" && !isStrong;
    const rad = isStrong ? 19 : (n.type === "app" ? 11 : 13);
    const op = isDimEnt ? 0.35 : 1.0;
    const ringStroke = isStrong ? "#f8fafc" : "#0f172a";
    const ringWidth = isStrong ? 3 : 2;
    html += `<circle cx="${p.x}" cy="${p.y}" r="${rad}" fill="${COLOR[n.type] || '#94a3b8'}" fill-opacity="${op}" stroke="${ringStroke}" stroke-width="${ringWidth}"><title>${escHtml(n.label)}${n.score !== undefined ? ' | score=' + Number(n.score).toFixed(3) : ''}${isStrong ? ' (Strongest shared hub)' : ''}</title></circle>`;
    const dy = n.type === "app" ? -16 : (isStrong ? 30 : 25);
    html += `<text x="${p.x}" y="${p.y + dy}" fill="${isStrong ? '#f8fafc' : '#cbd5e1'}" fill-opacity="${op}" font-weight="${isStrong ? '700' : '400'}" font-size="${isStrong ? '10.5' : '9.5'}" text-anchor="middle">${escHtml(n.label)}</text>`;
  });
  svg.innerHTML = html;
}

function drawTimeline(r) {
  const svg = document.getElementById("timeline");
  const pts = r.timeline.filter(t => t.ts_iso !== "unknown" && Number.isFinite(t.ts_min));
  if (!pts.length) { svg.innerHTML = ""; return; }
  const tMin = Math.min(...pts.map(p => p.ts_min));
  const tMax = Math.max(...pts.map(p => p.ts_min));
  const span = Math.max(1, tMax - tMin);
  const aMax = Math.max(1, ...pts.map(p => p.amount));
  let html = `<line x1="22" y1="115" x2="398" y2="115" stroke="#475569" stroke-width="1"/>`;
  pts.forEach(p => {
    const x = 28 + ((p.ts_min - tMin) / span) * 364;
    const h = 14 + (p.amount / aMax) * 82;
    const y = 115 - h;
    html += `<rect x="${x - 4}" y="${y}" width="8" height="${h}" rx="2" fill="#38bdf8" opacity="0.88"><title>${escHtml(p.application_id)} · ${escHtml(p.ts_iso)} · ${fmtINR(p.amount)}</title></rect>`;
  });
  html += `<text x="22" y="132" fill="#94a3b8" font-size="9">${escHtml(pts[0].ts_iso.slice(5, 16))}</text>`;
  html += `<text x="398" y="132" fill="#94a3b8" font-size="9" text-anchor="end">${escHtml(pts[pts.length - 1].ts_iso.slice(5, 16))}</text>`;
  svg.innerHTML = html;
}

document.getElementById("ringList").addEventListener("click", (ev) => {
  const item = ev.target.closest(".ring-item");
  if (item && item.dataset.ringId) selectRing(item.dataset.ringId);
});
document.getElementById("search").addEventListener("input", renderList);
document.getElementById("sortBy").addEventListener("change", renderList);

const initialSorted = getSortedRings();
if (initialSorted.length) activeId = initialSorted[0].ring_id;
renderList();
if (activeId) selectRing(activeId);
</script>
</body>
</html>
"""


def build_payload(input_csv: str, scores_csv: str) -> dict:
    rows, _ = pipeline_run.load_applications(input_csv)
    apps = pipeline_run.to_app_records(rows)
    soft_edges = pipeline_run._optional_soft_edges(rows, apps)
    pruned = clustering.prune_identity_graph(apps, soft_edges)
    score_map, ring_map = explainer._load_scores_csv(scores_csv)
    scores = [score_map.get(a.application_id, 0.0) for a in apps]
    ring_ids = [ring_map.get(a.application_id, "") for a in apps]
    dossiers = explainer.explain_rings(apps, pruned, scores, ring_ids)
    return {
        "total_applications": len(apps),
        "total_rings": len(dossiers),
        "total_flagged_apps": sum(d["size"] for d in dossiers),
        "total_exposure_inr": round(sum(d["total_amount_inr"] for d in dossiers), 2),
        "rings": dossiers,
    }


def _safe_json_for_html(payload: dict) -> str:
    """Serialize JSON safely for inline <script> embedding (prevents </script> XSS breakout)."""
    raw = json.dumps(payload, ensure_ascii=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_dashboard_html(payload: dict) -> str:
    return HTML_PAGE.replace("__PAYLOAD__", _safe_json_for_html(payload))


def make_handler(rendered_html: bytes):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline';",
            )
            self.send_header("Content-Length", str(len(rendered_html)))
            self.end_headers()
            self.wfile.write(rendered_html)

        def log_message(self, format, *args):
            return
    return Handler


def main():
    ap = argparse.ArgumentParser(description="Launch the local 30-second Analyst Ring View UI.")
    ap.add_argument("--input", default=os.path.join(REPO_ROOT, "testcases", "applications.csv"))
    ap.add_argument("--scores", required=True, help="Path to scores.csv generated by run.py")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--static-out", default="", help="Optional path to export standalone HTML without starting server")
    args = ap.parse_args()

    payload = build_payload(args.input, args.scores)
    rendered_str = render_dashboard_html(payload)
    if args.static_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.static_out)), exist_ok=True)
        with open(args.static_out, "w", encoding="utf-8") as f:
            f.write(rendered_str)
        print(f"Wrote static Ring View HTML ({payload['total_rings']} rings) to {args.static_out}")
        return
    rendered = rendered_str.encode("utf-8")

    server = HTTPServer(("127.0.0.1", args.port), make_handler(rendered))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Ring View UI running at {url} ({payload['total_rings']} rings). Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
