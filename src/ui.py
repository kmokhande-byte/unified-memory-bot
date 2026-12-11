"""Self-contained, zero-CDN Memory Explorer HTML/CSS/JS UI."""

from __future__ import annotations

import html


def render_ui_html(version: str) -> str:
    """Return a self-contained HTML page for the Unified Memory Bot Explorer."""
    safe_version = html.escape(str(version), quote=True)
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Unified Memory Explorer v{safe_version}</title>
<style>
  :root {{
    --bg: #0d1117;
    --surface: #161b22;
    --surface-2: #1f2630;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --accent-2: #3fb950;
    --warn: #d29922;
    --danger: #f85149;
    --radius: 10px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  [data-theme="light"] {{
    --bg: #f6f8fa;
    --surface: #ffffff;
    --surface-2: #f0f3f6;
    --border: #d0d7de;
    --text: #1f2328;
    --muted: #656d76;
    --accent: #0969da;
    --accent-2: #1a7f37;
    --warn: #9a6700;
    --danger: #cf222e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 24px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 10;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 1.05rem;
  }}
  .badge {{
    font-family: var(--mono);
    font-size: 0.75rem;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--accent);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  select, input, textarea, button {{
    font-family: inherit;
    font-size: 0.9rem;
    color: var(--text);
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 11px;
  }}
  button {{
    cursor: pointer;
    font-weight: 600;
  }}
  button.primary {{
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }}
  button.secondary:hover {{
    border-color: var(--accent);
  }}
  main {{
    max-width: 1200px;
    margin: 0 auto;
    padding: 20px 24px 48px;
    display: grid;
    gap: 20px;
  }}
  .auth-bar {{
    display: none;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding: 12px 16px;
    background: var(--surface);
    border: 1px solid var(--warn);
    border-radius: var(--radius);
  }}
  .auth-bar.visible {{ display: flex; }}
  .auth-bar input {{ flex: 1; min-width: 220px; font-family: var(--mono); }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
  }}
  .card-label {{
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }}
  .card-value {{
    font-size: 1.55rem;
    font-weight: 700;
    margin-top: 6px;
    font-family: var(--mono);
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 20px;
  }}
  section.panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  section.panel h2 {{
    margin: 0;
    font-size: 1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .row {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .row > input[type="text"], .row > input[type="search"] {{
    flex: 1;
    min-width: 180px;
  }}
  textarea {{
    width: 100%;
    min-height: 90px;
    resize: vertical;
  }}
  .list {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    max-height: 420px;
    overflow-y: auto;
  }}
  .item {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .item-meta {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.78rem;
    color: var(--muted);
    font-family: var(--mono);
  }}
  .item-body {{
    white-space: pre-wrap;
    word-break: break-word;
    font-size: 0.92rem;
  }}
  .timeline {{
    border-left: 2px solid var(--border);
    margin-left: 8px;
    padding-left: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .tl-node {{
    position: relative;
  }}
  .tl-node::before {{
    content: "";
    position: absolute;
    left: -20px;
    top: 6px;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
  }}
  .tl-node.superseded::before {{
    background: var(--muted);
  }}
  .status {{
    font-size: 0.85rem;
    color: var(--muted);
  }}
  .status.err {{ color: var(--danger); }}
  .status.ok {{ color: var(--accent-2); }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Unified Memory Explorer</span>
    <span class="badge">v{safe_version}</span>
  </div>
  <div class="controls">
    <label for="ns-select" class="status">Namespace:</label>
    <select id="ns-select">
      <option value="default">default</option>
    </select>
    <button id="btn-refresh" class="secondary" type="button">Refresh</button>
    <button id="btn-export" class="secondary" type="button">Export JSONL</button>
    <button id="btn-theme" class="secondary" type="button">Toggle Theme</button>
  </div>
</header>

<main>
  <div id="auth-bar" class="auth-bar" role="region" aria-label="Bearer Token Authentication">
    <span>Authentication required (401):</span>
    <input id="token-input" type="password" placeholder="Enter Bearer token" autocomplete="off" />
    <button id="btn-token-save" class="primary" type="button">Apply Token</button>
    <button id="btn-token-clear" class="secondary" type="button">Clear</button>
  </div>

  <div class="cards">
    <div class="card">
      <div class="card-label">Active Memories</div>
      <div class="card-value" id="stat-active">-</div>
    </div>
    <div class="card">
      <div class="card-label">Superseded Lineage</div>
      <div class="card-value" id="stat-superseded">-</div>
    </div>
    <div class="card">
      <div class="card-label">Embedding Backend</div>
      <div class="card-value" id="stat-backend">-</div>
    </div>
    <div class="card">
      <div class="card-label">DB Size</div>
      <div class="card-value" id="stat-dbsize">-</div>
    </div>
  </div>

  <div class="grid-2">
    <section class="panel">
      <h2>Hybrid Search Playground</h2>
      <form id="search-form" class="row">
        <input id="search-q" type="search" placeholder="Search memories (semantic + FTS)..." required />
        <input id="search-k" type="number" min="1" max="50" value="8" style="width: 76px;" title="Top K" />
        <button class="primary" type="submit">Search</button>
      </form>
      <div id="search-status" class="status"></div>
      <div id="search-results" class="list"></div>
    </section>

    <section class="panel">
      <h2>Add / Distill Memory</h2>
      <form id="add-form" style="display:flex; flex-direction:column; gap:10px;">
        <textarea id="add-content" placeholder="Enter memory text or conversation snippet to store or distill..." required></textarea>
        <div class="row" style="align-items:center;">
          <input id="add-tags" type="text" placeholder="Tags (comma-separated, optional)" />
          <label style="display:flex; align-items:center; gap:6px; font-size:0.88rem;">
            <input id="add-distill" type="checkbox" /> Distill
          </label>
          <button class="primary" type="submit">Save Memory</button>
        </div>
        <div id="add-status" class="status"></div>
      </form>
    </section>
  </div>

  <div class="grid-2">
    <section class="panel">
      <h2>Active Memories <span id="memories-count" class="badge">0</span></h2>
      <div id="memories-status" class="status"></div>
      <div id="memories-list" class="list"></div>
    </section>

    <section class="panel">
      <h2>Lineage Timeline</h2>
      <form id="lineage-form" class="row">
        <input id="lineage-id" type="text" placeholder="Memory ID" required />
        <button class="secondary" type="submit">Load Lineage</button>
      </form>
      <div id="lineage-status" class="status"></div>
      <div id="lineage-timeline" class="timeline"></div>
    </section>
  </div>
</main>

<script>
(() => {{
  const THEME_KEY = "umb_theme";
  const TOKEN_KEY = "umb_bearer_token";
  const $ = (id) => document.getElementById(id);

  function applyTheme(theme) {{
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
  }}
  applyTheme(localStorage.getItem(THEME_KEY) || "dark");
  $("btn-theme").addEventListener("click", () => {{
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  }});

  function getToken() {{
    return sessionStorage.getItem(TOKEN_KEY) || "";
  }}
  function showAuthBar(show) {{
    $("auth-bar").classList.toggle("visible", Boolean(show));
  }}
  $("btn-token-save").addEventListener("click", () => {{
    const val = $("token-input").value.trim();
    if (val) {{
      sessionStorage.setItem(TOKEN_KEY, val);
      showAuthBar(false);
      refreshAll();
    }}
  }});
  $("btn-token-clear").addEventListener("click", () => {{
    sessionStorage.removeItem(TOKEN_KEY);
    $("token-input").value = "";
  }});

  async function apiFetch(path, options = {{}}) {{
    const headers = Object.assign({{}}, options.headers || {{}});
    const token = getToken();
    if (token) headers["Authorization"] = "Bearer " + token;
    if (options.body && !headers["Content-Type"]) {{
      headers["Content-Type"] = "application/json";
    }}
    const res = await fetch(path, Object.assign({{}}, options, {{ headers }}));
    if (res.status === 401) {{
      showAuthBar(true);
      throw new Error("Unauthorized (401)");
    }}
    if (!res.ok) {{
      const txt = await res.text();
      throw new Error(res.status + " " + (txt || res.statusText));
    }}
    const ct = res.headers.get("content-type") || "";
    return ct.includes("application/json") ? res.json() : res.text();
  }}

  function esc(str) {{
    const d = document.createElement("div");
    d.textContent = str == null ? "" : String(str);
    return d.innerHTML;
  }}

  function formatBytes(bytes) {{
    if (bytes == null || isNaN(bytes)) return "-";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1048576).toFixed(2) + " MB";
  }}

  function currentNs() {{
    return $("ns-select").value || "default";
  }}

  async function loadStats() {{
    try {{
      const ns = encodeURIComponent(currentNs());
      const data = await apiFetch("/stats?namespace=" + ns);
      $("stat-active").textContent = data.active_memories ?? data.active_count ?? data.total_active ?? "-";
      $("stat-superseded").textContent = data.superseded_memories ?? data.superseded_count ?? data.lineage_count ?? "-";
      $("stat-backend").textContent = data.embedding_backend ?? data.embedder ?? data.backend ?? "-";
      $("stat-dbsize").textContent = data.db_size_human ?? (data.db_size_bytes != null ? formatBytes(data.db_size_bytes) : (data.db_size ?? "-"));
      if (Array.isArray(data.namespaces) && data.namespaces.length) {{
        const sel = $("ns-select");
        const prev = sel.value;
        const set = new Set(["default", ...data.namespaces]);
        sel.innerHTML = "";
        for (const n of set) {{
          const opt = document.createElement("option");
          opt.value = n;
          opt.textContent = n;
          sel.appendChild(opt);
        }}
        if (set.has(prev)) sel.value = prev;
      }}
    }} catch (err) {{
      $("stat-active").textContent = "err";
    }}
  }}

  function renderMemoryItem(m, showScore = false) {{
    const id = m.id ?? m.memory_id ?? "";
    const text = m.content ?? m.text ?? m.fact ?? JSON.stringify(m);
    const ns = m.namespace ?? currentNs();
    const score = showScore && m.score != null ? " | score: " + Number(m.score).toFixed(4) : "";
    const ts = m.created_at ?? m.updated_at ?? "";
    const div = document.createElement("div");
    div.className = "item";
    div.innerHTML = `
      <div class="item-meta">
        <span>#${{esc(id)}} [${{esc(ns)}}]${{esc(score)}}</span>
        <span>${{esc(ts)}}</span>
      </div>
      <div class="item-body">${{esc(text)}}</div>
      <div class="row">
        <button type="button" class="secondary" data-lineage-id="${{esc(id)}}">View Lineage</button>
      </div>
    `;
    div.querySelector("[data-lineage-id]").addEventListener("click", () => {{
      $("lineage-id").value = id;
      loadLineage(id);
    }});
    return div;
  }}

  async function loadMemories() {{
    $("memories-status").textContent = "Loading...";
    $("memories-status").className = "status";
    try {{
      const ns = encodeURIComponent(currentNs());
      const data = await apiFetch("/memories?namespace=" + ns);
      const items = Array.isArray(data) ? data : (data.memories || data.items || []);
      $("memories-count").textContent = String(items.length);
      const list = $("memories-list");
      list.innerHTML = "";
      if (!items.length) {{
        $("memories-status").textContent = "No active memories in this namespace.";
        return;
      }}
      $("memories-status").textContent = "";
      items.forEach((m) => list.appendChild(renderMemoryItem(m, false)));
    }} catch (err) {{
      $("memories-status").textContent = "Failed: " + err.message;
      $("memories-status").className = "status err";
    }}
  }}

  async function loadLineage(id) {{
    if (!id) return;
    $("lineage-status").textContent = "Loading lineage...";
    $("lineage-status").className = "status";
    const tl = $("lineage-timeline");
    tl.innerHTML = "";
    try {{
      const data = await apiFetch("/memories/" + encodeURIComponent(id) + "/lineage");
      const nodes = Array.isArray(data) ? data : (data.lineage || data.history || data.versions || []);
      if (!nodes.length) {{
        $("lineage-status").textContent = "No lineage entries found.";
        return;
      }}
      $("lineage-status").textContent = "";
      nodes.forEach((n) => {{
        const div = document.createElement("div");
        const sup = n.superseded || n.status === "superseded";
        div.className = "tl-node" + (sup ? " superseded" : "");
        const txt = n.content ?? n.text ?? JSON.stringify(n);
        const meta = [n.id ?? "", n.status ?? (sup ? "superseded" : "active"), n.created_at ?? ""].filter(Boolean).join(" | ");
        div.innerHTML = `<div class="item"><div class="item-meta"><span>${{esc(meta)}}</span></div><div class="item-body">${{esc(txt)}}</div></div>`;
        tl.appendChild(div);
      }});
    }} catch (err) {{
      $("lineage-status").textContent = "Failed: " + err.message;
      $("lineage-status").className = "status err";
    }}
  }}

  $("search-form").addEventListener("submit", async (e) => {{
    e.preventDefault();
    const q = $("search-q").value.trim();
    const k = Number($("search-k").value) || 8;
    if (!q) return;
    $("search-status").textContent = "Searching...";
    $("search-status").className = "status";
    const list = $("search-results");
    list.innerHTML = "";
    try {{
      let data;
      try {{
        data = await apiFetch("/memories/search", {{
          method: "POST",
          body: JSON.stringify({{ query: q, q, top_k: k, limit: k, namespace: currentNs() }})
        }});
      }} catch (postErr) {{
        if (String(postErr.message).startsWith("405")) {{
          data = await apiFetch("/memories/search?q=" + encodeURIComponent(q) + "&limit=" + k + "&namespace=" + encodeURIComponent(currentNs()));
        }} else {{
          throw postErr;
        }}
      }}
      const items = Array.isArray(data) ? data : (data.results || data.memories || []);
      $("search-status").textContent = items.length + " result(s)";
      items.forEach((m) => list.appendChild(renderMemoryItem(m, true)));
    }} catch (err) {{
      $("search-status").textContent = "Search failed: " + err.message;
      $("search-status").className = "status err";
    }}
  }});

  $("add-form").addEventListener("submit", async (e) => {{
    e.preventDefault();
    const content = $("add-content").value.trim();
    if (!content) return;
    const tags = $("add-tags").value.split(",").map((s) => s.trim()).filter(Boolean);
    const distill = $("add-distill").checked;
    $("add-status").textContent = "Saving...";
    $("add-status").className = "status";
    try {{
      await apiFetch("/memories", {{
        method: "POST",
        body: JSON.stringify({{ content, text: content, namespace: currentNs(), tags, distill }})
      }});
      $("add-content").value = "";
      $("add-status").textContent = "Saved successfully.";
      $("add-status").className = "status ok";
      refreshAll();
    }} catch (err) {{
      $("add-status").textContent = "Save failed: " + err.message;
      $("add-status").className = "status err";
    }}
  }});

  $("lineage-form").addEventListener("submit", (e) => {{
    e.preventDefault();
    loadLineage($("lineage-id").value.trim());
  }});

  $("btn-export").addEventListener("click", async () => {{
    try {{
      const ns = currentNs();
      const data = await apiFetch("/memories?namespace=" + encodeURIComponent(ns));
      const items = Array.isArray(data) ? data : (data.memories || data.items || []);
      const jsonl = items.map((m) => JSON.stringify(m)).join("\\n");
      const blob = new Blob([jsonl], {{ type: "application/x-ndjson" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "memories-" + ns + ".jsonl";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    }} catch (err) {{
      alert("Export failed: " + err.message);
    }}
  }});

  function refreshAll() {{
    loadStats();
    loadMemories();
  }}
  $("ns-select").addEventListener("change", refreshAll);
  $("btn-refresh").addEventListener("click", refreshAll);
  refreshAll();
}})();
</script>
</body>
</html>
"""
