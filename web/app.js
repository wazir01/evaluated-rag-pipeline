// ===== EvalRAG dashboard logic =====
const $ = (s) => document.querySelector(s);
const COLORS = {
  vector: "#6366f1",
  bm25: "#14b8a6",
  hybrid: "#f59e0b",
  hybrid_mmr: "#f43f5e",
};
const STRAT_ORDER = ["vector", "bm25", "hybrid", "hybrid_mmr"];
let LABELS = {};          // key -> label
let lastResult = null;    // final eval payload
let curMetric = "hit_rate";

// ---------- status ----------
async function loadStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    LABELS = {};
    (s.strategies || []).forEach((x) => (LABELS[x.key] = x.label));

    const pill = $("#ollama-pill");
    if (s.ollama) { pill.textContent = "online"; pill.className = "pill pill-ok"; }
    else { pill.textContent = "offline"; pill.className = "pill pill-bad"; }

    $("#side-model").textContent = s.chat_model || "—";
    $("#side-embed").textContent = s.embed_model || "—";
    $("#side-chunks").textContent = (s.chunks || 0) + " chunks";

    $("#kpi-chunks").textContent = s.chunks || 0;
    $("#kpi-sources").textContent = (s.sources && s.sources.length)
      ? s.sources.join(" · ") : "no index yet";
    $("#kpi-dataset").textContent = s.dataset_size || 0;
    $("#kpi-strats").textContent = (s.strategies || []).length || 4;

    // strategy dropdown
    const sel = $("#pg-strategy");
    sel.innerHTML = (s.strategies || [])
      .map((x) => `<option value="${x.key}">${x.label}</option>`).join("");
    sel.value = "hybrid_mmr";

    // model dropdown
    const msel = $("#pg-model");
    const models = s.models && s.models.length ? s.models : [s.chat_model];
    msel.innerHTML = models.filter(Boolean)
      .map((m) => `<option value="${m}">${m}</option>`).join("");
    if (s.chat_model) msel.value = s.chat_model;

    $("#btn-run").disabled = !s.ollama || (s.chunks || 0) === 0;
  } catch (e) {
    $("#ollama-pill").textContent = "error";
    $("#ollama-pill").className = "pill pill-bad";
  }
}

// ---------- build index ----------
$("#btn-build").addEventListener("click", async () => {
  const b = $("#btn-build");
  b.disabled = true; b.textContent = "Building…";
  try {
    const r = await fetch("/api/ingest", { method: "POST" });
    const d = await r.json();
    await loadStatus();
  } catch (e) { alert("Build failed: " + e); }
  b.disabled = false; b.textContent = "Build index";
});

// ---------- run evaluation (NDJSON stream) ----------
$("#btn-run").addEventListener("click", runEval);

async function runEval() {
  const run = $("#btn-run");
  run.disabled = true;
  run.innerHTML = '<span class="spin"></span>Evaluating…';
  $("#progress").classList.remove("hidden");
  setProgress(0, "Starting…");

  try {
    const resp = await fetch("/api/evaluate?answers=true&answer_strategy=hybrid_mmr");
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error || ("HTTP " + resp.status));
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const line of lines) {
        if (line.trim()) handleEvent(JSON.parse(line));
      }
    }
  } catch (e) {
    setProgress(100, "Error: " + e.message);
    run.disabled = false; run.textContent = "Run evaluation";
    return;
  }

  setProgress(100, "Complete");
  setTimeout(() => $("#progress").classList.add("hidden"), 900);
  run.disabled = false; run.textContent = "Run evaluation";
}

function setProgress(pct, label) {
  $("#progress-fill").style.width = pct + "%";
  $("#progress-pct").textContent = Math.round(pct) + "%";
  if (label) $("#progress-label").textContent = label;
}

function handleEvent(ev) {
  if (ev.type === "progress") {
    setProgress((ev.step / ev.total) * 100,
      (ev.phase === "answers" ? "Generating answers · " : "Retrieving · ") + ev.label);
  } else if (ev.type === "retrieval_done") {
    renderWinner(ev.winner, ev.winner_label);
    renderBars(ev.retrieval, ev.winner);
    renderTable(ev.retrieval);
  } else if (ev.type === "answers_done") {
    renderAnswers(ev.answers);
  } else if (ev.type === "done") {
    lastResult = ev;
  }
}

// ---------- winner KPI ----------
function renderWinner(key, label) {
  $("#kpi-winner").textContent = label;
  $("#kpi-winner-foot").textContent = "best hit-rate, then MRR";
}

// ---------- comparison bars ----------
function renderBars(retrieval, winner) {
  lastResult = lastResult || {};
  lastResult.retrieval = retrieval;
  lastResult.winner = winner;
  drawBars();
  // legend
  $("#legend").innerHTML = STRAT_ORDER.filter((k) => retrieval[k]).map((k) =>
    `<span class="legend-item"><span class="legend-dot" style="background:${COLORS[k]}"></span>${retrieval[k].label}</span>`
  ).join("");
}

function drawBars() {
  if (!lastResult || !lastResult.retrieval) return;
  const R = lastResult.retrieval;
  const el = $("#bars");
  el.innerHTML = STRAT_ORDER.filter((k) => R[k]).map((k) => {
    const v = R[k][curMetric];
    const win = k === lastResult.winner ? " win" : "";
    return `
      <div class="bar-row${win}">
        <div class="bar-name">${R[k].label}</div>
        <div class="bar-track"><div class="bar-fill" style="background:${COLORS[k]}"></div></div>
        <div class="bar-val">${v.toFixed(2)}</div>
      </div>`;
  }).join("");
  // animate widths after paint
  requestAnimationFrame(() => {
    const rows = el.querySelectorAll(".bar-row");
    rows.forEach((row, i) => {
      const k = STRAT_ORDER.filter((x) => R[x])[i];
      row.querySelector(".bar-fill").style.width = (R[k][curMetric] * 100) + "%";
    });
  });
}

document.querySelectorAll(".tab").forEach((t) => {
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    curMetric = t.dataset.metric;
    drawBars();
  });
});

// ---------- per-question table ----------
function renderTable(retrieval) {
  const keys = STRAT_ORDER.filter((k) => retrieval[k]);
  const rows = retrieval[keys[0]].per_q;
  const thead = `<tr><th class="q">Question</th>${keys.map((k) =>
    `<th>${retrieval[k].label}</th>`).join("")}</tr>`;
  const body = rows.map((_, i) => {
    const q = rows[i].question;
    const cells = keys.map((k) => {
      const r = retrieval[k].per_q[i].rank;
      let cls = "miss", txt = "—";
      if (r === 1) { cls = "r1"; txt = "1"; }
      else if (r === 2 || r === 3) { cls = "r" + r; txt = r; }
      else if (r > 0) { cls = "rk"; txt = r; }
      return `<td><span class="rank ${cls}">${txt}</span></td>`;
    }).join("");
    return `<tr><td class="q">${esc(q)}</td>${cells}</tr>`;
  }).join("");
  $("#perq-table").innerHTML = `<thead>${thead}</thead><tbody>${body}</tbody>`;
}

// ---------- answer quality ----------
function renderAnswers(a) {
  $("#acc-strat").textContent = "strategy: " + a.label;
  const pct = Math.round(a.accuracy * 100);
  $("#gauge-num").textContent = pct + "%";
  const C = 327; // 2πr, r=52
  $("#gauge-fg").style.strokeDashoffset = C * (1 - a.accuracy);
  $("#gauge-fg").style.stroke = a.accuracy >= 0.8 ? "#16a34a"
    : a.accuracy >= 0.5 ? "#f59e0b" : "#e11d48";

  $("#acc-list").innerHTML = a.rows.map((row) => `
    <div class="acc-item">
      <div class="acc-q">${esc(row.question)}
        <span class="badge ${row.correct ? "badge-ok" : "badge-bad"}">${row.correct ? "✓ correct" : "✗ miss"}</span>
      </div>
      <div class="acc-a"><b>expected:</b> ${esc(row.expected)}<br><b>answer:</b> ${esc(row.answer)}</div>
    </div>`).join("");
}

// ---------- playground ----------
$("#pg-go").addEventListener("click", askQuestion);
$("#pg-input").addEventListener("keydown", (e) => { if (e.key === "Enter") askQuestion(); });

async function askQuestion() {
  const q = $("#pg-input").value.trim();
  if (!q) return;
  const go = $("#pg-go");
  go.disabled = true; go.innerHTML = '<span class="spin"></span>Asking…';
  $("#pg-answer").textContent = "Retrieving and generating…";
  $("#pg-chunks").innerHTML = "";
  try {
    const r = await fetch("/api/query", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: q, strategy: $("#pg-strategy").value, model: $("#pg-model").value,
      }),
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    const badge = $("#pg-badge");
    badge.textContent = d.label; badge.classList.remove("hidden");
    $("#pg-answer").textContent = d.answer;
    $("#pg-chunks").innerHTML = (d.chunks || []).map((c) => `
      <div class="chunk">
        <div class="chunk-src">${esc(c.source)} · chunk ${c.chunk}</div>
        <div class="chunk-text">${esc(c.text)}</div>
      </div>`).join("");
  } catch (e) {
    $("#pg-answer").textContent = "Error: " + e.message;
  }
  go.disabled = false; go.textContent = "Ask";
}

// ---------- nav active state ----------
document.querySelectorAll(".nav-item").forEach((a) => {
  a.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach((x) => x.classList.remove("active"));
    a.classList.add("active");
  });
});

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

loadStatus();
