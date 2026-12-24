// Dashboard logic: status, repos, ingest jobs, and the chat.
// All text from repos and the model is inserted as text or escaped first,
// never as raw HTML.

const $ = (id) => document.getElementById(id);

const state = {
  repos: [],
  selectedRepo: null,          // null = all repositories
  jobsSeen: new Map(),         // job id -> last status, to refresh repos when one finishes
  busy: false,
  msgCount: 0,
};

// ---------------------------------------------------------------- helpers

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res;
}

// Minimal, safe Markdown: code blocks, inline code, bold, citations [n].
function renderAnswer(text, msgId) {
  const parts = text.split(/```/);
  let html = "";
  parts.forEach((part, i) => {
    if (i % 2 === 1) {
      const body = part.replace(/^[\w+-]*\n/, "").replace(/\n+$/, "");  // drop language name and trailing newlines
      html += `<pre><code>${escapeHtml(body)}</code></pre>`;
    } else {
      // Line breaks right next to a code block would add big gaps around it.
      if (i > 0) part = part.replace(/^\n+/, "");
      if (i < parts.length - 1) part = part.replace(/\n+$/, "");
      let t = escapeHtml(part);
      t = t.replace(/`([^`\n]+)`/g, "<code>$1</code>");
      t = t.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      t = t.replace(/\[(\d{1,2})\]/g, `<a class="cite" href="#src-${msgId}-$1" data-src="src-${msgId}-$1">[$1]</a>`);
      t = t.replace(/\n/g, "<br>");
      html += t;
    }
  });
  return html;
}

// ---------------------------------------------------------------- status & settings

async function loadStatus() {
  try {
    const s = await (await api("/api/status")).json();
    const dot = $("status-dot"), text = $("status-text");
    if (s.ollama.ok) {
      dot.className = "dot ok";
      text.textContent = `Ollama connected · ${s.ollama.models.length} model(s)`;
    } else {
      dot.className = "dot err";
      text.textContent = "Ollama not running: start it with `ollama serve`";
    }

    const embedSel = $("embed-model");
    if (!embedSel.options.length) {
      for (const m of s.embed_models) {
        embedSel.append(el("option", { value: m.key, text: `${m.key} (${m.size})`, title: m.summary }));
      }
      embedSel.value = localStorage.getItem("embedModel") || s.default_embed_model;
    }

    const llmSel = $("llm-model");
    const current = llmSel.value || localStorage.getItem("llm") || s.default_llm;
    llmSel.replaceChildren();
    const names = s.ollama.models.length ? s.ollama.models : [s.default_llm];
    for (const name of names) llmSel.append(el("option", { value: name, text: name }));
    if (!names.includes(current)) llmSel.append(el("option", { value: current, text: `${current} (not downloaded)` }));
    llmSel.value = current;
  } catch (e) {
    $("status-dot").className = "dot err";
    $("status-text").textContent = "Backend not reachable";
  }
}

$("embed-model").addEventListener("change", (e) => {
  localStorage.setItem("embedModel", e.target.value);
  renderRepos();
});
$("llm-model").addEventListener("change", (e) => localStorage.setItem("llm", e.target.value));

// ---------------------------------------------------------------- repos

async function loadRepos() {
  try {
    state.repos = await (await api("/api/repos")).json();
  } catch { state.repos = []; }
  renderRepos();
}

function renderRepos() {
  const list = $("repos");
  const model = $("embed-model").value;
  list.replaceChildren();
  if (!state.repos.length) {
    list.append(el("li", { class: "empty", text: "No repositories yet. Add one above." }));
    updateScope();
    return;
  }
  const option = (value, name, meta, badges, available) => {
    const input = el("input", { type: "radio", name: "repo", value: value ?? "" });
    input.checked = (state.selectedRepo ?? "") === (value ?? "");
    input.addEventListener("change", () => { state.selectedRepo = value; updateScope(); });
    return el("li", {},
      el("label", { class: `repo${available ? "" : " unavailable"}` },
        input,
        el("div", {},
          el("div", { class: "repo-name", text: name }),
          meta ? el("div", { class: "repo-meta", text: meta }) : null,
          badges)));
  };
  list.append(option(null, "All repositories", `${state.repos.length} repo(s)`, null, true));
  for (const r of state.repos) {
    const badges = el("div", {});
    for (const m of r.models) badges.append(el("span", { class: `badge${m === model ? " active" : ""}`, text: m }));
    if (!r.models.includes(model)) badges.append(el("span", { class: "badge", text: `not embedded with ${model}` }));
    list.append(option(r.repo, r.repo, `${r.chunks} chunks · ${r.branch || ""} @ ${r.commit}`, badges, r.models.includes(model)));
  }
  updateScope();
}

function updateScope() {
  $("scope").textContent = `Searching: ${state.selectedRepo || "all repositories"} · embeddings: ${$("embed-model").value}`;
}

// ---------------------------------------------------------------- ingest jobs

$("ingest-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const url = $("repo-url").value.trim();
  const err = $("ingest-error");
  err.hidden = true;
  $("ingest-btn").disabled = true;
  try {
    await api("/api/ingest", { method: "POST", body: JSON.stringify({ url, model: $("embed-model").value }) });
    $("repo-url").value = "";
    await loadJobs();
  } catch (ex) {
    err.textContent = ex.message;
    err.hidden = false;
  } finally {
    $("ingest-btn").disabled = false;
  }
});

async function loadJobs() {
  let jobs = [];
  try { jobs = await (await api("/api/jobs")).json(); } catch { return; }
  const list = $("jobs");
  list.replaceChildren();
  let finishedOne = false;
  for (const j of jobs) {
    const prev = state.jobsSeen.get(j.id);
    if (prev && prev !== j.status && (j.status === "done" || j.status === "error")) finishedOne = true;
    state.jobsSeen.set(j.id, j.status);

    const running = j.status === "ingesting" || j.status === "embedding" || j.status === "queued";
    const bar = el("div", { class: `bar${running && !j.total ? " indeterminate" : ""}` }, el("div"));
    if (j.total) bar.firstChild.style.width = `${Math.round((100 * j.done) / j.total)}%`;
    if (j.status === "done") bar.firstChild.style.width = "100%";

    list.append(el("li", { class: "job" },
      el("div", { class: "job-head" },
        el("span", { class: "job-repo", text: j.repo || j.url }),
        el("span", { class: `job-state ${j.status}`, text: j.status })),
      j.status === "error" ? null : bar,
      el("div", { class: "job-msg", text: j.message })));
  }
  if (finishedOne) loadRepos();
}

// ---------------------------------------------------------------- chat

function addMessage(role) {
  $("welcome")?.remove();
  const id = ++state.msgCount;
  const bubble = el("div", { class: "bubble" });
  const msg = el("div", { class: `msg ${role}` }, bubble);
  $("messages").append(msg);
  return { id, msg, bubble };
}

function scrollToBottom() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}

function renderSources(msg, id, sources) {
  if (!sources.length) return;
  const wrap = el("div", { class: "sources" }, el("div", { class: "sources-title", text: "Sources" }));
  for (const s of sources) {
    wrap.append(el("details", { class: "source", id: `src-${id}-${s.n}` },
      el("summary", {},
        el("span", { class: "n", text: `[${s.n}]` }),
        el("span", { class: "label", text: s.label }),
        s.note ? el("span", { class: "score", text: s.note }) : null,
        el("span", { class: "score", text: `score ${s.score.toFixed(3)}` }),
        s.url ? el("a", { class: "score", href: s.url, target: "_blank", rel: "noopener",
                          text: "GitHub", onclick: (e) => e.stopPropagation() }) : null),
      el("pre", {}, el("code", { text: s.text }))));
  }
  msg.append(wrap);
}

async function ask(question) {
  if (state.busy || !question.trim()) return;
  state.busy = true;
  $("ask-btn").disabled = true;

  addMessage("user").bubble.textContent = question;
  const { id, msg, bubble } = addMessage("assistant");
  bubble.innerHTML = '<span class="thinking">Searching the code and thinking… (on a CPU this can take a minute or two)</span>';
  scrollToBottom();

  let answer = "";
  let pending = false;
  const redraw = () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { bubble.innerHTML = renderAnswer(answer, id); pending = false; scrollToBottom(); });
  };

  try {
    const res = await api("/api/ask", {
      method: "POST",
      body: JSON.stringify({
        question,
        repo: state.selectedRepo,
        model: $("embed-model").value,
        llm: $("llm-model").value,
        k: Number($("top-k").value) || 6,
      }),
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.type === "sources") renderSources(msg, id, ev.sources);
        else if (ev.type === "token") { answer += ev.text; redraw(); }
        else if (ev.type === "error") throw new Error(ev.message);
      }
    }
    if (!answer) bubble.textContent = "(The model returned an empty answer.)";
  } catch (e) {
    bubble.classList.add("error");
    bubble.textContent = e.message;
  } finally {
    state.busy = false;
    $("ask-btn").disabled = false;
    scrollToBottom();
  }
}

// Clicking a citation [n] opens and highlights that source.
$("messages").addEventListener("click", (e) => {
  const link = e.target.closest(".cite");
  if (!link) return;
  e.preventDefault();
  const src = document.getElementById(link.dataset.src);
  if (!src) return;
  src.open = true;
  src.scrollIntoView({ behavior: "smooth", block: "center" });
  src.classList.add("flash");
  setTimeout(() => src.classList.remove("flash"), 1200);
});

$("ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("question").value;
  $("question").value = "";
  ask(q);
});

$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("ask-form").requestSubmit();
  }
});

document.querySelectorAll(".example").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));

// ---------------------------------------------------------------- start

(async () => {
  await loadStatus();
  await loadRepos();
  await loadJobs();
  setInterval(loadJobs, 2000);
  setInterval(loadStatus, 15000);
})();
