"use strict";
// uniguard web interface. Two ways to run the same Python code:
//  - server mode (python -m uniguard ui): the page calls the local server's api/...;
//  - browser mode (the public demo, <html data-mode="browser">): the uniguard package runs in
//    this browser tab under Pyodide, so the text never leaves the visitor's computer.
// Pasted text is always inserted with textContent / text nodes, never as HTML.
(function () {
  const $ = (id) => document.getElementById(id);
  const AUTO_LIMIT = 30000;   // check automatically while typing below this length
  const MAX_ROWS = 400;       // findings listed in the table
  const BROWSER = document.documentElement.dataset.mode === "browser";
  const PYODIDE_VERSION = "314.0.8";
  const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v" + PYODIDE_VERSION + "/full/";
  const DOT = " " + String.fromCharCode(183) + " ";

  const KIND = {
    invisible: ["invisible character", "invisible characters"],
    bidi: ["text-direction control", "text-direction controls"],
    variation_selector: ["variation selector", "variation selectors"],
    tag: ["tag character", "tag characters"],
    filler: ["blank-looking filler", "blank-looking fillers"],
    space: ["unusual space", "unusual spaces"],
    control: ["control character", "control characters"],
    noncharacter: ["noncharacter", "noncharacters"],
    private_use: ["private-use character", "private-use characters"],
    unassigned: ["unassigned code point", "unassigned code points"],
    styled_letter: ["styled letter", "styled letters"],
    hidden_run: ["run of hidden characters", "runs of hidden characters"],
    combining_stack: ["stack of combining marks", "stacks of combining marks"],
    homoglyph: ["look-alike letter", "look-alike letters"],
    mixed_script: ["letter from another script", "letters from another script"],
    same_script_confusable: ["look-alike letter (same script)", "look-alike letters (same script)"],
  };
  const POLICY_TEXT = {
    minimal: "Removes hidden characters outside legitimate contexts, turns unusual spaces into normal ones and drops stray controls. Look-alike letters stay.",
    standard: "Everything minimal does, plus folding look-alike letters back to the text's own script and NFC normalization. The setting the paper recommends.",
    aggressive: "Ignores the context rules and applies NFKC. It removes everything suspicious, but also changes legitimate text such as Persian ZWNJ and emoji joiners.",
  };
  const SEV = { low: 0, medium: 1, high: 2 };

  const state = { result: null, policy: "standard", status: null, samples: [], timer: null, seq: 0, marks: {} };

  // ---------------------------------------------------------------- helpers
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  const fmt = (n) => Number(n).toLocaleString("en-US");
  function kindText(kind, n) {
    const k = KIND[kind] || [kind.replace(/_/g, " "), kind.replace(/_/g, " ")];
    return n === undefined ? k[0] : fmt(n) + " " + (n === 1 ? k[0] : k[1]);
  }
  function codepoints(s) {
    return Array.from(s).length;
  }

  async function api(path, body) {
    const opts = body === undefined ? {} : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    };
    const r = await fetch(path, opts);
    let data = null;
    try { data = await r.json(); } catch (e) { data = null; }
    if (!r.ok) throw new Error((data && data.error) || ("The server answered " + r.status + "."));
    return data;
  }

  function showError(msg) {
    const e = $("error");
    e.textContent = msg || "";
    e.hidden = !msg;
  }

  // ---------------------------------------------------------------- header and footer
  const darkQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  function currentTheme() {
    const t = document.documentElement.dataset.theme;
    if (t === "light" || t === "dark") return t;
    return darkQuery && darkQuery.matches ? "dark" : "light";
  }

  function paintThemeButton() {
    const dark = currentTheme() === "dark";
    const b = $("themeToggle");
    const label = dark ? "Switch to light theme" : "Switch to dark theme";
    b.classList.toggle("is-dark", dark);
    b.setAttribute("aria-label", label);
    b.title = label;
  }

  function toggleTheme() {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("uniguard-theme", next); } catch (e) { /* not remembered */ }
    paintThemeButton();
  }

  function paintMode() {
    const badge = $("modeBadge");
    badge.classList.toggle("server", !BROWSER);
    $("modeText").textContent = BROWSER ? "Runs in your browser" : "Running on this computer";
    badge.title = BROWSER
      ? "uniguard runs inside this page; your text never leaves this device."
      : "Served by python -m uniguard ui on this computer; your text is not sent anywhere else.";
    badge.hidden = false;
    // Already running locally: the header link to the set-up steps would only point back here.
    $("runLocal").hidden = !BROWSER;
    $("privacyLine").textContent = BROWSER
      ? "This page runs uniguard in your browser with Pyodide; your text is never uploaded."
      : "This page is served from your own computer; your text is not sent anywhere else.";
  }

  function paintBuildInfo(version) {
    $("buildInfo").textContent = "uniguard v" + version + DOT +
      (BROWSER ? "Python in your browser via Pyodide " + PYODIDE_VERSION : "local server (python -m uniguard ui)");
  }

  // ---------------------------------------------------------------- browser engine (Pyodide)
  let pyReady = null;

  function setEngineStatus(msg, busy) {
    const s = $("engineStatus");
    s.textContent = "";
    if (busy) s.appendChild(el("span", "spin"));
    if (msg) s.appendChild(document.createTextNode(msg));
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.crossOrigin = "anonymous";
      s.onload = resolve;
      s.onerror = () => reject(new Error("Could not load " + src));
      document.head.appendChild(s);
    });
  }

  function loadPython() {
    if (pyReady) return pyReady;
    pyReady = (async () => {
      setEngineStatus("Loading Python into this page (about 10 MB, first visit only)...", true);
      await loadScript(PYODIDE + "pyodide.js");
      const py = await loadPyodide({ indexURL: PYODIDE });
      const manifest = await (await fetch("py/manifest.json")).json();
      py.FS.mkdirTree("/home/pyodide/uniguard");
      for (const name of manifest.files) {
        const r = await fetch("py/uniguard/" + name);
        if (!r.ok) throw new Error("Could not load " + name);
        py.FS.writeFile("/home/pyodide/uniguard/" + name, await r.text());
      }
      py.runPython(["import sys", "sys.path.insert(0, '/home/pyodide')",
                    "from uniguard.view import analyze_json"].join(String.fromCharCode(10)));
      setEngineStatus("uniguard " + manifest.version + " is running in this page; your text is not uploaded.");
      return py;
    })();
    pyReady.catch((err) => {
      pyReady = null;
      setEngineStatus("");
      showError("Could not start Python in this browser: " + err.message);
    });
    return pyReady;
  }

  async function engineAnalyze(text, rules) {
    if (!BROWSER) return api("api/analyze", { text: text, rules: rules });
    const py = await loadPython();
    const fn = py.globals.get("analyze_json");
    try {
      return JSON.parse(fn(text, rules));
    } finally {
      fn.destroy();
    }
  }

  // ---------------------------------------------------------------- analysis
  async function analyze() {
    const text = $("text").value;
    const seq = ++state.seq;
    if (!text) {
      $("results").hidden = true;
      showError("");
      return;
    }
    const btn = $("analyze");
    btn.disabled = true;
    try {
      const res = await engineAnalyze(text, $("rules").value);
      if (seq !== state.seq) return;   // a newer request is on its way
      showError("");
      state.result = res;
      render(res);
    } catch (err) {
      if (seq === state.seq) showError(err.message);
    } finally {
      if (seq === state.seq) btn.disabled = false;
    }
  }

  function render(res) {
    $("results").hidden = false;
    renderVerdict(res);
    renderRevealed(res);
    renderFindings(res);
    renderPolicy();
    resetDetectors();
  }

  function maxSeverity(ids, findings) {
    let best = "low";
    for (const id of ids) {
      const s = findings[id].severity;
      if (SEV[s] > SEV[best]) best = s;
    }
    return best;
  }

  function renderVerdict(res) {
    const v = $("verdict");
    v.textContent = "";
    const flagged = res.pieces.filter((p) => p.f).length;
    const kept = res.pieces.filter((p) => p.kept).length;
    const kinds = Object.entries(res.counts).filter(([k]) => k !== "hidden_run")
      .sort((a, b) => b[1] - a[1]).map(([k, n]) => kindText(k, n));
    const keptByLabel = {};
    for (const p of res.pieces) if (p.kept) keptByLabel[p.label || p.c] = (keptByLabel[p.label || p.c] || 0) + 1;
    const keptKinds = Object.entries(keptByLabel).sort((a, b) => b[1] - a[1]).map(([l, n]) => l + " x" + fmt(n));

    let title, line;
    if (res.suspicious) {
      v.className = "verdict bad";
      title = "Hidden or look-alike characters found";
      line = "A detector reads " + kinds.join(", ") + " that a person cannot see or tell apart.";
    } else if (flagged) {
      v.className = "verdict note";
      title = "Only minor oddities";
      line = "Low-severity only: " + kinds.join(", ") + ". These are usually harmless.";
    } else {
      v.className = "verdict good";
      title = "Nothing hidden";
      line = "No invisible or look-alike characters.";
    }
    if (kept) line += " Kept as part of normal writing: " + keptKinds.join(", ") + ".";
    v.appendChild(el("h2", null, title));
    v.appendChild(el("p", null, line));

    const stats = el("div", "stats");
    const stat = (value, label) => {
      const s = el("div", "stat");
      s.appendChild(el("b", null, value));
      s.appendChild(el("span", null, label));
      stats.appendChild(s);
    };
    stat(fmt(flagged), "flagged characters");
    stat(res.max_severity || "none", "highest severity");
    stat(fmt(Math.round(res.risk)), "risk score per 1,000 characters");
    stat(fmt(kept), "kept as legitimate");
    v.appendChild(stats);
  }

  function sameIds(a, b) {
    if (!a || !b) return a === b;
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  function describe(p, findings) {
    const lines = [p.cp + " " + p.name];
    if (p.f) {
      for (const id of p.f) {
        const f = findings[id];
        lines.push(f.severity + ": " + kindText(f.kind) + (f.detail ? " - " + f.detail : ""));
      }
    } else if (p.kept) {
      lines.push("kept: a legitimate " + kindText(p.kept) + " in this context");
    }
    return lines.join("\n");
  }

  function renderRevealed(res) {
    const box = $("revealed");
    box.textContent = "";
    $("detail").hidden = true;
    const showKept = $("showKept").checked;
    const frag = document.createDocumentFragment();
    const pieces = res.pieces;
    state.marks = {};
    for (let k = 0; k < pieces.length; k++) {
      const p = pieces[k];
      if (p.t !== undefined) { frag.appendChild(document.createTextNode(p.t)); continue; }
      if (!p.f && !showKept) { frag.appendChild(document.createTextNode(p.c)); continue; }
      let n = 1;
      if (p.badge) {   // one box for a run of identical hidden characters
        while (k + n < pieces.length) {
          const q = pieces[k + n];
          if (q.c !== p.c || !sameIds(q.f, p.f) || q.kept !== p.kept) break;
          n++;
        }
      }
      const cls = p.f ? "sev-" + maxSeverity(p.f, res.findings) : "kept";
      const span = el("span", "mark " + cls + (p.badge ? " badge" : ""));
      span.textContent = p.badge ? p.label + (n > 1 ? " \u00d7" + fmt(n) : "") : p.c;
      span.title = describe(p, res.findings) + (n > 1 ? "\n" + fmt(n) + " in a row" : "");
      span.dataset.k = String(k);
      span.dataset.n = String(n);
      if (p.f) for (const id of p.f) if (!(id in state.marks)) state.marks[id] = span;
      frag.appendChild(span);
      k += n - 1;
    }
    box.appendChild(frag);
  }

  function select(span) {
    for (const s of document.querySelectorAll(".mark.selected")) s.classList.remove("selected");
    if (!span) return;
    span.classList.add("selected");
    const p = state.result.pieces[Number(span.dataset.k)];
    const n = Number(span.dataset.n);
    const d = $("detail");
    d.textContent = describe(p, state.result.findings) + (n > 1 ? "\n" + fmt(n) + " in a row" : "");
    d.hidden = false;
  }

  function renderFindings(res) {
    const body = $("findings").querySelector("tbody");
    body.textContent = "";
    const list = res.findings;
    $("findingCount").textContent = list.length ? fmt(list.length) + (list.length === 1 ? " finding" : " findings") : "";
    if (!list.length) {
      const tr = el("tr");
      const td = el("td", "muted", "No findings.");
      td.colSpan = 5;
      tr.appendChild(td);
      body.appendChild(tr);
    }
    for (const f of list.slice(0, MAX_ROWS)) {
      const tr = el("tr");
      tr.dataset.id = String(f.id);
      tr.appendChild(el("td", "mono", f.length > 1 ? f.index + "\u2013" + (f.index + f.length - 1) : String(f.index)));
      tr.appendChild(el("td", null, kindText(f.kind)));
      const sev = el("td");
      sev.appendChild(el("span", "pill " + f.severity, f.severity));
      tr.appendChild(sev);
      tr.appendChild(el("td", "mono", f.codepoints.join(" ") + (f.length > 1 ? " \u00d7" + f.length : "")));
      tr.appendChild(el("td", null, f.detail));
      body.appendChild(tr);
    }
    const more = $("findingsMore");
    more.hidden = list.length <= MAX_ROWS;
    more.textContent = list.length > MAX_ROWS ? "Showing the first " + fmt(MAX_ROWS) + " of " + fmt(list.length) + "." : "";
  }

  // ---------------------------------------------------------------- cleaned text
  function renderPolicy() {
    const res = state.result;
    if (!res) return;
    for (const b of $("policyTabs").querySelectorAll("button")) {
      b.setAttribute("aria-selected", String(b.dataset.policy === state.policy));
    }
    const r = res.policies[state.policy];
    $("policyNote").textContent = POLICY_TEXT[state.policy];
    $("cleaned").value = r.text;
    const summary = $("changeSummary");
    const diff = res.length - codepoints(r.text);
    const size = diff > 0 ? fmt(diff) + (diff === 1 ? " character" : " characters") + " shorter"
      : diff < 0 ? fmt(-diff) + (diff === -1 ? " character" : " characters") + " longer" : "same length";
    summary.textContent = r.changes
      ? fmt(r.changes) + (r.changes === 1 ? " change" : " changes") + ", " + size
      : "No changes: nothing to clean under this policy.";
    const ul = $("edits");
    ul.textContent = "";
    for (const e of r.edits) {
      const li = el("li");
      li.appendChild(el("span", "count", "\u00d7" + fmt(e.count)));
      li.appendChild(el("span", null, e.to === "" ? "removed " + e.from_desc : e.from_desc + "  \u2192  " + e.to_desc));
      li.appendChild(el("span", "rule", e.rule));
      ul.appendChild(li);
    }
    if (r.more_edits) ul.appendChild(el("li", "muted", "and " + fmt(r.more_edits) + " more kinds of change"));
  }

  async function copyCleaned() {
    const text = $("cleaned").value;
    const btn = $("copy");
    try {
      await navigator.clipboard.writeText(text);
    } catch (e) {
      $("cleaned").select();
      document.execCommand("copy");
    }
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = "Copy cleaned text"; }, 1500);
  }

  // ---------------------------------------------------------------- detectors
  function resetDetectors() {
    $("detectOut").textContent = "";
    $("detectStatus").textContent = "";
    const ok = state.status && state.status.detectors_available;
    $("detect").disabled = !ok;
    $("detect").hidden = BROWSER;
    if (BROWSER) {
      $("detectStatus").textContent = "These detectors run GPT-2 and RoBERTa with PyTorch, so they work in the " +
        "local version only: clone the repository, pip install -e \".[detectors]\", then python -m uniguard ui.";
    } else if (state.status && !ok) {
      $("detectStatus").textContent = "Needs numpy, torch and transformers: pip install -e \".[detectors]\"";
    }
  }

  function verdictCell(v) {
    const td = el("td", "score");
    if (v.score === null) {
      td.appendChild(el("span", "pill na", "too short"));
      return td;
    }
    td.appendChild(document.createTextNode(v.score.toFixed(3) + " "));
    td.appendChild(el("span", "pill " + (v.machine ? "machine" : "human"), v.machine ? "machine" : "human"));
    return td;
  }

  async function runDetectors() {
    const text = $("text").value;
    if (!text) return;
    const btn = $("detect");
    btn.disabled = true;
    const status = $("detectStatus");
    status.textContent = "";
    status.appendChild(el("span", "spin"));
    status.appendChild(document.createTextNode(state.status.detectors_loaded ? "Scoring..." : "Loading the models and scoring..."));
    $("detectOut").textContent = "";
    try {
      const res = await api("api/detect", { text: text, policy: state.policy });
      state.status.detectors_loaded = true;
      status.textContent = "Scored in " + res.seconds + " s.";
      renderDetectors(res);
    } catch (err) {
      status.textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  }

  function renderDetectors(res) {
    const out = $("detectOut");
    out.textContent = "";
    const wrap = el("div", "table-wrap");
    const table = el("table", "detect-table");
    const head = el("tr");
    for (const h of ["Detector", "Original text", "Cleaned (" + res.policy + ")", "Machine if above"]) head.appendChild(el("th", null, h));
    const thead = el("thead");
    thead.appendChild(head);
    table.appendChild(thead);
    const tbody = el("tbody");
    let flips = 0;
    for (const r of res.rows) {
      const tr = el("tr");
      tr.appendChild(el("td", null, r.label));
      tr.appendChild(verdictCell(r.original));
      tr.appendChild(verdictCell(r.cleaned));
      tr.appendChild(el("td", "score", r.threshold.toFixed(3)));
      tbody.appendChild(tr);
      if (r.original.machine !== null && r.cleaned.machine !== null && r.original.machine !== r.cleaned.machine) flips++;
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
    out.appendChild(wrap);

    const notes = [];
    if (!res.cleaned_differs) notes.push("Cleaning changed nothing, so both columns are the same.");
    else if (flips) notes.push("Cleaning changes the verdict of " + flips + (flips === 1 ? " detector." : " detectors."));
    else notes.push("Cleaning does not change any verdict here.");
    if (state.result && state.result.words < 60) notes.push("This text is short; detector scores on fewer than about 60 words are unreliable.");
    notes.push(res.note + " Detectors make mistakes; a score is not proof of who wrote a text.");
    for (const n of notes) out.appendChild(el("p", "muted small", n));
  }

  // ---------------------------------------------------------------- wiring
  function updateCount() {
    const n = codepoints($("text").value);
    const max = state.status ? state.status.max_chars : 100000;
    $("count").textContent = fmt(n) + " characters" + (n > max ? " (over the " + fmt(max) + " limit)" : "");
  }

  function scheduleAnalyze() {
    updateCount();
    clearTimeout(state.timer);
    if ($("text").value.length <= AUTO_LIMIT) state.timer = setTimeout(analyze, 350);
  }

  async function init() {
    paintMode();
    paintThemeButton();
    $("themeToggle").addEventListener("click", toggleTheme);
    if (darkQuery && darkQuery.addEventListener) darkQuery.addEventListener("change", paintThemeButton);
    $("text").addEventListener("input", () => { $("sampleNote").hidden = true; scheduleAnalyze(); });
    $("text").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); analyze(); }
    });
    $("analyze").addEventListener("click", analyze);
    $("rules").addEventListener("change", analyze);
    $("showKept").addEventListener("change", () => { if (state.result) renderRevealed(state.result); });
    $("revealed").addEventListener("click", (e) => {
      const span = e.target.closest(".mark");
      if (span) select(span);
    });
    $("findings").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-id]");
      if (!tr) return;
      const span = state.marks[Number(tr.dataset.id)];
      if (span) {
        span.scrollIntoView({ block: "center", behavior: "smooth" });
        select(span);
      }
    });
    $("policyTabs").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-policy]");
      if (!b) return;
      state.policy = b.dataset.policy;
      renderPolicy();
      resetDetectors();
    });
    $("copy").addEventListener("click", copyCleaned);
    $("detect").addEventListener("click", runDetectors);
    $("sample").addEventListener("change", () => {
      const s = state.samples[Number($("sample").value)];
      if (!s) return;
      $("text").value = s.text;
      $("sampleNote").textContent = s.source ? "Source: " + s.source + "." : "";
      $("sampleNote").hidden = !s.source;
      updateCount();
      analyze();
    });

    try {
      if (BROWSER) {
        const manifest = await api("py/manifest.json");
        state.status = { version: manifest.version, max_chars: 100000, detectors_available: false };
        loadPython().catch(() => {});   // start now; the first check waits for it
      } else {
        state.status = await api("api/status");
      }
      $("version").textContent = "v" + state.status.version;
      paintBuildInfo(state.status.version);
    } catch (err) {
      showError((BROWSER ? "Cannot load the page's files: " : "Cannot reach the uniguard server: ") + err.message);
    }
    try {
      state.samples = await api("samples.json");
    } catch (err) {
      state.samples = [];
    }
    const sel = $("sample");
    sel.appendChild(el("option", null, "Choose a sample..."));
    sel.firstChild.value = "";
    state.samples.forEach((s, i) => {
      const o = el("option", null, s.name);
      o.value = String(i);
      sel.appendChild(o);
    });
    updateCount();
    resetDetectors();
    if ($("text").value) analyze();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
