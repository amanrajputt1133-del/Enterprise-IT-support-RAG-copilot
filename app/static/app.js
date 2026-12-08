const state = {
  lastSessionId: null,
  lastQuery: null,
  lastUserEmail: null,
  lastAnswer: null,
};

async function api(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `Request failed (${res.status})`);
  }
  return res.json();
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  if (tabName === "kb") loadDocuments();
  if (tabName === "escalations") loadEscalations();
  if (tabName === "analytics") loadMetrics();
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("query-input").value = chip.dataset.query || "";
    document.getElementById("filter-category").value = chip.dataset.cat || "";
    document.getElementById("filter-os").value = chip.dataset.os || "";
    document.getElementById("attempt-count").value = "1";
    document.getElementById("force-escalate").checked = false;
  });
});

async function refreshHealth() {
  try {
    const data = await api("/health");
    document.getElementById("health-status").textContent = data.status.toUpperCase();
    document.getElementById("health-llm").textContent = data.llm_provider;
    document.getElementById("health-emb").textContent = data.embedding_provider;
    document.getElementById("health-chunks").textContent = data.indexed_chunks;
    document.getElementById("pending-badge").textContent = data.pending_escalations;
  } catch (err) {
    document.getElementById("health-status").textContent = "OFFLINE";
  }
}

document.getElementById("query-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("submit-query-btn");
  btn.disabled = true;
  btn.textContent = "Running Workflow...";

  const query = document.getElementById("query-input").value.trim();
  const userEmail = document.getElementById("user-email").value.trim();
  const category = document.getElementById("filter-category").value;
  const os = document.getElementById("filter-os").value;
  const attemptCount = parseInt(document.getElementById("attempt-count").value || "1", 10);
  const forceEscalate = document.getElementById("force-escalate").checked;
  const continueSession = document.getElementById("continue-session").checked;

  const filters = {};
  if (category) filters.category = category;
  if (os) filters.os = os;

  try {
    const data = await api("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        session_id: continueSession && state.lastSessionId ? state.lastSessionId : null,
        user_email: userEmail,
        filters: Object.keys(filters).length ? filters : null,
        attempt_count: attemptCount,
        force_escalate: forceEscalate,
      }),
    });

    state.lastSessionId = data.session_id;
    state.lastQuery = query;
    state.lastUserEmail = userEmail;
    state.lastAnswer = data.answer;
    document.getElementById("active-session-label").textContent = data.session_id;

    renderQueryResult(data);
    await refreshHealth();
  } catch (err) {
    alert("Query failed: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run LangGraph Copilot";
  }
});

function renderQueryResult(data) {
  const area = document.getElementById("query-result");
  area.classList.remove("hidden");

  const badge = document.getElementById("result-status-badge");
  if (data.escalated) {
    badge.textContent = `ESCALATED (${data.escalation_ticket_id || "PENDING"})`;
    badge.className = "status-badge escalated";
    document.getElementById("escalate-action-bar").classList.add("hidden");
  } else {
    badge.textContent = "RESOLVED WITH KB";
    badge.className = "status-badge resolved";
    document.getElementById("escalate-action-bar").classList.remove("hidden");
  }

  document.getElementById("result-analysis-pill").textContent =
    `Triage: ${data.analysis.category} · ${data.analysis.os} · urgency=${data.analysis.urgency} · turn #${data.turn_number || 1}`;

  const applied = Object.entries(data.applied_filters || {})
    .map(([k, v]) => `${k}=${v}`)
    .join(", ");
  const redactionNote = (data.redactions_applied || []).length
    ? ` · redacted=${data.redactions_applied.join(",")}`
    : "";
  document.getElementById("result-filter-pill").textContent =
    `Mode: ${data.retrieval_mode || "hybrid_rrf"} · Filters: ${applied || "none"}${data.fallback_to_unfiltered ? " (fallback)" : ""} · ${data.latency_ms || 0} ms${redactionNote}`;

  const traceEl = document.getElementById("workflow-trace");
  traceEl.innerHTML = "";
  (data.workflow_trace || []).forEach((step, idx) => {
    const span = document.createElement("span");
    span.className = "trace-step";
    span.textContent = `${idx + 1}. ${step}`;
    traceEl.appendChild(span);
  });

  document.getElementById("result-answer").textContent = data.answer;

  const citations = data.citations || [];
  document.getElementById("citation-count").textContent = citations.length;
  const listEl = document.getElementById("citations-list");
  listEl.innerHTML = "";

  if (!citations.length) {
    listEl.innerHTML = `<p class="muted">No SOP chunks matched the query above threshold.</p>`;
    return;
  }

  citations.forEach((c) => {
    const item = document.createElement("div");
    item.className = "citation-item";
    item.innerHTML = `
      <div class="citation-head">
        <span>${escapeHtml(c.title)} (${escapeHtml(c.doc_id)}) — ${escapeHtml(c.section)}</span>
        <span>Score: ${(c.relevance_score * 100).toFixed(1)}%</span>
      </div>
      <div class="citation-excerpt">${escapeHtml(c.excerpt)}</div>
    `;
    listEl.appendChild(item);
  });
}

document.getElementById("manual-escalate-btn").addEventListener("click", async () => {
  if (!state.lastSessionId || !state.lastQuery) return;
  try {
    const ticket = await api("/api/escalations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.lastSessionId,
        query: state.lastQuery,
        user_email: state.lastUserEmail,
        reason: "User marked AI troubleshooting steps as unresolved.",
        attempted_steps: state.lastAnswer,
      }),
    });
    alert(`Escalated to Human Review Queue as ${ticket.ticket_id}`);
    await refreshHealth();
    switchTab("escalations");
  } catch (err) {
    alert("Escalation failed: " + err.message);
  }
});

async function loadDocuments() {
  const tbody = document.getElementById("kb-table-body");
  tbody.innerHTML = `<tr><td colspan="7" class="muted">Loading...</td></tr>`;
  try {
    const docs = await api("/api/documents");
    if (!docs.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="muted">No documents indexed yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = "";
    docs.forEach((doc) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><code>${escapeHtml(doc.doc_id)}</code></td>
        <td>${escapeHtml(doc.title)}</td>
        <td>${escapeHtml(doc.category)}</td>
        <td>${escapeHtml(doc.os)}</td>
        <td>${escapeHtml(doc.department)}</td>
        <td>${doc.chunk_count}</td>
        <td><button class="btn-danger" data-delete="${escapeHtml(doc.doc_id)}">Delete</button></td>
      `;
      tr.querySelector("[data-delete]").addEventListener("click", async () => {
        await api(`/api/documents/${encodeURIComponent(doc.doc_id)}`, { method: "DELETE" });
        await loadDocuments();
        await refreshHealth();
      });
      tbody.appendChild(tr);
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted">Error: ${escapeHtml(err.message)}</td></tr>`;
  }
}

document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = document.getElementById("upload-status");
  const fileInput = document.getElementById("upload-file");
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  const title = document.getElementById("upload-title").value.trim();
  const category = document.getElementById("upload-category").value;
  const os = document.getElementById("upload-os").value;
  if (title) formData.append("title", title);
  if (category) formData.append("category", category);
  if (os) formData.append("os", os);

  statusEl.textContent = "Indexing...";
  try {
    const res = await api("/api/documents/upload", { method: "POST", body: formData });
    statusEl.textContent = `Indexed '${res.title}' (${res.chunks_indexed} chunks).`;
    e.target.reset();
    await loadDocuments();
    await refreshHealth();
  } catch (err) {
    statusEl.textContent = "Error: " + err.message;
  }
});

document.getElementById("reingest-dir-btn").addEventListener("click", async () => {
  try {
    const res = await api("/api/documents/ingest-directory", { method: "POST" });
    alert(`Synced ${res.documents_processed} documents (${res.total_chunks_indexed} chunks).`);
    await loadDocuments();
    await refreshHealth();
  } catch (err) {
    alert("Sync failed: " + err.message);
  }
});

document.getElementById("escalation-filter").addEventListener("change", loadEscalations);

async function loadEscalations() {
  const container = document.getElementById("escalations-list");
  const statusFilter = document.getElementById("escalation-filter").value;
  const url = statusFilter ? `/api/escalations?status=${encodeURIComponent(statusFilter)}` : "/api/escalations";

  container.innerHTML = `<p class="muted">Loading tickets...</p>`;
  try {
    const tickets = await api(url);
    if (!tickets.length) {
      container.innerHTML = `<div class="card"><p class="muted">No escalation tickets in this view.</p></div>`;
      return;
    }

    container.innerHTML = "";
    tickets.forEach((t) => {
      const card = document.createElement("div");
      card.className = "ticket-card";
      const isPending = t.status === "pending_review" || t.status === "in_review";
      card.innerHTML = `
        <div class="ticket-header">
          <div>
            <strong>${escapeHtml(t.ticket_id)}</strong> ·
            <span class="meta-pill">${escapeHtml(t.category)}</span>
            <span class="meta-pill">urgency: ${escapeHtml(t.urgency)}</span>
          </div>
          <span class="status-badge ${isPending ? "escalated" : "resolved"}">${escapeHtml(t.status)}</span>
        </div>
        <div><strong>Requester:</strong> ${escapeHtml(t.user_email)}</div>
        <div><strong>Issue:</strong> ${escapeHtml(t.query)}</div>
        <div class="muted"><strong>Escalation Reason:</strong> ${escapeHtml(t.escalation_reason)}</div>
        <div class="muted"><strong>AI Triage Summary:</strong> ${escapeHtml(t.ai_draft_summary)}</div>
      `;

      if (isPending) {
        const form = document.createElement("form");
        form.innerHTML = `
          <div class="form-grid">
            <label>
              <span>Reviewer Name</span>
              <input type="text" name="reviewer_name" value="Tier-2 Engineer" required />
            </label>
            <label>
              <span>Decision</span>
              <select name="status">
                <option value="resolved">Resolved</option>
                <option value="closed_no_action">Closed (No Action)</option>
              </select>
            </label>
          </div>
          <label>
            <span>Verified Resolution Notes</span>
            <textarea name="human_resolution" rows="2" placeholder="Provide root cause and final resolution steps..." required></textarea>
          </label>
          <div class="form-actions">
            <label class="checkbox-inline">
              <input type="checkbox" name="add_resolution_to_kb" checked />
              <span>Index this verified resolution back into ChromaDB</span>
            </label>
            <button type="submit" class="btn-primary">Submit Human Review</button>
          </div>
        `;
        form.addEventListener("submit", async (e) => {
          e.preventDefault();
          const fd = new FormData(form);
          await api(`/api/escalations/${encodeURIComponent(t.ticket_id)}/review`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              reviewer_name: fd.get("reviewer_name"),
              status: fd.get("status"),
              human_resolution: fd.get("human_resolution"),
              add_resolution_to_kb: fd.get("add_resolution_to_kb") === "on",
            }),
          });
          await loadEscalations();
          await refreshHealth();
        });
        card.appendChild(form);
      } else if (t.human_resolution) {
        const resDiv = document.createElement("div");
        resDiv.className = "answer-box";
        resDiv.innerHTML = `<strong>Reviewed by ${escapeHtml(t.reviewer_name || "IT Engineer")}:</strong>\n${escapeHtml(t.human_resolution)}${t.added_to_kb ? "\n\n[Added to Knowledge Base]" : ""}`;
        card.appendChild(resDiv);
      }

      container.appendChild(card);
    });
  } catch (err) {
    container.innerHTML = `<div class="card"><p class="muted">Error: ${escapeHtml(err.message)}</p></div>`;
  }
}

document.getElementById("refresh-metrics-btn").addEventListener("click", loadMetrics);

async function loadMetrics() {
  try {
    const m = await api("/api/metrics");
    document.getElementById("kpi-total").textContent = m.total_queries;
    document.getElementById("kpi-deflection").textContent = `${m.deflection_rate_pct}%`;
    document.getElementById("kpi-latency").textContent = `${m.avg_latency_ms} ms`;
    document.getElementById("kpi-relevance").textContent = m.avg_top_relevance.toFixed(2);

    const catEl = document.getElementById("kpi-categories");
    const entries = Object.entries(m.by_category || {});
    if (!entries.length) {
      catEl.innerHTML = `<p class="muted">No queries recorded yet.</p>`;
      return;
    }
    const maxVal = Math.max(...entries.map(([, v]) => v), 1);
    catEl.innerHTML = "";
    entries.forEach(([cat, count]) => {
      const row = document.createElement("div");
      row.className = "cat-row";
      const pct = Math.round((count / maxVal) * 100);
      row.innerHTML = `
        <span>${escapeHtml(cat)}</span>
        <div class="cat-track"><div class="cat-fill" style="width:${pct}%"></div></div>
        <strong>${count}</strong>
      `;
      catEl.appendChild(row);
    });
  } catch (err) {
    document.getElementById("kpi-categories").innerHTML = `<p class="muted">Error loading metrics.</p>`;
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

refreshHealth();
