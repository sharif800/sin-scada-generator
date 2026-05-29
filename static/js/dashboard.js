// ============================================================
// SIN SCADA Lab — Dashboard JavaScript
// ============================================================

// ---- State ----
let currentExperiment = null;
let experiments = [];

// ---- Init ----
document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  loadExperiments();
});

// ---- Tabs ----
function initTabs() {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('panel-' + target).classList.add('active');
    });
  });
}

function switchTab(tabId) {
  document.querySelectorAll('.tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === tabId);
  });
  document.querySelectorAll('.tab-panel').forEach(p => {
    p.classList.toggle('active', p.id === 'panel-' + tabId);
  });
}

// ---- Toast notifications ----
function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => { toast.style.opacity = '0'; setTimeout(() => toast.remove(), 300); }, 4000);
}

// ---- Loading helpers ----
function showLoading(cardId, msg = 'Processing…') {
  const card = document.getElementById(cardId);
  if (!card) return;
  const overlay = document.createElement('div');
  overlay.className = 'loading-overlay';
  overlay.id = cardId + '-loading';
  overlay.innerHTML = `<div class="spinner"></div> ${msg}`;
  card.appendChild(overlay);
}
function hideLoading(cardId) {
  const el = document.getElementById(cardId + '-loading');
  if (el) el.remove();
}

// ---- API helpers ----
async function api(url, method = 'GET', body = null) {
  const opts = { method, headers: { 'Content-Type': 'application/json' } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(url, opts);
  if (res.status === 401 || res.redirected) { window.location.href = '/login'; return null; }
  return res.json();
}

// ============================================================
// Experiments
// ============================================================

async function loadExperiments() {
  const data = await api('/api/experiments');
  if (!data) return;
  experiments = data.experiments || [];
  renderExperimentList();
  updateOverviewStats();
}

function renderExperimentList() {
  const container = document.getElementById('experiment-list');
  if (!container) return;
  if (experiments.length === 0) {
    container.innerHTML = '<p style="color:var(--text-dim);font-size:0.88rem;padding:1rem;">No experiments yet. Generate your first baseline dataset to begin.</p>';
    return;
  }
  container.innerHTML = experiments.map(exp => `
    <div class="exp-item ${currentExperiment?.id === exp.id ? 'selected' : ''}" onclick="selectExperiment('${exp.id}')">
      <div>
        <strong>${exp.name || exp.id}</strong>
        <span class="badge ${exp.type === 'iteration' ? 'badge-yellow' : 'badge-blue'}" style="margin-left:0.5rem">${exp.type || 'baseline'}</span>
        <div class="exp-meta">${exp.timestamp || ''} · ${exp.summary?.physical_snapshots || 0} steps · ${exp.summary?.events || 0} events</div>
      </div>
      <div style="display:flex;gap:0.4rem;align-items:center">
        ${exp.metrics ? `<span class="badge badge-green">F1: ${exp.metrics.f1}</span>` : '<span class="badge badge-red">untrained</span>'}
        <button class="btn btn-danger btn-sm" onclick="event.stopPropagation();deleteExperiment('${exp.id}')" title="Delete">✕</button>
      </div>
    </div>
  `).join('');
}

function updateOverviewStats() {
  const el = (id, val) => { const e = document.getElementById(id); if (e) e.textContent = val; };
  el('stat-total-exp', experiments.length);
  const trained = experiments.filter(e => e.metrics).length;
  el('stat-trained', trained);
  const bestF1 = experiments.reduce((best, e) => e.metrics?.f1 > best ? e.metrics.f1 : best, 0);
  el('stat-best-f1', bestF1 > 0 ? bestF1.toFixed(4) : '—');
  const totalSteps = experiments.reduce((s, e) => s + (e.summary?.physical_snapshots || 0), 0);
  el('stat-total-steps', totalSteps.toLocaleString());
}

async function selectExperiment(expId) {
  const data = await api(`/api/experiments/${expId}`);
  if (!data) return;
  currentExperiment = data.experiment;
  renderExperimentList();
  renderExperimentDetails();
  switchTab('results');
}

async function deleteExperiment(expId) {
  if (!confirm('Delete this experiment?')) return;
  await api(`/api/experiments/${expId}`, 'DELETE');
  if (currentExperiment?.id === expId) currentExperiment = null;
  showToast('Experiment deleted', 'info');
  loadExperiments();
}

// ============================================================
// Generate Baseline Data
// ============================================================

async function runBaseline() {
  const scenarioFile = document.getElementById('gen-scenario').value;
  const name = document.getElementById('gen-name').value || undefined;
  const seed = parseInt(document.getElementById('gen-seed').value) || 42;
  const durationOverride = document.getElementById('gen-duration').value;
  const baseLoadOverride = document.getElementById('gen-baseload').value;

  const body = { scenario_file: scenarioFile, name, seed, overrides: {} };
  if (durationOverride) body.overrides.duration = parseInt(durationOverride);
  if (baseLoadOverride) body.overrides.power_system = { base_load: parseFloat(baseLoadOverride) };

  showLoading('card-generate', 'Running simulation…');
  const data = await api('/api/run', 'POST', body);
  hideLoading('card-generate');

  if (!data || data.status === 'error') {
    showToast(data?.message || 'Simulation failed', 'error');
    return;
  }

  showToast(`Baseline generated: ${data.experiment.summary.physical_snapshots} steps in ${data.experiment.elapsed_s}s`, 'success');
  currentExperiment = data.experiment;
  loadExperiments();
  renderExperimentDetails();
  switchTab('results');
}

// ============================================================
// Train CNN-LSTM
// ============================================================

async function trainModel() {
  if (!currentExperiment) { showToast('Select an experiment first', 'error'); return; }

  const windowSize = parseInt(document.getElementById('train-window').value) || 50;
  const epochs = parseInt(document.getElementById('train-epochs').value) || 10;
  const lr = parseFloat(document.getElementById('train-lr').value) || 0.001;
  const trainRatio = parseFloat(document.getElementById('train-ratio').value) || 0.7;

  showLoading('card-train', 'Training CNN-LSTM… This may take a moment.');
  const data = await api(`/api/train/${currentExperiment.id}`, 'POST', {
    window_size: windowSize, epochs, learning_rate: lr, train_ratio: trainRatio,
  });
  hideLoading('card-train');

  if (!data || data.status === 'error') {
    showToast(data?.message || 'Training failed', 'error');
    return;
  }

  showToast(`Training complete — F1: ${data.training.metrics.f1}, Accuracy: ${data.training.metrics.accuracy}`, 'success');

  // Update current experiment
  currentExperiment.training = data.training;
  currentExperiment.metrics = data.training.metrics;
  loadExperiments();
  renderExperimentDetails();
}

// ============================================================
// Iterate (modify & re-test)
// ============================================================

async function runIteration() {
  if (!currentExperiment) { showToast('Select a baseline experiment first', 'error'); return; }

  const name = document.getElementById('iter-name').value || undefined;
  const duration = document.getElementById('iter-duration').value;
  const baseLoad = document.getElementById('iter-baseload').value;
  const seed = parseInt(document.getElementById('iter-seed').value) || 42;
  const autoTrain = document.getElementById('iter-autotrain').checked;
  const windowSize = parseInt(document.getElementById('iter-window').value) || 50;
  const epochs = parseInt(document.getElementById('iter-epochs').value) || 10;

  const body = { name, seed, overrides: {}, training: { auto_train: autoTrain, window_size: windowSize, epochs } };
  if (duration) body.duration = parseInt(duration);
  if (baseLoad) body.overrides.power_system = { base_load: parseFloat(baseLoad) };

  // Custom events from textarea
  const eventsText = document.getElementById('iter-events').value.trim();
  if (eventsText) {
    try { body.events = JSON.parse(eventsText); }
    catch { showToast('Invalid JSON in events field', 'error'); return; }
  }

  showLoading('card-iterate', 'Running iteration…');
  const data = await api(`/api/iterate/${currentExperiment.id}`, 'POST', body);
  hideLoading('card-iterate');

  if (!data || data.status === 'error') {
    showToast(data?.message || 'Iteration failed', 'error');
    return;
  }

  showToast(`Iteration complete${data.iteration.metrics ? ` — F1: ${data.iteration.metrics.f1}` : ''}`, 'success');
  loadExperiments();
}

// ============================================================
// Render experiment details & charts
// ============================================================

function renderExperimentDetails() {
  const exp = currentExperiment;
  if (!exp) return;

  // Details panel
  const details = document.getElementById('result-details');
  if (details) {
    details.innerHTML = `
      <div class="grid-4" style="margin-bottom:1rem">
        <div class="stat-card"><div class="stat-label">Steps</div><div class="stat-value accent">${exp.summary?.physical_snapshots || 0}</div></div>
        <div class="stat-card"><div class="stat-label">Net Packets</div><div class="stat-value accent">${exp.summary?.network_packets || 0}</div></div>
        <div class="stat-card"><div class="stat-label">Events</div><div class="stat-value accent">${exp.summary?.events || 0}</div></div>
        <div class="stat-card"><div class="stat-label">Time</div><div class="stat-value accent">${exp.elapsed_s || 0}s</div></div>
      </div>
    `;
  }

  // Event timeline
  const timeline = document.getElementById('result-timeline');
  if (timeline && exp.event_timeline) {
    timeline.innerHTML = exp.event_timeline.map(e => {
      const isAttack = ['open_breaker', 'dos_attack'].includes(e.action);
      return `<div class="timeline-event ${isAttack ? 'attack' : 'normal'}">
        <span class="timeline-time">t=${e.time}</span>
        <span class="timeline-action">${e.action} ${e.source ? `(${e.source})` : ''}</span>
      </div>`;
    }).join('');
  }

  // Metrics
  const metricsEl = document.getElementById('result-metrics');
  if (metricsEl) {
    if (exp.metrics) {
      const m = exp.metrics;
      metricsEl.innerHTML = `
        <div class="grid-4">
          <div class="stat-card"><div class="stat-label">Accuracy</div><div class="stat-value accent">${(m.accuracy * 100).toFixed(1)}%</div><div class="metric-bar"><div class="metric-bar-fill" style="width:${m.accuracy*100}%"></div></div></div>
          <div class="stat-card"><div class="stat-label">Precision</div><div class="stat-value accent">${(m.precision * 100).toFixed(1)}%</div><div class="metric-bar"><div class="metric-bar-fill" style="width:${m.precision*100}%"></div></div></div>
          <div class="stat-card"><div class="stat-label">Recall</div><div class="stat-value accent">${(m.recall * 100).toFixed(1)}%</div><div class="metric-bar"><div class="metric-bar-fill" style="width:${m.recall*100}%"></div></div></div>
          <div class="stat-card"><div class="stat-label">F1 Score</div><div class="stat-value accent">${(m.f1 * 100).toFixed(1)}%</div><div class="metric-bar"><div class="metric-bar-fill" style="width:${m.f1*100}%"></div></div></div>
        </div>
        <div style="margin-top:1rem">
          <table class="data-table"><tr><th></th><th>Predicted Normal</th><th>Predicted Attack</th></tr>
            <tr><td><strong>Actual Normal</strong></td><td>${m.confusion_matrix.tn}</td><td>${m.confusion_matrix.fp}</td></tr>
            <tr><td><strong>Actual Attack</strong></td><td>${m.confusion_matrix.fn}</td><td>${m.confusion_matrix.tp}</td></tr>
          </table>
        </div>`;
    } else {
      metricsEl.innerHTML = '<div class="alert alert-info">No training results yet. Train the CNN-LSTM model on this experiment.</div>';
    }
  }

  // Training history chart
  if (exp.training?.history) renderTrainingChart(exp.training.history);

  // Physical timeseries chart
  if (exp.physical_timeseries) renderPhysicsChart(exp.physical_timeseries);

  // Iterations list
  renderIterations();
}

function renderTrainingChart(history) {
  const ctx = document.getElementById('chart-training');
  if (!ctx || !window.Chart) return;
  if (ctx._chart) ctx._chart.destroy();

  const epochs = history.map(h => h.epoch);
  ctx._chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: epochs,
      datasets: [
        { label: 'Loss', data: history.map(h => h.loss), borderColor: '#ef4444', backgroundColor: 'rgba(239,68,68,0.1)', tension: 0.3, fill: true },
        { label: 'Accuracy', data: history.map(h => h.accuracy), borderColor: '#00c9ff', backgroundColor: 'rgba(0,201,255,0.1)', tension: 0.3, fill: true, yAxisID: 'y1' },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#aaa', font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: '#666' }, grid: { color: 'rgba(255,255,255,0.03)' } },
        y: { position: 'left', ticks: { color: '#666' }, grid: { color: 'rgba(255,255,255,0.03)' }, title: { display: true, text: 'Loss', color: '#888' } },
        y1: { position: 'right', min: 0, max: 1, ticks: { color: '#666' }, grid: { display: false }, title: { display: true, text: 'Accuracy', color: '#888' } },
      },
    },
  });
}

function renderPhysicsChart(ts) {
  const ctx = document.getElementById('chart-physics');
  if (!ctx || !window.Chart || !ts.time) return;
  if (ctx._chart) ctx._chart.destroy();

  const datasets = [];
  const colors = ['#00c9ff', '#92fe9d', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899'];
  let ci = 0;
  for (const key of Object.keys(ts)) {
    if (key === 'time') continue;
    datasets.push({
      label: key, data: ts[key],
      borderColor: colors[ci % colors.length],
      backgroundColor: 'transparent',
      tension: 0.2, pointRadius: 0, borderWidth: 1.5,
    });
    ci++;
  }

  ctx._chart = new Chart(ctx, {
    type: 'line',
    data: { labels: ts.time, datasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#aaa', font: { size: 10 } } } },
      scales: {
        x: { ticks: { color: '#666', maxTicksLimit: 15 }, grid: { color: 'rgba(255,255,255,0.03)' }, title: { display: true, text: 'Sim Time', color: '#888' } },
        y: { ticks: { color: '#666' }, grid: { color: 'rgba(255,255,255,0.03)' } },
      },
    },
  });
}

function renderIterations() {
  const el = document.getElementById('iteration-list');
  if (!el || !currentExperiment) return;
  const iters = currentExperiment.iterations || [];
  if (iters.length === 0) {
    el.innerHTML = '<p style="color:var(--text-dim);font-size:0.85rem;">No iterations yet. Use the Iterate tab to modify parameters and re-test.</p>';
    return;
  }
  el.innerHTML = `<table class="data-table">
    <tr><th>Name</th><th>Time</th><th>Steps</th><th>Events</th><th>F1</th><th>Accuracy</th></tr>
    ${iters.map(it => `<tr>
      <td>${it.name}</td><td style="font-size:0.75rem">${it.timestamp || ''}</td>
      <td>${it.summary?.physical_snapshots || 0}</td><td>${it.summary?.events || 0}</td>
      <td>${it.metrics ? it.metrics.f1 : '—'}</td><td>${it.metrics ? it.metrics.accuracy : '—'}</td>
    </tr>`).join('')}
  </table>`;
}

// ============================================================
// Scenario Editor
// ============================================================

function loadScenarioIntoEditor(filename) {
  api(`/api/scenarios/${filename}`).then(data => {
    if (data?.config) {
      document.getElementById('scenario-editor').value = jsyaml ? jsyaml.dump(data.config) : JSON.stringify(data.config, null, 2);
      document.getElementById('scenario-filename').value = filename;
    }
  });
}

async function saveScenario() {
  const filename = document.getElementById('scenario-filename').value;
  const text = document.getElementById('scenario-editor').value;
  if (!filename) { showToast('Enter a filename', 'error'); return; }
  let config;
  try { config = jsyaml ? jsyaml.load(text) : JSON.parse(text); }
  catch (e) { showToast('Invalid YAML/JSON: ' + e.message, 'error'); return; }
  await api('/api/scenarios', 'POST', { filename, config });
  showToast('Scenario saved', 'success');
}

// ============================================================
// Compare experiments
// ============================================================

async function compareSelected() {
  const checkboxes = document.querySelectorAll('.compare-check:checked');
  const ids = Array.from(checkboxes).map(c => c.value);
  if (ids.length < 2) { showToast('Select at least 2 experiments to compare', 'error'); return; }

  const data = await api('/api/compare', 'POST', { experiment_ids: ids });
  if (!data) return;

  const el = document.getElementById('compare-results');
  const items = data.comparison.filter(c => c.metrics);
  if (items.length === 0) { el.innerHTML = '<div class="alert alert-info">Selected experiments have no training results to compare.</div>'; return; }

  el.innerHTML = `<table class="data-table">
    <tr><th>Experiment</th><th>Type</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
    ${items.map(c => `<tr>
      <td>${c.name || c.id}</td><td><span class="badge badge-blue">${c.type}</span></td>
      <td>${c.metrics.accuracy}</td><td>${c.metrics.precision}</td>
      <td>${c.metrics.recall}</td><td><strong>${c.metrics.f1}</strong></td>
    </tr>`).join('')}
  </table>`;
}
