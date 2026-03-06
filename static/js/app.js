/* ============================================================
   ColabLens — Frontend Application
   ============================================================ */

const API = {
    async get(url) {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
        return res.json();
    },
    async post(url, body) {
        const res = await fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
        return res.json();
    },
    async upload(url, formData) {
        const res = await fetch(url, { method: 'POST', body: formData });
        if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
        return res.json();
    },
};

/* ------- Toast notifications ------- */
function toast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
        el.classList.add('removing');
        setTimeout(() => el.remove(), 300);
    }, 3500);
}

/* ------- Navigation ------- */
function navigate(pageId) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

    const page = document.getElementById(pageId);
    const nav = document.querySelector(`.nav-item[data-page="${pageId}"]`);
    if (page) page.classList.add('active');
    if (nav) nav.classList.add('active');

    if (pageId === 'dashboard') loadDashboard();
    if (pageId === 'explorer') loadExplorer();
}

document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.nav-item').forEach(item => {
        item.addEventListener('click', () => navigate(item.dataset.page));
    });
    navigate('dashboard');
    initUpload();
    initSearch();
    initGenerative();
    initAnnotate();
});

/* ===================================================================
   DASHBOARD
   =================================================================== */
async function loadDashboard() {
    const statsEl = document.getElementById('dashboard-stats');
    const chartsEl = document.getElementById('dashboard-charts');
    const recentEl = document.getElementById('dashboard-recent');

    try {
        const stats = await API.get('/api/stats');

        statsEl.innerHTML = `
            <div class="stat-card"><div class="stat-number">${stats.total_notebooks}</div><div class="stat-label">Notebooks</div></div>
            <div class="stat-card"><div class="stat-number">${stats.total_cells}</div><div class="stat-label">Cells Indexed</div></div>
            <div class="stat-card"><div class="stat-number">${stats.annotated_notebooks}</div><div class="stat-label">Annotated</div></div>
            <div class="stat-card"><div class="stat-number">${Object.keys(stats.domain_distribution || {}).length}</div><div class="stat-label">Domains</div></div>
        `;

        const domains = stats.domain_distribution || {};
        const libs = stats.library_usage || {};
        chartsEl.innerHTML = '';

        if (Object.keys(domains).length > 0) {
            chartsEl.innerHTML += `<div class="chart-section"><h3>Domains</h3><div class="chart-bars">${renderBars(domains)}</div></div>`;
        }
        if (Object.keys(libs).length > 0) {
            chartsEl.innerHTML += `<div class="chart-section"><h3>Libraries</h3><div class="chart-bars">${renderBars(libs)}</div></div>`;
        }

        const nbData = await API.get('/api/notebooks');
        const nbs = nbData.notebooks || [];
        if (nbs.length === 0) {
            recentEl.innerHTML = `
                <div class="empty-state">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 6.042A8.967 8.967 0 006 3.75c-1.052 0-2.062.18-3 .512v14.25A8.987 8.987 0 016 18c2.305 0 4.408.867 6 2.292m0-14.25a8.966 8.966 0 016-2.292c1.052 0 2.062.18 3 .512v14.25A8.987 8.987 0 0018 18a8.967 8.967 0 00-6 2.292m0-14.25v14.25"/></svg>
                    <h3>No notebooks yet</h3>
                    <p>Upload some .ipynb files to get started</p>
                </div>`;
        } else {
            recentEl.innerHTML = '<h3 style="font-size:1rem;font-weight:600;color:var(--text-secondary);margin-bottom:16px;">Recent Notebooks</h3>';
            nbs.slice(0, 8).forEach(nb => {
                recentEl.innerHTML += renderNotebookListItem(nb);
            });
        }
    } catch (e) {
        statsEl.innerHTML = `<p class="text-muted">Failed to load stats</p>`;
    }
}

function renderBars(data) {
    const max = Math.max(...Object.values(data), 1);
    return Object.entries(data).slice(0, 10).map(([label, count], i) => {
        const pct = (count / max * 100).toFixed(0);
        return `<div class="chart-bar-row" style="animation-delay:${i * 0.03}s">
            <span class="chart-bar-label">${escHtml(label)}</span>
            <div class="chart-bar-track"><div class="chart-bar-fill" style="width:${pct}%">${count}</div></div>
        </div>`;
    }).join('');
}

function renderNotebookListItem(nb) {
    const domains = (nb.domains || []).slice(0, 3).map(d => `<span class="badge badge-domain">${escHtml(d)}</span>`).join('');
    return `<div class="nb-list-item" onclick="viewNotebook('${nb.notebook_id}')">
        <div>
            <div class="nb-list-title">${escHtml(nb.title || nb.filename)}</div>
            <div class="nb-list-meta">${nb.num_code_cells || nb.num_cells || '?'} cells · ${nb.filename} ${domains}</div>
        </div>
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"/></svg>
    </div>`;
}

/* ===================================================================
   SEARCH
   =================================================================== */
function initSearch() {
    const tabs = document.querySelectorAll('#search .tab');
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            document.querySelectorAll('.search-panel').forEach(p => p.classList.add('hidden'));
            document.getElementById(`panel-${tab.dataset.mode}`).classList.remove('hidden');
        });
    });
}

async function doSemanticSearch() {
    const query = document.getElementById('semantic-query').value.trim();
    if (!query) return;
    const resultsEl = document.getElementById('semantic-results');
    resultsEl.innerHTML = '<div class="loading"><div class="spinner"></div>Searching...</div>';

    try {
        const data = await API.post('/api/search/semantic', { query, n_results: 15 });
        resultsEl.innerHTML = `<p class="text-xs text-muted mb-16">${data.results.length} results</p>`;
        resultsEl.innerHTML += renderResults(data.results);
    } catch (e) {
        resultsEl.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

async function doCodeSearch() {
    const code = document.getElementById('code-input').value.trim();
    if (!code) return;
    const resultsEl = document.getElementById('code-results');
    resultsEl.innerHTML = '<div class="loading"><div class="spinner"></div>Finding similar code...</div>';

    try {
        const data = await API.post('/api/search/code', { code, n_results: 15 });
        resultsEl.innerHTML = `<p class="text-xs text-muted mb-16">${data.results.length} similar cells found</p>`;
        resultsEl.innerHTML += renderResults(data.results);
    } catch (e) {
        resultsEl.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

async function doHybridSearch() {
    const query = document.getElementById('hybrid-query').value.trim();
    if (!query) return;
    const library = document.getElementById('hybrid-lib').value.trim() || null;
    const domain = document.getElementById('hybrid-domain').value.trim() || null;
    const purpose = document.getElementById('hybrid-purpose').value.trim() || null;
    const resultsEl = document.getElementById('hybrid-results');
    resultsEl.innerHTML = '<div class="loading"><div class="spinner"></div>Searching...</div>';

    try {
        const data = await API.post('/api/search/hybrid', { query, library, domain, purpose, n_results: 15 });
        resultsEl.innerHTML = `<p class="text-xs text-muted mb-16">${data.results.length} results</p>`;
        resultsEl.innerHTML += renderResults(data.results);
    } catch (e) {
        resultsEl.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

async function doDNASearch() {
    const libs = document.getElementById('dna-libs').value.split(',').map(s => s.trim()).filter(Boolean);
    const doms = document.getElementById('dna-domains').value.split(',').map(s => s.trim()).filter(Boolean);
    if (!libs.length && !doms.length) return;
    const resultsEl = document.getElementById('dna-results');
    resultsEl.innerHTML = '<div class="loading"><div class="spinner"></div>Searching...</div>';

    try {
        const data = await API.post('/api/search/dna', {
            libraries: libs.length ? libs : null,
            domains: doms.length ? doms : null,
        });
        if (data.results.length === 0) {
            resultsEl.innerHTML = '<p class="text-muted">No matching notebooks found</p>';
        } else {
            resultsEl.innerHTML = `<p class="text-xs text-muted mb-16">${data.results.length} notebooks</p>`;
            resultsEl.innerHTML += data.results.map(nb => renderNotebookListItem(nb)).join('');
        }
    } catch (e) {
        resultsEl.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

async function doAsk() {
    const q = document.getElementById('ask-input').value.trim();
    if (!q) return;
    const resultsEl = document.getElementById('ask-results');
    resultsEl.innerHTML = '<div class="loading"><div class="spinner"></div>Thinking...</div>';

    try {
        const data = await API.post('/api/search/ask', { question: q });
        resultsEl.innerHTML = `<div class="card" style="animation:fadeInUp 0.4s ease forwards;"><div style="white-space:pre-wrap;line-height:1.7;">${escHtml(data.answer)}</div></div>`;
    } catch (e) {
        resultsEl.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

function renderResults(results) {
    if (!results.length) return '<p class="text-muted">No results found</p>';
    return '<div class="results-list">' + results.map(r => {
        const score = (r.score * 100).toFixed(0);
        const purposes = (r.purposes || []).map(p => `<span class="badge badge-purpose">${escHtml(p)}</span>`).join('');
        const domains = (r.domains || []).map(d => `<span class="badge badge-domain">${escHtml(d)}</span>`).join('');
        const chain = r.dependency_chain || [];
        return `<div class="result-card">
            <div class="result-header">
                <span class="result-title">${escHtml(r.notebook_title)}</span>
                <span class="badge badge-score">${score}%</span>
            </div>
            <div class="result-meta">Cell ${r.cell_index} · ${r.cell_type} · ${r.match_reason} · ${chain.length} cells in chain</div>
            <div class="result-code">${escHtml(r.source)}</div>
            <div class="badges">${purposes}${domains}</div>
        </div>`;
    }).join('') + '</div>';
}

/* ===================================================================
   GENERATIVE SEARCH
   =================================================================== */
function initGenerative() {}

async function doGenerativeSearch() {
    const desc = document.getElementById('gen-description').value.trim();
    if (!desc) return;
    const resultsEl = document.getElementById('gen-results');
    resultsEl.innerHTML = '<div class="loading"><div class="spinner"></div>Generating code & searching your notebooks...</div>';

    try {
        const data = await API.post('/api/search/generative', { description: desc, n_results: 10 });

        let html = `
            <div class="gen-box">
                <div class="gen-label">Generated Code</div>
                <div class="gen-explanation">${escHtml(data.explanation)}</div>
                <div class="result-code">${escHtml(data.generated_code)}</div>
            </div>
            <h3 style="font-size:1rem;font-weight:600;color:var(--text-secondary);margin-bottom:16px;">
                Your Similar Implementations (${data.matches.length} found)
            </h3>
        `;
        html += renderResults(data.matches);
        resultsEl.innerHTML = html;
    } catch (e) {
        resultsEl.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

/* ===================================================================
   NOTEBOOK EXPLORER
   =================================================================== */
async function loadExplorer() {
    const listEl = document.getElementById('explorer-list');
    const viewEl = document.getElementById('explorer-view');
    viewEl.classList.add('hidden');
    listEl.classList.remove('hidden');
    listEl.innerHTML = '<div class="loading"><div class="spinner"></div>Loading notebooks...</div>';

    try {
        const data = await API.get('/api/notebooks');
        const nbs = data.notebooks || [];
        if (nbs.length === 0) {
            listEl.innerHTML = `<div class="empty-state">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 6.042A8.967 8.967 0 006 3.75c-1.052 0-2.062.18-3 .512v14.25A8.987 8.987 0 016 18c2.305 0 4.408.867 6 2.292m0-14.25a8.966 8.966 0 016-2.292c1.052 0 2.062.18 3 .512v14.25A8.987 8.987 0 0018 18a8.967 8.967 0 00-6 2.292m0-14.25v14.25"/></svg>
                <h3>No notebooks indexed</h3>
                <p>Upload notebooks first</p>
            </div>`;
        } else {
            listEl.innerHTML = nbs.map(nb => renderNotebookListItem(nb)).join('');
        }
    } catch (e) {
        listEl.innerHTML = `<p class="text-muted">Error loading notebooks</p>`;
    }
}

async function viewNotebook(notebookId) {
    const listEl = document.getElementById('explorer-list');
    const viewEl = document.getElementById('explorer-view');
    listEl.classList.add('hidden');
    viewEl.classList.remove('hidden');
    viewEl.innerHTML = '<div class="loading"><div class="spinner"></div>Loading notebook...</div>';

    try {
        const data = await API.get(`/api/notebooks/${notebookId}`);
        const nb = data.notebook;
        const cells = data.cells || [];
        const annotations = data.annotations || [];

        const tags = (nb.tags || []).map(t => `<span class="badge badge-lib">${escHtml(t)}</span>`).join('');
        const domains = (nb.domains || []).map(d => `<span class="badge badge-domain">${escHtml(d)}</span>`).join('');

        let html = `
            <button class="btn btn-sm mb-24" onclick="loadExplorer()">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="15 18 9 12 15 6"/></svg>
                Back
            </button>
            <div class="nb-header">
                <div class="nb-title">${escHtml(nb.title || nb.filename)}</div>
                ${nb.summary ? `<p class="text-secondary" style="margin-top:8px;">${escHtml(nb.summary)}</p>` : ''}
                <div class="nb-metrics">
                    <div class="nb-metric"><strong>${nb.num_code_cells}</strong> code cells</div>
                    <div class="nb-metric"><strong>${nb.total_lines}</strong> lines</div>
                    <div class="nb-metric">quality <strong>${((nb.quality_score || 0) * 100).toFixed(0)}%</strong></div>
                </div>
                <div class="badges mt-16">${tags}${domains}</div>
            </div>
        `;

        const sectionAnns = annotations.filter(a => a.level === 'section');

        cells.forEach(cell => {
            sectionAnns.forEach(sa => {
                try {
                    const sec = JSON.parse(sa.content);
                    if (sec.start_cell === cell.cell_index) {
                        html += `<div class="section-divider">${escHtml(sec.title || 'Section')}<span class="section-desc">${escHtml(sec.description || '')}</span></div>`;
                    }
                } catch {}
            });

            if (cell.annotation) {
                html += `<div class="cell-annotation">${escHtml(cell.annotation)}</div>`;
            }

            const purposes = (cell.purposes || []).map(p => `<span class="badge badge-purpose">${p}</span>`).join(' ');
            html += `<div class="cell-block">
                <div class="cell-label">
                    ${cell.cell_type === 'code' ? 'CODE' : 'MD'} · Cell ${cell.cell_index}
                    ${purposes}
                </div>
                <div class="result-code">${escHtml(cell.source)}</div>
            </div>`;
        });

        html += `
            <div class="divider"></div>
            <h3 style="font-size:1rem;font-weight:600;margin-bottom:12px;">Extract Runnable Snippet</h3>
            <div class="flex gap-12" style="align-items:end;">
                <div class="input-group" style="flex:1;margin-bottom:0;">
                    <label>Target cell index</label>
                    <select id="extract-cell">
                        ${cells.filter(c => c.cell_type === 'code').map(c => `<option value="${c.cell_index}">Cell ${c.cell_index}</option>`).join('')}
                    </select>
                </div>
                <button class="btn btn-primary" onclick="extractSnippet('${notebookId}')">Extract</button>
            </div>
            <div id="extract-result" class="mt-16"></div>
        `;

        viewEl.innerHTML = html;
    } catch (e) {
        viewEl.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

async function extractSnippet(notebookId) {
    const cellIndex = parseInt(document.getElementById('extract-cell').value);
    const el = document.getElementById('extract-result');
    el.innerHTML = '<div class="loading"><div class="spinner"></div>Extracting...</div>';

    try {
        const data = await API.post('/api/extract', { notebook_id: notebookId, cell_index: cellIndex });
        if (data.script) {
            el.innerHTML = `
                <p class="text-xs text-muted mb-16">${data.chain_length} cells in dependency chain</p>
                <div class="result-code" style="max-height:500px;">${escHtml(data.script)}</div>
            `;
        } else {
            el.innerHTML = `<p class="text-muted">${data.error || 'No code extracted'}</p>`;
        }
    } catch (e) {
        el.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

/* ===================================================================
   UPLOAD
   =================================================================== */
function initUpload() {
    const zone = document.getElementById('upload-zone');
    const input = document.getElementById('upload-input');

    zone.addEventListener('click', () => input.click());
    zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', e => {
        e.preventDefault();
        zone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });
    input.addEventListener('change', () => handleFiles(input.files));
}

async function handleFiles(files) {
    const list = document.getElementById('upload-file-list');
    const progressEl = document.getElementById('upload-progress');

    const ipynbFiles = Array.from(files).filter(f => f.name.endsWith('.ipynb'));
    if (!ipynbFiles.length) {
        toast('Please upload .ipynb files', 'error');
        return;
    }

    list.innerHTML = ipynbFiles.map(f => `
        <div class="file-item">
            <span class="file-name">${escHtml(f.name)}</span>
            <span class="file-status pending" id="status-${escId(f.name)}">pending</span>
        </div>
    `).join('');

    progressEl.classList.remove('hidden');
    const fill = progressEl.querySelector('.progress-fill');
    fill.style.width = '0%';

    const formData = new FormData();
    ipynbFiles.forEach(f => formData.append('files', f));

    ipynbFiles.forEach(f => {
        const statusEl = document.getElementById(`status-${escId(f.name)}`);
        if (statusEl) { statusEl.textContent = 'indexing...'; statusEl.className = 'file-status indexing'; }
    });

    fill.style.width = '30%';

    try {
        const data = await API.upload('/api/upload', formData);
        fill.style.width = '100%';

        (data.results || []).forEach(r => {
            const statusEl = document.getElementById(`status-${escId(r.filename)}`);
            if (statusEl) {
                if (r.status === 'indexed') {
                    statusEl.textContent = `✓ ${r.cells_indexed} cells`;
                    statusEl.className = 'file-status done';
                } else if (r.status === 'error') {
                    statusEl.textContent = `✗ ${r.error}`;
                    statusEl.className = 'file-status error';
                } else {
                    statusEl.textContent = r.status;
                    statusEl.className = 'file-status';
                }
            }
        });

        const indexed = data.results.filter(r => r.status === 'indexed').length;
        toast(`Indexed ${indexed} notebook${indexed !== 1 ? 's' : ''}!`, 'success');
        updateSidebarStats();
    } catch (e) {
        fill.style.width = '100%';
        toast(`Upload failed: ${e.message}`, 'error');
    }
}

/* ===================================================================
   ANNOTATE
   =================================================================== */
function initAnnotate() {}

async function loadAnnotateList() {
    const el = document.getElementById('annotate-list');
    el.innerHTML = '<div class="loading"><div class="spinner"></div>Loading...</div>';

    try {
        const data = await API.get('/api/notebooks');
        const nbs = data.notebooks || [];
        const unannotated = nbs.filter(nb => !nb.annotated_at);

        el.innerHTML = `<p class="text-xs text-muted mb-16">${unannotated.length} of ${nbs.length} not annotated</p>`;
        el.innerHTML += nbs.map(nb => {
            const annotated = nb.annotated_at ? '✓ annotated' : 'not annotated';
            const cls = nb.annotated_at ? 'done' : 'pending';
            return `<div class="file-item">
                <span class="file-name">${escHtml(nb.title || nb.filename)}</span>
                <div class="flex gap-8" style="align-items:center;">
                    <span class="file-status ${cls}">${annotated}</span>
                    <button class="btn btn-sm" onclick="annotateOne('${nb.notebook_id}', this)">Annotate</button>
                </div>
            </div>`;
        }).join('');
    } catch (e) {
        el.innerHTML = `<p class="text-muted">Error: ${e.message}</p>`;
    }
}

async function annotateOne(notebookId, btn) {
    btn.disabled = true;
    btn.textContent = 'Working...';

    try {
        await API.post(`/api/annotate/${notebookId}`);
        toast('Annotation complete!', 'success');
        loadAnnotateList();
    } catch (e) {
        toast(`Annotation failed: ${e.message}`, 'error');
        btn.disabled = false;
        btn.textContent = 'Annotate';
    }
}

async function annotateAll() {
    const btn = document.getElementById('annotate-all-btn');
    btn.disabled = true;
    btn.textContent = 'Annotating...';

    try {
        const data = await API.post('/api/annotate/all');
        const ok = data.results.filter(r => r.status === 'ok').length;
        toast(`Annotated ${ok} notebooks!`, 'success');
        loadAnnotateList();
    } catch (e) {
        toast(`Error: ${e.message}`, 'error');
    } finally {
        btn.disabled = false;
        btn.textContent = 'Annotate All';
    }
}

/* ===================================================================
   SIDEBAR STATS
   =================================================================== */
async function updateSidebarStats() {
    try {
        const stats = await API.get('/api/stats');
        const el = document.getElementById('sidebar-stats');
        el.innerHTML = `
            <span>${stats.total_notebooks}</span> notebooks ·
            <span>${stats.total_cells}</span> cells ·
            <span>${stats.annotated_notebooks}</span> annotated
        `;
    } catch {}
}

/* ===================================================================
   HELPERS
   =================================================================== */
function escHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

function escId(name) {
    return name.replace(/[^a-zA-Z0-9]/g, '_');
}

/* Handle Enter key on search inputs */
document.addEventListener('keydown', e => {
    if (e.key !== 'Enter') return;
    const id = e.target.id;
    if (id === 'semantic-query') doSemanticSearch();
    if (id === 'hybrid-query') doHybridSearch();
    if (id === 'ask-input') doAsk();
});
