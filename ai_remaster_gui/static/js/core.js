let state = null;
let active = 'global';
let selected = {};
let lastRenderSignature = '';
let lastOutpaintVisualSignature = '';
let quitting = false;
let tabEpoch = 0;
let tabLoading = false;
let refreshEpoch = 0;
let refreshApplied = 0;
let refreshesInFlight = 0;
let pipelineNavSignature = '';

const media = path => '/media?path=' + encodeURIComponent(path);
const mediaClip = (path, start, end, key) => (
  '/media?path=' + encodeURIComponent(path)
  + '&clip_start=' + encodeURIComponent(start)
  + '&clip_end=' + encodeURIComponent(end)
  + '&clip_key=' + encodeURIComponent(key || '')
);
const stateUrl = () => '/api/state?' + new URLSearchParams({ active: active || '' }).toString();

async function api(path, opts = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  return await response.json();
}

let resultsWaiting = false;

async function refresh(force = false) {
  if (quitting || tabLoading) return;
  refreshesInFlight += 1;
  try {
    return await _refreshInner(force);
  } finally {
    refreshesInFlight -= 1;
  }
}

// Background poll: skip when any refresh is already running. Refreshes that follow a user
// action must call refresh() directly, or the page keeps showing the state from before it.
async function pollRefresh() {
  if (refreshesInFlight) return;
  return refresh();
}

async function _refreshInner(force = false) {
  if (quitting || tabLoading) return;
  const tab=active,epoch=tabEpoch,request=++refreshEpoch;
  const snap = captureScrollState();
  const editing = isEditingField();
  const mediaActive = hasMediaOnPage();

  const nextState = await api(stateUrl());
  if(tab!==active || epoch!==tabEpoch || request<refreshApplied) return;
  refreshApplied=request;
  // A page with videos is not rebuilt while someone watches them, but a finished run has new results to show.
  if ((state?.running || state?.queue_running) && !nextState.running && !nextState.queue_running) resultsWaiting = true;
  state = nextState;
  const runStatus=document.getElementById('workbenchRunStatus');
  if(runStatus) {
    runStatus.textContent=state.running ? state.running_stage : state.queue_running ? 'Queue running' : 'Idle';
    runStatus.title=runStatus.textContent;
  }
  const stopButton=document.querySelector('.header-actions .warn');
  if(stopButton) stopButton.disabled=!state.running && !state.queue_running;
  syncWorkflowOrderControls();
  drawNextStep();
  drawRunFailure();
  const navSignature=JSON.stringify([state.stages.map(item=>item.key),[...openPages()],state.settings.global.pipeline_order,state.settings.global.video_order,state.settings.global.preprocessing_order,Boolean(state.running || state.queue_running)]);
  if(navSignature!==pipelineNavSignature) { pipelineNavSignature=navSignature;drawTabs(); }
  pruneSelected();
  if (!availableTabs().includes(active)) active = 'global';

  updateSystemStatus();
  updateStickyOffsets();

  const sig = renderSignature();
  const currentOutpaintVisualSignature = outpaintVisualSignature();
  const outpaintVisualChanged = active === 'outpaint'
    && currentOutpaintVisualSignature !== lastOutpaintVisualSignature;
  if (outpaintSectionWaiting()) {
    showOutpaintLoadingShell();
    lastRenderSignature = sig;
    lastOutpaintVisualSignature = currentOutpaintVisualSignature;
    return;
  }
  // The section clip just finished: replace the loading shell with the real page.
  if (active === 'outpaint' && document.querySelector('#app > .outpaint-loading')) force = true;
  if (document.querySelector('#app > .stage-loading')) force = true;
  if (!force && active === 'global' && document.getElementById('app')?.children.length) {
    updateOverviewDynamicStatus();
    updateRunLogs();
    lastRenderSignature = sig;
    lastOutpaintVisualSignature = currentOutpaintVisualSignature;
    return;
  }

  if (!force && active === 'outpaint' && document.getElementById('app')?.children.length) {
    updateOutpaintGuidePreviews();
    updateOutpaintRawPreviews();
    updateRunLogs();
    updateOutpaintRuntimeControls();
    lastRenderSignature = sig;
    lastOutpaintVisualSignature = currentOutpaintVisualSignature;
    return;
  }

  // Polling never rebuilds the Shots page wholesale: that destroyed sliders mid-drag and
  // lost the edit. It only redraws for structural changes, and only when the user is idle.
  if (!force && active === 'shots' && document.getElementById('app')?.children.length) {
    updateShotsDynamicStatus();
    updateRunLogs();
    lastRenderSignature = sig;
    lastOutpaintVisualSignature = currentOutpaintVisualSignature;
    return;
  }

  // The matrix owns membership; reconcile only changed tiles, even when no output exists yet.
  if(active==='dust' && document.querySelector('[data-dust-catalog]')?.dataset.dustCatalog!==dustCatalog() && !editing) {
    drawDust(state.stages.find(s=>s.key==='dust'));lastRenderSignature=sig;return;
  }
  if (!force && document.querySelector('.step-result')) {
    refreshStepResult();
    updateRunLogs();
    lastRenderSignature = sig;
    return;
  }
  if (!force && isRestorationComparison() && document.querySelector('.denoise-workspace')) {
    updateDenoiseMatrixStatus();
    if(active==='dust') {dustUpdateStatus?.();dustRefreshByItself();}
    updateRunLogs();
    lastRenderSignature = sig;
    return;
  }

  if (!force && active === 'color_bible' && document.querySelector('.cb-auto')) {
    cbAutoUpdate();
    updateRunLogs();
    lastRenderSignature = sig;
    return;
  }

  if (!force && !editing && active === 'references' && document.getElementById('app')?.children.length) {
    updateReferencesDynamicStatus();
    updateRunLogs();
    lastRenderSignature = sig;
    lastOutpaintVisualSignature = currentOutpaintVisualSignature;
    return;
  }

  const showResults = resultsWaiting && !editing && !videoIsPlaying();
  if (!force && !showResults && (editing || (shouldPreserveInteractiveDom(mediaActive) && !outpaintVisualChanged) || sig === lastRenderSignature)) {
    if (active === 'global') updateOverviewDynamicStatus();
    updateOutpaintGuidePreviews();
    updateOutpaintRawPreviews();
    updateRunLogs();
    if (isRestorationComparison()) updateDenoiseMatrixStatus();
    if (active === 'outpaint') updateOutpaintRuntimeControls();
    lastRenderSignature = sig;
    lastOutpaintVisualSignature = currentOutpaintVisualSignature;
    return;
  }

  resultsWaiting = false;
  drawTabs();
  draw(false);
  wireColourShotVideos();
  lastRenderSignature = sig;
  lastOutpaintVisualSignature = currentOutpaintVisualSignature;
  restoreScrollState(snap);
}

function renderSignature() {
  if (!state) return '';

  return JSON.stringify({
    active,
    stages: state.stages,
    settings: state.settings,
    expected_outputs: state.expected_outputs,
    existing_outputs: state.existing_outputs,
    cleanup_comparison: state.cleanup_comparison,
    scenes: state.scenes,
    denoise_matrix: state.denoise_matrix,
    deflicker_matrix: state.deflicker_matrix,
    enhancement_matrix: state.enhancement_matrix,
    stabilize_matrix: state.stabilize_matrix,
    stabilization_comparison: state.stabilization_comparison,
    detail_comparison: state.detail_comparison,
    reference_luminance: state.reference_luminance,
    recomp_layout: state.recomp_layout,
    upscale_preview: state.upscale_preview,
    output_selection: state.output_selection,
    finished_film: state.finished_film,
    source_previews: state.source_previews,
    source_info: state.source_info,
    source_monochrome: state.source_monochrome,
    aspect_preview: state.aspect_preview,
    custom_outpaint_mask: state.custom_outpaint_mask,
    shot_views: state.shot_views,
    shot_scenes: state.shot_scenes,
    outpaint_chunks: state.outpaint_chunks,
    audio_stems: state.audio_stems,
    own_sound: state.own_sound,
    cache: state.cache,
    model_envs: state.model_envs,
    progress: state.progress,
    phase_progress: state.phase_progress,
    running: state.running,
    running_stage: state.running_stage,
    running_reference: state.running_reference,
  });
}

function drawSystem() {
  document.getElementById('app').innerHTML = `
    <section class="card system-page">
      <h1>System & info</h1>
      <p><strong>AI Remaster Pipeline <span>${esc(state.version || '')}</span></strong></p>
      <p class="root">${esc(state.root || '')}</p>
      <div id="systemStatus" class="system-status"></div>
      <div class="actions">
        <button type="button" onclick="refresh(true)">Refresh status</button>
        <button type="button" class="danger" onclick="quitArp()">Quit</button>
      </div>
      <a class="support-link" href="https://buymeacoffee.com/davidaddis" target="_blank" rel="noreferrer" aria-label="Buy me a coffee"><img src="/media?path=assets/branding/bmc-brand-logo.png" alt="Buy me a coffee"></a>
    </section>`;
  updateSystemStatus();
}

function updateSystemStatus() {
  const el = document.getElementById('systemStatus');
  if (!el) return;
  const status = (state && state.system_status) || {};
  const cuda = status.cuda || {};
  const cpu = status.cpu || {};
  const gpu = status.gpu || {};
  const ram = status.ram || {};
  const vram = status.vram || {};
  const cudaTone = cuda.available ? (cuda.warning ? 'warn' : 'ok') : 'bad';
  const badges = [
    statusBadge('CUDA', cuda.capability || (cuda.available ? 'Yes' : 'No'), cudaTone, statusDetail(cuda)),
    utilizationBadge(cpu, 'CPU'),
    utilizationBadge(gpu, 'GPU'),
    memoryBadge(ram),
    memoryBadge(vram),
  ];
  if (cuda.warning) badges.push(statusBadge('FlashVSR', 'Unsupported', 'warn', cuda.warning));
  badges.push(
    `<button type="button" class="compact-btn" id="freeVramBtn" onclick="freeVramNow()" ${state && state.running ? 'disabled' : ''} title="Unload ComfyUI models, ARP in-process CUDA caches, and idle Ollama models">Free VRAM</button>`
  );
  el.innerHTML = badges.join('');
}

function statusBadge(name, value, tone, title) {
  return `<span class="status-badge ${tone}" title="${esc(title || '')}"><span>${esc(name)}</span><strong>${esc(value)}</strong></span>`;
}

function memoryBadge(item) {
  const text = item && item.label ? String(item.label) : 'Unknown';
  const match = text.match(/^(\S+)\s+(.+)$/);
  const percent = Number(item && item.percent);
  const tone = Number.isFinite(percent) ? (percent >= 90 ? 'bad' : percent >= 75 ? 'warn' : 'ok') : 'unknown';
  return statusBadge(match ? match[1] : 'Memory', match ? match[2] : text, tone, statusDetail(item || {}));
}

function utilizationBadge(item, fallbackName) {
  const percent = Number(item && item.percent);
  const tone = Number.isFinite(percent) ? (percent >= 95 ? 'bad' : percent >= 80 ? 'warn' : 'ok') : 'unknown';
  return statusBadge((item && item.name) || fallbackName, Number.isFinite(percent) ? `${Math.round(percent)}%` : 'Unknown', tone, statusDetail(item || {}));
}

function statusDetail(item) {
  const details = [];
  if (item.detail) details.push(String(item.detail));
  if (item.torch) details.push('torch ' + item.torch);
  if (item.cuda) details.push('CUDA ' + item.cuda);
  if (item.warning) details.push(String(item.warning));
  return details.join(' | ');
}

function updateStickyOffsets() {
  const header = document.querySelector('header');
  if (!header) return;
  const height=Math.ceil(header.getBoundingClientRect().height),tabs=document.getElementById('tabs');
  const chromeHeight=height+(tabs && !header.contains(tabs) ? Math.ceil(tabs.getBoundingClientRect().height) : 0);
  document.documentElement.style.setProperty('--header-height', `${height}px`);
  document.documentElement.style.setProperty('--workbench-chrome-height', `${chromeHeight}px`);
}

window.addEventListener('resize', updateStickyOffsets);

function updateOverviewDynamicStatus() {
  const analysis = state.source_analysis || {};
  const analysisEl = document.getElementById('overviewSourceAnalysis');
  if (analysisEl) {
    analysisEl.outerHTML = sourceAnalysisHtml(analysis);
  }

  const toneEl = document.getElementById('overviewSourceTone');
  if (toneEl) {
    const source = (state.settings.global || {}).source || '';
    toneEl.textContent = source && !analysis.ready
      ? (analysis.message || 'Analyzing source material')
      : (state.source_monochrome ? 'Source looks black and white' : 'Source appears to contain colour');
  }

  const filmstripEl = document.getElementById('overviewFilmstrip');
  if (filmstripEl) filmstripEl.innerHTML = overviewFilmstripInner();

  const infoEl = document.getElementById('overviewSourceInfo');
  drawFilmList();
  if (infoEl) {
    const open = infoEl.querySelector('details')?.open;
    infoEl.innerHTML = overviewSourceInfoHtml();
    if (open) infoEl.querySelector('details').open = true;
  }
  updateOverviewSectionControlsFromState();

  const progressEl = document.getElementById('overviewPipelineProgress');
  if (progressEl) {
    const progress = (state.phase_progress && state.phase_progress.global) || { percent: 0, label: 'Waiting' };
    progressEl.innerHTML = progressHtml(progress.percent, progress.label);
  }

  for(const el of document.querySelectorAll('[data-workflow-stage-status]')) {
    const input=document.getElementById(el.dataset.workflowStageStatus);
    if(input || OVERVIEW_FIXED_STAGES[el.dataset.workflowStageStatus]) el.innerHTML=workflowStageProgressHtml(el.dataset.workflowStageStatus,input ? input.checked : true);
  }
}

function updateOverviewSectionControlsFromState() {
  const start = document.getElementById('sectionStart');
  const end = document.getElementById('sectionEnd');
  if (!start || !end) return;
  if ([start, end].includes(document.activeElement)) return;

  const global = (state.settings && state.settings.global) || {};
  const duration = parseDuration((state.source_info && state.source_info.duration) || '0');
  const startValue = Number(global.section_start || 0);
  const endValue = Number(global.section_end || duration || 0);
  const sliderMax = Math.max(duration, startValue, endValue, 1);
  const fpsText = (state.source_info && (state.source_info.fps || state.source_info.frame_rate)) || '';
  const fps = Math.max(1, Number(String(fpsText).split(' ')[0]) || 24);
  const step = (1 / fps).toFixed(6);

  start.max = String(sliderMax);
  end.max = String(sliderMax);
  start.step = step;
  end.step = step;
  start.dataset.fps = String(fps);
  end.dataset.fps = String(fps);
  start.value = String(Math.min(sliderMax, Math.max(0, startValue)));
  end.value = String(Math.min(sliderMax, Math.max(0, endValue || sliderMax)));
  for (const slider of [start, end]) slider.disabled = !duration;

  const startLabel = document.getElementById('sectionStartLabel');
  const endLabel = document.getElementById('sectionEndLabel');
  if (startLabel) startLabel.textContent = formatSeconds(start.value);
  if (endLabel) endLabel.textContent = endValue ? formatSeconds(end.value) : 'End';
  const use = document.getElementById('sectionUse');
  if (use) use.textContent = sectionUseText(startValue, endValue, duration);
}

function hasMediaOnPage() {
  return ['denoise', 'deflicker', 'enhancement', 'cleanup', 'stabilize', 'detail', 'outpaint', 'colour', 'recomp', 'audio', 'upscale', 'output'].includes(active)
    ? document.querySelectorAll('video').length > 0
    : false;
}

function videoIsPlaying() {
  return [...document.querySelectorAll('video')].some(video => !video.paused && !video.ended);
}

function shouldPreserveInteractiveDom(mediaActive) {
  const app = document.getElementById('app');
  if (!app || !app.children.length) return false;
  if (active === 'outpaint') return true;
  if (!mediaActive) return false;

  // Normal polling must not recreate video elements while the user is inspecting
  // chunk, shot, or recomposition previews. A manual Refresh still redraws.
  return ['denoise', 'deflicker', 'enhancement', 'cleanup', 'stabilize', 'detail', 'outpaint', 'colour', 'recomp', 'audio', 'upscale', 'output'].includes(active);
}

function outpaintVisualSignature() {
  if (!state || !state.outpaint_chunks) return '';
  return JSON.stringify((state.outpaint_chunks.rows || []).map(row => ({
    index: row.index,
    raw_exists: row.raw_exists,
    raw_mtime: row.raw_mtime,
    anchor_exists: row.anchor_exists,
    anchor_mtime: row.anchor_mtime,
    anchor_seconds: row.anchor_seconds,
    anchor_frame_preview: row.anchor_frame_preview,
    raw_start_preview: row.raw_start_preview,
    raw_middle_preview: row.raw_middle_preview,
    raw_end_preview: row.raw_end_preview,
    guides_sig: (row.guides || []).map(g => `${g.frame_idx}:${g.image_mtime}`).join(','),
  })));
}

function updateRunLogs() {
  document.querySelectorAll('[data-run-log]').forEach(el => {
    const html = logHtml(state.log);
    if (el.innerHTML === html) return;
    const shouldFollow = isNearLogBottom(el);
    el.innerHTML = html;
    if (shouldFollow) el.scrollTop = el.scrollHeight;
  });
}

/* A run that ended with an error is told on every page, in a line that stays until someone has read it. What a
   page asked for itself and did not get is told there and then, by the button that asked. */
let failureRead = '';
const FAILURE_READ_KEY = 'arp-failure-read';

function runFailureText(failure) {
  if (!failure.stage) return `${failure.film} could not be worked on`;
  return `${failure.film ? failure.film + ': ' : ''}${failure.stage} stopped with an error`;
}

function drawRunFailure() {
  const place = document.getElementById('runFailure');
  if (!place) return;
  const failure = state.failed_run || {};
  let read = failureRead;
  try { read = localStorage.getItem(FAILURE_READ_KEY) || read; } catch { /* private window */ }
  const html = !failure.id || failure.id === read ? '' : `
    <span class="next-step-text"><strong>${esc(runFailureText(failure))}</strong>${failure.reason ? ` <small>${esc(failure.reason)}</small>` : ''}</span>
    ${failure.log ? '<button type="button" onclick="showRunFailure()">Show the log</button>' : ''}
    <button type="button" onclick="closeRunFailure()">Understood</button>`;
  if ((place.dataset.drawn || '') === html) return;
  place.dataset.drawn = html;
  place.innerHTML = html;
  updateStickyOffsets();
}

function closeRunFailure() {
  failureRead = String(state.failed_run?.id || '');
  try { localStorage.setItem(FAILURE_READ_KEY, failureRead); } catch { /* lasts until the page is closed */ }
  closeErrorPopup();
  drawRunFailure();
}

function showRunFailure() {
  let modal = document.getElementById('logErrorModal');
  if (!modal) {
    modal = document.createElement('div');
    modal.id = 'logErrorModal';
    modal.className = 'image-modal hidden';
    modal.innerHTML = `
      <div class="image-modal-backdrop" onclick="closeErrorPopup()"></div>
      <div class="prompt-modal-panel error-modal-panel">
        <div class="image-modal-heading">
          <strong id="logErrorTitle"></strong>
          <button type="button" onclick="closeErrorPopup()">Close</button>
        </div>
        <p class="shot-empty">These are the last lines that the step wrote. The reason is usually at the end.</p>
        <pre id="logErrorExcerpt" class="log error-popup-log"></pre>
        <div class="actions">
          <button class="primary" type="button" onclick="copyRunLog(state.failed_run?.log)">Copy Log</button>
        </div>
      </div>
    `;
    document.body.appendChild(modal);
  }
  document.getElementById('logErrorTitle').textContent = runFailureText(state.failed_run || {});
  modal.classList.remove('hidden');
  const excerpt = document.getElementById('logErrorExcerpt');
  excerpt.textContent = state.failed_run?.log || '';
  excerpt.scrollTop = excerpt.scrollHeight;
}

function closeErrorPopup() {
  const modal = document.getElementById('logErrorModal');
  if (modal) modal.classList.add('hidden');
}

function isNearLogBottom(el) {
  return el.scrollHeight - el.clientHeight - el.scrollTop < 28;
}

function availableTabs() {
  const tabs = ['global'];
  let colorBibleInserted = false;
  for (const st of state.stages) {
    if (st.key === 'film') continue; // has no settings; its film is on the Output page
    if (st.key === 'references' && !colorBibleInserted) {
      tabs.push('color_bible');
      colorBibleInserted = true;
    }
    if (st.key === 'output') {
      if (!colorBibleInserted) {
        tabs.push('color_bible');
        colorBibleInserted = true;
      }
      tabs.push('cache');
    }
    tabs.push(st.key);
    if (st.key === 'shots' && !colorBibleInserted) {
      tabs.push('color_bible');
      colorBibleInserted = true;
    }
  }
  if (!colorBibleInserted) tabs.push('color_bible');
  tabs.push('settings', 'system');
  if (!tabs.includes('scenes') && state.settings?.global?.source) {
    // Not a stage of the run while no scene differs. The page still has its place after the restoration.
    const restoration = pipelineOrder().slice(0, 7).filter(key => tabs.includes(key));
    tabs.splice(restoration.length ? tabs.indexOf(restoration.at(-1)) + 1 : 1, 0, 'scenes');
  }
  return tabs;
}

const PAGE_NAMES = { global: 'Overview', cache: 'Cached Files', color_bible: 'Color Bible', scenes: 'Single Scenes', settings: 'Settings', system: 'System & info', detail: 'Detail Enhancement (legacy)' };

/* The first page of a group stands first in it, the others keep the order of the run. */
const PAGE_GROUPS = [
  { title: 'Film', pages: ['global'] },
  { title: 'Repair the film', pages: ['scenes', 'denoise', 'deflicker', 'enhancement', 'cleanup', 'stabilize', 'dust', 'detail', 'outpaint'] },
  { title: 'Colours', pages: ['shots', 'color_bible', 'references', 'colour', 'recomp'] },
  { title: 'Finished film', pages: ['output', 'audio', 'upscale'] },
  { title: 'Settings', pages: ['settings', 'cache', 'system'] },
];

function groupPages(group) {
  const [first] = group.pages;
  return availableTabs().filter(page => group.pages.includes(page)).sort((a, b) => (b === first) - (a === first));
}

/* The pages on which something is still to be done. Without a film that is only its choice. */
function openPages() {
  if (!state.settings?.global?.source) return new Set(['global']);
  const open = new Set((state.phase_progress?.stages || []).filter(item => item.percent < 100).map(item => item.key));
  const bible = state.color_bible_waiting || {};
  if (open.delete('film')) open.add('output');  // the step that saves the finished film has no page of its own
  if (open.has('colour') && state.settings.colour?.method === 'osi_masked_lab' && (!bible.searched || bible.open || bible.masks)) open.add('color_bible');
  return open;
}

function drawTabs() {
  const place = document.getElementById('tabs'), open = openPages();
  const group = PAGE_GROUPS.find(item => item.pages.includes(active)) || PAGE_GROUPS[0], pages = groupPages(group);
  const name = page => PAGE_NAMES[page] || stage(page).title;
  const mark = title => `<span class="open-mark" role="img" aria-label="${title}" title="${title}"></span>`;
  const focused = place.contains?.(document.activeElement) ? document.activeElement.dataset.tab : '';
  place.innerHTML = `
    <div class="tab-groups">${PAGE_GROUPS.map(groupButton).join('')}</div>
    ${pages.length > 1 ? `<div class="tab-pages">${pages.map(pageButton).join('')}</div>` : ''}
    <label class="tab-menu" ${pages.length > 1 ? '' : 'hidden'}><span class="sr-only">Page</span><select data-tab="menu" onchange="selectTab(this.value)">
      ${pages.map(page => `<option value="${page}" ${page === active ? 'selected' : ''}>${name(page)}${open.has(page) ? ' · still to do' : ''}</option>`).join('')}
    </select></label>`;
  if (focused) place.querySelector(`[data-tab="${focused}"]`)?.focus();
  drawNextStep();
  drawRunFailure();
  updateStickyOffsets();

  function groupButton(item) {
    const [first] = groupPages(item);
    return `<button type="button" class="tab-group ${item === group ? 'active' : ''}" data-tab="group-${item.pages[0]}" ${first ? `onclick="selectTab('${first}')"` : 'disabled title="Choose a film first"'}${item === group ? ' aria-current="true"' : ''}>
      <span>${item.title}</span>${item.pages.some(page => open.has(page)) ? mark('Something is still to be done here') : ''}</button>`;
  }

  function pageButton(tab) {
    const label = name(tab), isActive = active === tab;
    const movable=pipelineOrder().includes(tab);
    const order=pipelineOrder(),index=order.indexOf(tab),busy=state.running || state.queue_running || pipelineOrderPending;
    return `<span class="pipeline-tab" ${movable ? `data-order-tab="${tab}" draggable="${!busy}" ondragstart="pipelineDragStart(event,'${tab}')" ondragover="event.preventDefault()" ondrop="pipelineDrop(event,'${tab}')"` : 'title="Fixed pipeline position"'}>
      <button type="button" class="tab ${isActive ? 'active' : ''}" data-tab="${tab}" onclick="selectTab('${tab}')"${isActive ? ' aria-current="page"' : ''}>
        <span>${label}</span>${open.has(tab) ? mark('Still to do') : ''}
      </button>
      ${movable ? `<details class="pipeline-tab-menu expert-only" ontoggle="positionPipelineMenu(this)"><summary aria-label="Reorder ${esc(label)}" title="Change processing order"><svg width="14" height="18" viewBox="0 0 14 18" fill="currentColor" aria-hidden="true"><circle cx="4" cy="4" r="1"/><circle cx="10" cy="4" r="1"/><circle cx="4" cy="9" r="1"/><circle cx="10" cy="9" r="1"/><circle cx="4" cy="14" r="1"/><circle cx="10" cy="14" r="1"/></svg></summary><div>
        <button type="button" onclick="movePipelineStage('${tab}',-1)" ${busy || index===0 ? 'disabled' : ''}>Move earlier</button>
        <button type="button" onclick="movePipelineStage('${tab}',1)" ${busy || index===order.length-1 ? 'disabled' : ''}>Move later</button>
      </div></details>` : ''}</span>
    `;
  }
}

let tabRequest=null;
function showStageLoading(tab,error='') {
  const title=PAGE_NAMES[tab] || state?.stages?.find(item=>item.key===tab)?.title || tab;
  document.getElementById('app').innerHTML=`<section class="card stage-loading" aria-busy="${!error}"><h1>${esc(title)}</h1>
    <p role="${error ? 'alert' : 'status'}">${esc(error || 'Loading input and result status…')}</p>
    ${error ? '<button type="button" onclick="selectTab(active)">Try again</button>' : '<output data-tab-loading>Waiting for the server. You can switch to another tab.</output>'}</section>`;
}
async function selectTab(tab) {
  const epoch=++tabEpoch;
  tabRequest?.abort();const request=new AbortController();tabRequest=request;
  tabLoading=true;
  if (isRestorationComparison()) denoiseWorkspaceDeactivate();
  active = tab;
  drawTabs();
  if (tab === 'outpaint') showOutpaintLoadingShell();
  else if (['shots', 'references', 'colour'].includes(tab)) showShotLoadingShell(tab);
  else showStageLoading(tab);
  const started=Date.now();
  const timer=setInterval(()=>{
    if(epoch!==tabEpoch) return;
    const output=document.querySelector('[data-tab-loading]');
    if(output) output.textContent=`Waiting for server response · ${Math.floor((Date.now()-started)/1000)} s. You can switch tabs.`;
  },1000);
  try {
    const nextState = await api(stateUrl(),{signal:request.signal});
    if(epoch!==tabEpoch) return;
    if(!Array.isArray(nextState?.stages)) throw new Error(nextState?.error || 'Invalid server response.');
    state = nextState;
    pruneSelected();
    drawTabs();
    draw(false);
    wireColourShotVideos();
    lastRenderSignature = renderSignature();
    lastOutpaintVisualSignature = outpaintVisualSignature();
  } catch(error) {
    if(epoch===tabEpoch && error?.name!=='AbortError') showStageLoading(tab,'Stage data could not be loaded. '+(error?.message || 'Check the local server.'));
  } finally {
    clearInterval(timer);
    if(tabRequest===request) tabRequest=null;
    if(epoch===tabEpoch) tabLoading=false;
  }
}

let pipelineOrderPending=false;
function positionPipelineMenu(menu) {
  if(!menu.open) return;
  const rect=menu.querySelector('summary').getBoundingClientRect();
  const popup=menu.querySelector('div');
  popup.style.top=rect.bottom+'px';
  popup.style.left=Math.max(8,Math.min(rect.left,innerWidth-180))+'px';
}
window.addEventListener('resize',()=>document.querySelectorAll('.pipeline-tab-menu[open]').forEach(positionPipelineMenu));
function pipelineOrder() {
  const defaults=['denoise','deflicker','enhancement','cleanup','stabilize','dust','detail'];
  const tail=['outpaint','shots','references','colour','recomp','audio','upscale'];
  const complete=state.settings.global.pipeline_order;
  if(complete) {const order=complete.split(','),all=[...defaults,...tail];return order.length===all.length && new Set(order).size===all.length && order.every(key=>all.includes(key)) ? order : all;}
  const stored=state.settings.global.video_order;
  if(stored) {const order=stored.split(',');return [...(order.length===defaults.length && new Set(order).size===defaults.length && order.every(key=>defaults.includes(key)) ? order : defaults),...tail];}
  const legacy=state.settings.global.preprocessing_order;
  const order=typeof legacy==='string' ? legacy.split(',') : defaults.slice(0,3);
  return [...(order.length===3 && new Set(order).size===3 && order.every(key=>defaults.slice(0,3).includes(key)) ? [...order,...defaults.slice(3)] : defaults),...tail];
}
function processingInputHtml(key) {
  const input=state.processing_input || {},parameters=Object.entries(input.parameters || {}).map(([name,value])=>`${name}: ${value}`).join(' · ');
  return `<p class="pipeline-chain">Source → ${(input.chain || []).map(item=>item.key===key ? `<strong aria-current="step">${esc(item.title)}</strong>` : esc(item.title)).join(' → ')}</p>
    <p><strong>Stage input:</strong> ${esc(input.label || 'Selected processing input')}</p>
    <details class="comparison-provenance"><summary>Input provenance${input.from_stage ? ' · Selected for pipeline' : ''}</summary>
    <p>${esc(parameters)}</p><p class="pipeline-source-path">${esc(input.source || 'No source selected')}</p></details>
    ${input.problem ? `<p class="inline-warning" role="status">${esc(input.problem)} Previous results do not match this input; render the required upstream result first.</p>${earlierStepButton(key)}` : ''}`;
}
function pipelineDragStart(event,key) { event.dataTransfer.setData('text/plain',key); }
function pipelineDrop(event,target) {
  event.preventDefault();
  const key=event.dataTransfer.getData('text/plain'),order=pipelineOrder();
  if(!order.includes(key)||key===target) return;
  const position=order.indexOf(target);
  order.splice(order.indexOf(key),1);order.splice(position,0,key);
  void savePipelineOrder(order,key);
}
function movePipelineStage(key,direction) {
  const order=pipelineOrder(),index=order.indexOf(key),target=index+direction;
  if(index<0||target<0||target>=order.length) return;
  [order[index],order[target]]=[order[target],order[index]];
  return savePipelineOrder(order,key);
}
function syncWorkflowOrderControls() {
  const order=pipelineOrder(),busy=state.running || state.queue_running || pipelineOrderPending;
  for(const button of document.querySelectorAll('[data-workflow-order-key]')) {
    const target=order.indexOf(button.dataset.workflowOrderKey)+Number(button.dataset.workflowOrderDirection);
    button.disabled=Boolean(busy || target<0 || target>=order.length);
  }
}
async function savePipelineOrder(order,key) {
  if(state.running || state.queue_running || pipelineOrderPending) return;
  const project=String(state.project_path || '');
  const fromTile=document.activeElement?.hasAttribute('data-workflow-order-key');
  pipelineOrderPending=true;drawTabs();syncWorkflowOrderControls();
  try {
    const response=await postJson('/api/settings',{stage:'global',values:{pipeline_order:order.join(',')},project});
    if(project!==String(state.project_path || '')) return;
    if(!response?.ok) throw new Error(response?.error || 'Could not change pipeline order.');
    await refresh(true);
  } catch(error) { if(project===String(state.project_path || '')) alert(error.message); }
  finally {
    pipelineOrderPending=false;drawTabs();syncWorkflowOrderControls();
    document.querySelector(fromTile ? `[data-workflow-order-key="${key}"]:not(:disabled)` : `[data-order-tab="${key}"] summary`)?.focus();
  }
}

// The Outpainting page waits for the trimmed source-section clip, which the server makes in
// the background the first time a section range is opened.
function outpaintSectionWaiting() {
  const job = (state && state.source_section_job) || {};
  return active === 'outpaint' && Boolean(job.pending || job.error);
}

function showOutpaintLoadingShell() {
  const app = document.getElementById('app');
  if (!app) return;
  const job = (active === 'outpaint' && state && state.source_section_job) || {};
  if (job.error) {
    app.innerHTML = `
      <section class="card outpaint-loading">
        <div>
          <h2>Could Not Prepare the Source Section</h2>
          <p class="shot-empty">${esc(job.error)}</p>
          <div class="actions"><button class="primary" onclick="retrySourceSection()">Try Again</button></div>
        </div>
      </section>
    `;
    return;
  }
  const detail = job.pending
    ? 'Trimming the selected section of the source. This happens once per section range.'
    : 'Checking chunk ranges and cached previews...';
  app.innerHTML = `
    <section class="card outpaint-loading">
      <span class="spinner"></span>
      <div>
        <h2>Preparing Outpainting</h2>
        <p class="shot-empty">${esc(detail)}</p>
        ${job.pending ? progressHtml(job.percent, job.label) : ''}
      </div>
    </section>
  `;
}

async function retrySourceSection() {
  state = await api(stateUrl() + '&retry_section=1');
  showOutpaintLoadingShell();
}

function showShotLoadingShell(tab) {
  const app = document.getElementById('app');
  if (!app) return;
  const copy = {
    shots: ['Loading Shot Detection', 'Reading the shot manifest and rendering boundary thumbnails...'],
    references: ['Loading References', 'Reading the shot manifest and reference thumbnails...'],
    colour: ['Loading Shot Segments', 'Reading the shot manifest and colour previews...'],
  }[tab] || ['Loading', 'Reading the shot manifest...'];
  app.innerHTML = `
    <section class="card outpaint-loading">
      <span class="spinner"></span>
      <div>
        <h2>${esc(copy[0])}</h2>
        <p class="shot-empty">${esc(copy[1])}</p>
      </div>
    </section>
  `;
}

function stage(key) {
  return state.stages.find(s => s.key === key);
}

function settings(key) {
  return state.settings[key] || {};
}

function pruneSelected() {
  if (!state || !state.stages) return;

  // The server only lists files for the open tab, so other tabs' selections are kept.
  for (const st of state.stages) {
    if (st.key !== active) continue;
    if (selected[st.key] && !st.files.some(f => f.path === selected[st.key])) {
      delete selected[st.key];
    }
  }
}

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[c]));
}

function jsArg(value) {
  return esc(JSON.stringify(String(value ?? '')));
}
