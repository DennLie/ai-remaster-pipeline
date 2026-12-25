/* Single scenes: restore some scenes in another way than the rest of the film. */

const SCENES_PER_PAGE = 24;
const scenesChosen = new Set();
const scenePictures = new Map();
let scenePage = 0, sceneFilter = '', scenesFilm = '';

const SCENE_FINDINGS = { noise: 'Noise', flicker: 'Flicker', weave: 'Weave', dust: 'Dust', scratches: 'Scratches' };

// Another page comes without them. Pictures that were asked for here can still arrive then.
const sceneList = () => (state.scenes?.starts ? state.scenes : { starts: [], steps: [], settings: {}, changed: [], tried: {} });

function sceneEnd(start) {
  const { starts, frames } = sceneList();
  return starts[starts.indexOf(start) + 1] ?? frames;
}

function sceneTime(frame) {
  const seconds = Math.floor(frame / (sceneList().fps || 24)), two = value => String(value).padStart(2, '0');
  const hours = Math.floor(seconds / 3600), minutes = Math.floor(seconds / 60) % 60;
  return hours ? `${hours}:${two(minutes)}:${two(seconds % 60)}` : `${minutes}:${two(seconds % 60)}`;
}

function sceneBusy() { return state.running || state.queue_running ? 'disabled' : ''; }

function shownScenes() {
  const { starts, changed, condition } = sceneList();
  if (sceneFilter === 'changed') return starts.filter(start => changed.includes(start));
  return sceneFilter ? starts.filter(start => condition?.levels[start]?.[sceneFilter]) : starts;
}

function sceneFindingsHtml(start) {
  const levels = sceneList().condition?.levels[start] || {};
  return Object.entries(SCENE_FINDINGS).filter(([name]) => levels[name])
    .map(([name, title]) => `<span${levels[name] > 1 ? ' class="strong"' : ''}>${title}${levels[name] > 1 ? ' (strong)' : ''}</span>`).join('');
}

/* What ARP measured, and what it would do about it. */
function sceneAdviceHtml() {
  const { condition, starts } = sceneList();
  if (!condition) return '<p class="field-help">Find the scenes again, and ARP also judges their condition.</p>';
  const counts = Object.entries(SCENE_FINDINGS).filter(([name]) => condition.counts[name]);
  if (!counts.length && !condition.light_dust) return '<div class="scene-advice"><h2>What the film needs</h2><p>ARP found nothing that has to be repaired.</p></div>';
  const how = { own: 'only in', strong: 'more strongly in', skip: 'not in' };
  return `
    <div class="scene-advice">
      <h2>What the film needs</h2>
      <dl>
        <dt>Found</dt><dd>${counts.map(([name, title]) => `<span><span>${title}</span> <span>in ${condition.counts[name]} of ${starts.length} scenes</span></span>`).join('')}${condition.light_dust ? '<span>A little dirt here and there all over the film</span>' : ''}</dd>
        ${condition.film.length ? `<dt>For the whole film</dt><dd>${condition.film.map(title => `<span>${esc(title)}</span>`).join('')}</dd>` : ''}
        ${condition.scenes.length ? `<dt>For single scenes</dt><dd>${condition.scenes.map(({ title, count, mode }) => `<span><span>${esc(title)}</span> <span>${how[mode]} ${count} ${count === 1 ? 'scene' : 'scenes'}</span></span>`).join('')}</dd>` : ''}
      </dl>
      ${condition.open
    ? `<button type="button" class="primary" onclick="changeScenes('suggest')" ${sceneBusy()}>Set it up like this</button><p class="field-help">What you have chosen for a scene yourself stays.</p>`
    : '<p>This is how it is set up.</p>'}
    </div>`;
}

function sceneCardHtml(start) {
  const { starts, steps, settings, changed, condition } = sceneList();
  const different = steps.filter(step => settings[start]?.[step.key]).map(step => step.title);
  const picture = scenePictures.get(`${start}-${sceneEnd(start)}`);
  const number = starts.indexOf(start) + 1;
  return `
    <div class="scene-tile"><button type="button" class="scene-card" data-scene="${start}" aria-pressed="${scenesChosen.has(start)}" aria-label="Scene ${number}" onclick="chooseScene(${start},event.ctrlKey||event.metaKey)">
      <span class="scene-picture">${picture ? `<img src="${media(picture)}" alt="" loading="lazy">` : ''}</span>
      <span class="scene-name"><strong>${number}</strong> <span>${sceneTime(start)}</span></span>
      ${condition?.levels[start] ? `<span class="scene-findings">${sceneFindingsHtml(start)}</span>` : ''}
      ${changed.includes(start) ? `<span class="scene-mark">${different.map(title => `<span>${esc(title)}</span>`).join(', ')}</span>` : ''}
    </button><input type="checkbox" data-scene-more="${start}" aria-label="Select scene ${number} as well" title="Select several scenes" ${scenesChosen.has(start) ? 'checked' : ''} onchange="chooseScene(${start},true)"></div>`;
}

function sceneGridHtml() {
  const shown = shownScenes(), last = Math.max(0, Math.ceil(shown.length / SCENES_PER_PAGE) - 1);
  scenePage = Math.min(scenePage, last);
  const first = scenePage * SCENES_PER_PAGE, { starts, changed, condition } = sceneList();
  const option = (value, text, count) => `<option value="${value}" ${sceneFilter === value ? 'selected' : ''}>${text} (${count})</option>`;
  return `
    <div class="shot-pager">
      ${last ? `
        <button type="button" onclick="showScenePage(${scenePage - 1})" ${scenePage ? '' : 'disabled'}>Previous</button>
        <span>${first + 1} to ${Math.min(shown.length, first + SCENES_PER_PAGE)} of ${shown.length}</span>
        <button type="button" onclick="showScenePage(${scenePage + 1})" ${scenePage < last ? '' : 'disabled'}>Next</button>
        <label>Go to scene <input type="number" min="1" max="${sceneList().starts.length}" onchange="goToScene(Number(this.value))"></label>` : ''}
      <label>Show <select onchange="sceneFilter=this.value;showScenePage(0)">
        ${option('', 'All scenes', starts.length)}${option('changed', 'Set differently', changed.length)}
        ${Object.entries(SCENE_FINDINGS).filter(([name]) => condition?.counts[name]).map(([name, title]) => option(name, title, condition.counts[name])).join('')}
      </select></label>
      ${sceneFilter && shown.length ? '<button type="button" onclick="chooseShownScenes()">Select all of them</button>' : ''}
    </div>
    <div class="scene-grid">${shown.slice(first, first + SCENES_PER_PAGE).map(sceneCardHtml).join('') || '<p>None.</p>'}</div>`;
}

/* What the chosen scenes say about one step: '' like the film, 'own', 'skip', or 'mixed'. */
function sceneChoice(step) {
  const { settings } = sceneList();
  const found = [...scenesChosen].map(start => JSON.stringify(settings[start]?.[step.key] || {}));
  if (new Set(found).size > 1) return { mode: 'mixed', values: {} };
  return { mode: '', values: {}, ...JSON.parse(found[0] || '{}') };
}

function sceneFieldHtml(step, field, values) {
  const [key, label, kind] = field;
  const [other, needed] = step.shown_with[key] || [];
  if (other && !needed.includes(values[other])) return '';
  const value = values[key] ?? '', help = fieldDescription(step.key, key);
  const blocked = state.blocked_choices?.[step.key]?.[key] || {};
  const saves = `data-step="${step.key}" data-scene-field="${key}" onchange="saveSceneStep('${step.key}')"`;
  if (kind.startsWith('select:')) return `<div>${selectFieldHtml(key === 'method' ? `${step.key}_method` : key, label, kind, value, help, { blocked }).replace(/data-field="[^"]*"/, saves)}</div>`;
  if (kind === 'checkbox') return `<label class="scene-check"${tooltipTitle(help)}><input type="checkbox" ${saves} ${value === 'true' ? 'checked' : ''} ${blocked.true ? 'disabled' : ''}><span>${esc(label)}</span>${blocked.true ? ' <small>(not for commercial use)</small>' : ''}</label>`;
  const [low = 0, high = '', by = 'any'] = kind.startsWith('range:') ? kind.slice(6).split('|') : [];
  return `<div><label${tooltipTitle(help)}>${esc(label)}</label><input type="number" min="${low}" max="${high}" step="${by}" value="${esc(value)}" ${saves}></div>`;
}

function sceneStepHtml(step) {
  const { mode, values } = sceneChoice(step);
  const option = (value, text) => `<option value="${value}" ${mode === value ? 'selected' : ''}>${text}</option>`;
  return `
    <li>
      <label for="scene-${step.key}">${esc(step.title)}</label>
      <select id="scene-${step.key}" onchange="setSceneMode('${step.key}',this.value)">
        ${mode === 'mixed' ? '<option value="mixed" selected disabled>Not the same in these scenes</option>' : ''}
        ${option('', step.on ? 'Like the film (on)' : 'Like the film (off)')}
        ${option('own', 'Own settings')}
        ${step.on || mode === 'skip' ? option('skip', 'Leave out') : ''}
      </select>
      ${mode === 'own' ? `<div class="scene-fields" data-scene-fields="${step.key}">${step.fields.map(field => sceneFieldHtml(step, field, { ...step.values, ...values })).join('')}</div>` : ''}
    </li>`;
}

/* One place for the picture. What there is of the scene lies on top of each other at the same moment, one of it is shown. */
function sceneSides(start) {
  const { film, source, tried } = sceneList(), end = start === undefined ? 0 : sceneEnd(start);
  const all = (key, title, path) => ({ key, title, path, from: start || 0, to: end });
  return [all('source', 'Before', source), film && film !== source && all('film', 'Like the film', film),
    tried[start] && { key: 'tried', title: 'With the settings of this scene', path: tried[start], from: 0, to: end - start }].filter(Boolean);
}

function sceneStageHtml() {
  const { fps, starts } = sceneList();
  const chosen = [...scenesChosen].sort((a, b) => a - b), [start] = chosen, sides = sceneSides(start);
  const shown = sides.find(side => side.key === sceneSide) || sides.at(-1);
  return `
    <div class="work-picture">${sides.map(({ key, path, from, to }) => `
      <video data-scene-side="${key}" controls loop muted playsinline preload="metadata" src="${to ? mediaClip(path, from / fps, to / fps, `scene-${path}`) : media(path)}" ${key === shown.key ? '' : 'hidden'}></video>`).join('')}</div>
    <div class="work-transport">
      ${sides.length > 1 ? `<div class="work-switch" role="group" aria-label="Before and after">${sides.map(({ key, title }) => `<button type="button" data-scene-show="${key}" aria-pressed="${key === shown.key}" onclick="showSceneSide('${key}')">${title}</button>`).join('')}</div>` : ''}
      ${start === undefined ? '' : `<span>Scene ${starts.indexOf(start) + 1}</span>`}
    </div>`;
}

let sceneSide = 'tried';  // the furthest of them, until another one is chosen

const sceneVideo = () => document.querySelector('[data-scene-side]:not([hidden])');

function showSceneSide(key) {
  const now = sceneVideo(), next = document.querySelector(`[data-scene-side="${key}"]`);
  sceneSide = key;
  if (!next || next === now) return;
  if (now) {
    next.currentTime = now.currentTime;
    if (!now.paused) void next.play();
    now.pause();
    now.hidden = true;
  }
  next.hidden = false;
  document.querySelectorAll('[data-scene-show]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.sceneShow === key)));
}

function drawSceneStage() {
  const place = document.getElementById('sceneStage'), html = sceneStageHtml();
  if (!place || place.dataset.drawn === html) return;  // a video that is watched goes on while something else changes
  place.dataset.drawn = html;
  place.innerHTML = html;
}

function scenePanelHtml() {
  const { starts, steps, changed, settings } = sceneList();
  const chosen = [...scenesChosen], [start] = chosen;
  if (!chosen.length) {
    return `
      <h1>Single Scenes</h1>
      <p>Repair single scenes more strongly, more gently or not at all. All others follow the settings of the film. Only the scenes that differ are computed again.</p>
      ${sceneAdviceHtml()}
      <p>Select one or several scenes to set them differently.</p>`;
  }
  const some = chosen.filter(item => changed.includes(item)).length;
  return `
    <div class="scene-panel-head">
      <h2>${chosen.length === 1 ? `Scene ${starts.indexOf(start) + 1}` : `${chosen.length} scenes`}</h2>
      ${chosen.length === 1 ? `<span>${sceneTime(start)} to ${sceneTime(sceneEnd(start))}</span>` : ''}
      <button type="button" onclick="chooseScene(null)">Select none</button>
    </div>
    ${chosen.length === 1 && sceneFindingsHtml(start) ? `<p class="scene-findings">${sceneFindingsHtml(start)}</p>` : ''}
    <ul class="scene-steps">${steps.map(sceneStepHtml).join('')}</ul>
    <div class="actions">
      <button type="button" class="primary" onclick="changeScenes('try',{starts:[...scenesChosen]})" ${sceneBusy() || (some ? '' : 'disabled')}>${chosen.length === 1 ? 'Try this scene' : `Try these scenes (${some})`}</button>
      <button type="button" onclick="changeScenes('reset',{starts:[...scenesChosen]})" ${chosen.some(item => settings[item]) ? '' : 'disabled'}>Everything like the film</button>
    </div>
    ${chosen.length === 1 ? `
      <details class="scene-borders"><summary>This is not one scene</summary>
        <p class="field-help">Stop the video where the new scene begins, then split. Both parts keep their settings.</p>
        <div class="actions">
          <button type="button" onclick="splitScene(${start})">Split here</button>
          <button type="button" onclick="joinScene(${start})" ${start ? '' : 'disabled'}>Join with the scene before</button>
        </div>
      </details>` : ''}
    ${steps.some(step => step.key === 'dust') ? '<p class="field-help">Corrections that you painted into the dust mask of the film do not apply to a scene with settings of its own.</p>' : ''}`;
}

function drawScenes() {
  const { source, starts, changed } = sceneList();
  if (scenesFilm !== source) { scenesFilm = source; scenesChosen.clear(); scenePage = 0; sceneFilter = ''; }
  for (const start of scenesChosen) if (!starts.includes(start)) scenesChosen.delete(start);
  const waiting = (state.phase_progress?.stages || []).find(item => item.key === 'scenes')?.percent !== 100;
  const find = first => `<button type="button" ${first ? 'class="primary"' : ''} onclick="findScenes()" ${sceneBusy() || (source ? '' : 'disabled')}>${first ? 'Find scenes' : 'Find scenes again'}</button>`;
  document.getElementById('app').innerHTML = starts.length ? `
    <section class="work-page scenes-page">
      <div id="sceneStage" class="work-stage"></div>
      <aside id="scenePanel" class="work-panel">${scenePanelHtml()}</aside>
      <div class="work-strip">
        <div class="actions">
          ${changed.length ? `<button type="button" class="${waiting ? 'primary' : 'expert-only'}" onclick="runStage('scenes')" ${sceneBusy()}>Put changed scenes into the film (${changed.length})</button>` : ''}
          ${changed.length && !waiting ? '<span>The scenes that you changed are in the film.</span>' : ''}
          ${find(false)}
        </div>
        <div id="sceneGrid">${sceneGridHtml()}</div>
      </div>
    </section>` : `
    <section class="work-start scenes-page">
      <h1>Single Scenes</h1>
      <p>Repair single scenes more strongly, more gently or not at all. All others follow the settings of the film. Only the scenes that differ are computed again.</p>
      <div class="actions">${find(true)}</div><p class="field-help">${source ? 'ARP looks through the film once: where its cuts are, and how much every scene is damaged. A long film takes a while.' : 'Choose a film on the Overview tab first.'}</p>
    </section>`;
  drawSceneStage();
  loadScenePictures();
}

function redrawScenes() {
  const grid = document.getElementById('sceneGrid'), panel = document.getElementById('scenePanel');
  if (!grid || !panel) return drawScenes();
  grid.innerHTML = sceneGridHtml();
  panel.innerHTML = scenePanelHtml();
  drawSceneStage();
  loadScenePictures();
}

async function loadScenePictures() {
  const first = scenePage * SCENES_PER_PAGE, film = scenesFilm;
  const wanted = shownScenes().slice(first, first + SCENES_PER_PAGE).filter(start => !scenePictures.has(`${start}-${sceneEnd(start)}`));
  if (!wanted.length) return;
  const result = await api(`/api/scenes/pictures?starts=${wanted.join(',')}`);
  if (film !== scenesFilm || !result.ok) return;
  for (const [start, path] of Object.entries(result.pictures)) {
    scenePictures.set(`${start}-${sceneEnd(Number(start))}`, path);
    const place = document.querySelector(`[data-scene="${start}"] .scene-picture`);
    if (place && path) place.innerHTML = `<img src="${media(path)}" alt="">`;
  }
}

function showScenePage(page) { scenePage = Math.max(0, page); redrawScenes(); }

function goToScene(number) {
  const start = sceneList().starts[number - 1];
  if (start === undefined) return;
  sceneFilter = '';
  scenesChosen.clear();
  scenesChosen.add(start);
  showScenePage(Math.floor((number - 1) / SCENES_PER_PAGE));
}

/* A click shows that scene. Its box, or a click with Ctrl, takes it along with the others or out again. */
function chooseScene(start, more = false) {
  if (!more) scenesChosen.clear();
  if (start !== null && !scenesChosen.delete(start)) scenesChosen.add(start);
  document.querySelectorAll('[data-scene]').forEach(card => card.setAttribute('aria-pressed', scenesChosen.has(Number(card.dataset.scene))));
  document.querySelectorAll('[data-scene-more]').forEach(box => { box.checked = scenesChosen.has(Number(box.dataset.sceneMore)); });
  document.getElementById('scenePanel').innerHTML = scenePanelHtml();
  drawSceneStage();
}

function chooseShownScenes() {
  shownScenes().forEach(start => scenesChosen.add(start));
  redrawScenes();
}

async function changeScenes(action, data = {}) {
  const result = await postJson(`/api/scenes/${action}`, data);
  if (!result.ok) { alert(result.error); redrawScenes(); return false; }
  state = result.state;
  drawTabs();
  drawScenes();
  lastRenderSignature = renderSignature();
  return true;
}

function setSceneMode(key, mode) {
  const step = sceneList().steps.find(item => item.key === key), values = {};
  if (mode === 'own') {
    for (const [name, , kind] of step.fields) {
      const allowed = kind.startsWith('select:') ? kind.slice(7).split('|').filter(option => !state.blocked_choices?.[key]?.[name]?.[option]) : null;
      values[name] = !allowed || allowed.includes(step.values[name]) ? step.values[name] : allowed[0];
    }
    if (key === 'cleanup' && !['devignette', 'dearchive', 'ai_descratch'].some(name => values[name] === 'true')) values.devignette = 'true';
  }
  return changeScenes('choose', { starts: [...scenesChosen], step: key, mode, values });
}

function saveSceneStep(key) {
  const step = sceneList().steps.find(item => item.key === key);
  const values = { ...step.values, ...sceneChoice(step).values };
  document.querySelectorAll(`[data-step="${key}"]`).forEach(input => {
    values[input.dataset.sceneField] = input.type === 'checkbox' ? String(input.checked) : input.value;
  });
  const own = Object.fromEntries(step.fields.map(([name]) => [name, values[name]]));
  return changeScenes('choose', { starts: [...scenesChosen], step: key, mode: 'own', values: own });
}

async function findScenes() {
  const { changed } = sceneList();
  if (changed.length && !confirm('Scenes that you split or joined will begin and end as ARP finds them, and lose their settings. Go on?')) return;
  const button = document.querySelector('[onclick="findScenes()"]');
  if (button) button.disabled = true;     // the start itself takes some seconds
  if (!await changeScenes('find') && button) button.disabled = false;
}

function splitScene(start) {
  const frame = start + Math.round((sceneVideo()?.currentTime || 0) * sceneList().fps);
  if (frame <= start || frame >= sceneEnd(start)) return alert('Stop the video at the picture where the new scene begins.');
  return changeScenes('split', { frame });
}

function joinScene(start) {
  const { starts } = sceneList(), before = starts[starts.indexOf(start) - 1];
  scenesChosen.clear();
  scenesChosen.add(before);
  return changeScenes('join', { start });
}
