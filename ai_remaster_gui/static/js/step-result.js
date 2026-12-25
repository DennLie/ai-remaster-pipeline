/* A step that ARP does by itself opens with its result, before and after. The comparison desk comes behind the second button.
   Flicker and shaking cannot be seen on a still, so those two show a short piece of the film. */
const STEP_LOOKS = {
  denoise: { look: 'Look at faces and fine patterns: they should stay clear.' },
  deflicker: { look: 'Watch the brightness: it should stay even.', moving: true },
  enhancement: { look: 'Look at the edges: clearer, but without bright lines beside them.' },
  stabilize: { look: 'Watch the edge of the picture: it should stand still.', moving: true },
};
const STEP_PLACES = 9, STEP_SECONDS = 4;
const stepDesk = new Set();  // steps whose comparison desk is open
let stepShown = { file: '', place: 4, after: true, frames: 0 }, stepLoad = 0;

function stepHasResultPage(key) {
  return Boolean(STEP_LOOKS[key]) && settings(key).method !== 'off';
}

function stepResultFirst(key) {
  return stepHasResultPage(key) && !stepDesk.has(key);
}

function showStepDesk(open) {
  stepDesk[open ? 'add' : 'delete'](active);
  denoiseWorkspaceDeactivate();
  draw();
}

/* Without a method there is no result to go back to; a method that is chosen on the desk leaves the desk open. */
function markStepDesk(key) {
  if (!STEP_LOOKS[key]) return;
  stepDesk.add(key);
  if (!stepHasResultPage(key)) return;
  document.querySelector('.comparison-workbench-title')?.insertAdjacentHTML('afterbegin', '<button type="button" onclick="showStepDesk(false)">Back to the result</button>');
}

function stepResultKey(key) {
  const progress = stageProgress(key);
  return JSON.stringify([progress.percent, progress.label, state.running, state.queue_running, state.expected_outputs?.[key]]);
}

function refreshStepResult() {
  const page = document.querySelector('.step-result');
  if (page && page.dataset.key !== stepResultKey(active)) drawStepResult(stage(active));
}

function drawStepResult(st) {
  const progress = stageProgress(st.key), done = progress.percent === 100, look = STEP_LOOKS[st.key];
  document.getElementById('app').innerHTML = `
    <section class="${done ? 'work-page' : 'work-start'} step-result" data-key="${esc(stepResultKey(st.key))}">
      ${done ? `<div class="work-stage">
        <div class="work-picture">${['before', 'after'].map(side => look.moving
          ? `<video data-step-side="${side}" muted loop autoplay playsinline controls hidden></video>` : `<img data-step-side="${side}" alt="" hidden>`).join('')}</div>
        <div class="work-transport">
          <div class="work-switch" role="group" aria-label="Before and after"><button type="button" data-step="before" onclick="showStepSide(false)">Before</button><button type="button" data-step="after" onclick="showStepSide(true)">After</button></div>
          <button type="button" onclick="showStepPlace(-1)">Previous place</button><button type="button" onclick="showStepPlace(1)">Next place</button>
          <output data-step="status" role="status"></output>
        </div>
      </div>` : ''}
      <div class="${done ? 'work-panel' : ''}">
        <h1>${esc(st.title)}</h1>
        ${done ? `<p>This is the result, and the film uses it.</p><p>${look.look}</p>`
          : `<p>ARP does this by itself, with the method that suits most films. You do not have to choose anything.</p>${progressHtml(progress.percent, progress.label)}`}
        <div class="actions">
          ${done ? '<button type="button" class="primary" onclick="selectTab(\'global\')">Looks good</button>'
            : `<button type="button" class="primary" onclick="runStage('${st.key}')" ${notNow()}>Run ${esc(st.title)}</button>`}
          <button type="button" onclick="showStepDesk(true)">Try another method</button>
        </div>
      </div>
    </section>`;
  if (!done) return;
  const file = String(state.expected_outputs?.[st.key]);
  if (stepShown.file !== file) stepShown = { file, place: Math.floor(STEP_PLACES / 2), after: true, frames: 0 };
  showStepSide(stepShown.after);
  loadStepPlace();
}

function showStepSide(after) {
  stepShown.after = after;
  const shown = document.querySelector(`[data-step-side="${after ? 'after' : 'before'}"]`), other = document.querySelector(`[data-step-side="${after ? 'before' : 'after'}"]`);
  if (!shown || !other) return;
  if (shown.play && other.readyState) shown.currentTime = other.currentTime;
  shown.hidden = false;
  other.hidden = true;
  for (const [name, on] of [['before', !after], ['after', after]]) document.querySelector(`[data-step="${name}"]`)?.setAttribute('aria-pressed', String(on));
}

function showStepPlace(by) {
  stepShown.place = (stepShown.place + by + STEP_PLACES) % STEP_PLACES;
  loadStepPlace();
}

async function loadStepPlace() {
  const mine = ++stepLoad, key = active, say = text => {
    const status = document.querySelector('[data-step="status"]');
    if (status && mine === stepLoad) status.textContent = text;
  };
  const read = async frame => {
    const data = await api(`/api/frame-inspector?stage=${key}&frame=${frame}`);
    if (!data.ok) throw Error(data.error || 'The frame could not be read.');
    return data;
  };
  say('Loading the pictures…');
  try {
    if (!stepShown.frames) stepShown.frames = (await read(0)).frames;
    const frame = Math.floor((stepShown.place + 0.5) / STEP_PLACES * stepShown.frames), data = await read(frame);
    if (mine !== stepLoad || active !== key) return;
    const seconds = Math.max(0, Math.min(frame, data.frames - STEP_SECONDS * data.fps) / data.fps);
    for (const side of ['before', 'after']) {
      const place = document.querySelector(`[data-step-side="${side}"]`);
      if (place) place.src = STEP_LOOKS[key].moving ? mediaClip(data[`${side}_video`], seconds.toFixed(3), (seconds + STEP_SECONDS).toFixed(3), `step_${key}_${side}`) : media(data[side]);
    }
    say(`Place ${stepShown.place + 1} of ${STEP_PLACES}`);
  } catch (error) { say(error.message); }
}
