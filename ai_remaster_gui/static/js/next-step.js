/* One line above every page: what to do next, and the button that does it. */

const NEXT_STEP_TASKS = {
  scenes: 'Restore the scenes that are set differently',
  shots: 'Find the shots of the film',
  references: 'Make one coloured still for every shot',
  colour: 'Carry the colours of the stills through the film',
  recomp: 'Put picture, colour and sound together',
  audio: 'Make a soundtrack',
  upscale: 'Enlarge the finished film',
  film: 'Save the finished film',
  outpaint: 'Extend the picture',
};

function nextStep(now) {
  const film = now.settings?.global?.source;
  const stages = now.phase_progress?.stages || [];
  if (now.running || now.queue_running) {
    const making = now.source_preparing || {};
    const row = stages.find(item => item.stage === now.running_stage);
    const run = now.films?.run || {};
    const place = run.total > 1 ? `Film ${run.position} of ${run.total}: ` : '';
    if (making.label) return { text: place + making.label, percent: making.percent };
    const work = row || now.running_progress || {};
    return { text: `${place}${now.running_stage || 'The whole remaster'} is running`, percent: work.percent ?? null, detail: work.label === 'Running' ? '' : work.label || '' };
  }
  if (!film) return { text: 'Choose a film, or one scene of it', button: 'Choose…', act: 'browseGlobalSource()' };
  if (now.blocked_stages?.length) {
    return {
      text: `Not licensed for commercial use: the methods selected for ${now.blocked_stages.join(', ')}`,
      button: 'Use permitted methods', act: 'usePermittedMethods()', warning: true,
    };
  }
  if (now.film_advice && !stages.some(item => item.percent > 0)) {
    // Nothing has been done yet and no repair is switched on. What the film needs is found out first, and can be left out.
    const found = now.film_advice === 'set_up', plain = nextStep({ ...now, film_advice: '' });
    return {
      text: found ? 'Switch on the repairs that the film needs' : 'Find out which repairs the film needs', then: stages.map(item => item.stage),
      button: found ? 'Show what ARP found' : 'Let ARP judge the film…', act: "selectTab('scenes')",
      there: found ? { button: 'Set it up like this', act: "changeScenes('suggest')" } : { button: 'Find scenes', act: 'findScenes()' },
      skip: stages.length ? 'Go on without repairs' : plain.button, skipAct: plain.act,
    };
  }
  const [next, ...later] = stages.filter(item => item.percent < 100);
  if (!next) {
    return stages.length
      ? { text: 'Finished. Every stage is up to date', done: true, button: 'Show the result', act: "selectTab('output')" }
      : { text: 'No stage is switched on', button: 'Choose stages', act: "selectTab('global')" };
  }
  const bible = now.color_bible_waiting || {};
  const finish = { button: 'Finish the film', act: "runFilms('finish',true)" };
  const coloured = now.settings?.colour?.method === 'osi_masked_lab';
  const then = later.map(item => item.stage);
  if (next.key === 'colour' && coloured) {
    const open = !bible.searched ? 'Check that the same object has the same colour in every shot'
      : bible.open ? `Decide on the colour of ${bible.open} object${bible.open === 1 ? '' : 's'}` : '';
    const there = bible.searched ? {} : { button: 'Find objects', act: 'cbAutoFind()' };
    if (open) return { text: open, button: 'Open Color Bible', act: "selectTab('color_bible')", there, then: [next.stage, ...then], skip: 'Finish without it', skipAct: finish.act };
    if (bible.masks) return { text: `Make ${bible.masks} mask${bible.masks === 1 ? '' : 's'} for the chosen colours, then colourise`, then, ...finish };
  }
  const redo = next.label.startsWith('Changed');
  const audio = now.settings?.audio || {};
  if (next.key === 'audio' && !audio.sound_file && audio.create_music === 'false' && audio.create_sfx === 'false') {
    return { text: 'Choose a sound for the film', button: `Go to ${next.stage}`, act: "selectTab('audio')", then };
  }
  const task = next.key === 'audio' && audio.sound_file ? 'Put your sound on the film' : NEXT_STEP_TASKS[next.key];
  if (task && coloured && ['shots', 'references'].includes(next.key) && !redo) {
    const stills = bible.searched ? task : 'Make one coloured still for every shot and look for objects';
    return {
      text: next.key === 'shots' ? 'Find the shots, make a coloured still for each and look for objects' : stills, detail: next.percent ? `${next.stage}: ${next.label}` : '',
      then: later.filter(item => item.key !== 'references').map(item => item.stage),
      button: 'Prepare the film', act: "runFilms('prepare',true)", skip: 'Run only this step', skipAct: `runStage('${next.key}')`,
    };
  }
  const said = { text: `${task || next.stage}${redo ? ' again, because its settings or inputs changed' : ''}`, detail: next.percent ? next.label : '', then };
  if (task) return { ...said, ...finish, skip: 'Run only this step', skipAct: `runStage('${next.key}')` };
  // A repair can run as it is set up. Its methods are compared on its own page, and one without a method is chosen there first.
  const open = { button: `Go to ${next.stage}`, act: `selectTab('${next.key}')` };
  if (now.settings?.[next.key]?.method === 'off') return { ...said, text: `Choose a method for ${next.stage}`, ...open };
  const run = coloured ? { button: 'Prepare the film', act: "runFilms('prepare',true)" } : finish;
  return { ...said, ...run, skip: open.button, skipAct: open.act };
}

/* A page that is already open needs no button that opens it. It may have one of its own for the step. */
function nextStepOn(page, now) {
  const step = nextStep(now), here = `selectTab('${page}')`;
  if (step.act === here) Object.assign(step, { button: '', act: '' }, step.there);
  if (step.skipAct === here) Object.assign(step, { skip: '', skipAct: '' });
  return step;
}

function drawNextStep() {
  const place = document.getElementById('nextStep');
  if (!place) return;
  const step = nextStepOn(active, state);
  const html = `
    <span class="next-step-text">${step.percent === undefined && !step.done ? '<strong>Up next</strong> ' : ''}${esc(step.text)}${step.detail ? ` <small>${esc(step.detail)}</small>` : ''}${step.then?.length ? ` <small class="next-step-then">${esc(`Then: ${step.then.join(', ')}`)}</small>` : ''}</span>
    ${step.percent == null ? '' : `<progress max="100" value="${Number(step.percent)}" aria-label="${esc(step.text)}"></progress>`}
    ${step.button ? `<button type="button" class="primary" onclick="${step.act}">${esc(step.button)}</button>` : ''}
    ${step.skip ? `<button type="button" onclick="${step.skipAct}">${esc(step.skip)}</button>` : ''}`;
  if (place.dataset.drawn === html) return;
  place.dataset.drawn = html;
  place.className = `next-step${step.warning ? ' is-warning' : ''}`;
  place.innerHTML = html;
}

/* The first step before this one that is still open. */
function earlierStep(key) {
  const stages = state.phase_progress?.stages || [], place = stages.findIndex(item => item.key === key);
  return stages.slice(0, place < 0 ? stages.length : place).find(item => item.percent < 100);
}

function earlierStepButton(key) {
  const first = earlierStep(key);
  if (!first) return '';
  const open = state.settings[first.key]?.method === 'off', act = open ? 'selectTab' : 'runStage';
  return `<button type="button" onclick="${act}('${first.key}')" ${state.running || state.queue_running ? 'disabled' : ''}>${esc(open ? `Go to ${first.stage}` : `Run ${first.stage}`)}</button>`;
}

/* What a page says that has to wait, with the button for the step that is missing first. */
function earlierStepHtml(key, otherwise = '') {
  const first = earlierStep(key);
  return first ? `<p class="earlier-step"><span>${esc(`Run ${first.stage} first.`)}</span> ${earlierStepButton(key)}</p>` : otherwise;
}

/* The server did not begin a step. If an earlier one or another method is needed first, the answer comes with the button for it. */
async function sayRefusal(key, result) {
  const step = stage(result.needs), title = stage(key)?.title;
  if (!step && !state.blocked_stages?.includes(title)) return alert(result.message);
  const page = step && (result.by_hand || state.settings[step.key]?.method === 'off');
  if (page && step.key === active) return alert(result.message);
  const label = !step ? 'Use permitted methods' : page ? `Go to ${step.title}` : `Run ${step.title}`;
  const go = await choiceDialog({
    title: step ? 'Another step comes first' : 'This method is not permitted', message: result.message,
    choices: [{ label, value: 'go', className: 'primary', default: true }, { label: 'Cancel', value: null }],
  });
  if (!go) return;
  if (!step) return usePermittedMethods();
  return page ? selectTab(step.key) : runStage(step.key);
}

/* What is missing for a run is said before it begins, in one list. True if it may begin. */
async function readyToStart(run) {
  const { missing = [], begins = true } = await postJson('/api/start-check', run);
  if (!missing.length) return true;
  const stops = missing.some(item => item.stops);
  const start = !stops ? 'Go on' : run.stage || !begins ? '' : 'Start all the same';
  const answer = await choiceDialog({
    title: stops ? 'Something is still missing' : 'Before it starts',
    message: start && stops ? 'ARP can begin, but it stops at the step for which something is missing.' : '',
    html: missingHtml(missing),
    choices: [
      ...(start ? [{ label: start, value: '', className: stops ? '' : 'primary', default: !stops }] : []),
      { label: start ? 'Cancel' : 'Close', value: null, default: stops },
    ],
  });
  if (answer) selectTab(answer);
  return answer === '';
}

const missingPage = page => ({ settings: 'Settings', cache: 'Cached Files', output: 'Output' })[page] || stage(page)?.title || page;

const missingButton = item => item.page && item.page !== active
  ? `<button type="button" data-choice="${esc(item.page)}">${esc(`Go to ${missingPage(item.page)}`)}</button>` : '';

function missingHtml(missing, button = missingButton) {
  return `<ul class="missing-list">${missing.map(item => `
    <li class="${item.stops ? 'stops' : ''}">
      <strong>${esc(item.what)}</strong>
      <ul>${item.steps.map(({ step, size }) => `<li><span>${esc(step)}</span>${size ? ` <small>${esc(`about ${size} GB`)}</small>` : ''}</li>`).join('')}</ul>
      <p>${esc(item.do)}</p>
      ${item.names ? `<p class="expert-only field-help" translate="no">${esc(item.names)}</p>` : ''}
      ${button(item)}
    </li>`).join('')}</ul>`;
}

async function usePermittedMethods() {
  const result = await postJson('/api/use-permitted-methods', {});
  if (!result.ok) return alert(result.error);
  await refresh(true);
}
