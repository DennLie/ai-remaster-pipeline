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
    return { text: `${place}${now.running_stage || 'The whole remaster'} is running`, percent: work.percent ?? null, detail: work.label || '' };
  }
  if (!film) return { text: 'Choose a film, or one scene of it', button: 'Choose…', act: 'browseGlobalSource()' };
  if (now.blocked_stages?.length) {
    return {
      text: `Not licensed for commercial use: the methods selected for ${now.blocked_stages.join(', ')}`,
      button: 'Use permitted methods', act: 'usePermittedMethods()', warning: true,
    };
  }
  const next = stages.find(item => item.percent < 100);
  if (!next) {
    return stages.length
      ? { text: 'Finished. Every stage is up to date', button: 'Show the result', act: "selectTab('output')" }
      : { text: 'No stage is switched on', button: 'Choose stages', act: "selectTab('global')" };
  }
  const bible = now.color_bible_waiting || {};
  const finish = { button: 'Finish the film', act: "runFilms('finish',true)" };
  const coloured = now.settings?.colour?.method === 'osi_masked_lab';
  if (next.key === 'colour' && coloured) {
    const open = !bible.searched ? 'Check that the same object has the same colour in every shot'
      : bible.open ? `Decide on the colour of ${bible.open} object${bible.open === 1 ? '' : 's'}` : '';
    if (open) return { text: open, button: 'Open Color Bible', act: "selectTab('color_bible')", skip: 'Finish without it', skipAct: finish.act };
    if (bible.masks) return { text: `Make ${bible.masks} mask${bible.masks === 1 ? '' : 's'} for the chosen colours, then colourise`, ...finish };
  }
  const redo = next.label.startsWith('Changed');
  const task = NEXT_STEP_TASKS[next.key];
  if (task && coloured && ['shots', 'references'].includes(next.key) && !redo) {
    return {
      text: 'Find the shots, make a coloured still for each and look for objects', detail: next.percent ? `${next.stage}: ${next.label}` : '',
      button: 'Prepare the film', act: "runFilms('prepare',true)", skip: 'Run only this step', skipAct: `runStage('${next.key}')`,
    };
  }
  const said = { text: `${task || next.stage}${redo ? ' again, because its settings or inputs changed' : ''}`, detail: next.percent ? next.label : '' };
  if (task) return { ...said, ...finish, skip: 'Run only this step', skipAct: `runStage('${next.key}')` };
  // A repair can run as it is set up. Its methods are compared on its own page, and one without a method is chosen there first.
  const open = { button: `Open ${next.stage}`, act: `selectTab('${next.key}')` };
  if (now.settings?.[next.key]?.method === 'off') return { ...said, ...open };
  const run = coloured ? { button: 'Prepare the film', act: "runFilms('prepare',true)" } : finish;
  return { ...said, ...run, skip: open.button, skipAct: open.act };
}

function drawNextStep() {
  const place = document.getElementById('nextStep');
  if (!place) return;
  const step = nextStep(state);
  const html = `
    <span class="next-step-text">${step.percent === undefined ? '<strong>Up next</strong> ' : ''}${esc(step.text)}${step.detail ? ` <small>${esc(step.detail)}</small>` : ''}</span>
    ${step.percent == null ? '' : `<progress max="100" value="${Number(step.percent)}" aria-label="${esc(step.text)}"></progress>`}
    ${step.button ? `<button type="button" class="primary" onclick="${step.act}">${esc(step.button)}</button>` : ''}
    ${step.skip ? `<button type="button" onclick="${step.skipAct}">${esc(step.skip)}</button>` : ''}`;
  if (place.dataset.drawn === html) return;
  place.dataset.drawn = html;
  place.className = `next-step${step.warning ? ' is-warning' : ''}`;
  place.innerHTML = html;
}

async function usePermittedMethods() {
  const result = await postJson('/api/use-permitted-methods', {});
  if (!result.ok) return alert(result.error);
  await refresh(true);
}
