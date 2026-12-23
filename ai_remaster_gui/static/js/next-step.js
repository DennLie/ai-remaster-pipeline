/* One line above every page: what to do next, and the button that does it. */

const NEXT_STEP_TASKS = {
  shots: 'Find the shots of the film',
  references: 'Make one coloured still for every shot',
  colour: 'Carry the colours of the stills through the film',
  recomp: 'Put picture, colour and sound together',
  audio: 'Make a soundtrack',
  upscale: 'Enlarge the finished film',
  outpaint: 'Extend the picture',
};

function nextStep(now) {
  const film = now.settings?.global?.source;
  const stages = now.phase_progress?.stages || [];
  if (now.running || now.queue_running) {
    const row = stages.find(item => item.stage === now.running_stage);
    return { text: `${now.running_stage || 'The whole remaster'} is running`, percent: row?.percent ?? null, detail: row?.label || '' };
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
  if (next.key === 'colour' && now.settings?.colour?.method === 'osi_masked_lab') {
    const open = !bible.searched ? 'Check that the same object has the same colour in every shot'
      : bible.open ? `Decide on the colour of ${bible.open} object${bible.open === 1 ? '' : 's'}`
      : bible.masks ? `Make ${bible.masks} mask${bible.masks === 1 ? '' : 's'} for the chosen colours` : '';
    if (open) return { text: open, button: 'Open Color Bible', act: "selectTab('color_bible')", skip: 'Colourise without it', skipAct: "runStage('colour')" };
  }
  const redo = next.label.startsWith('Changed');
  const task = NEXT_STEP_TASKS[next.key];
  return {
    text: `${task || next.stage}${redo ? ' again, because its settings or inputs changed' : ''}`,
    detail: next.percent ? next.label : '',
    // Repairs and comparisons are chosen on their own page.
    button: task ? 'Run this step' : `Open ${next.stage}`,
    act: task ? `runStage('${next.key}')` : `selectTab('${next.key}')`,
    skip: 'Run everything', skipAct: 'runAll()',
  };
}

function drawNextStep() {
  const place = document.getElementById('nextStep');
  if (!place) return;
  const step = nextStep(state);
  const html = `
    <span class="next-step-text">${step.percent === undefined ? '<strong>Next</strong> ' : ''}${esc(step.text)}${step.detail ? ` <small>${esc(step.detail)}</small>` : ''}</span>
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
