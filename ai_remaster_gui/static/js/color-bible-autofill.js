// Color Bible: find objects, decide on their colour, make masks. One card per object found.

const cbAuto = {
  data: null, error: '', message: '', loading: false, busy: false, shown: 12, wasRunning: false,
  labels: null, drafts: {}, drawing: null,
};

// ARP finds out itself what a film shows. These are only for what it has missed; the recognition understands English words.
const CB_THINGS = [
  'hat', 'umbrella', 'flag', 'house', 'brick wall', 'fence', 'door', 'tree', 'grass', 'flowers', 'horse', 'dog', 'car', 'carriage', 'train',
  'boat', 'curtain', 'carpet', 'sofa', 'chair', 'table', 'bed', 'lamp',
];

function cbAutoWords() {
  return String(cbAuto.labels ?? cbAuto.data.labels).split(',').map(word => word.trim()).filter(Boolean);
}

// "*" stands for what ARP sees in the film itself, "-hat" for something of it that is to be left out.
function cbAutoLooksFor(word) {
  const words = cbAutoWords().map(item => item.toLowerCase());
  const seen = (cbAuto.data.seen || []).find(item => item.word === word);
  return words.includes(word) || Boolean(seen?.chosen && words.includes('*') && !words.includes('-' + word));
}

function cbAutoLookFor(word, on) {
  const others = cbAutoWords().filter(item => ![word, '-' + word].includes(item.toLowerCase()));
  cbAuto.labels = [...others, ...(on ? [word] : word === '*' || word === 'clothes' || !others.includes('*') ? [] : ['-' + word])].join(', ');
  const field = document.getElementById('cbAutoLabels');
  if (field) field.value = cbAuto.labels;
  if (word === '*') drawColorBible();
}

function cbAutoThingHtml(word, count = 0) {
  const name = word === '*' ? 'What the film shows' : word[0].toUpperCase() + word.slice(1);
  return `<label><input type="checkbox" ${cbAutoLooksFor(word) ? 'checked' : ''} onchange="cbAutoLookFor('${esc(word)}', this.checked)"> <span>${esc(name)}</span>${count
    ? ` <small title="${count === 1 ? 'Seen in 1 shot' : `Seen in ${count} shots`}">${count}</small>` : ''}</label>`;
}

function cbAutoThingsHtml() {
  const seen = cbAuto.data.seen || [];
  const known = new Set(seen.map(item => item.word));
  return `<fieldset class="cb-auto-things"><legend>What shall ARP look for?</legend>${cbAutoThingHtml('*')}${cbAutoThingHtml('clothes')}</fieldset>
    ${seen.length ? `<fieldset class="cb-auto-things"><legend>ARP has seen this in the film</legend>${seen.slice(0, 40).map(item => cbAutoThingHtml(item.word, item.stills.length)).join('')}</fieldset>`
      : '<p class="cb-helper-text">ARP first looks at the picture of every shot and notes what is in it, for example fences, ships or a dog. Then it looks for the most frequent things.</p>'}
    <details class="cb-auto-more" ${cbAuto.moreOpen ? 'open' : ''} ontoggle="cbAuto.moreOpen = this.open"><summary>Something is missing</summary>
      <fieldset class="cb-auto-things"><legend>Tick only what the film really shows. ARP looks for it in every shot and may take something else for it.</legend>${CB_THINGS.filter(word => !known.has(word)).map(word => cbAutoThingHtml(word)).join('')}</fieldset></details>`;
}

const CB_FIND = 'Find objects for the Color Bible';
const CB_MASKS = 'Make Color Bible masks';

async function cbAutoLoad() {
  if (cbAuto.loading) return;
  cbAuto.loading = true;
  try {
    const result = await api('/api/color-bible/autofill');
    if (!result.ok) throw new Error(result.error);
    cbAuto.data = result;
    cbAuto.error = '';
  } catch (error) {
    cbAuto.error = error.message || String(error);
  } finally {
    cbAuto.loading = false;
  }
  if (active === 'color_bible') drawColorBible();
}

// Called with every redraw: fetch once when the page opens, and again when a job has ended.
function cbAutoFollowJobs() {
  const running = Boolean(state.running) && [CB_FIND, CB_MASKS].includes(state.running_stage);
  if (cbAuto.wasRunning && !running) {
    cbAuto.message = '';
    setTimeout(() => { cbAutoLoad(); loadColorBibleData(cbState.activeFilmId, true); });
  } else if (!cbAuto.data && !cbAuto.loading && !cbAuto.error) {
    setTimeout(cbAutoLoad);
  }
  cbAuto.wasRunning = running;
  return running;
}

async function cbAutoSend(action, body) {
  if (cbAuto.busy) return false;
  cbAuto.busy = true;
  cbAuto.error = cbAuto.message = '';
  drawColorBible();
  try {
    const result = await postJson('/api/color-bible/autofill/' + action, body);
    if (!result.ok) throw new Error(result.error || 'That did not work.');
    if (result.proposals) cbAuto.data = { ...cbAuto.data, ...result };
    if (result.message) {
      state.running = true;
      state.running_stage = action === 'masks' ? CB_MASKS : CB_FIND;
    }
    return true;
  } catch (error) {
    cbAuto.error = error.message || String(error);
    return false;
  } finally {
    cbAuto.busy = false;
    drawColorBible();
  }
}

// Polling keeps the page as it is, so that nothing typed or scrolled is lost, until a job starts or ends.
function cbAutoUpdate() {
  const before = cbAuto.wasRunning;
  const running = cbAutoFollowJobs();
  if (running !== before && !isEditingField()) return drawColorBible();
  const progress = document.getElementById('cbAutoProgress');
  if (progress) progress.textContent = cbAutoLastLine();
}

function cbAutoLastLine() {
  return String(state.log || '').trimEnd().split('\n').pop() || '';
}

function cbAutoRedrawCard(id) {
  const focused = document.activeElement?.dataset?.key;
  document.getElementById('cbAutoCard-' + id).outerHTML = cbAutoCardHtml(cbAutoFindProposal(id));
  if (focused) document.querySelector(`[data-key="${focused}"]`)?.focus();
}

// What the person has typed and ticked on a card so far; it survives a redraw.
function cbAutoDraft(proposal) {
  return cbAuto.drafts[proposal.id] ||= {
    name: proposal.name || '', colour: '', colourShot: null, usual: Boolean(proposal.usual?.first),
    shots: new Set(proposal.shots.filter(shot => shot.ticked).map(shot => shot.shot)),
  };
}

function cbAutoFindProposal(id) {
  return cbAuto.data.proposals.find(item => item.id === id);
}

function cbAutoFind() {
  cbAutoSend('find', { labels: document.getElementById('cbAutoLabels')?.value || cbAuto.data?.labels || '' });
}

async function cbAutoDecide(id, action) {
  const proposal = cbAutoFindProposal(id);
  const draft = cbAutoDraft(proposal);
  const colour = draft.colour || (cbAutoTakesUsual(draft) ? proposal.usual.colour : '');
  if (action === 'accept' && !draft.name.trim()) {
    cbAuto.error = '';
    const field = document.getElementById('cbAutoName-' + id);
    field?.setCustomValidity('Give the object a name, for example "Red jacket".');
    field?.reportValidity();
    return;
  }
  const done = await cbAutoSend('decide', {
    id, action, name: draft.name, shots: [...draft.shots], colour,
    colour_shot: colour ? null : draft.colourShot, colour_from: cbAutoKnown(draft)?.ref || '',
  });
  if (!done) return;
  if (action !== 'accept') delete cbAuto.drafts[id];
  await loadColorBibleData(cbState.activeFilmId, true);
}

function cbAutoName(id, field) {
  field.setCustomValidity('');
  const proposal = cbAutoFindProposal(id);
  const draft = cbAutoDraft(proposal);
  const before = cbAutoKnown(draft, true);
  draft.name = field.value;
  // Only the parts that change are redrawn: the field keeps the cursor and the buttons stay clickable.
  if (cbAutoKnown(draft, true) !== before) {
    document.getElementById('cbAutoColours-' + id).innerHTML = cbAutoColoursHtml(proposal);
    const same = document.getElementById('cbAutoSame-' + id);
    if (same) same.innerHTML = cbAutoSameHtml(proposal);
  }
}

// A name decided before, in this film or in another one, brings its colour along, until another colour is picked here.
function cbAutoKnown(draft, offered = false) {
  const name = draft.name.trim().toLowerCase();
  const same = item => item.name.toLowerCase() === name;
  if (!name || (!offered && (draft.colour || draft.colourShot !== null))) return null;
  return (cbAuto.data.decided || []).find(same)
    || (cbAuto.data.entries.some(entry => entry.toLowerCase() === name) ? null : (cbAuto.data.elsewhere || []).find(same))
    || null;
}

// The colour that such a thing nearly always has, for example green for a tree, unless another one is picked or known.
function cbAutoTakesUsual(draft) {
  return draft.usual && !cbAutoKnown(draft);
}

// The objects decided in this film: one click says that this is the same thing. A fence is offered the fences first,
// then come the objects from the nearest shots.
function cbAutoSameHtml(proposal) {
  const id = esc(proposal.id);
  const name = cbAutoDraft(proposal).name.trim().toLowerCase();
  const far = item => Math.min(...item.shots.map(shot => Math.abs(shot - proposal.best_shot)));
  const other = item => !(item.kinds || []).includes(proposal.label.trim().toLowerCase());
  const known = (cbAuto.data.decided || []).map((item, index) => ({ ...item, index })).filter(item => item.picture)
    .sort((one, two) => other(one) - other(two) || far(one) - far(two)).slice(0, 8);
  return known.length ? `<span>The same as</span>${known.map(item => `
    <button type="button" class="cb-auto-same-as" data-key="${id}-same-${item.index}" aria-pressed="${item.name.toLowerCase() === name}" onclick="cbAutoSameAs('${id}', ${item.index})">
      <img src="${media(item.picture)}" alt="" loading="lazy"><span translate="no">${esc(item.name)}</span></button>`).join('')}` : '';
}

function cbAutoSameAs(id, index) {
  const draft = cbAutoDraft(cbAutoFindProposal(id));
  const { name } = cbAuto.data.decided[index];
  const again = draft.name.trim().toLowerCase() === name.toLowerCase();
  Object.assign(draft, { name: again ? '' : name, colour: '', colourShot: null, usual: false });
  cbAutoRedrawCard(id);
}

function cbAutoPickUsual(id) {
  Object.assign(cbAutoDraft(cbAutoFindProposal(id)), { colour: cbAutoFindProposal(id).usual.colour, colourShot: null, usual: true });
  cbAutoRedrawCard(id);
}

function cbAutoPickKnown(id) {
  Object.assign(cbAutoDraft(cbAutoFindProposal(id)), { colour: '', colourShot: null, usual: false });
  cbAutoRedrawCard(id);
}

function cbAutoColoursHtml(proposal) {
  const id = esc(proposal.id);
  const draft = cbAutoDraft(proposal);
  const source = draft.colourShot ?? proposal.best_shot;
  const current = proposal.shots.find(shot => shot.shot === source) || proposal.shots[0];
  const other = cbAutoKnown(draft, true);
  const taken = cbAutoKnown(draft);
  const usual = cbAutoTakesUsual(draft);
  const from = other && (other.film ? `As in ${other.film}` : `As decided for ${other.name}`);
  const swatch = (key, colour, pressed, title, act) => `<button type="button" class="cb-auto-swatch" data-key="${id}-colour-${key}" style="background:${esc(colour)}" aria-pressed="${pressed}" title="${esc(title)} (${esc(colour)})" onclick="${act}"><span class="sr-only">${esc(title)}</span></button>`;
  return `
    <span>Colour</span>
    ${other ? swatch('known', other.colour, Boolean(taken), from, `cbAutoPickKnown('${id}')`) : ''}
    ${cbAutoColours(proposal).map(shot => swatch(shot.shot, shot.colour, !taken && !usual && !draft.colour && shot.shot === source, `As in shot ${shot.shot + 1}`, `cbAutoPickShot('${id}', ${shot.shot})`)).join('')}
    ${proposal.usual ? swatch('usual', proposal.usual.colour, usual, 'The usual colour', `cbAutoPickUsual('${id}')`) : ''}
    <label class="cb-auto-other${draft.colour && !usual ? ' chosen' : ''}">Other <input type="color" data-key="${id}-other" value="${esc(draft.colour || current.colour)}" onchange="cbAutoPickColour('${id}', this.value)"></label>
    ${taken ? `<span>${esc(from)}</span>` : usual ? '<span>The usual colour, not that of the still</span>' : ''}`;
}

function cbAutoTick(id, shot, on) {
  const shots = cbAutoDraft(cbAutoFindProposal(id)).shots;
  shots[on ? 'add' : 'delete'](shot);
  cbAutoRedrawCard(id);
}

function cbAutoPickShot(id, shot) {
  Object.assign(cbAutoDraft(cbAutoFindProposal(id)), { colour: '', colourShot: shot, usual: false });
  cbAutoRedrawCard(id);
}

function cbAutoPickColour(id, colour) {
  Object.assign(cbAutoDraft(cbAutoFindProposal(id)), { colour, colourShot: null, usual: false });
  cbAutoRedrawCard(id);
}

// One swatch for each colour that can be told apart, the proposed one first.
function cbAutoColours(proposal) {
  const best = proposal.shots.find(shot => shot.shot === proposal.best_shot) || proposal.shots[0];
  const chosen = [];
  for (const shot of [best, ...proposal.shots]) {
    if (chosen.length < 8 && chosen.every(other => Math.hypot(...shot.lab.map((value, axis) => value - other.lab[axis])) > 6)) chosen.push(shot);
  }
  return chosen;
}

function cbShotNumbers(numbers) {
  const runs = [];
  for (const number of [...new Set(numbers)].sort((a, b) => a - b)) {
    const last = runs[runs.length - 1];
    if (last && last[1] === number - 1) last[1] = number;
    else runs.push([number, number]);
  }
  return runs.map(([first, last]) => first === last ? `${first + 1}` : `${first + 1}–${last + 1}`).join(', ');
}

function cbAutoCardHtml(proposal) {
  const draft = cbAutoDraft(proposal);
  const source = draft.colourShot ?? proposal.best_shot;
  const current = proposal.shots.find(shot => shot.shot === source) || proposal.shots[0];
  const count = draft.shots.size;
  const id = esc(proposal.id);
  return `
    <article class="cb-auto-card" id="cbAutoCard-${id}" aria-label="${esc(draft.name || proposal.label)}">
      <img class="cb-auto-picture" src="${media(current.crop)}" alt="${esc(proposal.label)} in shot ${current.shot + 1}" loading="lazy">
      <div class="cb-auto-body">
        <label class="cb-auto-name">What is it?
          <input id="cbAutoName-${id}" list="cbAutoNames" value="${esc(draft.name)}" placeholder="e.g. Anna's jacket" maxlength="80" oninput="cbAutoName('${id}', this)">
        </label>
        ${(cbAuto.data.decided || []).some(item => item.picture) ? `<div class="cb-auto-same" id="cbAutoSame-${id}" role="group" aria-label="The same as">${cbAutoSameHtml(proposal)}</div>` : ''}
        <div class="cb-auto-colours" id="cbAutoColours-${id}" role="group" aria-label="Colour">${cbAutoColoursHtml(proposal)}</div>
        ${proposal.difference > 10 ? '<p class="cb-auto-hint">The shots colour this object differently. Pick the colour that is right; all ticked shots get it.</p>' : ''}
        ${proposal.shots.length === 1 ? `<p>Shot ${current.shot + 1}</p>` : `<div class="cb-auto-shots">
          ${proposal.shots.map(shot => `
            <label class="cb-auto-shot" title="${esc(shot.source)}">
              <img src="${media(shot.crop)}" alt="" loading="lazy">
              <span><input type="checkbox" data-key="${id}-tick-${shot.shot}" ${draft.shots.has(shot.shot) ? 'checked' : ''} onchange="cbAutoTick('${id}', ${shot.shot}, this.checked)"> Shot ${shot.shot + 1}${shot.ticked ? '' : ' <em>not sure</em>'}</span>
            </label>`).join('')}
        </div>`}
        <div class="cb-auto-actions">
          <button type="button" class="primary" ${count && !cbAuto.busy ? '' : 'disabled'} onclick="cbAutoDecide('${id}', 'accept')">${count === 1 ? 'Use in this shot' : `Use in ${count} shots`}</button>
          <button type="button" ${cbAuto.busy ? 'disabled' : ''} onclick="cbAutoDecide('${id}', 'reject')">Not useful</button>
        </div>
      </div>
    </article>`;
}

function cbAutoDecidedHtml(title, items, note) {
  if (!items.length) return '';
  return `
    <details class="cb-auto-decided"><summary>${title} (${items.length})</summary>
      <p class="cb-helper-text">${note}</p>
      <ul>${items.map(item => `<li>
        <img src="${media(item.shots[0].crop)}" alt="" loading="lazy">
        <span><strong>${esc(item.name || item.label)}</strong> Shot ${cbShotNumbers(item.shots.filter(shot => item.status !== 'accepted' || shot.ticked).map(shot => shot.shot))}</span>
        <button type="button" class="small" ${cbAuto.busy ? 'disabled' : ''} onclick="cbAutoDecide('${esc(item.id)}', 'reopen')">Take back</button>
      </li>`).join('')}</ul>
    </details>`;
}

function cbAutoStepsHtml(data, open, running) {
  const jobs = data.jobs.length;
  const accepted = data.proposals.some(item => item.status === 'accepted') || (cbState.data?.assignments || []).length > 0;
  const now = running ? (state.running_stage === CB_MASKS ? 3 : 1) : open ? 2 : jobs ? 3 : accepted ? 4 : 1;
  return `<ol class="cb-auto-steps">${['Find objects', 'Decide on colours', 'Make masks', 'Colourise'].map((name, index) =>
    `<li${index + 1 === now ? ' aria-current="step"' : ''}>${name}</li>`).join('')}</ol>`;
}

function cbAutoHtml() {
  const running = cbAutoFollowJobs();
  const data = cbAuto.data;
  const error = cbAuto.error ? `<p class="cb-auto-error" role="alert">${esc(cbAuto.error)} <button type="button" class="small" onclick="cbAuto.error = ''; cbAutoLoad()">OK</button></p>` : '';
  if (!data) return `<section class="card cb-auto" aria-busy="true"><h1>Color Bible</h1>${error || '<p>Loading…</p>'}</section>`;
  const open = data.proposals.filter(item => item.status === 'open');
  const several = open.filter(item => item.shots.length > 1);
  const single = open.filter(item => item.shots.length === 1);
  // With only one scene, or nothing that returns, the objects of single shots are the work list.
  const main = several.length ? several : single;
  const rest = several.length ? single : [];
  const locked = running || state.running || cbAuto.busy || !data.ready;
  const failed = data.jobs.filter(job => job.error);
  return `
    <section class="card cb-auto">
      <h1>Color Bible</h1>
      <p class="cb-auto-lead">Decide once which colour an object has, and it gets that colour in every shot. ARP looks for objects, you decide. Nothing is coloured before that.</p>
      ${cbAutoStepsHtml(data, open.length, running)}
      ${error}
      ${data.ready ? '' : earlierStepHtml('colour', `<p class="cb-auto-hint">${esc(data.reason)}</p>`)}
      ${data.recognition ? cbAutoThingsHtml() : ''}
      <div class="cb-auto-find">
        <label class="expert-only">Look for
          <input id="cbAutoLabels" value="${esc(cbAuto.labels ?? data.labels)}" oninput="cbAuto.labels = this.value" ${data.recognition ? '' : 'disabled'} aria-describedby="cbAutoFindHelp">
        </label>
        <button type="button" class="${open.length || data.jobs.length || !data.recognition ? '' : 'primary'}" ${locked ? 'disabled' : ''} onclick="cbAutoFind()">${data.updated_at ? 'Search again' : 'Find objects'}</button>
        <button type="button" class="${open.length || data.jobs.length || data.recognition ? '' : 'primary'}" ${data.ready ? '' : 'disabled'} onclick="cbDrawOpen()">Paint an object</button>
      </div>
      <p id="cbAutoFindHelp" class="cb-helper-text">${data.recognition
        ? '<span class="expert-only">“*” means what the film shows, “clothes” the clothes of every person, “-hat” no hats. Other things in English words, separated by commas: *, clothes, piano.</span>'
        : 'ARP cannot recognise objects by itself yet, one program is missing. Until then, paint an object in one shot; ARP finds it in the others.'}${data.recognition && !data.tracker
        ? ' <span>SAM 2.1 is not installed. With it the search is faster and the outlines are more exact.</span>' : ''}</p>
      ${data.recognition ? '' : `<div class="actions"><button type="button" onclick="installModelEnv('transformers_seg')" ${state.running ? 'disabled' : ''}>Install the recognition</button></div><p class="cb-helper-text" data-env-status="transformers_seg"></p>`}
      ${running ? `<p class="cb-auto-progress" role="status">${esc(state.running_stage)}… <span id="cbAutoProgress">${esc(cbAutoLastLine())}</span></p>` : ''}
      ${data.notes.map(note => `<p class="cb-auto-hint">${esc(note)}</p>`).join('')}
    </section>
    ${main.length ? `
      <section class="card cb-auto" aria-labelledby="cbAutoInbox">
        <h2 id="cbAutoInbox">${main.length} object${main.length === 1 ? '' : 's'} to decide</h2>
        <p class="cb-helper-text">Largest colour differences and longest time on screen first. What was decided before is offered with a picture: click it if this is the same thing, and both share one colour.</p>
        <datalist id="cbAutoNames">${[...new Set([...data.entries, ...(data.elsewhere || []).map(item => item.name)])].map(name => `<option value="${esc(name)}">`).join('')}</datalist>
        ${main.slice(0, cbAuto.shown).map(cbAutoCardHtml).join('')}
        ${main.length > cbAuto.shown ? `<button type="button" onclick="cbAuto.shown += 12; drawColorBible()">Show ${Math.min(12, main.length - cbAuto.shown)} more</button>` : ''}
        ${rest.length ? `<details class="cb-auto-single" ${cbAuto.singleOpen ? 'open' : ''} ontoggle="cbAuto.singleOpen = this.open"><summary>Seen in one shot only (${rest.length})</summary>
          <p class="cb-helper-text">Worth an entry only if the colour there is wrong, or if it is an object from above seen from another side.</p>
          ${rest.slice(0, cbAuto.shown).map(cbAutoCardHtml).join('')}
          ${rest.length > cbAuto.shown ? '<button type="button" onclick="cbAuto.shown += 12; drawColorBible()">Show more</button>' : ''}
        </details>` : ''}
      </section>` : data.updated_at && !running && !data.jobs.length ? '<section class="card cb-auto"><p>Nothing is waiting for a decision.</p></section>' : ''}
    ${data.jobs.length ? `
      <section class="card cb-auto" aria-labelledby="cbAutoMasks">
        <h2 id="cbAutoMasks">${data.jobs.length} mask${data.jobs.length === 1 ? '' : 's'} to make</h2>
        <p>A mask tells ARP where the object is in every frame of a shot. ${data.tracker ? 'SAM 2.1 follows it.' : 'SAM 2.1 is not installed, so ARP follows the motion of the picture. That suits calm shots; check busy ones.'}</p>
        ${failed.length ? `<ul class="cb-auto-failed">${failed.map(job => `<li>Shot ${job.shot + 1}, ${esc(job.name)}: ${esc(job.error)}</li>`).join('')}</ul>` : ''}
        <button type="button" class="${open.length ? '' : 'primary'}" ${locked ? 'disabled' : ''} onclick="cbAutoSend('masks', {})">Make masks</button>
      </section>` : ''}
    ${!data.jobs.length && !open.length && data.proposals.some(item => item.status === 'accepted') ? `
      <section class="card cb-auto"><h2>Ready to colourise</h2>
        <p>The entries and their masks are in place. Colourising again changes only the shots concerned.</p>
        <button type="button" class="primary" onclick="selectTab('colour')">Go to Colorization</button>
      </section>` : ''}
    <div class="cb-auto-history">
      ${cbAutoDecidedHtml('Used', data.proposals.filter(item => item.status === 'accepted'), 'Taking one back removes its colour and shots from the Color Bible.')}
      ${cbAutoDecidedHtml('Not useful', data.proposals.filter(item => item.status === 'rejected'), 'These are not proposed again.')}
    </div>`;
}

// --- Painting an object on a still ---

function cbDrawOpen(position = 0) {
  const stills = cbAuto.data.stills;
  cbAuto.drawing = { position: Math.max(0, Math.min(stills.length - 1, position)), subtract: false, size: 36, last: null, name: cbAuto.drawing?.name || '' };
  let modal = document.getElementById('cbDrawModal');
  if (!modal) {
    modal = document.createElement('div');
    modal.id = 'cbDrawModal';
    modal.className = 'image-modal';
    document.body.appendChild(modal);
  }
  modal.innerHTML = `
    <div class="image-modal-panel cb-draw" role="dialog" aria-modal="true" aria-labelledby="cbDrawTitle">
      <div class="image-modal-heading"><strong id="cbDrawTitle">Paint an object</strong><button type="button" onclick="cbDrawClose()">Close</button></div>
      <p>Paint over the whole object in one shot. ARP looks for it in the other shots.</p>
      <div class="cb-draw-bar">
        <button type="button" onclick="cbDrawStep(-1)">Previous</button>
        <label>Shot <input id="cbDrawShot" type="number" min="1" onchange="cbDrawGo(Number(this.value))"></label>
        <button type="button" onclick="cbDrawStep(1)">Next</button>
        <button type="button" id="cbDrawPaint" aria-pressed="true" onclick="cbDrawTool(false)">Paint</button>
        <button type="button" id="cbDrawErase" aria-pressed="false" onclick="cbDrawTool(true)">Erase</button>
        <label>Brush <input type="range" min="4" max="160" value="36" oninput="cbAuto.drawing.size = Number(this.value)"></label>
        <button type="button" onclick="cbDrawClear()">Clear</button>
      </div>
      <div class="cb-draw-canvas"><canvas id="cbDrawImage"></canvas><canvas id="cbDrawPaintLayer"></canvas></div>
      <div class="cb-draw-bar">
        <label class="cb-auto-name">What is it? <input id="cbDrawName" list="cbAutoNames" maxlength="80" placeholder="e.g. Anna's jacket" value="${esc(cbAuto.drawing.name)}" oninput="cbAuto.drawing.name = this.value"></label>
        <button type="button" class="primary" onclick="cbDrawSave()">Find it in the film</button>
        <span id="cbDrawStatus" role="status"></span>
      </div>
    </div>`;
  const layer = document.getElementById('cbDrawPaintLayer');
  layer.addEventListener('pointerdown', event => {
    if (event.button) return;
    layer.setPointerCapture(event.pointerId);
    cbAuto.drawing.last = paintMaskStroke(layer, event, { ...cbAuto.drawing, last: null });
  });
  layer.addEventListener('pointermove', event => {
    if (event.buttons & 1) cbAuto.drawing.last = paintMaskStroke(layer, event, cbAuto.drawing);
  });
  cbDrawShow();
}

function cbDrawClose() {
  document.getElementById('cbDrawModal')?.remove();
}

function cbDrawShow() {
  const still = cbAuto.data.stills[cbAuto.drawing.position];
  document.getElementById('cbDrawShot').value = still.shot + 1;
  const image = new Image();
  image.onload = () => {
    const scale = Math.min(1, 1400 / Math.max(image.naturalWidth, image.naturalHeight));
    for (const id of ['cbDrawImage', 'cbDrawPaintLayer']) {
      const canvas = document.getElementById(id);
      canvas.width = Math.round(image.naturalWidth * scale);
      canvas.height = Math.round(image.naturalHeight * scale);
    }
    const canvas = document.getElementById('cbDrawImage');
    canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
  };
  image.src = media(still.colour);
}

function cbDrawStep(by) {
  cbAuto.drawing.position = Math.max(0, Math.min(cbAuto.data.stills.length - 1, cbAuto.drawing.position + by));
  cbDrawShow();
}

function cbDrawGo(number) {
  const stills = cbAuto.data.stills;
  const nearest = stills.reduce((best, still, index) => Math.abs(still.shot + 1 - number) < Math.abs(stills[best].shot + 1 - number) ? index : best, 0);
  cbAuto.drawing.position = nearest;
  cbDrawShow();
}

function cbDrawTool(subtract) {
  cbAuto.drawing.subtract = subtract;
  document.getElementById('cbDrawPaint').setAttribute('aria-pressed', String(!subtract));
  document.getElementById('cbDrawErase').setAttribute('aria-pressed', String(subtract));
}

function cbDrawClear() {
  const canvas = document.getElementById('cbDrawPaintLayer');
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

async function cbDrawSave() {
  const status = document.getElementById('cbDrawStatus');
  status.textContent = 'Saving…';
  const saved = await cbAutoSend('draw', {
    shot: cbAuto.data.stills[cbAuto.drawing.position].shot, name: cbAuto.drawing.name,
    image: document.getElementById('cbDrawPaintLayer').toDataURL('image/png'),
  });
  if (saved) {
    cbAuto.drawing.name = '';
    return cbDrawClose();
  }
  status.textContent = cbAuto.error;
  cbAuto.error = '';
}
