/* Films and scenes: single scenes, several clips or whole films side by side. */

const filmsOff = new Set();

function filmPartText(film) {
  if (!film.start && !film.end) return 'whole film';
  return `${formatSeconds(film.start)} to ${film.end ? formatSeconds(film.end) : 'the end'}`;
}

function filmStatusText(film, run, rows = []) {
  if (film.missing) return 'File not found';
  if (rows.some(other => other !== film && other.source === film.source && other.start === film.start && other.end === film.end)) {
    return film.current ? 'Mark the start and end of this scene at the film above' : 'Same part as another line';
  }
  if (film.current && run.total) return 'Running';
  if (film.note) return film.note;
  return film.percent >= 100 ? 'Finished' : film.percent ? `${film.percent}% complete` : 'Not started';
}

function filmListHtml() {
  const { rows = [], run = {} } = state.films || {};
  const busy = state.running || state.queue_running ? 'disabled' : '';
  const chosen = rows.filter(film => !filmsOff.has(film.id) && !film.missing).length;
  const several = rows.length > 1;
  return `
    <div class="film-list-head">
      <h2>Films and scenes</h2>
      <button type="button" onclick="changeFilms('add')" ${busy}>Add films or clips…</button>
      ${rows.length ? `<button type="button" onclick="changeFilms('add-part')" ${busy}>Add another scene of this film</button>` : ''}
    </div>
    ${several ? `
      <ul class="film-list">${rows.map(film => `
        <li class="${film.current ? 'is-open' : ''}">
          <input type="checkbox" aria-label="Include ${esc(film.name)}" ${filmsOff.has(film.id) ? '' : 'checked'} ${film.missing ? 'disabled' : ''} onchange="includeFilm('${film.id}',this.checked)">
          <button type="button" class="film-name" title="${esc(film.source)}" onclick="changeFilms('open',{id:'${film.id}'})" ${film.current ? 'aria-current="true"' : ''} ${busy || (film.missing ? 'disabled' : '')}>${esc(film.name)}</button>
          <span>${esc(filmPartText(film))}</span>
          <span class="film-status">${esc(filmStatusText(film, run, rows))}</span>
          ${film.current ? '<span>Open</span>' : `<button type="button" class="film-remove" title="Takes it out of this list. No file is deleted." aria-label="Remove ${esc(film.name)} from the list" onclick="changeFilms('remove',{id:'${film.id}'})" ${busy}>Remove</button>`}
        </li>`).join('')}
      </ul>
      <div class="actions">
        <button type="button" onclick="runFilms('prepare')" ${busy || (chosen ? '' : 'disabled')}>Prepare selected (${chosen})</button>
        <button type="button" onclick="runFilms('finish')" ${busy || (chosen ? '' : 'disabled')}>Finish selected (${chosen})</button>
      </div>
      <p class="field-help">Prepare finds the shots, makes the coloured stills and looks for objects. Then decide on the colours of each film. Finish does the rest. A film that fails does not stop the others.</p>` : ''}`;
}

function drawFilmList() {
  const place = document.getElementById('filmList');
  if (!place) return;
  const html = filmListHtml();
  if (place.dataset.drawn === html) return;
  place.dataset.drawn = html;
  place.innerHTML = html;
}

function includeFilm(id, on) {
  if (on) filmsOff.delete(id); else filmsOff.add(id);
  drawFilmList();
}

async function changeFilms(action, data = {}) {
  if (action === 'add-part') sectionShown = true;
  const result = await postJson(`/api/films/${action}`, data);
  if (!result.ok) return alert(result.error);
  selected = {};
  state = result.state;
  pruneSelected();
  drawTabs();
  draw();
  lastRenderSignature = renderSignature();
}

async function runFilms(goal, onlyThis = false) {
  const { rows = [] } = state.films || {};
  const ids = rows.filter(film => (onlyThis ? film.current : !filmsOff.has(film.id) && !film.missing)).map(film => film.id);
  // The others are looked at when their turn comes; what stops one is written beside it.
  if (rows.some(film => film.current && ids.includes(film.id)) && !await readyToStart({ goal })) return;
  return changeFilms('run', { goal, ids });
}
