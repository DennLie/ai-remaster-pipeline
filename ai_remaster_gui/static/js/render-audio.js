/* The page of the soundtrack: a sound file of the user first, the models that make a sound after it. */

const OWN_SOUND_FIELDS = ['sound_file', 'sound_original', 'sound_end', 'sound_fade', 'sound_gain_db', 'sound_offset'];
const SOUND_MODEL_SWITCHES = ['create_music', 'create_sfx'];

const SOUND_THEN = {
  once: 'After your sound it is quiet.',
  repeat: 'Your sound is repeated until the film ends.',
  cut: 'The film ends first, so the rest of your sound is left out.',
};

function drawAudio(st, expected, sp) {
  const own = Boolean(settings('audio').sound_file), film = ((state.existing_outputs || {}).audio || [])[0] || '';
  const fields = names => names.map(name => st.fields.find(field => field[0] === name)).filter(Boolean).map(field => fieldHtml(st, field)).join('');
  const others = st.fields.map(field => field[0]).filter(name => ![...OWN_SOUND_FIELDS, ...SOUND_MODEL_SWITCHES].includes(name));

  document.getElementById('app').innerHTML = `
    <div class="grid audio-page">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        <h3>Your own sound</h3>
        ${fields(['sound_file'])}
        ${own ? ownSoundHtml() + fields(ownSoundChoices()) : ''}
        ${own ? '' : `<h3>Or let AI models make a sound</h3>
          <p>${soundModelsText()}</p>
          ${fields(SOUND_MODEL_SWITCHES)}
          ${(state.audio_stems || []).some(stem => stem.exists) ? audioStemLinksHtml() : ''}`}
        ${progressHtml(sp.percent, sp.label)}
        ${stageActionsHtml('audio', own ? 'Put the sound on the film' : `Run ${st.title}`)}
        ${advancedHtml(`
          ${fields(own ? ['input_video'] : others)}
          ${shotOutputList(expected, null)}
          ${stageCheckboxes(settings('audio'))}
          <div class="command" id="cmd"></div>`)}
      </section>
      <section class="card preview">
        <h3>The film with its sound</h3>
        ${film ? `
          ${sp.percent < 100 ? '<p class="inline-warning">This film was made before your last change. Run the step again to hear the change.</p>' : ''}
          ${/\.mov$/i.test(film) ? `<p>${UNPLAYABLE_VIDEO}</p>` : `<video src="${media(film)}" controls preload="metadata"></video>`}
          <p class="expert-only">${esc(film)}</p>` : '<p>You can watch and hear it here as soon as the step has run.</p>'}
      </section>
    </div>
  `;
  bindStageFields('audio');
  showCommand('audio');
}

/* Only what changes something for this sound and this film is asked. */
function ownSoundChoices() {
  const { then, film_has_sound: filmHasSound, problem } = state.own_sound || {};
  if (problem && !then) return [];
  return [
    ...(filmHasSound ? ['sound_original'] : []),
    ...(['once', 'repeat'].includes(then) ? ['sound_end'] : []),
    'sound_gain_db',
    ...(['cut', 'repeat'].includes(then) ? ['sound_fade'] : []),
    'sound_offset',
  ];
}

function ownSoundHtml() {
  const sound = state.own_sound || {};
  const problem = sound.problem ? `<p class="inline-warning">${esc(sound.problem)}</p>` : '';
  if (!sound.seconds) return problem;
  const lengths = sound.film_seconds
    ? `Your sound lasts ${soundClock(sound.seconds)}, the film ${soundClock(sound.film_seconds)}.` : `Your sound lasts ${soundClock(sound.seconds)}.`;
  return `
    <p class="own-sound"><strong translate="no">${esc(sound.name)}</strong><audio src="${media(settings('audio').sound_file)}" controls preload="metadata"></audio></p>
    ${problem || `<p class="own-sound-fits"><span>${lengths}</span> ${sound.then ? `<span>${SOUND_THEN[sound.then]}</span>` : ''}</p>`}
  `;
}

function soundClock(seconds) {
  const total = Math.max(1, Math.round(Number(seconds) || 0)), two = value => String(value).padStart(2, '0');
  const hours = Math.floor(total / 3600), minutes = Math.floor(total / 60) % 60;
  return `${hours ? `${hours}:${two(minutes)}` : minutes}:${two(total % 60)}`;
}

function soundModelsText() {
  return state.blocked_choices?.audio
    ? 'For a silent film that you do not sell: the licences of these models are not cleared for commercial use.'
    : 'For a silent film. This needs ComfyUI and large downloads, and takes much longer than a file of your own.';
}
