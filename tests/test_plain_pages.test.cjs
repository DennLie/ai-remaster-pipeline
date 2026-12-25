// What a layperson sees on the pages of the steps: results first, plain words, one button for one thing.
const test = require('node:test'), assert = require('node:assert/strict'), fs = require('node:fs'), vm = require('node:vm'), path = require('node:path');
const read = name => fs.readFileSync(path.join(__dirname, '../ai_remaster_gui/static/js', name), 'utf8');

function setup(files, more = {}) {
  const places = { app: { innerHTML: '' } }, asked = [];
  const context = vm.createContext({
    console, active: 'denoise', selected: {},
    state: { settings: {}, stages: [], expected_outputs: {}, phase_progress: { stages: [] }, model_envs: {} },
    document: { getElementById: id => places[id] || null, querySelector: () => null, querySelectorAll: () => [], addEventListener() {}, body: { classList: { toggle() {} } } },
    localStorage: { getItem: () => null, setItem() {} }, confirm: () => true, alert() {}, drawTabs() {}, denoiseWorkspaceDeactivate() {},
    api: async url => { asked.push(url); return { ok: true, frames: 90, fps: 24, before: 'b.png', after: 'a.png', before_video: 'b.mkv', after_video: 'a.mkv', pictures: {} }; },
    ...more,
  });
  vm.runInContext(read('core.js').match(/function esc\(value\) \{[\s\S]*?\n\}/)[0], context);
  vm.runInContext(read('core.js').match(/const media = .*/)[0], context);
  vm.runInContext(read('core.js').match(/function jsArg\(value\) \{[\s\S]*?\n\}/)[0], context);
  vm.runInContext(read('core.js').match(/const mediaClip = [\s\S]*?\n\);/)[0], context);
  vm.runInContext('function settings(key) { return state.settings[key] || {}; } function stage(key) { return state.stages.find(item => item.key === key); }', context);
  for (const file of ['render-helpers.js', ...files]) vm.runInContext(read(file), context);
  return { context, places, asked };
}

test('a finished step opens with its result, the comparison desk comes behind the second button', async () => {
  const { context, places, asked } = setup(['step-result.js']);
  const drawn = [];
  Object.assign(context, { drawDenoise: st => { drawn.push(st.key); context.markStepDesk(st.key); }, draw: () => context.drawStage(context.state.stages[0]) });
  Object.assign(context.state, { stages: [{ key: 'denoise', title: 'Remove Noise' }], expected_outputs: { denoise: ['a.mkv'] },
    settings: { denoise: { method: 'motion' } }, phase_progress: { stages: [{ key: 'denoise', percent: 100, label: 'Ready' }] } });
  context.draw();
  assert.match(places.app.innerHTML, /data-step-side="before"[\s\S]*data-step-side="after"[\s\S]*>Looks good<[\s\S]*>Try another method</);
  assert.deepEqual(drawn, []);
  await new Promise(done => setTimeout(done));
  assert.match(asked.join(), /stage=denoise&frame=0,.*stage=denoise&frame=45/, 'the middle of the film first');

  context.showStepDesk(true);
  assert.deepEqual(drawn, ['denoise']);
  context.showStepDesk(false);
  assert.match(places.app.innerHTML, /Looks good/);

  context.state.phase_progress.stages[0] = { key: 'denoise', percent: 0, label: 'Changed since the last run' };
  context.draw();
  assert.match(places.app.innerHTML, /You do not have to choose anything[\s\S]*onclick="runStage\('denoise'\)"/);
  assert.doesNotMatch(places.app.innerHTML, /Looks good|data-step-side/, 'an old result is not shown as the one of the film');

  context.state.settings.denoise.method = 'off';
  context.draw();
  assert.deepEqual(drawn, ['denoise', 'denoise'], 'without a method there is nothing to show but the desk');
});

test('a step can only be started when there is a film and nothing else runs', () => {
  const { context, places } = setup(['step-result.js']);
  const st = { key: 'denoise', title: 'Remove Noise' };
  const locked = () => { context.drawStepResult(st); return [places.app.innerHTML, context.stageActionsHtml('recomp', 'Run')].map(html => /onclick="runStage\('\w+'\)" disabled/.test(html)); };
  context.state.phase_progress.stages = [{ key: 'denoise', percent: 0, label: 'Waiting' }];
  assert.deepEqual(locked(), [true, true]);
  context.state.settings.global = { source: 'film.mkv' };
  assert.deepEqual(locked(), [false, false]);
  context.state.queue_running = true;
  assert.deepEqual(locked(), [true, true]);
});

test('flicker is shown as a piece of the film, a still would not show it', async () => {
  const { context, places } = setup(['step-result.js'], { active: 'deflicker' });
  Object.assign(context.state, { stages: [{ key: 'deflicker', title: 'Light Deflicker' }], phase_progress: { stages: [{ key: 'deflicker', percent: 100, label: 'Ready' }] } });
  context.drawStepResult(context.state.stages[0]);
  assert.equal([...places.app.innerHTML.matchAll(/<video data-step-side/g)].length, 2);
  assert.doesNotMatch(places.app.innerHTML, /<img/);
});

test('a method is offered by what it does, its real name stands under the advanced settings', () => {
  const { context } = setup([]);
  context.state.settings.colour = { method: 'osi_masked_lab' };
  context.state.blocked_choices = { colour: { method: { cmnet2: 'no licence' } } };
  const field = context.fieldHtml({ key: 'colour' }, ['method', 'Method', 'select:osi_masked_lab|cmnet2', 'osi_masked_lab']);
  const simple = field.replace(/<small class="field-help expert-only">.*?<\/small>/, '');
  assert.match(simple, /Adds only colour \(commercial use allowed\)/);
  assert.match(simple, /From all coloured stills of a shot \(not for commercial use\)/);
  assert.doesNotMatch(simple, /LAB|CMNET/);
  assert.match(field, /expert-only">OSI Masked LAB/);
});

test('warm and cool are words, the number in Kelvin is an advanced setting', () => {
  const { context } = setup([]);
  assert.deepEqual([2500, 5500, 6500, 9500].map(value => context.rangeDisplayValue('temperature', value)), ['100% warmer', '25% warmer', 'neutral', '100% cooler']);
  const field = context.rangeFieldHtml('temperature', 'Temperature', 'range:2500|9500|1', '6500');
  assert.match(field, /class="pixel-nudge-row expert-only"/);
  assert.doesNotMatch(context.rangeFieldHtml('saturation', 'Saturation', 'range:0|200|1', '100'), /expert-only/);
});

test('a still has one row of buttons, and counts only when it is there', () => {
  const { context } = setup(['render-shots.js']);
  const row = still => ({ index: 0, can_split: true, start_frame: 0, end_frame: 71, end_boundary_frame: 72, fps: 24, reference_items: [{ reference_index: 0, source_reference: 's.png', source_reference_mtime: 1, ...still }] });
  const card = still => context.shotCard('references', 'm.csv', row(still));
  const open = card({}), done = card({ color_reference: 'c.png', color_reference_mtime: 1 });
  for (const name of ['Use Custom Image', 'Generate Reference']) assert.equal(open.split(`>${name}<`).length, 2, name);
  assert.match(open, /No coloured still yet/);
  assert.doesNotMatch(open, /1 reference frame|\[ \]/);
  assert.match(done, /1 reference frame</);
});

test('what the colour check found and the place of it are two texts, so that both are translated', () => {
  const { context } = setup(['render-shots.js']);
  const card = context.shotCard('colour', 'm.csv', { index: 0, qc_status: 'warn', qc_note: 'The colours differ from the coloured still.', qc_frame: '9', fps: 24, reference_items: [] });
  assert.match(card, />The colours differ from the coloured still\. <span>At 00:00:00\.375\.<\/span></);
});

test('a shot is split at the picture that the slider shows', async () => {
  const sent = [], { context, places } = setup(['render-shots.js'], { captureScrollState() {}, redrawWithState() {}, markShotActionBusy() {}, window: { scrollX: 0, scrollY: 0, scrollTo() {} } });
  const actions = read('actions.js');
  vm.runInContext(actions.match(/async function splitShot\([\s\S]*?\n\}/)[0], context);
  context.postJson = async (url, data) => { sent.push([url, data.index, data.frame]); return { ok: true, state: {} }; };
  const card = context.shotCard('shots', 'm.csv', { index: 0, can_split: true, start_frame: 0, end_frame: 71, end_boundary_frame: 72, fps: 24 });
  assert.match(card, /In between: frame 35[\s\S]*id="shotSplitRange_0"[\s\S]*min="1"\s+max="71"[\s\S]*Split at this picture/);
  places.shotSplitRange_0 = { value: '20' };
  await context.splitShot('m.csv', 0);
  assert.deepEqual(sent, [['/api/shot-split', 0, 20]]);
});

test('the page of temporary files names groups and sizes, single files only on request', () => {
  const { context, places } = setup(['render-cache.js']);
  context.state.cache = { count: 1, total_label: '1 MB', categories: [
    { key: 'colour', title: 'Colorization', total_label: '1 MB', count: 1, files: [{ path: 'a/b_4f2.mkv', size_label: '1 MB' }] },
    { key: 'dust', title: 'Dust & Scratches', total_label: '0 B', count: 0, files: [] }] };
  context.drawCache();
  assert.match(places.app.innerHTML, /<details\s+ontoggle[^>]*><summary>Show the files<\/summary>[\s\S]*b_4f2\.mkv/);
  assert.doesNotMatch(places.app.innerHTML, /Dust &amp; Scratches/, 'an empty group only takes room');
  context.state.cache.categories = [{ key: 'output', title: 'Finished films', total_label: '1 MB', count: 1, files: [{ path: 'film.mp4', size_label: '1 MB' }] }];
  context.drawCache();
  assert.match(places.app.innerHTML, /onclick="clearAllCache\(\)" disabled/, 'finished films are not temporary');
});

test('things to look for are ticked in plain words, the recognition gets the English ones', () => {
  const { context } = setup(['color-bible-autofill.js'], { selectTab() {} });
  vm.runInContext("cbAuto.data = { labels: 'clothes, piano' }", context);
  assert.match(context.cbAutoThingsHtml(), /checked onchange="cbAutoLookFor\('clothes'[^>]*> <span>Clothes/);
  context.cbAutoLookFor('car', true);
  context.cbAutoLookFor('clothes', false);
  assert.equal(vm.runInContext('cbAuto.labels', context), 'piano, car');
});

test('changed scenes that are in the film already ask for nothing', () => {
  const { context, places } = setup(['render-scenes.js']);
  context.state.settings.global = { source: 'f' };
  context.state.scenes = { source: 'f.mkv', film: '', steps: [], starts: [0, 24], frames: 48, fps: 24, settings: { 24: { denoise: { mode: 'skip' } } }, changed: [24], tried: {} };
  places.sceneGrid = places.scenePanel = { innerHTML: '' };
  const button = percent => {
    context.state.phase_progress.stages = [{ key: 'scenes', percent }];
    context.drawScenes();
    return places.app.innerHTML.match(/class="([\w-]*)" onclick="runStage\('scenes'\)"/)[1];
  };
  assert.equal(button(0), 'primary');
  assert.equal(button(100), 'expert-only');
  assert.match(places.app.innerHTML, /The scenes that you changed are in the film\./);
});

test('the page of the soundtrack asks for a file first, and then only for what matters to it', () => {
  const { context, places } = setup(['render-audio.js', 'render-recomp.js']);
  Object.assign(context, { advancedHtml: html => `<details>${html}</details>`, showCommand() {}, bindStageFields() {} });
  const kinds = { sound_file: 'sound', sound_original: 'select:replace|mix', sound_end: 'select:once|repeat', sound_gain_db: 'range:-30|12|1', sound_fade: 'range:0|10|1',
    sound_offset: 'number', create_music: 'checkbox', create_sfx: 'checkbox', music_prompt: 'text' };
  const st = { key: 'audio', title: 'Create Audio Track', description: '', fields: Object.entries(kinds).map(([name, kind]) => [name, name, kind, '']) };
  const page = (audio, own = {}, percent = 0, film = []) => {
    Object.assign(context.state, { settings: { global: { source: 'film.mkv' }, audio }, own_sound: own, audio_stems: [], existing_outputs: { audio: film } });
    context.drawAudio(st, [], { percent, label: 'Waiting' });
    return places.app.innerHTML;
  };
  const asked = html => [...html.split('<details>')[0].matchAll(/data-field="(\w+)"/g)].map(found => found[1]);

  const empty = page({ sound_file: '' });
  assert.deepEqual(asked(empty), ['sound_file', 'create_music', 'create_sfx']);
  assert.doesNotMatch(empty, /clearField|<audio/);

  const sound = { name: 'a.wav', seconds: 12, film_seconds: 3725, film_has_sound: false, problem: '', then: 'once' };
  const file = { sound_file: 'D:/Töne/a.wav' };
  assert.deepEqual(asked(page(file, sound)), ['sound_file', 'sound_end', 'sound_gain_db', 'sound_offset']);
  assert.match(places.app.innerHTML, /clearField[\s\S]*<audio[\s\S]*Your sound lasts 0:12, the film 1:02:05\.[\s\S]*After your sound it is quiet\.[\s\S]*Put the sound on the film/);
  assert.deepEqual(asked(page(file, { ...sound, then: 'repeat', film_has_sound: true })), ['sound_file', 'sound_original', 'sound_end', 'sound_gain_db', 'sound_fade', 'sound_offset']);
  assert.deepEqual(asked(page(file, { ...sound, then: 'cut' })), ['sound_file', 'sound_gain_db', 'sound_fade', 'sound_offset']);

  const broken = page(file, { name: 'a.wav', film_seconds: 20, problem: 'There is no sound in this file. Choose another one: a.wav' });
  assert.deepEqual(asked(broken), ['sound_file']);
  assert.match(broken, /There is no sound in this file/);

  assert.doesNotMatch(page(file, sound, 100, ['output/a.mp4']), /made before your last change/);
  assert.match(page(file, sound, 0, ['output/a.mp4']), /made before your last change[\s\S]*<video/);
  assert.match(page(file, sound, 100, ['output/a.mov']), /<p>[^<]+<\/p>\s*<p class="expert-only">output\/a\.mov/, 'a browser cannot play it');
});
