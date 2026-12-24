const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const gui = path.resolve(__dirname, '../ai_remaster_gui');
const read = name => fs.readFileSync(path.join(gui, 'static/js', name), 'utf8');

function load({search = '', kept = null, browser = 'en-US'} = {}) {
  const asked = [];
  const context = vm.createContext({
    URLSearchParams, URL,
    Node: {TEXT_NODE: 3, ELEMENT_NODE: 1},
    MutationObserver: class { constructor(changed) { context.changed = changed; } observe() {} },
    document: {documentElement: {}, body: {nodeType: 8}, getElementById: () => null},
    location: {search}, navigator: {language: browser},
    localStorage: {getItem: () => kept},
    alert: text => asked.push(text), confirm: text => asked.push(text), prompt: text => asked.push(text),
  });
  context.window = context;
  vm.runInContext(`${read('german.js')}\n${read('language.js')}
    Object.assign(globalThis, {german, GERMAN, translateNode, programLanguage});`, context);
  return Object.assign(context, {asked});
}

/* Just enough of an element for translateNode. */
function element(tag, attributes = {}, ...children) {
  const node = {
    nodeType: 1, tagName: tag.toUpperCase(), attributes, childNodes: children, parentElement: null,
    get textContent() { return children.map(child => child.data ?? child.textContent).join(''); },
    hasAttribute: name => name in attributes, getAttribute: name => attributes[name] ?? null,
    setAttribute: (name, value) => { attributes[name] = value; },
    matches: selector => selector.split(', ').some(one => one === tag || (one === '[translate="no"]' && attributes.translate === 'no')),
    closest(selector) { return node.matches(selector) ? node : node.parentElement?.closest(selector) ?? null; },
  };
  children.forEach(child => { child.parentElement = node; });
  return node;
}
const text = data => ({nodeType: 3, data, parentElement: null});

test('the language is the one chosen, otherwise that of the browser', () => {
  assert.equal(load().programLanguage(), 'en');
  assert.equal(load({browser: 'de-AT'}).programLanguage(), 'de');
  assert.equal(load({browser: 'de-DE', kept: 'en'}).programLanguage(), 'en');
  assert.equal(load({kept: 'en', search: '?lang=de'}).programLanguage(), 'de');
});

test('texts with numbers, names and several parts are translated', () => {
  const {german} = load();
  assert.equal(german('Shot 12'), 'Szene 12');
  assert.equal(german('  Shot Detection\n'), '  Szenen finden\n');
  assert.equal(german('50% complete'), '50 % fertig');
  assert.equal(german('Film 2 of 5: Reference Generation is running'), 'Film 2 von 5: Farbbilder läuft');
  assert.equal(german('Not licensed for commercial use: the methods selected for Upscaling, Colorization'),
    'Nicht kommerziell erlaubt: das gewählte Verfahren bei Hochskalieren, Einfärben');
  assert.equal(german('HQDN3D · Balanced, not rendered'), 'HQDN3D · Ausgewogen, noch nicht berechnet');
  assert.equal(german('Motion check · dust, blotches and scratches · [Operational]'), 'Vergleich mit Nachbarbildern · Staub, Flecken und Kratzer · [einsatzbereit]');
  assert.equal(german('Could not save project: disk full'), 'Das Projekt konnte nicht gespeichert werden: disk full');
});

test('the reasons against an LTX model name its text encoder in German as well', () => {
  const {german} = load();
  const python = fs.readFileSync(path.join(gui, 'commercial_policy.py'), 'utf8');
  const [gemma3, gemma4] = [...python.matchAll(/^ {4}"ltx(?:25)?": "(.+)",$/gm)].map(found => found[1]);
  const reason = (start, encoder) => german(`Not permitted for commercial use: ${start}: check and confirm in Settings the company revenue, the LoRA and the ${encoder}.`);
  for (const [start, encoder, number] of [
    ['LTX 2.3 Dearchive is not cleared for unrestricted commercial use', gemma3, 3],
    ['LTX Colorizer is not cleared for unrestricted commercial use', gemma3, 3],
    ['oumoumad uses an LTX model/LoRA bundle without unrestricted clearance', gemma3, 3],
    ['ltx25 uses an LTX model/LoRA bundle without unrestricted clearance', gemma4, 4],
    ['LTX upscaling models/LoRAs are not cleared for unrestricted commercial use', gemma4, 4],
  ]) assert.match(reason(start, encoder), new RegExp(`^Nicht kommerziell erlaubt: Prüfe und bestätige .+ Gemma ${number} `));
  const cq = python.match(/"(LTX 2\.5 CQ Enhancer LoRA .+)"/)[1];
  assert.match(german(`Not permitted for commercial use: ${cq}.`), /ohne Lizenz/);
});

test('names of files and anything unknown stay as they are', () => {
  const {german} = load();
  for (const name of ['Open Range (2003).mkv', 'clip_e.mkv', 'manifests/references/film_shots_1.csv', 'Rote Jacke', '1:1', ''])
    assert.equal(german(name), name);
});

test('a German text is not translated again', () => {
  const {german, GERMAN} = load();
  for (const result of Object.values(GERMAN)) assert.equal(german(result), result);
});

test('only what is read is translated, never what is saved', () => {
  const {translateNode} = load();
  const plain = element('option', {}, text('Off'));
  const chosen = element('option', {value: 'off'}, text('Off'));
  const button = element('button', {title: 'Undo stroke'}, text('Save'));
  const own = element('b', {translate: 'no', title: 'Save'}, text('Save'));
  const typed = element('textarea', {placeholder: 'No files yet.'}, text('Save'));
  const log = element('pre', {}, text('Shot 1'));
  translateNode(element('div', {}, plain, chosen, button, own, typed, log));
  assert.deepEqual([plain.attributes.value, plain.textContent], ['Off', 'Aus']);
  assert.deepEqual([chosen.attributes.value, chosen.textContent], ['off', 'Aus']);
  assert.deepEqual([button.attributes.title, button.textContent], ['Strich zurücknehmen', 'Speichern']);
  assert.deepEqual([own.attributes.title, own.textContent], ['Save', 'Save']);
  assert.deepEqual([typed.attributes.placeholder, typed.textContent], ['Noch keine Dateien.', 'Save']);
  assert.equal(log.textContent, 'Shot 1');
});

test('questions in the browser window are translated line by line', () => {
  const page = load({search: '?lang=de'});
  page.confirm('Delete this cached file?\n\nfilm.mkv');
  page.alert('Browse failed: no access');
  assert.deepEqual(page.asked, ['Diese Zwischendatei löschen?\n\nfilm.mkv', 'Das hat nicht geklappt: no access']);
  assert.equal(page.document.documentElement.lang, 'de');
});

test('the German texts belong to texts that the program still shows', () => {
  const plain = source => source.replaceAll('&amp;', '&').replaceAll("\\'", "'").replaceAll('\\n', ' ').replace(/\s+/g, ' ');
  const scripts = fs.readdirSync(path.join(gui, 'static/js')).filter(name => name !== 'german.js').map(read);
  const python = fs.readdirSync(gui).filter(name => name.endsWith('.py')).map(name => fs.readFileSync(path.join(gui, name), 'utf8'));
  const program = plain([...scripts, ...python, fs.readFileSync(path.join(gui, 'static/index.html'), 'utf8')].join('\n'));
  const keys = Object.keys(load().GERMAN);
  // Some texts are put together from pieces and cannot be found as a whole.
  const gone = keys.filter(key => !program.includes(plain(key.replace(/~$/, ''))));
  assert.ok(gone.length < keys.length / 10, `changed in the program, but not in german.js:\n${gone.join('\n')}`);
});
