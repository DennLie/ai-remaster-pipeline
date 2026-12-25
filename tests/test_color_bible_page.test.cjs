const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const folder = path.join(__dirname, '..', 'ai_remaster_gui', 'static', 'js');

function page(data) {
  const context = {
    console, URLSearchParams, setTimeout: () => {}, active: 'color_bible',
    state: { running: false, running_stage: '', log: '', settings: { colour: {}, references: {} } },
    esc: text => String(text ?? '').replace(/[&<>"']/g, sign => `&#${sign.charCodeAt(0)};`),
    media: file => '/media?path=' + encodeURIComponent(file),
    document: { getElementById: () => null, querySelector: () => null },
  };
  vm.createContext(context);
  const source = ['color-bible-autofill.js', 'render-color-bible.js'].map(name => fs.readFileSync(path.join(folder, name), 'utf8')).join('\n');
  vm.runInContext(source + '\nglobalThis.cbAuto = cbAuto; globalThis.cbState = cbState;', context);
  context.cbAuto.data = {
    ready: true, reason: '', recognition: true, tracker: false, labels: 'clothes', updated_at: 'now', shot_count: 40,
    proposals: [], jobs: [], notes: [], seen: [], stills: [], entries: [], ...data,
  };
  return context;
}

const shot = (number, colour = '#803020', lab = [40, 30, 20], ticked = true) => ({
  shot: number, start_frame: number * 10, mask: 'm', still: 's', crop: `c${number}.jpg`, lab, colour, source: 'recognised', ticked,
});
const proposal = (id, shots, more = {}) => ({
  id, label: 'clothes', shots, best_shot: shots[0].shot, difference: 0, status: 'open', name: '', ...more,
});

test('objects that return come first; those of one shot are folded away', () => {
  const html = page({ proposals: [proposal('a', [shot(3), shot(8)]), proposal('b', [shot(5)])] }).cbAutoHtml();
  assert.match(html, /1 object to decide/);
  assert.match(html, /Seen in one shot only \(1\)/);
  assert.match(html, /Use in 2 shots/);
  assert.match(html, /Shot 4<\/span>/);
});

test('a single scene shows its objects as the work list', () => {
  const html = page({ proposals: [proposal('a', [shot(0)]), proposal('b', [shot(0)])], shot_count: 1 }).cbAutoHtml();
  assert.match(html, /2 objects to decide/);
  assert.doesNotMatch(html, /Seen in one shot only/);
  assert.match(html, /Use in this shot/);
});

test('colours that look the same are offered once', () => {
  const shots = [shot(1), shot(2, '#813121', [41, 30, 20]), shot(3, '#203080', [30, 10, -50])];
  assert.deepEqual(Array.from(page({}).cbAutoColours(proposal('a', shots)), item => item.shot), [1, 3]);
});

test('a name decided in another film brings its colour, until another one is picked', () => {
  const context = page({ proposals: [proposal('a', [shot(1)])], elsewhere: [{ ref: 'r1', name: 'Coat', film: 'Clip B', colour: '#123456' }] });
  const item = context.cbAuto.data.proposals[0];
  assert.doesNotMatch(context.cbAutoColoursHtml(item), /Clip B/);
  const draft = context.cbAutoDraft(item);
  draft.name = ' coat';
  assert.match(context.cbAutoColoursHtml(item), /#123456" aria-pressed="true"/);
  assert.equal(context.cbAutoKnown(draft).ref, 'r1');
  draft.colour = '#ffffff';
  assert.match(context.cbAutoColoursHtml(item), /#123456" aria-pressed="false"/);
  assert.equal(context.cbAutoKnown(draft), null);
});

test('one click on a picture says that this is an object decided before, and it keeps that colour', () => {
  const decided = [
    { name: 'Coat', colour: '#123456', picture: 'coat.jpg', shots: [30] }, { name: "Anna's hat", colour: '#654321', picture: 'hat.jpg', shots: [2, 9] },
    { name: 'By hand', colour: '#111111', picture: '', shots: [] },
  ];
  const context = page({ proposals: [proposal('a', [shot(4)])], entries: ['Coat', "Anna's hat", 'By hand'], decided });
  const item = context.cbAuto.data.proposals[0];
  const names = () => [...context.cbAutoSameHtml(item).matchAll(/aria-pressed="(\w+)"[^]*?<span translate="no">([^<]+)/g)].map(found => found[2] + ' ' + found[1]);
  assert.deepEqual(names(), ['Anna&#39;s hat false', 'Coat false']); // the nearest shot first
  context.cbAutoRedrawCard = () => {};
  const draft = context.cbAutoDraft(item);
  draft.colour = '#ffffff';
  context.cbAutoSameAs('a', 1);
  assert.equal(draft.name, "Anna's hat");
  assert.deepEqual(names(), ['Anna&#39;s hat true', 'Coat false']);
  assert.match(context.cbAutoColoursHtml(item), /#654321" aria-pressed="true"[^]*As decided for Anna/);
  assert.equal(context.cbAutoKnown(draft).ref, undefined);
  context.cbAutoSameAs('a', 1);
  assert.equal(draft.name, '');
  assert.doesNotMatch(page({ proposals: [proposal('a', [shot(4)])] }).cbAutoHtml(), /The same as/);
});

test('things of the same kind are offered first as the same, also from far away', () => {
  const known = (name, shots, kinds) => ({ name, colour: '#123456', picture: 'p.jpg', shots, kinds });
  const context = page({ proposals: [proposal('a', [shot(30)], { label: 'fence' })],
    decided: [known('Coat', [29], ['clothes']), known('Barrel', [31], ['barrel']), known('Garden fence', [2], ['fence'])] });
  const html = context.cbAutoSameHtml(context.cbAuto.data.proposals[0]);
  assert.deepEqual([...html.matchAll(/translate="no">([^<]+)/g)].map(found => found[1]), ['Garden fence', 'Coat', 'Barrel']);
});

test('the page leads from one step to the next', () => {
  const step = data => /aria-current="step">([^<]+)/.exec(page(data).cbAutoHtml())[1];
  const accepted = proposal('a', [shot(1)], { status: 'accepted', name: 'Coat' });
  const job = { shot: 1, name: 'Coat', error: '' };
  assert.equal(step({ updated_at: '' }), 'Find objects');
  assert.equal(step({ proposals: [proposal('b', [shot(2)]), accepted], jobs: [job] }), 'Decide on colours');
  assert.equal(step({ proposals: [accepted], jobs: [job] }), 'Make masks');
  assert.equal(step({ proposals: [accepted] }), 'Colourise');
});

test('the page offers what ARP has seen in the film, and remembers what is left out', () => {
  const seen = [{ word: 'fence', stills: [1, 2], chosen: true }, { word: 'sky', stills: [4], chosen: false }];
  const context = page({ labels: '*, clothes', seen });
  const box = word => new RegExp(`type="checkbox" (checked)? ?onchange="cbAutoLookFor\\(&#39;${word}|type="checkbox" (checked)? ?onchange="cbAutoLookFor\\('${word}'`).exec(context.cbAutoHtml());
  const ticked = word => Boolean(box(word)[1] || box(word)[2]);
  assert.deepEqual([ticked('fence'), ticked('sky'), ticked('clothes'), ticked('sofa')], [true, false, true, false]);
  assert.match(context.cbAutoHtml(), /title="Seen in 2 shots">2</);
  assert.equal(context.cbAutoHtml().split('>Fence<').length, 2);  // not once more among what may be missing
  context.cbAutoLookFor('fence', false);
  context.cbAutoLookFor('sky', true);
  assert.equal(context.cbAuto.labels, '*, clothes, -fence, sky');
  assert.deepEqual([ticked('fence'), ticked('sky')], [false, true]);
  context.cbAutoLookFor('fence', true);
  assert.equal(context.cbAuto.labels, '*, clothes, sky, fence');
});

test('the usual colour of a thing comes first where the stills have another one, and gives way to a decided or picked one', async () => {
  const usual = { colour: '#5f7044', first: true };
  const context = page({ proposals: [proposal('a', [shot(1), shot(3, '#203080', [30, 10, -50])], { label: 'tree', usual })], elsewhere: [{ ref: 'r1', name: 'Oak', film: 'Clip B', colour: '#123456' }] });
  const item = context.cbAuto.data.proposals[0];
  const pressed = () => /background:(#\w+)" aria-pressed="true"/.exec(context.cbAutoColoursHtml(item))[1];
  const sent = [];
  Object.assign(context, { cbAutoRedrawCard: () => {}, drawColorBible: () => {}, loadColorBibleData: () => {}, postJson: async (_url, body) => { sent.push(body); return { ok: true }; } });
  const draft = context.cbAutoDraft(item);
  draft.name = 'Tree';
  assert.equal(pressed(), '#5f7044');
  await context.cbAutoDecide('a', 'accept');
  assert.deepEqual([sent[0].colour, sent[0].colour_shot], ['#5f7044', null]);
  draft.name = 'Oak';
  assert.equal(pressed(), '#123456');
  context.cbAutoPickShot('a', 3);
  assert.equal(pressed(), '#203080');
  context.cbAutoPickUsual('a');
  assert.equal(pressed(), '#5f7044');
});

test('names typed by people and files are shown as text', () => {
  const html = page({ proposals: [proposal('a', [shot(1)], { name: '<img src=x onerror=alert(1)>' })], notes: ['<b>'] }).cbAutoHtml();
  assert.doesNotMatch(html, /<img src=x|<b>/);
});

test('shots are counted from 1 on the page and from 0 in the Color Bible', () => {
  const context = page({});
  assert.equal(context.cbShotNumbers([0, 1, 2, 7]), '1–3, 8');
  assert.equal(JSON.stringify(context.cbParseShotRanges('5, 12-18', 40)), '[[4,4],[11,17]]');
  for (const text of ['0', '7-5', '39-41', 'x']) assert.throws(() => context.cbParseShotRanges(text, 40));
});
