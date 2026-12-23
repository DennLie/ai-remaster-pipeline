const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const context=vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js/next-step.js'),'utf8'),context);

const stage=(key,percent=100,label=percent===100?'Ready':'Waiting')=>({key,stage:{shots:'Shot Detection',dust:'Dust & Scratches'}[key]||key,percent,label});
const film={settings:{global:{source:'input/film.mkv'},colour:{method:'osi_masked_lab'}},blocked_stages:[],color_bible_waiting:{searched:true,open:0,masks:0}};
const step=changes=>context.nextStep({...film,...changes});

test('without a film the only step is to choose one',()=>{
  assert.equal(step({settings:{global:{}}}).act,'browseGlobalSource()');
});
test('a method that may not be used is named before anything runs',()=>{
  const next=step({blocked_stages:['Outpainting'],phase_progress:{stages:[stage('shots',0)]}});
  assert.match(next.text,/Outpainting/);assert.equal(next.act,'usePermittedMethods()');
});
test('work without a stage of its own shows how far it is',()=>{
  const next=step({running:true,running_stage:'The search for scenes',running_progress:{percent:40,label:'Finding scenes'},phase_progress:{stages:[]}});
  assert.equal(next.percent,40);assert.equal(next.detail,'Finding scenes');
});
test('the first unfinished stage is next, a repair runs as it is set up',()=>{
  assert.equal(step({phase_progress:{stages:[stage('shots'),stage('references',12,'1 of 8'),stage('colour',0)]}}).act,"runFilms('prepare',true)");
  assert.equal(step({phase_progress:{stages:[stage('shots'),stage('recomp',0)]}}).act,"runFilms('finish',true)");
  const repair={phase_progress:{stages:[stage('dust',0),stage('shots',0)]}};
  assert.equal(step(repair).act,"runFilms('prepare',true)");assert.equal(step(repair).skipAct,"selectTab('dust')");
  assert.equal(step({...repair,settings:{global:film.settings.global}}).act,"runFilms('finish',true)");
  assert.equal(step({...repair,settings:{...film.settings,dust:{method:'off'}}}).act,"selectTab('dust')");
  assert.match(step({phase_progress:{stages:[stage('shots',0,'Changed since the last run')]}}).text,/again, because/);
});
test('the Color Bible comes before colouring until nothing is open',()=>{
  const stages=[stage('shots'),stage('references'),stage('colour',0)];
  const bible=waiting=>step({phase_progress:{stages},color_bible_waiting:waiting});
  assert.match(bible({searched:false,open:0,masks:0}).text,/same colour/);
  assert.match(bible({searched:true,open:1,masks:2}).text,/1 object$/);
  assert.match(bible({searched:true,open:0,masks:2}).text,/2 masks/);
  assert.equal(bible({searched:true,open:0,masks:0}).act,"runFilms('finish',true)");
});
test('a running stage shows its progress and offers nothing else',()=>{
  const next=step({running:true,running_stage:'Shot Detection',phase_progress:{stages:[stage('shots',40,'40 %')]}});
  assert.equal(next.percent,40);assert.equal(next.button,undefined);
  assert.match(step({queue_running:true,running_stage:'Colorization',films:{run:{position:2,total:5}}}).text,/^Film 2 of 5: Colorization/);
});
test('making the working copy is a step of its own',()=>{
  const next=step({running:true,running_stage:'',queue_running:true,source_preparing:{percent:12,label:'Making the working copy (01:30:00)'}});
  assert.equal(next.text,'Making the working copy (01:30:00)');assert.equal(next.percent,12);
});
test('when all is up to date it leads to the result',()=>{
  assert.equal(step({phase_progress:{stages:[stage('shots'),stage('recomp')]}}).act,"selectTab('output')");
});
