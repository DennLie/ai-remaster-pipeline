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
test('the line names only what is still open, and what comes after it',()=>{
  const names=(...open)=>step({phase_progress:{stages:['dust','shots','references','colour','recomp'].map(key=>stage(key,open.includes(key) ? 0 : 100))},color_bible_waiting:{searched:false}});
  assert.match(names('shots','references','colour').text,/^Find the shots/);
  const stills=names('references','colour','recomp');
  assert.equal(stills.text,'Make one coloured still for every shot and look for objects');
  assert.deepEqual([...stills.then],['colour','recomp']);
  assert.deepEqual([...names('dust','shots','references').then],['Shot Detection','references']);
  assert.equal(step({phase_progress:{stages:[stage('shots'),stage('references',0),stage('colour',0)]}}).text,'Make one coloured still for every shot');
});
test('a page gets no button that opens it',()=>{
  const on=(page,changes)=>context.nextStepOn(page,{...film,...changes});
  const colour={phase_progress:{stages:[stage('colour',0)]}};
  assert.equal(on('global',{...colour,color_bible_waiting:{searched:false}}).act,"selectTab('color_bible')");
  assert.equal(on('color_bible',{...colour,color_bible_waiting:{searched:false}}).act,'cbAutoFind()');
  const decide=on('color_bible',{...colour,color_bible_waiting:{searched:true,open:2}});
  assert.equal(decide.button,'');assert.equal(decide.skipAct,"runFilms('finish',true)");
  assert.equal(on('output',{phase_progress:{stages:[stage('shots')]}}).button,'');
  assert.equal(on('dust',{phase_progress:{stages:[stage('dust',0)]}}).skip,'');
});

test('a film without any repair is judged first, and that can be left out',()=>{
  const fresh={phase_progress:{stages:[stage('shots',0),stage('colour',0)]}},on=(name,changes)=>context.nextStepOn(name,{...film,...fresh,...changes});
  const judge=on('global',{film_advice:'search'});
  assert.equal(judge.act,"selectTab('scenes')");assert.equal(judge.skip,'Go on without repairs');assert.equal(judge.skipAct,"runFilms('prepare',true)");
  assert.deepEqual([...judge.then],['Shot Detection','colour']);
  assert.equal(on('scenes',{film_advice:'search'}).act,'findScenes()');
  assert.equal(on('scenes',{film_advice:'set_up'}).act,"changeScenes('suggest')");
  // Without any step the way out is to choose steps, not to go on.
  assert.equal(on('scenes',{film_advice:'search',phase_progress:{stages:[]}}).skipAct,"selectTab('global')");
  // Work that has begun is not held up, and neither is a film whose advice was followed.
  assert.match(on('global',{film_advice:'search',phase_progress:{stages:[stage('shots'),stage('colour',0)]}}).text,/^Carry the colours/);
  assert.match(on('global',{film_advice:''}).text,/^Find the shots/);
});

function page(state,{answer='go',active='recomp'}={}) {
  const calls=[],asked=[];
  const here=vm.createContext({state,active,esc:String,stage:key=>state.stages.find(item=>item.key===key),alert:text=>calls.push(['alert',text]),
    choiceDialog:async question=>{asked.push(question);return answer;},runStage:key=>calls.push(['run',key]),selectTab:key=>calls.push(['open',key]),
    postJson:async url=>{calls.push([url]);return {ok:true};},refresh:async()=>{}});
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js/next-step.js'),'utf8'),here);
  return {here,calls,asked};
}
const waiting={stages:[{key:'dust',title:'Dust & Scratches'},{key:'recomp',title:'Recomposition'}],settings:{},
  phase_progress:{stages:[stage('dust',0),stage('recomp',0)]}};
test('a refusal offers the step that has to come first',async()=>{
  const refuse=async(result,options,changes)=>{const it=page({...waiting,...changes},options);await it.here.sayRefusal('recomp',{message:'Run Dust & Scratches first.',...result});return it;};
  const run=await refuse({needs:'dust'});
  assert.deepEqual([...run.asked[0].choices.map(item=>item.label)],['Run Dust & Scratches','Cancel']);
  assert.equal(run.asked[0].message,'Run Dust & Scratches first.');assert.deepEqual(run.calls,[['run','dust']]);
  assert.deepEqual((await refuse({needs:'dust'},{answer:null})).calls,[]);
  assert.deepEqual((await refuse({needs:'dust',by_hand:true})).calls,[['open','dust']]);
  assert.deepEqual((await refuse({needs:'dust'},{},{settings:{dust:{method:'off'}}})).calls,[['open','dust']]);
  assert.deepEqual((await refuse({needs:'dust',by_hand:true},{active:'dust'})).calls,[['alert','Run Dust & Scratches first.']]);
  assert.deepEqual((await refuse({needs:'',message:'The disk is full'})).calls,[['alert','The disk is full']]);
  assert.deepEqual((await refuse({needs:''},{},{blocked_stages:['Recomposition']})).calls,[['/api/use-permitted-methods']]);
});
test('what is missing is said in one list before a run begins',async()=>{
  const item=(what,more)=>({what,do:'Do this.',page:'',stops:true,names:'',steps:[{step:'Upscaling',size:0}],...more});
  const ask=async(run,reply,answer)=>{const it=page(waiting,{answer});it.here.postJson=async(url,data)=>{it.calls.push([url,data]);return reply;};it.ready=await it.here.readyToStart(run);return it;};
  const labels=it=>[...it.asked[0].choices.map(choice=>choice.label)];
  const all={goal:'finish'},download=item('Models',{stops:false,steps:[{step:'Outpainting',size:19},{step:'Upscaling',size:0}],names:'a.gguf'}),comfy=item('ComfyUI is <not> installed',{page:'settings'});
  const fine=await ask(all,{ok:true,missing:[],begins:true});
  assert.equal(fine.ready,true);assert.equal(fine.asked.length,0);assert.deepEqual(JSON.parse(JSON.stringify(fine.calls)),[['/api/start-check',all]]);
  assert.equal((await ask(all,{ok:false,error:'x'})).ready,true);          // the run has checks of its own
  const load=await ask(all,{missing:[download],begins:true},'');
  assert.equal(load.ready,true);assert.deepEqual(labels(load),['Go on','Cancel']);assert.equal(load.asked[0].choices[0].default,true);
  assert.match(load.asked[0].html,/Outpainting<\/span> <small>about 19 GB<[\s\S]*Upscaling<\/span><\/li>[\s\S]*expert-only[^>]*>a\.gguf/);
  const later=await ask(all,{missing:[comfy,download],begins:true},null);
  assert.equal(later.ready,false);assert.deepEqual(labels(later),['Start all the same','Cancel']);assert.match(later.asked[0].message,/^ARP can begin/);
  assert.deepEqual(labels(await ask(all,{missing:[comfy],begins:false},null)),['Close']);
  assert.deepEqual(labels(await ask({stage:'upscale'},{missing:[comfy],begins:true},null)),['Close']);
  const go=await ask(all,{missing:[comfy],begins:true},'settings');
  assert.equal(go.ready,false);assert.deepEqual(go.calls.at(-1),['open','settings']);assert.match(go.asked[0].html,/data-choice="settings">Go to Settings</);
});
test('a page that has to wait has the button for the first open step before it',()=>{
  assert.match(page(waiting).here.earlierStepHtml('recomp','other'),/Run Dust & Scratches first\.<[^]*onclick="runStage\('dust'\)" >Run Dust & Scratches</);
  assert.equal(page(waiting).here.earlierStepHtml('dust','other'),'other');
  assert.match(page({...waiting,running:true}).here.earlierStepHtml('recomp'),/disabled/);
  assert.match(page({...waiting,settings:{dust:{method:'off'}}}).here.earlierStepHtml('recomp'),/selectTab\('dust'\)" >Go to Dust/);
});
test('a film that gets a sound needs a file first, if no model makes one',()=>{
  const sound=audio=>step({settings:{...film.settings,audio},phase_progress:{stages:[stage('recomp'),stage('audio',0)]}});
  const off={create_music:'false',create_sfx:'false'};
  assert.equal(sound(off).text,'Choose a sound for the film');assert.equal(sound(off).act,"selectTab('audio')");
  assert.equal(sound({...off,sound_file:'D:/a.wav'}).text,'Put your sound on the film');
  assert.equal(sound({create_music:'true',create_sfx:'false'}).text,'Make a soundtrack');
});
