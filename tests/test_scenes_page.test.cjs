const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const read=name=>fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js',name),'utf8');
const steps=[
  {key:'denoise',title:'Remove Noise',on:true,values:{method:'hqdn3d',preset:'gentle'},shown_with:{preset:['method',['hqdn3d','nlmeans']]},
    fields:[['method','Method','select:hqdn3d|nlmeans','off'],['preset','Strength','select:gentle|strong','gentle']]},
  {key:'enhancement',title:'Enhancement',on:false,values:{method:'off',mix:'100'},shown_with:{mix:['method',['cas']]},
    fields:[['method','Method','select:nafnet|cas','off'],['mix','Mix','range:0|100|1','100']]},
  {key:'cleanup',title:'Clean Up',on:false,values:{devignette:'false',ai_descratch:'false'},shown_with:{},
    fields:[['devignette','DeVignette','checkbox','false'],['ai_descratch','AI','checkbox','false']]},
];
function setup(changes={},more={}) {
  const places={},sent=[],said=[];
  const context=vm.createContext({console,
    state:{settings:{global:{source:'f'}},blocked_choices:{enhancement:{method:{nafnet:'no'}},cleanup:{ai_descratch:{true:'no'}}},
      scenes:{source:'f.mkv',film:'',steps,starts:[0,24,48],frames:72,fps:24,settings:{},changed:[],tried:{},...changes},...more},
    document:{getElementById:id=>places[id]||null,querySelector:()=>null,querySelectorAll:()=>[]},
    postJson:async(url,data)=>{sent.push([url,JSON.parse(JSON.stringify(data))]);return {ok:false,error:'no'};},
    api:async()=>({ok:true,pictures:{}}),alert:text=>said.push(text),confirm:()=>true,drawTabs(){},renderSignature:()=>'',lastRenderSignature:'',
  });
  vm.runInContext(read('core.js').match(/function esc\(value\) \{[\s\S]*?\n\}/)[0],context);
  vm.runInContext(read('core.js').match(/const media = [\s\S]*?\n\);/)[0],context);
  vm.runInContext(read('render-helpers.js'),context);
  vm.runInContext(read('render-scenes.js'),context);
  places.app={innerHTML:''};places.sceneGrid={innerHTML:''};places.scenePanel={innerHTML:''};
  return {context,places,sent,said};
}
const choose=(context,...starts)=>starts.forEach(start=>context.chooseScene(start,true));
test('without a list the page offers to look for the scenes',()=>{
  const {context,places}=setup({starts:[],frames:0});context.drawScenes();
  assert.match(places.app.innerHTML,/>Find scenes</);assert.doesNotMatch(places.app.innerHTML,/scene-card/);
});
test('every scene has a card, those set differently say in what',()=>{
  const {context}=setup({changed:[24],settings:{24:{denoise:{mode:'skip'}}}});
  const html=context.sceneGridHtml();
  assert.equal((html.match(/class="scene-card"/g)||[]).length,3);assert.match(html,/Set differently \(1\)/);
  assert.equal((html.match(/scene-mark/g)||[]).length,1);assert.match(html,/scene-mark"><span>Remove Noise/);
  vm.runInContext("sceneFilter='changed'",context);assert.equal((context.sceneGridHtml().match(/class="scene-card"/g)||[]).length,1);
});
const condition={levels:{0:{noise:1},24:{noise:2,dust:1}},counts:{noise:2,flicker:0,weave:0,dust:1,scratches:0},
  film:['Remove Noise'],scenes:[{title:'Remove Noise',count:1,mode:'strong'},{title:'Dust & Scratches',count:1,mode:'own'}],open:true};
test('the page says what ARP found, and sets it up on request',async()=>{
  const {context,places,sent}=setup({condition});context.drawScenes();const html=places.app.innerHTML;
  assert.match(html,/Noise<\/span> <span>in 2 of 3 scenes/);assert.doesNotMatch(html,/Flicker|Weave|Scratches<\/span> <span>in/);
  assert.match(html,/more strongly in 1 scene</);assert.match(html,/Dust &amp; Scratches<\/span> <span>only in 1 scene</);
  assert.match(html,/Set it up like this/);await context.changeScenes('suggest');assert.equal(sent[0][0],'/api/scenes/suggest');
  assert.match(context.sceneGridHtml(),/<span class="strong">Noise \(strong\)<\/span><span>Dust<\/span>/);
  const done=setup({condition:{...condition,open:false}});done.context.drawScenes();
  assert.doesNotMatch(done.places.app.innerHTML,/Set it up like this/);assert.match(done.places.app.innerHTML,/This is how it is set up/);
  const clean=setup({condition:{levels:{},counts:{noise:0},film:[],scenes:[],open:false}});clean.context.drawScenes();
  assert.match(clean.places.app.innerHTML,/nothing that has to be repaired/);
  const light=setup({condition:{levels:{},counts:{noise:0},light_dust:true,film:['Dust & Scratches'],scenes:[],open:true}});light.context.drawScenes();
  assert.match(light.places.app.innerHTML,/dirt here and there all over the film/);assert.match(light.places.app.innerHTML,/Set it up like this/);
});
test('scenes with the same damage are shown and chosen together',()=>{
  const {context}=setup({condition});vm.runInContext("sceneFilter='dust'",context);
  const html=context.sceneGridHtml();assert.equal((html.match(/class="scene-card"/g)||[]).length,1);assert.match(html,/value="noise" >Noise \(2\)/);
  assert.doesNotMatch(html,/value="flicker"/);
  vm.runInContext("sceneFilter='noise'",context);context.chooseShownScenes();assert.match(context.scenePanelHtml(),/2 scenes/);
});
test('a long film is shown in parts',()=>{
  const {context}=setup({starts:Array.from({length:60},(_,at)=>at*10),frames:600});
  context.showScenePage(9);const html=context.sceneGridHtml();
  assert.match(html,/49 to 60 of 60/);assert.equal((html.match(/class="scene-card"/g)||[]).length,12);
  context.goToScene(30);assert.match(context.sceneGridHtml(),/25 to 48 of 60/);assert.match(context.scenePanelHtml(),/Scene 30/);
});
test('a step says what the film does, and shows its own fields only when they matter',()=>{
  const {context}=setup({settings:{24:{enhancement:{mode:'own',values:{method:'cas',mix:'40'}}}},changed:[24]});choose(context,24);
  const html=context.scenePanelHtml();
  assert.match(html,/Like the film \(on\)/);assert.match(html,/Like the film \(off\)/);assert.equal((html.match(/Leave out/g)||[]).length,1);
  assert.match(html,/value="40" data-step="enhancement" data-scene-field="mix"/);assert.doesNotMatch(html,/data-field=/);
  assert.doesNotMatch(html,/data-step="denoise"/);assert.doesNotMatch(html,/sceneAfter/);
});
test('several scenes with different settings are not made equal by looking at them',()=>{
  const {context}=setup({settings:{24:{denoise:{mode:'skip'}}},changed:[24]});choose(context,24,48);
  const html=context.scenePanelHtml();
  assert.match(html,/2 scenes/);assert.match(html,/Not the same in these scenes/);assert.doesNotMatch(html,/<video/);assert.match(html,/Try these scenes \(1\)/);
});
test('settings of its own begin with something that works and is allowed',async()=>{
  const {context,sent}=setup();choose(context,0,24);
  for(const key of ['denoise','enhancement','cleanup']) await context.setSceneMode(key,'own');
  await context.setSceneMode('denoise','skip');
  assert.deepEqual(sent.map(([url,data])=>[url,data.starts,data.step,data.mode,data.values]),[
    ['/api/scenes/choose',[0,24],'denoise','own',{method:'hqdn3d',preset:'gentle'}],
    ['/api/scenes/choose',[0,24],'enhancement','own',{method:'cas',mix:'100'}],
    ['/api/scenes/choose',[0,24],'cleanup','own',{devignette:'true',ai_descratch:'false'}],
    ['/api/scenes/choose',[0,24],'denoise','skip',{}],
  ]);
});
test('a tried scene stands beside the film, in the same pictures',()=>{
  const {context}=setup({film:'done.mkv',changed:[24],settings:{24:{denoise:{mode:'skip'}}},tried:{24:'piece.mkv'}});choose(context,24);
  const html=context.sceneStageHtml();
  assert.match(html,/path=done\.mkv&(amp;)?clip_start=1&(amp;)?clip_end=2/);assert.match(html,/path=piece\.mkv&(amp;)?clip_start=0&(amp;)?clip_end=1/);
  assert.deepEqual([...html.matchAll(/data-scene-show="(\w+)" aria-pressed="(\w+)"/g)].map(found=>found.slice(1,3)),[['source','false'],['film','false'],['tried','true']]);
  assert.equal((html.match(/ hidden>/g)||[]).length,2,'one picture at a time');
  context.chooseScene(24,true);assert.equal((context.sceneStageHtml().match(/<video/g)||[]).length,2,'the whole film, before and after');
});
test('a click shows one scene, the box takes several',()=>{
  const {context}=setup();context.chooseScene(0);context.chooseScene(24);
  assert.match(context.sceneStageHtml(),/Scene 2/);assert.match(context.scenePanelHtml(),/<h2>Scene 2/);
  context.chooseScene(48,true);assert.match(context.scenePanelHtml(),/2 scenes/);
  context.chooseScene(24,true);assert.match(context.scenePanelHtml(),/<h2>Scene 3/);
  context.chooseScene(null);assert.match(context.scenePanelHtml(),/Select one or several scenes/);
});
test('pictures that arrive after another page was opened do no harm',()=>{
  const {context}=setup();vm.runInContext('state.scenes={}',context);
  assert.doesNotThrow(()=>context.sceneEnd(24));assert.doesNotThrow(()=>context.shownScenes());
});
test('a scene is split only inside itself',()=>{
  const {context,sent,said}=setup();const video={currentTime:0};context.document.querySelector=()=>video;
  context.splitScene(24);assert.equal(said.length,1);video.currentTime=0.5;context.splitScene(24);
  assert.deepEqual(sent,[['/api/scenes/split',{frame:36}]]);
});
test('nothing starts while ARP is working',()=>{
  const {context,places}=setup({changed:[24],settings:{24:{denoise:{mode:'skip'}}}},{running:true});context.drawScenes();choose(context,24);context.drawScenes();
  for(const name of ['Put changed scenes','Find scenes again','Try this scene']) assert.match(places.app.innerHTML,new RegExp(`disabled>${name}`));
});
