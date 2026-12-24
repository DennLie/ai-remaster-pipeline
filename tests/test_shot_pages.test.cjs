const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
function setup(count) {
  const context=vm.createContext({document:{addEventListener(){},getElementById:()=>null,querySelector:()=>null},active:'references',esc:String,jsArg:String,media:String,
    state:{shot_views:{references:Array.from({length:count},(_,index)=>({index,color_reference:'still.png',color_reference_mtime:index===700?0:1}))}}});
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js/render-shots.js'),'utf8'),context);
  context.shotListEntry=(mode,manifest,row)=>`<i>${row.index}</i>`;
  const shown=()=>[...context.shotCards('references').matchAll(/<i>(\d+)<\/i>/g)].map(match=>Number(match[1]));
  return {context,shown};
}
test('a short scene has no pages, a feature film shows one page of its shots',()=>{
  const short=setup(1);short.context.state.shot_views.references[0].color_reference_mtime=1;
  assert.deepEqual(short.shown(),[0]);assert.doesNotMatch(short.context.shotCards('references'),/shot-pager/);
  const {context,shown}=setup(1000);
  assert.deepEqual([shown().length,shown()[0]],[30,0]);
  assert.match(context.shotCards('references'),/1 to 30 of 1000/);
});
test('going to a shot opens its page, and the filter lists what is missing',()=>{
  const {context,shown}=setup(1000);
  context.document.getElementById=()=>({closest:()=>({scrollIntoView(){}})});context.wireReferenceTimeControls=()=>{};
  context.goToShot(1000);assert.equal(shown().at(-1),999);
  vm.runInContext('shotAttentionOnly=true;shotPage=0',context);assert.deepEqual(shown(),[700]);
});
test('Shot Detection says that the scenes are known already, and offers to follow them',async()=>{
  const {context}=setup(1),calls=[],said=scenes=>{context.state.shot_scenes=scenes;return context.shotScenesHtml();};
  assert.equal(said(undefined),'');assert.equal(said({}),'');
  assert.match(said({scenes:14,taken:true,found:false}),/has found 14 scenes in this film already\. They are taken over/);
  assert.match(said({scenes:14,taken:false,found:false}),/settings of its own here/);
  assert.match(said({scenes:14,taken:true,found:true,different:0}),/divided here as on the page “Single Scenes”\.</);assert.doesNotMatch(context.shotScenesHtml(),/<button/);
  assert.match(said({scenes:14,taken:true,found:true,different:0,divided:true}),/Long scenes are divided further/);
  assert.match(said({scenes:14,taken:true,found:true,different:1}),/at 1 place\./);
  assert.match(said({scenes:14,taken:true,found:true,different:3}),/at 3 places[\s\S]*onclick="takeScenesOver\(\)" >/);
  context.state.running=true;assert.match(context.shotScenesHtml(),/onclick="takeScenesOver\(\)" disabled/);
  Object.assign(context,{postJson:async url=>{calls.push(url);return {ok:true};},refresh:async()=>calls.push('refresh')});
  await context.takeScenesOver();assert.deepEqual(calls,['/api/scenes/to-shots','refresh']);
  const labels=[];context.drawShotStage=options=>labels.push(options.runLabel);
  for(const scenes of [undefined,{taken:true,found:false},{taken:true,found:true},{taken:false,found:false}]) {context.state.shot_scenes=scenes;context.drawShots();}
  assert.deepEqual(labels,['Run Shot Detection','Take over the scenes','Run Shot Detection','Run Shot Detection']);
});
