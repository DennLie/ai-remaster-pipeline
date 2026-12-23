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
