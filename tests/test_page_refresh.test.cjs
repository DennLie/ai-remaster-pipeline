const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const core=fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js/core.js'),'utf8');

// The Colorization page: it shows a video, so polling leaves it alone.
function page(video) {
  const drawn=[],app={children:[1]};
  const element={textContent:'',disabled:false};
  const context=vm.createContext({
    console,URLSearchParams,setInterval(){},setTimeout(){},window:{addEventListener(){}},location:{hash:''},localStorage:{getItem(){return null},setItem(){}},
    document:{
      getElementById:id=>id==='app'?app:element,querySelector:()=>null,querySelectorAll:query=>query==='video'?[video]:[],
      addEventListener(){},activeElement:null,
    },
  });
  vm.runInContext(core,context);
  const states=[];
  for(const name of ['captureScrollState','restoreScrollState','syncWorkflowOrderControls','drawNextStep','drawTabs','pruneSelected','notifyNewLogErrors','updateSystemStatus',
    'updateOverviewDynamicStatus','updateOutpaintGuidePreviews','updateOutpaintRawPreviews','updateRunLogs','wireColourShotVideos']) context[name]=()=>{};
  Object.assign(context,{
    isEditingField:()=>false,stateUrl:()=>'',availableTabs:()=>['colour'],outpaintSectionWaiting:()=>false,isRestorationComparison:()=>false,
    api:async()=>states.shift(),draw:()=>drawn.push(vm.runInContext('state.shot',context)),
  });
  vm.runInContext("active='colour'",context);
  return {drawn,poll:async state=>{states.push({settings:{global:{}},stages:[],...state});await context.refresh();}};
}

test('a page with a video shows the results once a run has ended',async()=>{
  const {drawn,poll}=page({paused:true});
  await poll({running:true,shot:'running'});
  await poll({running:true,shot:'still running'});
  assert.deepEqual(drawn,[]);
  await poll({running:false,shot:'checked'});
  await poll({running:false,shot:'later'});
  assert.deepEqual(drawn,['checked']);
});
test('a video that plays is not interrupted; the results follow when it stops',async()=>{
  const video={paused:false,ended:false},{drawn,poll}=page(video);
  await poll({running:true});await poll({running:false,shot:'checked'});
  assert.deepEqual(drawn,[]);
  video.paused=true;await poll({running:false,shot:'checked'});
  assert.deepEqual(drawn,['checked']);
});
