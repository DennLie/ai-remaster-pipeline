const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const js=path.join(__dirname,'../ai_remaster_gui/static/js/');
const read=name=>fs.readFileSync(js+name,'utf8');

// Two pages of one browser: the same server, the same storage, each with its own document.
function browser() {
  const kept=new Map(),server={log:'Ready',get log_count() {return this.log.split('\n').length;},failed_run:{}};
  const page=()=>{
    const element=()=>({textContent:'',innerHTML:'',dataset:{},children:[],disabled:false,classList:{add(){},remove(){}}});
    const elements=new Map(),said=[],made=[];
    const context=vm.createContext({
      console,URLSearchParams,setInterval(){},setTimeout(){},window:{addEventListener(){}},alert:text=>said.push(text),
      localStorage:{getItem:key=>kept.get(key) ?? null,setItem:(key,value)=>kept.set(key,value)},
      document:{
        getElementById:id=>{if(id==='logErrorModal') return null;if(!elements.has(id)) elements.set(id,element());return elements.get(id);},
        querySelector:()=>null,querySelectorAll:()=>[],addEventListener(){},activeElement:null,
        createElement:()=>{const one=element();made.push(one);return one;},body:{appendChild(){}},
      },
    });
    vm.runInContext(read('core.js'),context);
    for(const name of ['captureScrollState','restoreScrollState','syncWorkflowOrderControls','drawNextStep','drawTabs','updateSystemStatus','updateStickyOffsets',
      'updateOverviewDynamicStatus','updateOutpaintGuidePreviews','updateOutpaintRawPreviews','updateRunLogs','draw','wireColourShotVideos']) context[name]=()=>{};
    Object.assign(context,{isEditingField:()=>false,availableTabs:()=>['global'],isRestorationComparison:()=>false,
      api:async()=>({settings:{global:{}},stages:[],...server})});
    return {said,made,poll:()=>context.refresh(),strip:()=>elements.get('runFailure')?.innerHTML || '',read:()=>context.closeRunFailure()};
  };
  return {server,page};
}

test('what another page was refused is not told here',async()=>{
  const {server,page}=browser(),here=page();
  await here.poll();
  server.log+='\nFilms and scenes failed: Open another film first, then remove this one.';
  await here.poll();
  assert.equal(here.made.length,0,'no window opens');
  assert.deepEqual([here.said,here.strip()],[[],'']);
});

test('a run that failed stands on every page until someone has read it, and never opens a window',async()=>{
  const {server,page}=browser(),here=page(),there=page();
  await here.poll();
  server.failed_run={id:'7',stage:'Colorization',film:'',reason:'No <room>',log:'the end'};
  for(const one of [here,there]) {await one.poll();await one.poll();assert.match(one.strip(),/Colorization stopped with an error.*No &lt;room&gt;/);}
  assert.deepEqual([here.made.length,there.made.length],[0,0]);
  here.read();await there.poll();
  assert.deepEqual([here.strip(),there.strip()],['','']);
  server.failed_run={...server.failed_run,id:'8',stage:'',film:'one.mkv'};
  await there.poll();
  assert.match(there.strip(),/one\.mkv could not be worked on/);
});

test('a page says itself what it was refused',async()=>{
  const said=[],answers=[{ok:false,error:'Stop processing first.'},{ok:true}];
  const context=vm.createContext({window:{addEventListener(){}},document:{addEventListener(){}},alert:text=>said.push(text),api:async()=>answers.shift()});
  vm.runInContext(read('actions.js'),context);
  assert.equal(await context.saveOrSay('/api/settings',{}),false);
  assert.equal(await context.saveOrSay('/api/settings',{}),true);
  assert.deepEqual(said,['Stop processing first.']);
  // Nothing is sent without a look at the answer, except what ends the work or ARP itself.
  for(const name of fs.readdirSync(js)) for(const [line] of read(name).matchAll(/^ *await (?:postJson|api)\([^\n]*/gm))
    assert.match(line,/\/api\/(?:stop|quit)'/,`${name}: ${line.trim()}`);
});
