const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const read=name=>fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js',name),'utf8');

const FORMATS=['h264','hevc10','prores'].map(value=>({value,problem:''}));
function page(finished_film,more={}) {
  const app={},listeners={},bound=[];
  const context=vm.createContext({
    console,esc:String,media:file=>`/media?path=${file}`,bindStageFields:key=>bound.push(key),
    document:{getElementById:()=>app,addEventListener:(type,run)=>{listeners[type]=run;}},
    state:{existing_outputs:{output:['output/finished/film.mov']},expected_outputs:{output:['output/finished/film.mov']},output_selection:{label:'Finished film'},finished_film,...more},
  });
  vm.runInContext(read('render-recomp.js'),context);
  context.drawOutput();
  return {html:app.innerHTML,bound,context,listeners};
}
const film=changes=>({format:'',plain:'h264',formats:FORMATS.slice(1),left_out:[],playable:true,...changes});

test('the Output page has one selection for the format and one line about it',()=>{
  const {html,bound}=page(film());
  assert.equal(html.match(/<select/g).length,1);
  assert.deepEqual([...html.matchAll(/<option value="([^"]*)" (selected)?/g)].map(found=>[found[1],!!found[2]]),[['',true],['hevc10',false],['prores',false]]);
  assert.match(html,/H\.264, plays everywhere/);assert.match(html,/plays on every device/);
  assert.match(html,/data-field="film_format"/);assert.deepEqual(bound,['output']);
  const restored=page(film({plain:'working',formats:FORMATS,format:'prores'})).html;
  assert.match(restored,/As ARP works with it/);assert.match(restored,/value="prores" selected/);assert.match(restored,/The master for a distributor/);
});
test('while a step runs the format stays',()=>{
  assert.doesNotMatch(page(film()).html,/<select[^>]*disabled/);
  assert.match(page(film(),{running:true}).html,/<select[^>]*disabled/);
  assert.match(page(film(),{queue_running:true}).html,/<select[^>]*disabled/);
});
test('a format that cannot be written cannot be chosen, and says why',()=>{
  const {html}=page(film({formats:[{value:'hevc10',problem:'x265 is missing.'},FORMATS[2]]}));
  assert.match(html,/value="hevc10"\s+disabled title="x265 is missing\."/);assert.match(html,/<p[^>]*>x265 is missing\.<\/p>/);
});
test('subtitles that stay behind are named',()=>{
  assert.match(page(film({left_out:['fre','English signs']})).html,/do not fit into this format: fre, English signs/);
  assert.doesNotMatch(page(film()).html,/subtitles/);
});
test('a master shows a sentence, not a player that does nothing',()=>{
  assert.match(page(film()).html,/<video/);
  const {html}=page(film({format:'prores',playable:false}));
  assert.doesNotMatch(html,/<video/);assert.match(html,/The browser cannot play this video/);assert.match(html,/film\.mov/);
});
test('any player the browser cannot fill gives way to that sentence',()=>{
  const {context,listeners}=page(film());
  context.wireUnplayableVideos();
  const player=code=>{
    const names=new Set(),added=[];
    const video={videoWidth:0,error:code?{code}:null,matches:()=>true,closest:()=>null,classList:{contains:name=>names.has(name),add:name=>names.add(name)},insertAdjacentHTML:(_place,html)=>added.push(html)};
    return {video,names,added};
  };
  for(const [type,code,width,replaced] of [['error',4,0,true],['error',3,0,true],['error',2,0,false],['loadedmetadata',0,0,true],['loadedmetadata',0,640,false]]) {
    const shown=player(code);shown.video.videoWidth=width;
    listeners[type]({type,target:shown.video});listeners[type]({type,target:shown.video});
    assert.equal(shown.names.has('hidden'),replaced,`${type} ${code} ${width}`);
    assert.equal(shown.added.length,replaced?1:0);
  }
  listeners.error({type:'error',target:{}});
});
test('the step that saves the film has no page of its own, but a name',()=>{
  const context=vm.createContext({console,window:{addEventListener(){}},location:{hash:''},localStorage:{getItem(){return null}},document:{getElementById:()=>null,addEventListener(){}},setInterval(){},setTimeout(){}});
  vm.runInContext(`${read('core.js')}\n${read('next-step.js')}\nstate={stages:['detail','film','output'].map(key=>({key})),settings:{}};`,context);
  const tabs=vm.runInContext('availableTabs()',context);
  assert.ok(tabs.includes('detail')&&tabs.includes('output')&&!tabs.includes('film'));
  const step=context.nextStep({settings:{global:{source:'a.mkv'}},phase_progress:{stages:[{key:'film',stage:'Film File',percent:0,label:'Waiting'}]}});
  assert.equal(step.text,'Save the finished film');assert.equal(step.skipAct,"runStage('film')");
});
test('every text of the choice is there in German',()=>{
  const context=vm.createContext({
    URLSearchParams,Node:{},MutationObserver:class{observe(){}},document:{documentElement:{},body:{nodeType:8},getElementById:()=>null},location:{search:''},navigator:{language:'en'},
    localStorage:{getItem:()=>null},alert(){},confirm(){},prompt(){},
  });
  context.window=context;
  vm.runInContext(`${read('german.js')}\n${read('language.js')}\nObject.assign(globalThis,{german});`,context);
  const {context:shown}=page(film());
  const texts=[...vm.runInContext('Object.values(FILM_FORMATS).flat()',shown),vm.runInContext('UNPLAYABLE_VIDEO',shown),'Format of the finished film','Save the finished film','Film File',
    'These subtitles are pictures, not text, and do not fit into this format: fre',
    'The FFmpeg on this computer cannot write HEVC 10 bit (libx265 is missing). Choose another film format on the Output page, or install a complete FFmpeg.'];
  for(const text of texts) assert.notEqual(context.german(text),text,text);
});
