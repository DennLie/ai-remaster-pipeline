const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const read=name=>fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js',name),'utf8');

const FORMATS=['h264','hevc10','prores'].map(value=>({value,problem:''}));
function page(finished_film,more={}) {
  const app={},listeners={},bound=[];
  const context=vm.createContext({
    console,esc:String,jsArg:JSON.stringify,media:file=>`/media?path=${file}`,bindStageFields:key=>bound.push(key),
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
const steps=(...rows)=>({phase_progress:{stages:rows.map(([stage,percent,label='Ready'])=>({key:stage.toLowerCase(),stage,percent,label}))}});
const project={settings:{global:{source:'D:\\Filme\\Hochzeit 1931.avi'}},source_playback:'D:\\Filme\\Hochzeit 1931.avi',output_selection:{label:'Remove Noise output'},films:{rows:[{name:'other.mp4'},{name:'Hochzeit 1931.avi',current:true}]}};
test('a film with open steps is called unfinished, and what is missing stands there',()=>{
  const {html}=page(film(),{...project,...steps(['Remove Noise',100],['Dust & Scratches',0,'Changed settings or inputs'],['Colorization',40,'2 of 5 shots'])});
  assert.match(html,/<h2>Not finished yet: Hochzeit 1931<\/h2>/);
  assert.deepEqual([...html.matchAll(/<li>(.*?)<\/li>/g)].map(found=>found[1]),['Dust & Scratches · Changed since the last run','Colorization']);
  assert.match(html,/Interim version · Remove Noise output/);assert.match(html,/<video/);
  assert.doesNotMatch(html,/Finished film|Open folder|Save as|film-switch/);
  const master=page(film({playable:false}),{...project,...steps(['Colorization',0])}).html;
  assert.match(master,/Interim version/);assert.match(master,/The browser cannot play this video/);
  const none=page(film(),{...project,...steps(['Colorization',0]),existing_outputs:{output:[]}}).html;
  assert.match(none,/Not finished yet/);assert.match(none,/<li>Colorization/);assert.doesNotMatch(none,/Interim version|<video/);
  // Without any step there is a film to choose steps for, but none that is finished.
  assert.match(page(film(),{...project,...steps()}).html,/Not finished yet/);
});
test('a finished film has its own name, its folder and the source film beside it',()=>{
  const all=steps(['Remove Noise',100],['Colorization',100]);
  const {html}=page(film(),{...project,...all});
  assert.match(html,/<h2>Finished film: Hochzeit 1931<\/h2>/);
  assert.doesNotMatch(html,/Not finished|Interim|still missing/);
  assert.match(html,/openFilmFolder\(\)/);assert.match(html,/exportMedia\("output\/finished\/film\.mov"\)/);
  assert.deepEqual([...html.matchAll(/<video src="([^"]+)"/g)].map(found=>found[1]),['/media?path=D:\\Filme\\Hochzeit 1931.avi','/media?path=output/finished/film.mov']);
  const part=page(film(),{...project,...all,source_section:{enabled:true,start:12.5,end:20}}).html;
  assert.match(part,/data-start="12\.5"/);assert.match(part,/1931\.avi#t=12\.5,20"/);
  assert.doesNotMatch(page(film({playable:false}),{...project,...all}).html,/<video|film-switch/);
});
test('a film that is only restored offers a format instead of a folder',()=>{
  const all={...project,...steps(['Remove Noise',100]),existing_outputs:{output:['intermediate/denoised/film.mkv']}};
  const {html}=page(film({plain:'working',formats:FORMATS}),all);
  assert.match(html,/still a working file/);assert.match(html,/Save as/);assert.doesNotMatch(html,/Open folder/);
});
test('the source film and the finished film show the same moment',()=>{
  const {context}=page(film());
  const video=currentTime=>({currentTime,paused:true,ended:false,readyState:4,volume:1,muted:false,done:null,pause(){this.paused=true;},play(){this.paused=false;},addEventListener(type,run){this.done=type==='seeked'?run:null;}});
  const before=video(0),after=video(3),buttons=['before','after'].map(side=>({dataset:{side},setAttribute(_name,value){this.pressed=value;}}));
  const box={dataset:{side:'after',start:'12.5'},querySelectorAll:()=>[before,after]};
  Object.assign(context.document,{querySelector:()=>box,querySelectorAll:()=>buttons});
  Object.assign(after,{paused:false,volume:.4});
  context.showFilmSide('before');
  assert.equal(before.currentTime,15.5);assert.equal(before.volume,.4);assert.equal(after.paused,true);
  assert.equal(box.dataset.side,'after');before.done();assert.equal(box.dataset.side,'before');assert.equal(before.paused,false);
  assert.deepEqual(buttons.map(button=>button.pressed),['true','false']);
  before.currentTime=16;context.showFilmSide('after');after.done();
  assert.equal(after.currentTime,3.5);assert.equal(box.dataset.side,'after');assert.equal(after.paused,false);assert.equal(before.paused,true);
  // Back again before the picture was there: the last press counts.
  context.showFilmSide('before');const late=before.done;context.showFilmSide('after');after.done();late();
  assert.equal(box.dataset.side,'after');
  before.currentTime=1;box.dataset.side=box.dataset.wanted='before';context.showFilmSide('after');assert.equal(after.currentTime,0);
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
    'Finished film: Hochzeit 1931','Not finished yet: Hochzeit 1931','File: output/a.mp4','This computer cannot open the folder by itself. The film is in /home/a',
    'These subtitles are pictures, not text, and do not fit into this format: fre',
    'The FFmpeg on this computer cannot write HEVC 10 bit (libx265 is missing). Choose another film format on the Output page, or install a complete FFmpeg.'];
  for(const text of texts) assert.notEqual(context.german(text),text,text);
  assert.equal(context.german('Interim version · Remove Noise output'),'Zwischenstand · Ergebnis von „Rauschen entfernen“');
});
