const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
function setup(films,changes={}) {
  const context=vm.createContext({esc:value=>String(value).replaceAll('<','&lt;'),formatSeconds:value=>`${value}s`,state:{films,...changes}});
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js/render-films.js'),'utf8'),context);
  return context;
}
const film=(id,changes={})=>({id,name:`${id}.mkv`,source:`input/${id}.mkv`,start:0,end:0,percent:0,note:'',current:false,missing:false,...changes});
test('one film needs no list, only the way to add more',()=>{
  const html=setup({rows:[film('a',{current:true})],run:{}}).filmListHtml();
  assert.match(html,/Add films or clips/);assert.match(html,/another scene/);assert.doesNotMatch(html,/<li/);
});
test('every line says which part it is and how far it is',()=>{
  const html=setup({rows:[film('a',{current:true,percent:100}),film('b',{start:3,end:7,note:'References failed'}),film('c',{missing:true})],run:{}}).filmListHtml();
  assert.match(html,/whole film/);assert.match(html,/3s to 7s/);assert.match(html,/Finished/);assert.match(html,/References failed/);assert.match(html,/File not found/);
  assert.match(html,/Finish selected \(2\)</);
});
test('two lines for the same part are pointed out',()=>{
  const html=setup({rows:[film('a'),film('a',{id:'b',current:true})],run:{}}).filmListHtml();
  assert.match(html,/Mark the start and end/);assert.match(html,/Same part as another line/);
});
test('only the chosen films run, and nothing can change meanwhile',async()=>{
  const context=setup({rows:[film('a',{current:true}),film('b'),film('c')],run:{}});
  const sent=[],checked=[];let ready=true;
  Object.assign(context,{document:{getElementById:()=>null},postJson:async(url,data)=>{sent.push([url,data]);return {ok:false,error:''};},alert(){},readyToStart:async run=>{checked.push(run.goal);return ready;}});
  context.includeFilm('b',false);await context.runFilms('finish');await context.runFilms('prepare',true);
  assert.deepEqual(JSON.parse(JSON.stringify(sent)),[['/api/films/run',{goal:'finish',ids:['a','c']}],['/api/films/run',{goal:'prepare',ids:['a']}]]);
  // Something is missing for the film on screen, and the person does not want to begin.
  assert.deepEqual(checked,['finish','prepare']);ready=false;await context.runFilms('finish',true);assert.equal(sent.length,2);
  context.state.queue_running=true;
  assert.equal((context.filmListHtml().match(/<button/g)||[]).length,(context.filmListHtml().match(/<button[^>]*disabled/g)||[]).length);
});
