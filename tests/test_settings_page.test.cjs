const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const scripts=path.join(__dirname,'../ai_remaster_gui/static/js');

function setup({global={source:'film.mp4'},missing=[],refused='',agrees=true}={}) {
 const sent=[],places={app:{innerHTML:''},settingsNeeds:{innerHTML:'',dataset:{},contains:()=>false}},alerts=[];
 const context={
  state:{settings:{global,references:{},cloud:{},outpaint:{},recomp:{}},model_envs:{}},active:'settings',lastRenderSignature:'',
  stage:()=>undefined,renderSignature:()=>'drawn',drawTabs() {},selectTab() {},showAdvanced() {},languageSwitchHtml:()=>'<select class="language-choice"></select>',
  advancedHtml:body=>`<details class="stage-advanced">${body}</details>`,
  api:async()=>context.state,stateUrl:()=>'',confirm:()=>agrees,alert:said=>alerts.push(said),
  postJson:async(address,data)=>{sent.push([address,data]);return address==='/api/start-check' ? {missing} : refused ? {ok:false,error:refused} : {ok:true}},
  saveOrSay:async(address,data)=>{const result=await context.postJson(address,data);if(!result.ok) alerts.push(result.error);return result.ok},
  document:{getElementById:id=>places[id] || null,querySelector:()=>null,querySelectorAll:()=>[],activeElement:null,createElement:()=>({setAttribute() {}})},
  settings:key=>context.state.settings[key] || {},
  esc:value=>String(value ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;'),
 };
 vm.createContext(context);
 for(const file of ['next-step.js','settings.js']) vm.runInContext(fs.readFileSync(path.join(scripts,file),'utf8'),context,{filename:file});
 return {context,sent,places,alerts};
}
const saves=sent=>sent.filter(([address])=>address==='/api/settings').map(([,data])=>data);
const field=(place,value,more={})=>({type:'text',value,dataset:{setting:place,...more}});

test('language, protection of licences and what is missing stand first, everything else is folded away',()=>{
 const {context,places}=setup();
 context.drawSettings();
 const [first,rest]=places.app.innerHTML.split('<details class="stage-advanced">');
 assert.deepEqual([...first.matchAll(/<h2>(.+?)<\/h2>/g)].map(found=>found[1]),['Language','Protection of licences','What your film still needs']);
 assert.deepEqual([...first.matchAll(/data-setting="(.+?)"/g)].map(found=>found[1]),['global.commercial_model_guard']);
 assert.equal([...rest.matchAll(/<details class="settings-group"/g)].length,8);
 assert.match(first,/commercial_model_guard" checked/,'the protection is on unless it was switched off');
});

test('every setting of the page can still be changed, and none needs a button to be saved',()=>{
 const {context,places}=setup();
 context.drawSettings();
 const html=places.app.innerHTML;
 for(const name of ['global.auto_free_vram','global.company_revenue_under_10m_usd','global.qwen_2511_audited','global.ic_lora_audited','global.gemma_encoder_audited',
  'global.weight_vgg19_audited','global.color_bible_db','cloud.runpod_api_key','cloud.runpod_pod_id','cloud.runpod_gpu_types','cloud.runpod_image','cloud.runpod_storage_mode',
  'cloud.runpod_volume_gb','cloud.runpod_data_center_id','cloud.runpod_network_volume_id','cloud.runpod_idle_minutes','cloud.huggingface_token','cloud.intermediate_format',
  'references.masked_workflow','references.openai_api_key','references.openai_image_model','references.openai_image_size','references.openai_image_quality'])
  assert.equal(html.split(`data-setting="${name}"`).length,2,name);
 assert.doesNotMatch(html,/<button[^>]*>\s*Save/);
});

test('a changed field saves itself and nothing else',async()=>{
 const {context,sent}=setup();
 await context.saveSetting(field('cloud.runpod_api_key',' key '));
 await context.saveSetting({type:'checkbox',checked:true,dataset:{setting:'global.ic_lora_audited'}});
 const size=field('cloud.runpod_volume_gb','',{default:'100'});
 await context.saveSetting(size);
 await context.saveSetting({type:'text',value:'http://127.0.0.1:8188',dataset:{}});
 assert.deepEqual(JSON.parse(JSON.stringify(saves(sent))),[{stage:'cloud',values:{runpod_api_key:'key'}},{stage:'global',values:{ic_lora_audited:'true'}},{stage:'cloud',values:{runpod_volume_gb:'100'}}]);
 assert.equal(size.value,'100');
});

test('the protection of licences goes off only after a question',async()=>{
 const tick=()=>({type:'checkbox',checked:false,dataset:{setting:'global.commercial_model_guard'}});
 const no=setup({agrees:false}),kept=tick();
 await no.context.saveSetting(kept);
 assert.equal(kept.checked,true);
 assert.deepEqual(saves(no.sent),[]);
 const yes=setup();
 await yes.context.saveSetting(tick());
 assert.deepEqual(JSON.parse(JSON.stringify(saves(yes.sent))),[{stage:'global',values:{commercial_model_guard:'false',non_commercial_benchmark_override:'true'}}]);
});

test('a refused value does not stay on the page',async()=>{
 const {context,places,alerts}=setup({refused:'No.'});
 await context.saveSetting(field('cloud.runpod_volume_gb','many'));
 assert.deepEqual(alerts,['No.']);
 assert.match(places.app.innerHTML,/runpod_volume_gb"[^>]*value="100"/);
});

test('what is missing can be mended on the spot',async()=>{
 const items=[{what:'Objects',do:'',page:'settings',install:'transformers_seg',steps:[],stops:false},{what:'Key',do:'',page:'settings',key:'cloud.runpod_api_key',steps:[],stops:true},{what:'Room',do:'',page:'cache',steps:[],stops:true}];
 const {context,sent,places}=setup({missing:items});
 context.drawSettings();
 assert.match(places.app.innerHTML,/ARP looks at what is there/);
 await context.loadSettingsNeeds();
 assert.deepEqual(sent[0],['/api/start-check',sent[0][1]]);
 assert.equal(sent[0][1].goal,'all');
 const html=places.settingsNeeds.innerHTML;
 assert.match(html,/installModelEnv\('transformers_seg'\)/);
 assert.match(html,/type="password"[^>]*data-setting="cloud\.runpod_api_key"/);
 assert.match(html,/selectTab\('cache'\)[^<]*Go to Cached Files/);
 const nothing=setup();
 nothing.context.drawSettings();await nothing.context.loadSettingsNeeds();
 assert.match(nothing.places.settingsNeeds.innerHTML,/Nothing is missing/);
 const empty=setup({global:{}});
 empty.context.drawSettings();
 assert.match(empty.places.app.innerHTML,/Choose a film first/);
 assert.deepEqual(empty.sent,[]);
});
