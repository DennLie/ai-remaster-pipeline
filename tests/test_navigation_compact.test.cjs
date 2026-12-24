const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/index.html'),'utf8');
const core=fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static/js/core.js'),'utf8');
test('the head of the page has the navigation, the state of the run and Stop',()=>{
 const header=html.match(/<header class="workbench-navigation">[\s\S]*?<\/header>/)[0];
 assert.match(header,/<nav id="tabs" class="tabs" aria-label="Pages of the program"><\/nav>/);
 for(const id of ['tabs','workbenchRunStatus']) assert.equal(html.split('id="'+id+'"').length,2);
 assert.match(header,/onclick="stopRun\(\)" disabled/);
 assert.doesNotMatch(html.slice(html.indexOf('</header>')+9),/<nav id="tabs"/);
});
test('sticky offsets count a contained tab row once and retain separate-row compatibility',()=>{
 const styles=new Map(),tabs={getBoundingClientRect:()=>({height:51})};
 let combined=true;
 const header={getBoundingClientRect:()=>({height:48}),contains:element=>combined&&element===tabs};
 const context=vm.createContext({window:{addEventListener(){}},document:{querySelector:()=>header,getElementById:()=>tabs,documentElement:{style:{setProperty:(name,value)=>styles.set(name,value)}}}});
 vm.runInContext(core,context);
 context.updateStickyOffsets();assert.equal(styles.get('--header-height'),'48px');assert.equal(styles.get('--workbench-chrome-height'),'48px');
 combined=false;context.updateStickyOffsets();assert.equal(styles.get('--workbench-chrome-height'),'99px');
});

/* The navigation for a film with these steps. `percent` says how far they are; what is not named is finished. */
function navigation({keys,percent={},active='global',source='film.mkv',colour='osi_masked_lab',bible={searched:true}}) {
 const host={innerHTML:''};
 const context=vm.createContext({window:{addEventListener(){}},document:{getElementById:id=>id==='tabs' ? host : null,querySelector:()=>null},esc:String,drawNextStep(){}});
 vm.runInContext(core,context);
 context.next={stages:[...keys,'output'].map(key=>({key,title:'<'+key+'>'})),settings:{global:{source},colour:{method:colour}},color_bible_waiting:bible,
  phase_progress:{stages:keys.map(key=>({key,percent:percent[key] ?? 100}))}};
 context.page=active;
 vm.runInContext('state=next;active=page',context);
 context.drawTabs();
 const part=name=>host.innerHTML.match(new RegExp(`<div class="${name}">([\\s\\S]*?)</div>\\s*<(?:div class="tab-pages|label)`))[1];
 const buttons=[...part('tab-groups').matchAll(/<button[^>]*>[\s\S]*?<\/button>/g)].map(found=>found[0]);
 return {
  html:host.innerHTML,
  groups:buttons.map(button=>button.match(/<span>(.*?)<\/span>/)[1]),
  opens:buttons.map(button=>button.match(/selectTab\('(\w+)'\)/)?.[1]),
  chosen:buttons.filter(button=>button.includes('aria-current')).map(button=>button.match(/<span>(.*?)<\/span>/)[1]),
  marked:buttons.filter(button=>button.includes('open-mark')).map(button=>button.match(/<span>(.*?)<\/span>/)[1]),
  pages:[...host.innerHTML.matchAll(/<option value="(\w+)"/g)].map(found=>found[1]),
 };
}
const ALL=['denoise','dust','scenes','outpaint','shots','references','colour','recomp','audio','upscale'];

test('five groups stand above the pages of the chosen one',()=>{
 const {groups,opens,chosen,pages}=navigation({keys:ALL,active:'dust'});
 assert.deepEqual(groups,['Film','Repair the film','Colours','Finished film','Settings']);
 assert.deepEqual(opens,['global','scenes','shots','output','settings']);
 assert.deepEqual(chosen,['Repair the film']);
 assert.deepEqual(pages,['scenes','denoise','dust','outpaint']);
 assert.deepEqual(navigation({keys:ALL,active:'references'}).pages,['shots','color_bible','references','colour','recomp']);
 assert.deepEqual(navigation({keys:ALL,active:'output'}).pages,['output','audio','upscale']);
 assert.deepEqual(navigation({keys:ALL,active:'cache'}).pages,['settings','cache','system']);
});

test('a group with one page does not name it a second time',()=>{
 const one=navigation({keys:['dust','shots','references','colour','recomp'],active:'output'}).html;
 assert.doesNotMatch(one,/tab-pages/);assert.match(one,/<label class="tab-menu" hidden>/);
 assert.doesNotMatch(navigation({keys:ALL}).html,/tab-pages/);
 assert.match(navigation({keys:ALL,active:'output'}).html,/<div class="tab-pages">/);
});

test('the pages of a group keep the order of the run, and every page belongs to a group',()=>{
 assert.deepEqual(navigation({keys:['dust','denoise','outpaint','shots'],active:'denoise'}).pages,['scenes','dust','denoise','outpaint']);
 const models=fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/models.py'),'utf8');
 const known=[...models.matchAll(/Stage\(\n\s+"(\w+)"/g)].map(found=>found[1]);
 assert.ok(known.length>10);
 for(const key of known.filter(item=>item!=='film')) assert.ok(navigation({keys:known.filter(item=>item!=='output'),active:key}).pages.includes(key),key);
});

test('a mark stands where something is still to be done',()=>{
 assert.deepEqual(navigation({keys:ALL}).marked,[]);
 assert.deepEqual(navigation({keys:ALL,percent:{dust:40,upscale:0}}).marked,['Repair the film','Finished film']);
 const {html}=navigation({keys:ALL,percent:{dust:40},active:'dust'});
 assert.equal(html.split('aria-label="Still to do"').length,2);
 assert.match(html,/<option value="dust" selected><dust> · still to do<\/option>/);
 assert.deepEqual(navigation({keys:ALL,percent:{dust:0,colour:0},source:''}).marked,['Film']);
 // The step that saves the finished film has no page of its own.
 const film=navigation({keys:[...ALL,'film'],percent:{film:0},active:'output'});
 assert.deepEqual(film.marked,['Finished film']);
 assert.match(film.html,/<option value="output" selected><output> · still to do<\/option>/);
});

test('the Color Bible is marked while the colours wait for it',()=>{
 const marked=options=>/<option value="color_bible" >[^<]*still to do/.test(navigation({keys:ALL,active:'colour',...options}).html);
 assert.equal(marked({percent:{colour:0},bible:{searched:false}}),true);
 assert.equal(marked({percent:{colour:0},bible:{searched:true,open:2}}),true);
 assert.equal(marked({percent:{colour:0}}),false);
 assert.equal(marked({bible:{searched:false}}),false);
 assert.equal(marked({percent:{colour:0},bible:{searched:false},colour:'other'}),false);
});

test('without a film and without a repair step the group for repairs has nothing to open',()=>{
 const {opens,html}=navigation({keys:[],source:''});
 assert.deepEqual(opens,['global',undefined,'color_bible','output','settings']);
 assert.match(html,/data-tab="group-scenes" disabled title="Choose a film first"/);
});
