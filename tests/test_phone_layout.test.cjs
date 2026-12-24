const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const folder=path.join(__dirname,'../ai_remaster_gui/static');
const css=['styles.css','comparison-workbench.css','dust.css'].map(name=>fs.readFileSync(path.join(folder,name),'utf8')).join('\n').replace(/\/\*[\s\S]*?\*\//g,'');

// Every rule with the narrowest window in which it still holds (0 = always, a max-width rule: its width as `below`).
function rules(text,within={}) {
 const found=[];
 for(let at=0;at<text.length;) {
  const open=text.indexOf('{',at);if(open<0)break;
  let end=open+1;for(let depth=1;depth&&end<text.length;end++){if(text[end]==='{')depth++;if(text[end]==='}')depth--}
  const head=text.slice(at,open).trim(),body=text.slice(open+1,end-1);at=end;
  if(head.startsWith('@media')) found.push(...rules(body,{below:Number(head.match(/max-width:\s*(\d+)px/)?.[1])||undefined,above:Number(head.match(/min-width:\s*(\d+)px/)?.[1])||undefined}));
  else if(!head.startsWith('@')) found.push({...within,selectors:head.split(/,(?![^(]*\))/).map(name=>name.trim()),body});
 }
 return found;
}
const all=rules(css);
const columns=rule=>rule.body.match(/grid-template-columns:\s*([^;}]+)/)?.[1].trim();
// What the columns take at least: fixed widths and the lower ends of minmax().
const least=value=>value.includes('repeat(auto')?0:value.replace(/repeat\((\d+),\s*(.+)\)$/,(_,times,one)=>Array(Number(times)).fill(one).join(' '))
 .replace(/minmax\(([^,]+),[^)]*\)/g,'$1').split(/\s+/).reduce((sum,part)=>sum+(/^\d+px$/.test(part)?parseInt(part):0),0);

const ROOM=220;  // a card has about 330 px on a phone; one column more needs at least a third of them

test('no page keeps columns on a phone that leave no room beside them',()=>{
 const narrow=all.filter(rule=>rule.below>=600&&columns(rule)&&least(columns(rule))<=ROOM).flatMap(rule=>rule.selectors);
 const wide=all.filter(rule=>!rule.below&&!rule.above&&columns(rule)&&least(columns(rule))>ROOM).flatMap(rule=>rule.selectors);
 assert.ok(wide.includes('.editor-page')&&wide.includes('.shot-page'),'the check finds the wide pages');
 assert.deepEqual(wide.filter(name=>!narrow.some(other=>other===name||other.endsWith(name))),[]);
});

test('the pages of the steps have one column up to 870 px',()=>{
 for(const page of ['.grid','.shot-page','.editor-page','.outpaint-mask-layout','.upscale-shot-card']) {
  const rule=all.filter(rule=>rule.below>=870&&rule.selectors.includes(page)&&columns(rule)).at(-1);
  assert.equal(rule&&columns(rule),'minmax(0, 1fr)',page);
 }
});

test('a dialog is never wider than the room it has',()=>{
 assert.ok(all.some(rule=>rule.selectors.includes('.image-modal > *')&&/max-width:\s*100%/.test(rule.body)));
});
