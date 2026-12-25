const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const read=name=>fs.readFileSync(path.join(__dirname,'../ai_remaster_gui/static',name),'utf8');
test('workbench uses one explicit method help instead of decorating every control',()=>{
 const layout=read('js/comparison-layout.js');
 assert.match(layout,/data-method-help/);assert.doesNotMatch(layout,/mountComparisonHelp\(page\)/);
 assert.match(layout,/heading\.after\(zoomHint\)/);
 assert.doesNotMatch(layout,/analysis\.append\([^;]*review-zoom-hint/);
});
test('pipeline and membership have independent state markers',()=>{
 const layout=read('js/comparison-layout.js'),css=read('comparison-workbench.css');
 assert.match(layout,/classList\.toggle\('is-pipeline'/);assert.match(layout,/data-comparison-membership|comparisonMembership/);
 assert.match(css,/\.comparison-method-row\.is-pipeline\s*\{[^}]*pipeline-fill/);
 assert.match(css,/data-zoom-native[^}]*color:#252525; background:#dbdbdb/);
});
test('state palette foregrounds have AA text contrast',()=>{
 const luminance=hex=>{const c=hex.match(/\w\w/g).map(v=>parseInt(v,16)/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);return c[0]*.2126+c[1]*.7152+c[2]*.0722};
  for(const [background,foreground] of [['4a4a4a','f5f5f5'],['3d3d3d','ebebeb'],['333333','f4f4f4'],['dbdbdb','252525'],['444444','f0f0f0'],['4a4a4a','fff0be'],['ededed','161616'],['262626','b4b4b4'],['1c1c1c','d9a94a'],['313131','ffb4a8']]){
  const a=luminance(background),b=luminance(foreground);
  assert.ok((Math.max(a,b)+.05)/(Math.min(a,b)+.05)>=4.5,`${background}/${foreground}`);
 }
});

test('surfaces and borders are pure grey, so that nothing beside the film shifts its colours',()=>{
 const tinted=[];
 for(const name of ['styles.css','comparison-workbench.css','comparison-help.css','dust.css','workspace.css']) {
  // Marks that are drawn on the film, the bars of a chart and the logo of another firm keep their colours.
  for(const line of read(name).split('\n').filter(line=>!/swatch-|data-dust-tool=|support-link|#4abfa5/.test(line))) {
   for(const [,property,value] of line.matchAll(/(background(?:-color)?|--(?:bg|panel|well|line|accent)):([^;}]*)/g)) {
    for(const [,hex] of value.matchAll(/#([0-9a-f]{6}|[0-9a-f]{3})\b/gi)) {
     const [r,g,b]=(hex.length===3 ? [...hex].map(c=>c+c) : hex.match(/../g)).map(part=>parseInt(part,16));
     // Amber and red small marks say that something needs a look; a surface is darker than they are.
     if((r!==g||g!==b)&&!(r>g&&g>=b&&r>200)&&!(r>200&&b<r)) tinted.push(`${name}: ${property}:#${hex}`);
    }
   }
  }
 }
 assert.deepEqual(tinted,[]);
});
