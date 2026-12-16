"""Build a self-contained HTML report from saved predictions, without external assets."""
from prepare import read,dump,Path
from score import parse

pairs={p['id']:p for p in read('pairs.jsonl')}
raw={n:read(n+'.raw.jsonl') for n in ('base','small','main','encoder') if Path(n+'.raw.jsonl').exists()}
data=[]
for i,r in enumerate(read('test.jsonl')):
    row=dict(i=i,s=r['sentence'],gold=r['output']['entities'])
    if i in pairs:
        row.update(proxy=pairs[i]['projected']['entities'],rule=pairs[i]['rule'])
    for n,values in raw.items():
        y=parse(values[i])
        row[n]=None if y is None else y['entities']
    data.append(row)
page=r"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hindi NER | Evidence explorer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5ef;color:#122f33;font:16px/1.55 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:36px 4%}
header,.line,.toolbar,.row,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-top:4px solid #146459;padding-top:12px;font-weight:700;letter-spacing:2px;font-size:12px}
h1{font:normal clamp(32px,5vw,50px)/1.1 Georgia,serif;margin:28px 0 10px;letter-spacing:-1px}p{margin:6px 0 18px;color:#456166}
button,input,select{font:inherit;color:inherit;border:1px solid #afc2bc;border-radius:6px;background:white;padding:9px 12px;max-width:100%}button,select{cursor:pointer}button:hover{background:#e3f1ea}
button:disabled{opacity:.45}input{min-width:130px;flex:1}label{font-size:13px;font-weight:600;display:grid;gap:4px;flex:1}
section{border:1px solid #d8ded6;background:white;border-radius:12px;padding:22px;margin:18px 0}
.meters{display:grid;gap:12px;margin-top:16px}.meter{display:grid;grid-template-columns:minmax(90px,1fr) 3fr 65px;align-items:center;gap:14px;font-size:14px}
.track{background:#e8eeeb;height:12px;border-radius:3px;overflow:hidden}.bar{background:#176a60;height:100%}
.meter strong{text-align:right;font-variant-numeric:tabular-nums}#sentence{font-size:23px;line-height:1.7;color:#122f33;margin:22px 0}
.row{justify-content:flex-start;padding:12px 0;border-top:1px solid #e4e9e5;align-items:baseline}
.row b{min-width:132px;font-size:14px}.chips{flex:1;min-width:180px}.chip{display:inline-block;background:#e0f4ed;border-radius:5px;padding:4px 9px;margin:3px;font-size:17px;overflow-wrap:anywhere}
.chip small{font:600 11px system-ui;color:#215a53;margin-left:7px}.extra{background:#fce4d9}.extra small{color:#9a3626}.missing{background:#fff;border:1px dashed #c77f4b}
.muted,footer{color:#536a6c;font-size:13px}.badge{font-size:12px;letter-spacing:1px;font-weight:700;color:#186457}
#example{scroll-margin-top:10px}#jump{width:100px;flex:none}a{color:#106457}
@media(max-width:620px){main{padding-top:18px}section{padding:14px}.row{display:block}.toolbar{display:grid;grid-template-columns:1fr}label{min-width:0}#sentence{font-size:20px}}
</style>
<main>
<header><span>नामपदम &nbsp; / &nbsp; HINDI NER</span><span>TEST SET &nbsp;·&nbsp; 867 ROWS</span></header>
<h1>Where do the labels disagree?</h1>
<p>Compare human references, projected labels and four model runs on the same Hindi sentences. All calculations run offline.</p>
<div class="toolbar">
<label>Sentence group<select id="slice"><option value="all">All test rows</option><option value="pair">Both annotations available</option><option value="diff">Annotations disagree</option><option value="same">Annotations agree</option><option value="reject">Flagged by the data filters</option><option value="empty">No human mentions</option><option value="invalid">Invalid main JSON</option><option value="absent">Main invented text</option></select></label>
<label>Entity type<select id="type"><option value="">All types</option><option>PER</option><option>ORG</option><option>LOC</option></select></label>
<label>Find in sentence<input id="search" placeholder="Try दिल्ली" lang="hi"></label>
</div>
<section><div class="line"><b id="count"></b><span class="muted">Micro F1 against human labels</span></div>
<div id="meters" class="meters"></div><p class="muted" id="hint"></p></section>
<nav><span><button id="prev">← Previous</button> <button id="next">Next →</button></span><b id="pos"></b>
<span><input id="jump" type="number" min="0" max="866" placeholder="Row ID" aria-label="Test row ID"> <button id="go">Go</button></span></nav>
<section id="example"></section>
<footer>One-to-one NFC text and type matches. Repeated mentions count separately. Invalid JSON scores as empty. Groups use all entity types. Type filtering changes the scores and displayed mentions. A zero denominator gives zero. The overlapping rows appear only in this retrospective analysis, never in training or checkpoint selection. <a href="https://github.com/AMODADARSH/hindi-ner-naamapadam">Code and full report</a></footer></main>
<script>
const rows=DATASET, $=id=>document.getElementById(id),names={base:'Qwen base',small:'LoRA · 1,024',main:'LoRA · 4,096',encoder:'MuRIL'};
let selected=[],index=0;
function el(tag,s,c){let x=document.createElement(tag);x.textContent=s;if(c)x.className=c;return x}
const key=e=>e.type+'|'+e.text.normalize('NFC'), eq=(a,b)=>JSON.stringify(a.map(key).sort())===JSON.stringify(b.map(key).sort());
function show(a){return (a||[]).filter(e=>!$('type').value||e.type===$('type').value)}
function compare(r,n){
 let gold=show(r.gold).slice(),hits=[],extra=[];
 for(let e of show(r[n])){let j=gold.findIndex(g=>key(g)===key(e));if(j<0)extra.push(e);else{hits.push(e);gold.splice(j,1)}}
 return [hits,extra,gold]
}
function refresh(){
 index=0;let v=$('slice').value,q=$('search').value.trim().normalize('NFC');
 selected=rows.filter(r=>r.s.normalize('NFC').includes(q)&&(
 v==='all'||v==='pair'&&r.proxy||v==='diff'&&r.proxy&&!eq(r.proxy,r.gold)||v==='same'&&r.proxy&&eq(r.proxy,r.gold)||
 v==='reject'&&r.rule&&r.rule!=='eligible'||v==='empty'&&!r.gold.length||v==='invalid'&&r.main===null||
 v==='absent'&&r.main&&r.main.some(e=>!r.s.includes(e.text))));
 $('count').textContent=selected.length+' sentences';$('meters').replaceChildren();
 for(let [n,label] of Object.entries(names)){
 let tp=0,fp=0,fn=0;
 for(let r of selected){let [a,b,c]=compare(r,n);tp+=a.length;fp+=b.length;fn+=c.length}
 let f=2*tp/Math.max(1,2*tp+fp+fn),line=el('div','','meter'),track=el('div','','track'),bar=el('div','','bar');
 bar.style.width=100*f+'%';track.append(bar);line.append(el('span',label),track,el('strong',selected.length?f.toFixed(4):'—'));
 line.title=tp+' correct · '+fp+' extra · '+fn+' missed';$('meters').append(line)
 }
 $('hint').textContent='Hover over a score for counts. Small groups are descriptive only.';draw()
}
function draw(){
 let r=selected[index],box=$('example');box.replaceChildren();
 $('prev').disabled=index===0;$('next').disabled=index>=selected.length-1;
 $('pos').textContent=r?(index+1)+' of '+selected.length:'No matches';
 if(!r){box.textContent='Choose another group or clear the search.';return}
 box.append(el('div','TEST ROW '+r.i+(r.rule?'   /   FILTER · '+r.rule:'   /   NO PAIRED LABEL'),'badge'));
 let s=el('p',r.s);s.id='sentence';s.lang='hi';box.append(s);
 box.append(el('p','✓ matched or human reference     + extra     − missed','muted'));
 for(let [n,label] of Object.entries({gold:'Human',proxy:'Projected',...names})){
 if(r[n]===undefined)continue;
 let line=el('div','','row'),chips=el('div','','chips');line.append(el('b',label),chips);
 if(r[n]===null)chips.append(el('span','Invalid JSON · scored as empty','muted'));
 let parts=compare(r,n);
 for(let j=0;j<3;j++)for(let e of parts[j]){
 let chip=el('span',['✓ ','+ ','− '][j]+e.text,'chip '+['','extra','missing'][j]);chip.append(el('small',e.type));chips.append(chip)}
 if(!chips.childNodes.length)chips.append(el('span','No mentions','muted'));box.append(line)}
}
for(let id of ['slice','search','type'])$(id).oninput=refresh;
$('prev').onclick=()=>{if(index)index--;draw()};$('next').onclick=()=>{if(index<selected.length-1)index++;draw()};
$('go').onclick=()=>{let i=Number($('jump').value);if(!$('jump').value||!rows[i])return;$('slice').value='all';$('search').value='';refresh();index=i;draw()};
refresh();
</script></html>"""
if 'encoder' not in raw:
    page=page.replace(",encoder:'MuRIL'","").replace("four model runs","three model runs")
Path('explorer.html').write_text(page.replace('DATASET',dump(data).replace('<',r'\u003c')),encoding='utf8')
