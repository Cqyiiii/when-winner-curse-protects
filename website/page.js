'use strict';
const D=window.WINNER_DATA;
const $=id=>document.getElementById(id);
const sign=(x,n=2)=>(x>0?'+':x<0?'−':'')+Math.abs(x).toFixed(n);
const fmtP=x=>x<.0001?x.toExponential(2):x.toFixed(4);
const escapeHTML=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');

function updateBudget(){
  const b=+$('budget').value,nf=b/2,extra=(b-256)/2,nh=256+extra;
  $('budget-value').textContent=b;$('fresh-pairs').textContent=nf;$('hybrid-pairs').textContent=nh;
  $('fresh-meter').style.width=100*nf/384+'%';$('cached-meter').style.width=100*256/384+'%';$('extra-meter').style.width=100*extra/384+'%';
  $('hybrid-detail').textContent=`256 reused + ${extra} fresh`;$('pair-ratio').textContent=(nh/nf).toFixed(2)+'×';
}
$('budget').addEventListener('input',updateBudget);updateBudget();

// Full one-sided McNemar tail, P[Bin(b+c, 1/2) >= b].
// Numeric controls bound b+c well below floating-point underflow.
function exactTail(b,c){
  const m=b+c;if(b===0)return 1;
  let mass=2**(-m),tail=0;
  for(let k=0;k<=m;k++){if(k>=b)tail+=mass;mass*= (m-k)/(k+1);}
  return Math.min(1,tail);
}
const auditIds=['repairs','regressions','unread-zero','unread-one','unread-fresh'];
function updateAudit(){
  const inputs=auditIds.map($);
  const degrading=document.querySelector('[data-audit="degrading"]').getAttribute('aria-pressed')==='true';
  $('audit-example').hidden=!degrading;
  if(inputs.some(x=>x.value===''||!x.checkValidity())){$('audit-decision').textContent='Enter valid whole counts';$('audit-decision').parentElement.dataset.verdict='pending';$('audit-explanation').textContent='Use 0–256 for unread cached items and 0–80 for the other counts.';$('p-min').textContent='—';$('p-max').textContent='—';$('p-range').style.width='0';$('audit-savings').textContent='';return;}
  const [b,c,u0,u1,f]=inputs.map(x=>+x.value),pmin=exactTail(b+u0+f,c),pmax=exactTail(b,c+u1+f),remaining=u0+u1+2*f;
  const verdict=pmax<=.05?'accept':pmin>.05?'reject':'pending';
  $('audit-decision').textContent={accept:'Deploy the child',reject:'Retain the parent',pending:'Keep evaluating'}[verdict];
  $('audit-decision').parentElement.dataset.verdict=verdict;
  $('p-min').textContent=fmtP(pmin);$('p-max').textContent=fmtP(pmax);
  $('p-range').style.left=pmin*100+'%';$('p-range').style.width=Math.max(0,pmax-pmin)*100+'%';
  $('audit-explanation').textContent={accept:'Even the worst admissible completion passes the fixed 5% gate.',reject:'Even the most favorable completion cannot pass the fixed 5% gate.',pending:'Both endpoint decisions remain possible. More observations are needed.'}[verdict];
  $('audit-savings').textContent=verdict==='pending'?`${remaining} new evaluations remain: ${u0+u1} child-only calls and ${f} two-call fresh pairs.`:`${remaining} remaining evaluations can be skipped with the same endpoint decision.`;
  if(degrading)$('audit-savings').textContent=`${remaining} of 256 calls can be skipped (82.0%) with the same endpoint rejection.`;
}
auditIds.forEach(id=>$(id).addEventListener('input',()=>{document.querySelectorAll('[data-audit]').forEach(b=>b.setAttribute('aria-pressed','false'));updateAudit();}));
document.querySelectorAll('[data-audit]').forEach(button=>button.addEventListener('click',()=>{
  const vals={pending:[8,2,8,22,10],accept:[20,1,1,1,2],reject:[2,18,5,10,4],degrading:[0,46,64,146,0]}[button.dataset.audit];
  auditIds.forEach((id,i)=>$(id).value=vals[i]);document.querySelectorAll('[data-audit]').forEach(b=>b.setAttribute('aria-pressed',b===button));updateAudit();
}));updateAudit();

const tiers=[['certified','Certified 5% finite-sample audits'],['heuristic','Uncertified reuse heuristics · no 5% guarantee · full budget'],['baseline','No-audit baselines']];
const studyLabels={bank256:'Banking77 · 48 cohorts · B = 256',mixed:'SIGMORPHON · 64 cohorts · B = 334',qwen:'Qwen3-8B subgroup · 40',mistral:'Mistral-7B subgroup · 24',bank334:'Banking77 · secondary B = 334'};
$('study-buttons').innerHTML=Object.entries(studyLabels).map(([key,label])=>`<button type="button" data-study="${key}" aria-pressed="${key==='bank256'}">${label}</button>`).join('');
$('comparator-buttons').innerHTML=['AlwaysUpdate','FreshUnconditional','FreshExact','NoUpdate'].map(key=>`<button type="button" data-comparator="${key}" aria-pressed="${key==='AlwaysUpdate'}">${key}</button>`).join('');
document.querySelectorAll('[data-study]').forEach(button=>button.addEventListener('click',()=>{$('study').value=button.dataset.study;updateResults();}));
document.querySelectorAll('[data-comparator]').forEach(button=>button.addEventListener('click',()=>{$('comparator').value=button.dataset.comparator;updateContrast();}));

function resultChart(s){
  const mobile=window.innerWidth<620,W=mobile?Math.max(288,window.innerWidth-32):940,H=465,L=mobile?112:160,R=mobile?49:70,B=38;
  const low=Math.min(0,...s.policies.map(p=>p.ci[0])),high=Math.max(...s.policies.map(p=>p.ci[1]));
  const lo=Math.floor((low-1)/2)*2,hi=Math.ceil((high+1)/2)*2,x=v=>L+(v-lo)/(hi-lo)*(W-L-R);
  let content=`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><text x="0" y="17" font-size="${mobile?14:16}" fill="#52656a">Deployment gain over NoUpdate (pp)</text>`;
  content+=`<rect x="0" y="32" width="${W}" height="163" rx="4" fill="#f0f7f5"/>`;
  const ticks=mobile?3:5;
  for(let i=0;i<=ticks;i++){const v=lo+(hi-lo)*i/ticks;content+=`<line x1="${x(v)}" x2="${x(v)}" y1="58" y2="${H-B}" stroke="#e4ebe7"/><text x="${x(v)}" y="${H-12}" text-anchor="middle" font-size="14" fill="#52656a">${v.toFixed(1)}</text>`;}
  content+=`<line x1="${x(0)}" x2="${x(0)}" y1="58" y2="${H-B}" stroke="#8c9d96" stroke-dasharray="3 3"/>`;
  for(const [label,y] of [['Certified 5% audits',49],['Uncertified heuristics',223],['No-audit baselines',349]]){
    content+=`<text x="${mobile?5:10}" y="${y}" font-size="14" font-weight="600" fill="#52656a">${label}</text>`;
    if(y>49)content+=`<line x1="0" x2="${W}" y1="${y-21}" y2="${y-21}" stroke="#c4d2cc" stroke-dasharray="4 4"/>`;
  }
  const ys=[78,125,172,253,300,379,426];
  const short={HybridCertified:'Hybrid',FreshUnconditional:'Fresh-Uncond',FreshExact:'Fresh-Exact',NaiveReuse_Z05:'Naive-Z',NaiveReuse_Mean:'Naive-Mean',AlwaysUpdate:'AlwaysUpdate',NoUpdate:'NoUpdate'};
  s.policies.forEach((p,i)=>{const y=ys[i],color=p.color;
    content+=`<text x="${L-12}" y="${y+5}" text-anchor="end" font-size="${mobile?14:15}" font-weight="${i===0?650:450}" fill="#203035">${short[p.key]}</text><line x1="${x(p.ci[0])}" x2="${x(p.ci[1])}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="2.5"/><path d="M${x(p.ci[0])} ${y-5}v10M${x(p.ci[1])} ${y-5}v10" stroke="${color}" stroke-width="1.5"/><circle cx="${x(p.gain)}" cy="${y}" r="5.5" fill="${color}"/><text x="${W-R+(mobile?6:13)}" y="${y+5}" font-size="${mobile?14:15}" fill="${color}">${sign(p.gain)}</text>`;
  });return content+'</svg>';
}
function updateOracle(s){
  const o=s.oracle;
  $('oracle-title').textContent='How much regression protection is recovered?';
  $('oracle-percent').textContent=(o.captured_over_always*100).toFixed(1)+'%';
  $('oracle-description').textContent=`Hybrid captures ${(o.captured_over_always*100).toFixed(1)}% of the observed oracle’s ${o.headroom.toFixed(2)} pp headroom over AlwaysUpdate.`;
  $('oracle-progress').value=o.captured_over_always;
  $('oracle-numbers').innerHTML=[['AlwaysUpdate',o.always_gain],['HybridCertified',o.hybrid_gain],['Hindsight oracle',o.gain]].map(([label,value])=>`<div><span>${label}</span><strong>${sign(value)} <small>pp</small></strong></div>`).join('');
  $('oracle-reading').textContent=`Relative to NoUpdate, Hybrid captures ${(o.captured_over_no_update*100).toFixed(1)}% of the oracle gain. Completion saves ${o.saved_ratio.toFixed(2)}× as many virtual calls as Fresh-U.`;
}
function updateResults(){
  const s=D.studies[$('study').value];$('study-note').textContent=s.note;
  document.querySelectorAll('[data-study]').forEach(button=>button.setAttribute('aria-pressed',button.dataset.study===$('study').value));
  $('result-chart').innerHTML=resultChart(s);
  $('result-chart').setAttribute('aria-label',s.title+', deployment gains grouped by guarantee. Exact values and recipe counts appear in the following table.');
  $('policy-table').innerHTML=tiers.map(([tier,label])=>`<tr class="table-tier"><th colspan="7" scope="rowgroup">${label}</th></tr>`+s.policies.filter(p=>p.tier===tier).map(p=>{
    const dagger=p.key==='HybridCertified'&&s.kind==='inflection'&&p.g2.accepted>0;
    const badge=p.valid===null?'—':`<span class="valid-badge ${p.valid?'valid':'invalid'}" aria-label="${p.valid?'Certified under stated assumptions':'No finite-sample 5% guarantee'}">${p.valid?'✓':'✗'}</span>`;
    const saved=p.saved===null?'—':p.key==='HybridCertified'?`<strong>${p.saved.toFixed(1)}</strong>`:p.saved.toFixed(1);
    return `<tr data-policy="${p.key}"${p.key==='HybridCertified'?' class="emphasis"':''}><th scope="row">${p.label}</th><td>${badge}</td><td>${p.accuracy.toFixed(2)}%</td><td>${sign(p.gain)}</td><td>${p.g1.accepted}/${p.g1.denominator}</td><td>${p.g2.accepted}/${p.g2.denominator}${dagger?'<sup>†</sup>':''}</td><td>${saved}</td></tr>`;
  }).join('')).join('');
  $('g2-note').innerHTML=`${s.kind==='inflection'?'† The single accepted G2b cohort (Qwen c030) has <strong>positive</strong> independent test gain (+1.86 pp). ':''}Primary pooled diagnostics: among observed nonpositive-gain updates, Hybrid accepts <strong>0/29</strong> in inflection and <strong>0/24</strong> in Banking77; Naive-Mean accepts <strong>3/29</strong> in inflection. These post-hoc counts are not population Type-I guarantees.`;
  updateOracle(s);updateContrast();
}
function updateContrast(){
  const s=D.studies[$('study').value],key=$('comparator').value,c=s.contrasts[key];
  document.querySelectorAll('[data-comparator]').forEach(button=>button.setAttribute('aria-pressed',button.dataset.comparator===key));
  $('contrast-gain').textContent=sign(c.gain)+' pp';$('contrast-ci').textContent=`[${sign(c.ci[0])}, ${sign(c.ci[1])}]`;
  $('contrast-p').textContent=fmtP(c.p_one)+' / '+fmtP(c.p_two);
  let reading=c.p_one<.05?(c.p_two<.05?'The positive contrast passes both prespecified Holm-adjusted tests.':'The positive contrast passes the one-sided Holm gate, but not the two-sided gate.'):'This contrast does not pass the prespecified superiority gate; this does not establish equivalence.';
  if(c.gain===0&&c.ci[0]===0&&c.ci[1]===0)reading='The policies make identical decisions in this subgroup; this is not a population equivalence result.';
  $('contrast-reading').textContent=reading;
}
$('study').addEventListener('change',updateResults);$('comparator').addEventListener('change',updateContrast);updateResults();
const historical=D.evidence.historical;
$('historical-gain').textContent=sign(historical.gain)+' pp';
$('historical-reading').innerHTML=`Across <b>${historical.n} historical inflection cohorts</b>, Hybrid accepts <b>${historical.hybrid_accepted}/${historical.n} (${(100*historical.hybrid_accepted/historical.n).toFixed(1)}%)</b> updates versus Fresh-U’s <b>${historical.fresh_accepted}/${historical.n} (${(100*historical.fresh_accepted/historical.n).toFixed(1)}%)</b>, improving accuracy by <b>${sign(historical.gain)} pp</b> (ordinary cohort 95% interval [${historical.ci.map(x=>x.toFixed(2)).join(', ')}] pp).`;
const bound=(policy,n)=>D.evidence.null_bounds.find(row=>row.policy===policy&&row.n===n).upper.toFixed(2)+'%';
$('null-table').innerHTML=`<tr><th scope="row">Exact McNemar</th><td>${bound('HybridCertified',256)} / ${bound('HybridCertified',295)}</td><td>0%</td></tr><tr><th scope="row">Naive-Z</th><td>${bound('NaiveReuse_Z05',256)} / ${bound('NaiveReuse_Z05',295)}</td><td>12.50%</td></tr><tr><th scope="row">Naive-Mean</th><td>${D.evidence.naive_mean_null_grid_range.map(x=>x.toFixed(1)+'%').join('–')}<small class="cell-note">range across grid</small></td><td>50.00%</td></tr>`;
$('savings-table').innerHTML=D.evidence.bank_savings.map(r=>`<tr><th scope="row">${r.label}<small class="cell-note">${r.n} cohorts</small></th><td><strong>${r.hybrid.toFixed(1)}</strong></td><td>${r.fresh.toFixed(1)}</td><td><strong>${r.skipped_percent.toFixed(1)}%</strong></td><td>${r.ratio.toFixed(2)}×</td></tr>`).join('');

const canvas=$('phase-canvas'),ctx=canvas.getContext('2d');
const plot={left:74,top:30,right:1020,bottom:704};
const maxGap=Math.max(...Object.values(D.phase.maps).flat(2).map(Math.abs));
function heatColor(v){const a=[248,248,245],b=v>=0?[0,114,136]:[172,69,46],f=Math.min(1,Math.abs(v)/maxGap);return `rgb(${a.map((x,i)=>Math.round(x+(b[i]-x)*f)).join(',')})`;}
function updatePhase(){
  const budget=$('phase-budget').value,g=+$('phase-gain').value,d=+$('phase-drag').value,map=D.phase.maps[budget],value=map[d][g],gain=D.phase.gain[g],drag=D.phase.drag[d];
  $('phase-gain-value').textContent=gain.toFixed(1)+' pp';$('phase-drag-value').textContent=drag.toFixed(2)+' pp';
  $('phase-difference').textContent=sign(value,1)+' pp';$('phase-difference').style.color=value>=0?'#007288':'#ae513b';
  $('phase-verdict').textContent=Math.abs(value)<.05?'Near the power boundary.':value>0?'Hybrid has higher surrogate power.':'Fresh has higher surrogate power.';
  $('phase-utility').textContent=`Implied utility difference: ${sign(gain*value/100,3)} pp at this true gain.`;
  ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#ffffff';ctx.fillRect(0,0,canvas.width,canvas.height);
  const fontSize=14*canvas.width/canvas.clientWidth;
  plot.left=Math.max(74,fontSize*3);plot.bottom=canvas.height-Math.max(96,fontSize*3.2);
  const w=plot.right-plot.left,h=plot.bottom-plot.top,nx=D.phase.gain.length,ny=D.phase.drag.length;
  for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){ctx.fillStyle=heatColor(map[y][x]);ctx.fillRect(plot.left+x*w/nx,plot.top+(ny-1-y)*h/ny,w/nx+1,h/ny+1);}
  const px=gain=>plot.left+gain/15*w,py=drag=>plot.bottom-drag/4*h;
  // Trace sign changes along columns; this is the zero contour of the supplied grid.
  ctx.strokeStyle='#30403f';ctx.lineWidth=2.4;ctx.beginPath();let started=false;
  for(let x=0;x<nx;x++){
    let crossing=null;for(let y=1;y<ny;y++)if(map[y-1][x]>=0&&map[y][x]<0){crossing=D.phase.drag[y-1]+.05*map[y-1][x]/(map[y-1][x]-map[y][x]);break;}
    if(crossing===null){started=false;continue;}if(started)ctx.lineTo(px(D.phase.gain[x]),py(crossing));else{ctx.moveTo(px(D.phase.gain[x]),py(crossing));started=true;}
  }ctx.stroke();
  ctx.font=`${fontSize}px "DM Sans", sans-serif`;ctx.fillStyle='#52656a';ctx.textAlign='center';
  for(let x=0;x<=15;x+=3)ctx.fillText(x,px(x),plot.bottom+fontSize*1.4);
  ctx.textAlign='right';for(let y=0;y<=4;y++)ctx.fillText(y,plot.left-fontSize*.6,py(y)+fontSize*.33);
  ctx.textAlign='center';ctx.fillText('True gain Δ (pp)',(plot.left+plot.right)/2,plot.bottom+fontSize*2.8);
  ctx.save();ctx.translate(fontSize*.95,(plot.top+plot.bottom)/2);ctx.rotate(-Math.PI/2);ctx.fillText('Selection drag δₛ (pp)',0,0);ctx.restore();
  ctx.strokeStyle='#203035';ctx.lineWidth=1;ctx.strokeRect(plot.left,plot.top,w,h);
  const sx=px(gain),sy=py(drag);ctx.beginPath();ctx.strokeStyle='#203035';ctx.lineWidth=2;ctx.setLineDash([5,6]);ctx.moveTo(sx,plot.top);ctx.lineTo(sx,plot.bottom);ctx.moveTo(plot.left,sy);ctx.lineTo(plot.right,sy);ctx.stroke();ctx.setLineDash([]);
  ctx.beginPath();ctx.arc(sx,sy,10,0,2*Math.PI);ctx.fillStyle='#fff';ctx.fill();ctx.lineWidth=4;ctx.strokeStyle='#203035';ctx.stroke();
}
['phase-gain','phase-drag'].forEach(id=>$(id).addEventListener('input',updatePhase));$('phase-budget').addEventListener('change',updatePhase);
canvas.addEventListener('click',e=>{const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*canvas.width,y=(e.clientY-r.top)/r.height*canvas.height;
  $('phase-gain').value=Math.max(0,Math.min(150,Math.round((x-plot.left)/(plot.right-plot.left)*150)));
  $('phase-drag').value=Math.max(0,Math.min(80,Math.round((plot.bottom-y)/(plot.bottom-plot.top)*80)));updatePhase();});updatePhase();
document.fonts.ready.then(updatePhase);

const groups=[...new Set(D.figures.map(f=>f.group))];let currentFigure=D.figures[0];
$('figure-groups').innerHTML=groups.map((g,i)=>`<button data-group="${escapeHTML(g)}" aria-pressed="${i===0}">${escapeHTML(g)}</button>`).join('');
function showFigure(id){
  currentFigure=D.figures.find(f=>f.id===id);const f=currentFigure;
  $('figure-image').src=`assets/figures/${f.id}.png`;$('figure-image').alt=f.title+'. '+f.caption;
  $('figure-title').textContent=(f.paper_figure?'Figure '+f.paper_figure+' · ':'')+f.title;$('figure-caption').textContent=f.caption;$('figure-pdf').href=`assets/figures/${f.id}.pdf`;
}
function selectGroup(group){
  document.querySelectorAll('[data-group]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.group===group));
  const figs=D.figures.filter(f=>f.group===group);$('figure-select').innerHTML=figs.map(f=>`<option value="${f.id}">${escapeHTML(f.title)}</option>`).join('');showFigure(figs[0].id);
}
document.querySelectorAll('[data-group]').forEach(b=>b.addEventListener('click',()=>selectGroup(b.dataset.group)));$('figure-select').addEventListener('change',()=>showFigure($('figure-select').value));selectGroup(groups[0]);
function enlargeFigure(){const f=currentFigure;$('dialog-title').textContent=f.title;$('dialog-image').src=`assets/figures/${f.id}.png`;$('dialog-image').alt=f.title;$('dialog-caption').textContent=f.caption;$('figure-dialog').showModal();}
$('figure-zoom').addEventListener('click',enlargeFigure);$('figure-enlarge').addEventListener('click',enlargeFigure);$('dialog-close').addEventListener('click',()=>$('figure-dialog').close());
$('figure-dialog').addEventListener('click',e=>{if(e.target===$('figure-dialog')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();}});
$('copy-bib').addEventListener('click',async()=>{
  try{await navigator.clipboard.writeText($('bibtex').textContent);$('copy-status').textContent='BibTeX copied.';}
  catch{const range=document.createRange();range.selectNodeContents($('bibtex'));const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);$('copy-status').textContent='Citation selected. Press Ctrl+C or Command+C to copy.';}
});
document.querySelectorAll('.small-nav a').forEach(a=>a.addEventListener('click',()=>document.querySelector('.small-nav').open=false));
const observer=new IntersectionObserver(entries=>{for(const e of entries)if(e.isIntersecting){document.querySelectorAll('.wide-nav a').forEach(a=>{if(a.hash==='#'+e.target.id)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');});}},{rootMargin:'-10% 0px -70% 0px'});
document.querySelectorAll('section[id]').forEach(s=>observer.observe(s));
window.addEventListener('resize',()=>{updateResults();updatePhase();});
