function makeEngine(D){
  const O=D.ontology, E=O.entities, TW=O.type_weights, CS=O.structure.component_station;
  const UP={};for(const[k,v]of Object.entries(O.structure.upstream))if(!k.startsWith('_'))UP[k]=v;
  const esc=s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
  const forms=[];
  for(const[t,keys]of Object.entries(E))for(const[k,surf]of Object.entries(keys))for(const s of surf)forms.push([s,t,k]);
  forms.sort((a,b)=>b[0].length-a[0].length);
  const pats=forms.map(([s,t,k])=>({t,k,re:new RegExp('(?<![\\p{L}\\p{N}_-])'+esc(s)+'(?![\\p{L}\\p{N}_])','giu')}));
  const key=(t,k)=>t+':'+k;
  const label=(t,k)=>t==='error_code'?k:E[t][k][0];
  function extract(text){
    const found=new Map(), masked={};
    for(const p of pats){const s=masked[p.t]??text;p.re.lastIndex=0;
      if(p.re.test(s)){found.set(key(p.t,p.k),{t:p.t,k:p.k});p.re.lastIndex=0;masked[p.t]=s.replace(p.re,' ');}}
    for(const m of text.matchAll(/\bE\d{4}\b/g))found.set(key('error_code',m[0]),{t:'error_code',k:m[0]});
    return found;
  }
  const docEnts={};
  for(const d of D.docs){const f=extract(d.text);
    for(const e of [...f.values()])if(e.t==='component'&&CS[e.k])f.set(key('station',CS[e.k]),{t:'station',k:CS[e.k]});
    docEnts[d.id]=f;d.causes=[...f.values()].filter(e=>e.t==='cause').map(e=>label(e.t,e.k)).sort();
    d.station=[...f.values()].filter(e=>e.t==='station').map(e=>e.k);}
  function expand(ents){const w=new Map();
    for(const[kk,e]of ents)w.set(kk,{...e,w:TW[e.t]??1});
    for(const e of [...ents.values()])if(e.t==='component'&&CS[e.k]){const kk=key('station',CS[e.k]);if(!w.has(kk))w.set(kk,{t:'station',k:CS[e.k],w:TW.station*.5,via:'component'});}
    for(const e of [...w.values()].filter(x=>x.t==='station')){const u=UP[e.k];if(u){const kk=key('station',u);if(!w.has(kk))w.set(kk,{t:'station',k:u,w:TW.station*.3,via:'upstream'});}}
    return w;}
  function gscore(q,id){if(!q.size)return 0;const d=docEnts[id];let tot=0,m=0;
    for(const[kk,e]of q){tot+=e.w;if(d.has(kk))m+=e.w;}if(!m)return 0;let s=m/tot;
    for(const t of ['component','error_code']){const qs=[...q.keys()].filter(k=>k.startsWith(t+':'));if(!qs.length)continue;
      const ds=[...d.keys()].filter(k=>k.startsWith(t+':'));if(ds.length&&!qs.some(k=>d.has(k)))s*=.6;}
    return s;}
  const tok=s=>(s.toLowerCase().match(/[\p{L}\p{N}_]+/gu)||[]);
  // BM25 Okapi (rank_bm25 defaults)
  const docs=D.docs, N=docs.length, toks=docs.map(d=>tok(d.text)), avgdl=toks.reduce((a,t)=>a+t.length,0)/N;
  const tfs=toks.map(t=>{const m=new Map();for(const w of t)m.set(w,(m.get(w)||0)+1);return m});
  const df=new Map();for(const m of tfs)for(const w of m.keys())df.set(w,(df.get(w)||0)+1);
  const idf=new Map();let isum=0;const neg=[];
  for(const[w,n]of df){const v=Math.log(N-n+.5)-Math.log(n+.5);idf.set(w,v);isum+=v;if(v<0)neg.push(w);}
  const eps=.25*isum/idf.size;for(const w of neg)idf.set(w,eps);
  function bm25(q){const qt=tok(q);return docs.map((d,i)=>{let s=0;const dl=toks[i].length;
    for(const w of qt){const f=tfs[i].get(w)||0;if(!f)continue;s+=(idf.get(w)||0)*f*2.5/(f+1.5*(.25+.75*dl/avgdl));}return s;});}
  // char_wb TF-IDF 3-5, sublinear, smooth idf, l2
  function grams(text){const out=new Map();for(const w0 of text.toLowerCase().split(/\s+/).filter(Boolean)){const w=' '+w0+' ';
    for(let n=3;n<=5;n++){let o=0;const add=g=>out.set(g,(out.get(g)||0)+1);add(w.slice(o,o+n));while(o+n<w.length){o++;add(w.slice(o,o+n));}}}return out;}
  const dg=docs.map(d=>grams(d.text)), gdf=new Map();for(const m of dg)for(const g of m.keys())gdf.set(g,(gdf.get(g)||0)+1);
  const gidf=g=>Math.log((1+N)/(1+(gdf.get(g)||0)))+1;
  const vec=m=>{const v=new Map();let nn=0;for(const[g,c]of m){if(!gdf.has(g))continue;const x=(1+Math.log(c))*gidf(g);v.set(g,x);nn+=x*x;}nn=Math.sqrt(nn)||1;for(const[g,x]of v)v.set(g,x/nn);return v;};
  const dv=dg.map(vec);
  function dense(q){const qv=vec(grams(q));return dv.map(v=>{let s=0;for(const[g,x]of qv){const y=v.get(g);if(y)s+=x*y;}return s;});}
  const rank=(sc,k)=>sc.map((s,i)=>[docs[i].id,s]).filter(x=>x[1]>0).sort((a,b)=>b[1]-a[1]).slice(0,k);
  const W={bm25:1,dense:1,graph:1.5}, BETA=.12, RK=60;
  function search(q,method='hybrid',k=6){
    const qe=expand(extract(q));
    const parts={bm25:rank(bm25(q),30),dense:rank((D.denseFn||dense)(q),30),graph:rank(docs.map(d=>gscore(qe,d.id)),30)};
    let hits;const contrib={};
    if(method!=='hybrid')hits=parts[method].slice(0,k).map(([id,s])=>({id,score:s}));
    else{const f=new Map();
      for(const[m,list]of Object.entries(parts))list.forEach(([id,s],r)=>{const c=W[m]/(RK+r+1)+(m==='graph'?BETA*s:0);
        f.set(id,(f.get(id)||0)+c);(contrib[id]??={bm25:0,dense:0,graph:0})[m]+=c;});
      hits=[...f].sort((a,b)=>b[1]-a[1]).slice(0,k).map(([id,score])=>({id,score}));}
    const byId=Object.fromEntries(docs.map(d=>[d.id,d]));
    return {qe,parts,hits:hits.map(h=>({...byId[h.id],score:h.score,contrib:contrib[h.id],
      matched:[...qe].filter(([kk])=>docEnts[h.id].has(kk)).map(([kk,e])=>label(e.t,e.k))}))};
  }
  function answer(hits){const inc=hits.filter(d=>d.type==='incident');if(!inc.length)return null;
    const g=new Map();for(const d of inc){const x=g.get(d.fix)||{score:0,ids:[],causes:new Set()};x.score+=d.score;x.ids.push(d.id);d.causes.forEach(c=>x.causes.add(c));g.set(d.fix,x);}
    const r=[...g].sort((a,b)=>b[1].score-a[1].score);const best=r[0][1];
    return {cause:[...best.causes].join(', ')||'see records',ids:best.ids,fix:r[0][0],
      others:r.slice(1,4).filter(x=>x[1].score>=.4*best.score).slice(0,2).map(([fix,x])=>({fix,cause:[...x.causes].join(', ')||'unknown',ids:x.ids})),
      manual:hits.find(d=>d.type==='manual')};}
  function evaluate(qs){const pat=Object.fromEntries(docs.filter(d=>d.type==='incident').map(d=>[d.id,d.pattern]));const res={},per=[];
    for(const m of ['bm25','dense','graph','hybrid']){let h1=0,h3=0,mrr=0,r5=0;
      for(const q of qs){const gp=[].concat(q.gold_pattern);const hits=search(q.query,m,30).hits.filter(d=>d.type==='incident').map(d=>d.id);
        const gold=Object.keys(pat).filter(i=>gp.includes(pat[i]));const ranks=hits.map((d,i)=>gold.includes(d)?i+1:0).filter(Boolean);const f=ranks[0];
        h1+=f===1;h3+=!!(f&&f<=3);mrr+=f?1/f:0;r5+=ranks.filter(r=>r<=5).length/Math.min(5,gold.length);per.push({m,qid:q.qid,rank:f||null});}
      const n=qs.length;res[m]={'Hit@1':h1/n,'Hit@3':h3/n,MRR:mrr/n,'Recall@5':r5/n};}
    return {res,per};}
  let nodes=0,edges=0;{const ent=new Set();for(const f of Object.values(docEnts))for(const k of f.keys()){ent.add(k);edges++;}
    Object.entries(CS).forEach(([c,s])=>{ent.add('component:'+c);ent.add('station:'+s);edges++;});Object.entries(UP).forEach(([a,b])=>{ent.add('station:'+a);ent.add('station:'+b);edges++;});nodes=ent.size+N;}
  // Knowledge graph 2.0: multi-hop diagnosis over tickets (symptom -> causes -> fixes), as in src/relations.py
  function diagnose(q,k=3){const qe=expand(extract(q));const ents=[...qe.values()];
    let sym=ents.filter(e=>e.t==='symptom').map(e=>e.k);const comp=new Set(ents.filter(e=>e.t==='component').map(e=>e.k));
    const st=new Set(ents.filter(e=>e.t==='station'&&!e.via).map(e=>e.k));
    const inc=docs.filter(d=>d.type==='incident');const has=(d,t,k)=>docEnts[d.id].has(t+':'+k);
    const near=d=>[...comp].some(c=>has(d,'component',c))||[...st].some(s=>has(d,'station',s));
    if(!sym.length){const pool=inc.filter(near);sym=[...new Set(pool.flatMap(d=>[...docEnts[d.id].values()].filter(e=>e.t==='symptom').map(e=>e.k)))];}
    const agg=new Map();
    for(const d of inc){if(!sym.some(s=>has(d,'symptom',s)))continue;const cs=[...docEnts[d.id].values()].filter(e=>e.t==='cause');
      for(const c of cs){const a=agg.get(c.k)||{score:0,tickets:[],fixes:new Map(),origin:new Set()};a.score+=(near(d)?2:1)/cs.length;a.tickets.push(d.id);
        a.fixes.set(d.fix,(a.fixes.get(d.fix)||0)+1);
        const ds=new Set([...docEnts[d.id].values()].filter(e=>e.t==='station').map(e=>e.k));
        for(const m of (d.fix||'').matchAll(/\bST\d0\b/g))if(ds.size>1)a.origin.add(m[0]);agg.set(c.k,a);}}
    return {symptoms:sym.map(s=>label('symptom',s)),causes:[...agg].sort((a,b)=>b[1].score-a[1].score).slice(0,k).map(([key,a])=>({key,label:label('cause',key),score:a.score,tickets:a.tickets,
      fix:[...a.fixes].sort((x,y)=>y[1]-x[1])[0][0],origin:[...a.origin]}))};}
  return {extract,expand,search,answer,diagnose,evaluate,label,docEnts,CS,UP,E,stats:{nodes,edges}};
}
if(typeof module!=='undefined')module.exports=makeEngine;
