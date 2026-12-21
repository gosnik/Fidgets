// Device world construction, clock/command acceptance, collisions and CPU trajectories.
const assert=require('node:assert/strict');
module.exports=async function checkWorlds(page){
 const reports=[];
 const fixtureTimeout=Number(process.env.FIDGETS_WORLD_TIMEOUT_MS||180000);
 assert(Number.isInteger(fixtureTimeout)&&fixtureTimeout>=1000&&fixtureTimeout<=1800000,'Valid world fixture timeout');
 const first=Number(process.env.FIDGETS_WORLD_FIRST_CASE||0);
 assert(Number.isInteger(first)&&first>=0&&first<148,'Valid first world case');
 const firstOp=Number(process.env.FIDGETS_WORLD_FIRST_OPERATION||0);
 assert(Number.isInteger(firstOp)&&firstOp>=0&&firstOp<3,'Valid first world operation');
 const last=Number(process.env.FIDGETS_WORLD_LAST_CASE??147);
 assert(Number.isInteger(last)&&last>=first&&last<148,'Valid last world case');
 for(let c=first;c<=last;c++)for(let op=c===first?firstOp:0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_world_run(c,op),{c,op});
  await page.waitForFunction(()=>window.computeWorldResult,null,{timeout:fixtureTimeout});
  const report=await page.evaluate(async()=>{
   const {testCase:c,operation:op,capacity:cap,steps,accepted,error,reference,commandPackets,pointerPackets,queued,queueError,stability,commandUniformBytes,commandUniformAlignedBytes}=window.computeWorldResult;
   const audit=window.__computeAudit,expected=window.computeWorldExpected;
   let trayMetrics,pileMetrics,sieveMotion,basketMetrics,elasticSieveMetrics;
   const clock=await audit.read('physics-state-world-clock'),meta=await audit.read('physics-state-world-metadata');
   const floats=a=>new Float32Array(new Uint32Array(a).buffer);
   const pose=await audit.read('physics-state-world-poses'),velocity=await audit.read('physics-state-world-velocities');
   if(window.computeWorldMaterialExpected.length){const actual=floats(await audit.read('physics-state-world-mpm-points')),expectedMaterial=floats(window.computeWorldMaterialExpected);
    for(let i=0;i<actual.length;i++)if(!(Number.isFinite(actual[i])&&(!reference||Math.abs(actual[i]-expectedMaterial[i])<.003+.002*Math.abs(expectedMaterial[i]))))throw Error('material trajectory '+i);}
   const p=floats(pose),v=floats(velocity),ep=floats(expected.pose),ev=floats(expected.velocity);
   const check=(ok,why)=>{if(!ok)throw Error(`world c=${c} op=${op}: ${why}`);};
   if(c===147){const material=floats(await audit.read('physics-state-world-mpm-points'));if(op===2)check(material[0]>.12307983023881912,'half-cell material follows pointer');}
   if(c===142 || c===145 || c===147 || (c>=53&&c<70)||(c>=83&&c<91)||c===113||c===120){const selection=await audit.read('physics-state-pointer-selection');
    check(selection[0]===expected.pointer[0]&&selection[1]===expected.pointer[1]&&selection[3]===expected.pointer[3],`resident pointer selection ${Array.from(selection.slice(0,4))} vs ${expected.pointer}`);}
   if(c>=43&&c<=50&&op===0&&!error){
    const r=await audit.read('physics-state-surface-reduce-diagnostics');
    check(r[2]===0&&r[0]>=r[1]&&r[1]>0,'valid reduced surface contacts');
    if([43,44,45,50].includes(c))check(r[0]>=2&&r[1]===1,'one contact on shared feature');
    if([46,48].includes(c))check(r[0]===2&&r[1]===2,'distinct meshes/points retain both contacts');
    check(v[2]>-.19,'nonzero rigid surface reaction');
   }
   check(clock[0]===accepted&&clock[1]===0&&clock[2]===error&&clock[3]===(error?0:1),`clock ${Array.from(clock)}`);
   check(meta[0]===cap&&meta[1]===(error?0:cap)&&meta[2]===error,'world acceptance gate');
   for(let i=0;i<cap;i++){
    const at=4*i,q=4*(cap+i);let norm=0,dot=0;
    for(let k=0;k<4;k++){norm+=p[q+k]**2;dot+=p[q+k]*ep[q+k];}
    check(Math.abs(norm-1)<2e-5,'unit quaternion');
    for(let k=0;k<3;k++)check(Number.isFinite(p[at+k]),'finite position');
    if(!reference)continue;
    for(let k=0;k<3;k++)check(Math.abs(p[at+k]-ep[at+k])<5e-4+2e-6*Math.abs(ep[at+k]),`CPU position ${i}/${k}: ${p[at+k]} vs ${ep[at+k]}`);
    for(let k=0;k<4;k++)check(Math.abs(p[q+k]-(dot<0?-ep[q+k]:ep[q+k]))<5e-4,'CPU orientation');
    for(let field=0;field<3;field++)for(let k=0;k<3;k++){const index=4*(field*cap+i)+k;
     check(Number.isFinite(v[index])&&Math.abs(v[index]-ev[index])<.002+.001*Math.abs(ev[index]),`CPU velocity ${i}/${field}/${k}: ${v[index]} vs ${ev[index]}`);
    }
   }
   if(c===91||c===92){
    const np=floats(await audit.read('physics-state-world-nodes'));
    if(c===91){
     (window.mixedLoadedHeights ||= [])[op]=[p[2],np[10]];
     check(floats(await audit.read('physics-state-world-grain-motion'))[2]>0,'elastic surface pushes grain upward');
    }else if(window.mixedLoadedHeights?.[op]){
     check(p[2]>window.mixedLoadedHeights[op][0]+1e-7&&np[10]>window.mixedLoadedHeights[op][1]+1e-7,'grain load reaches elastic node and rigid support');
    }
   }
   if(c>=127&&c<=129){const m=await audit.read('physics-state-world-elastic-sieve-metrics'),v=floats(m);
    check(m[0]===steps&&m[1]===0&&m[5]===Math.min(steps,2000),'elastic sieve interval envelope');
    elasticSieveMetrics={samples:m[0],errors:m[1],mean:v[2]/m[5],upward:v[3],maxEdge:v[8]};
    if(c===127){window.elasticSieveEmpty??=[];window.elasticSieveEmpty[op]=elasticSieveMetrics.mean;}
    if(op>0&&c===128)check(floats(await audit.read('physics-state-world-grain-spheres'))[2]<.2,'small grain passes elastic sieve');
    if(op>0&&c===129){check(Number.isFinite(window.elasticSieveEmpty?.[op]),'empty elastic sieve control required');
     elasticSieveMetrics.sag=window.elasticSieveEmpty[op]-elasticSieveMetrics.mean;
     check(elasticSieveMetrics.sag>.002&&v[3]>.01,'elastic sieve load and upward reaction');}}
   if(c===125||c===126){const m=await audit.read('physics-state-world-basket-metrics'),v=floats(m),windowSize=op===2?8000:Math.min(steps,1000);
    const mean=[v[1]/m[0],v[2]/m[0],v[3]/m[0]];
    check(m[0]===windowSize&&m[5]===steps&&m[7]===0,'basket retention and window samples');
    basketMetrics={samples:m[5],window:m[0],mean,upward:v[8]};
    if(c===125){window.basketLoadedMeans??=[];window.basketLoadedMeans[op]=mean;
     if(op===2)check(v[8]>.01,'basket pushes grains upward');}
    else if(op===2){check(window.basketLoadedMeans?.[op]?.length===3,'loaded basket control required');
     basketMetrics.sag=mean.map((x,i)=>x-window.basketLoadedMeans[op][i]);
     check(basketMetrics.sag.every(x=>x>.005),'grain weight reaches mesh and both supports');}}
   if(c===123){const m=await audit.read('physics-state-world-pile-metrics'),v=floats(m);
    pileMetrics={samples:m[0],errors:m[1],peakSpeed:v[2],peakOverlap:v[3],settleSpeed:v[4],contacts:m[5],top:v[6],trajectoryDelta:0};
    check(m[0]===steps&&m[1]===0,'pile interval envelope');
    if(steps>=6000)check(v[4]<.15&&v[6]>.25&&v[6]<.7&&m[5]>=13,'pile settling window and stacked contacts');}
   if(c===121||c===124){const m=await audit.read('physics-state-world-sieve-metrics'),z=floats(m);
    check(m[2]===0&&m[3]===steps&&z[0]<.52&&z[1]>.52,'sieve passage/retention throughout run');
    if(steps>=3000){const g=floats(await audit.read('physics-state-world-grain-spheres')),v=floats(await audit.read('physics-state-world-grain-motion'));
     check(g[2]<.2,'passed grain reached catch floor');for(const i of [0,8])check(Math.hypot(...v.slice(i,i+3))<.15,'sieve grains settled');}}
   if(c===124){const travel=steps*.0005*.02;
    for(let i=0;i<18;i++){const x=i<9?(i-4)*.2:0,y=i<9?0:(i-13)*.2;
     check(Math.hypot(p[4*i]-x-travel,p[4*i+1]-y,p[4*i+2]-.5)<.0005,'sieve bars translate together');}
    const g=floats(await audit.read('physics-state-world-grain-spheres'));
    if(steps>=3000)check(g[4]>.5+.25*travel,'moving sieve entrains retained grain');
    sieveMotion={travel,retainedGrainX:g[4]};}
   if(c>=116&&c<=120){const s=await audit.read('physics-state-retry-state');
    check(s[2]===(error?2:1),'world retry terminal status');
    if(c===116||c>=119)check(s[0]>0&&s[3]>1,'world exercised smaller-step recovery');
    if(c===118)check(s[3]===1,'fatal capacity error did not retry');}
   if(c===114||c===115){const s=await audit.read('physics-state-retry-state'),m=await audit.read('physics-state-retry-test-metrics');
    const e=[1,524288,8388609][op];
    const a=c===115?[0,0,2,1,0,e,e,0]:op===0?[0,1,1,1,0,0,0,0]:op===1?[2,4,1,7,2,8388608,0,0]:[2,0,2,3,2,8388608,8388608,0];
    const b=c===115||op===0?[1,1,1,0]:op===1?[7,3,3,0]:[3,3,1,0];
    check(s.every((x,i)=>x===a[i]),'retry progress/terminal state');check(m.every((x,i)=>x===b[i]),'retry dt and first/last flags');}
   if((c>=109&&c<=113)||c===145){for(let i=0;i<window.computeCheckpointCount;i++){
    const a=await audit.read('physics-state-world-checkpoint-before-'+i),b=await audit.read('physics-state-world-checkpoint-after-'+i);
    check(a.length===b.length&&a.every((x,j)=>x===b[j]),'world checkpoint exact restoration '+i);}}
   if(c===108){const data=await audit.read('physics-state-checkpoint-test-target');
    for(let i=0;i<data.length/4;i++){const e=op===1?[~i,i,~(i*17),i]:[i,~i,i*17,0x7fc00000+i];
     for(let k=0;k<4;k++)check(data[4*i+k]===(e[k]>>>0),'checkpoint exact bits or inactive restore');}
    check((await audit.read('physics-state-checkpoint-test-meta'))[2]===0,'checkpoint latches restored predicate');}
   if(stability){const m=await audit.read('physics-state-world-tray-stability');trayMetrics={samples:m[0],errors:m[1],maxSpeed:floats(m)[2],maxEdgeRatio:floats(m)[3]};
    check(m[0]===steps&&m[1]===0,'every tray interval stays within stability envelope');}
   if(c===5||(c>=98&&c<=104)){const f=await audit.read('physics-state-world-first-fault'),stage=c===5?9:error?(c===98?1:8):0;
    check(f[0]===stage&&f[1]===(error?accepted:0)&&f[2]===0&&f[3]===error,'first fault stage and accepted clock');}
   if(c===105){const s=await audit.read('physics-state-retry-state');check(s[2]===1&&s[6]===0,'accepted push run has no terminal retry error');}
   if(c===95||c===104){
    check((await audit.read('physics-state-world-grain-before-19'))[0]>0,'mixed rollback has accepted grain/surface contacts');
    const h=await audit.read('physics-state-world-grain-before-17');
    check(h.some((v,i)=>i%8>=4&&i%8<7&&(v&0x7fffffff)!==0),'mixed rollback preserves nonzero friction');
   }
   if(window.computeWorldGrainExpected[0].length) {
    const ge=window.computeWorldGrainExpected,count=ge[0].length/4;
    const gm=await audit.read('physics-state-world-grain-meta');
    check(gm[0]===count&&gm[1]===(error?0:count)&&gm[2]===error,'world grain shared gate');
    const indices=[3,5,6,4];
    for(let k=0;k<4;k++) {
     const actual=await audit.read('physics-state-world-grain-after-'+indices[k]),oracle=ge[k],a=floats(actual),e=floats(oracle);
     check(actual.length===oracle.length,'world grain layout');
     for(let i=0;i<actual.length;i+=4) {
      if(k!==2)check(actual[i+3]===oracle[i+3],'world grain radius/mass/inertia');
      for(let j=0;j<(k===2?4:3);j++){if(!reference||stability||((c===123||c>=127&&c<=129)&&!reference)){check(Number.isFinite(a[i+j]),"finite stable grain state");if(pileMetrics)pileMetrics.trajectoryDelta=Math.max(pileMetrics.trajectoryDelta,Math.abs(a[i+j]-e[i+j]));continue;}const tol=(k===1?.002:3e-4)+.001*Math.abs(e[i+j]);check(Number.isFinite(a[i+j])&&Math.abs(a[i+j]-e[i+j])<=tol,`world grain ${k}/${i/4}/${j}: ${a[i+j]} vs ${e[i+j]} tolerance ${tol}`);}
     }
    }
    if(error){for(let i=0;i<(c>=91?20:16);i++) {
     if(i===16)continue;
     const a=await audit.read('physics-state-world-grain-after-'+i),b=await audit.read('physics-state-world-grain-before-'+i);
     check(a.length===b.length,'world grain snapshot size');for(let k=0;k<a.length;k++)check(a[k]===b[k],`world grain rollback ${i}/${k}`);
    }
     const old=await audit.read('physics-state-world-grain-before-16');check(clock[0]===old[0]&&clock[1]===old[1],'world grain clock rollback');
     if(c>=83&&c<91){const a=await audit.read('physics-state-pointer-selection'),b=await audit.read('physics-state-world-pointer-frozen');check(a.length===b.length&&a.every((v,i)=>v===b[i]),'grain pointer and target rollback');}
    }
    if([75,76,81].includes(c))check((await audit.read('physics-state-contact-cache-history-meta'))[0]>0,'grain-loaded rigid contact cache');
    if(c===81)check((await audit.read('physics-state-world-grain-before-12'))[0]>0&&(await audit.read('physics-state-world-grain-before-15'))[0]>0,'populated grain/internal and grain/boundary histories before rejection');
   }
   if(expected.nodes.length){
    const nodes=expected.nodes.length/4;
    const np=await audit.read('physics-state-world-nodes'),nv=await audit.read('physics-state-world-node-velocities'),previous=await audit.read('physics-state-world-previous-nodes');
    const em=await audit.read('physics-state-world-elastic-meta');
    check(em[0]===nodes&&em[1]===(error?0:nodes)&&em[2]===error,'common elastic gate');
    const compare=(actual,oracle,velocity)=>{const a=floats(actual),b=floats(oracle);
     for(let i=0;i<actual.length;i+=4){check(actual[i+3]===oracle[i+3],'elastic inverse mass/metadata');
      for(let k=0;k<3;k++){const tolerance=velocity?.003+.002*Math.abs(b[i+k]):.0005+2e-6*Math.abs(b[i+k]);
       if(!reference){check(Number.isFinite(a[i+k]),'finite node state');
        if(!velocity&&np[i+3]===0)check(Math.abs(a[i+k]-b[i+k])<1e-6,'fixed node anchored');continue;}
       check(Number.isFinite(a[i+k])&&Math.abs(a[i+k]-b[i+k])<tolerance,`CPU elastic ${velocity?'velocity':'position'} ${i/4}/${k}: ${a[i+k]} vs ${b[i+k]}`);}
     }
    };
    compare(np,expected.nodes,false);compare(nv,expected.nodeVelocity,true);compare(previous,expected.previousNodes,false);
    if(c===51||c===52){
     const n=floats(np);check(n[18]>.8&&n[18]<1.6,'tray remains suspended');
     for(let i=1;i<=(c===51?4:2);i++){
      check(p[4*i+2]>1&&p[4*i+2]<3&&Math.abs(p[4*i])<1.3&&Math.abs(p[4*i+1])<1.1,'supports/loads stay above catch tray');
      check(Math.abs(v[4*i])+Math.abs(v[4*i+1])+Math.abs(v[4*i+2])<20,'bounded tray velocities');
     }
     if(steps>=120){check(n[18]<1.49,'balls compress elastic bowl');
      if(c===51)check((await audit.read('physics-state-surface-owner-metadata'))[1]>0,'live tray surface contacts');}
    }
    if(op===2&&(c===51||c===52)){
     const n=floats(np),heights=[n[18],p[6],p[10]];
     if(c===51)window.trayLoadedHeights=heights;
     else if(window.trayLoadedHeights)for(let i=0;i<3;i++)
      check(window.trayLoadedHeights[i]<heights[i]-.005,'ball load reaches elastic mesh and both rigid supports');
    }
    if(error){
     const oldPose=await audit.read('physics-state-world-previous'),frozen=await audit.read('physics-state-world-elastic-frozen');
     let at=0;for(const array of [pose,oldPose,velocity,np,previous,nv])for(const word of array)check(word===frozen[at++],`exact shared world rollback word ${at-1}`);
     check(clock[0]===frozen[at]&&clock[1]===frozen[at+1],'exact accepted clock');
     const j=await audit.read('physics-state-joints-history'),contacts=await audit.read('physics-state-contact-cache-history'),
      cm=await audit.read('physics-state-contact-cache-history-meta'),e=await audit.read('physics-state-elastic-history'),
      a=await audit.read('physics-state-attachment-history'),h=await audit.read('physics-state-world-elastic-history-frozen');
     at=0;for(const array of [j,contacts,cm,e,a])for(const word of array)check(word===h[at++],`exact shared history rollback word ${at-1}`);
     if(c===142 || c===145 || c===147 ||(c>=53&&c<70)||(c>=83&&c<91)||c===113||c===120){
      const selection=await audit.read('physics-state-pointer-selection'),saved=await audit.read('physics-state-world-pointer-frozen');
      check(selection.length===saved.length,'pointer checkpoint size');
      for(let i=0;i<selection.length;i++)check(selection[i]===saved[i],`exact pointer rollback ${i}`);
     }
     if(c>=34&&c<=52){
      const surface=await audit.read('physics-state-surface-history'),saved=await audit.read('physics-state-world-surface-history-frozen');
      check(surface.length===saved.length,'surface history snapshot size');
      for(let i=0;i<surface.length;i++)check(surface[i]===saved[i],`exact surface history rollback word ${i}`);
     }
    }
   }
   const live=await audit.read('physics-state-world-live-commands');
   check(live[0]===queued&&live[2]===queueError,'live command queue acceptance');
   check(expected.retained.length===queued*12,'retained command oracle count');
   for(let i=0;i<expected.retained.length;i++)
    check(live[4+i]===expected.retained[i],`retained command payload/order at word ${i}`);
   const history=await audit.read('physics-state-contact-cache-history-meta');
   if([4,5,6,7].includes(c))check(history[0]===0,'rejected/excluded contact history empty');
   if(c>=27&&c<=32&&c!==31)check(history[0]>0,'coupled world generated persistent contacts');
   if(c===33){
    const xyz=(a,i)=>Array.from(a.slice(4*i,4*i+3)),sub=(a,b)=>a.map((x,i)=>x-b[i]),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
    const point=(i,r)=>{if(i<0)return r;const q=Array.from(p.slice(4*(cap+i),4*(cap+i)+4)),t=cross(q,r).map(x=>2*x),u=cross(q,t);return r.map((x,k)=>p[4*i+k]+x+q[3]*t[k]+u[k]);};
    const gap=(a,b)=>Math.hypot(...sub(a,b));
    check(gap(point(-1,[-1.9,0,3]),point(5,[0,0,.825]))<.01,'pivot joint remains connected');
    check(gap(point(5,[0,0,-.825]),point(4,[0,0,.25]))<.01,'bob joint remains connected');
    const nodes=floats(await audit.read('physics-state-world-nodes'));
    const attachments=[[3,1,-.85,-.55,.09],[7,1,-.85,.55,.09],[11,1,.85,-.55,.09],[15,1,.85,.55,.09],[16,4,0,0,0],[18,1,-.95,0,0]];
    for(const [node,body,...local] of attachments)check(gap(xyz(nodes,node),point(body,local))<.01,'attachment remains connected');
    for(let i=0;i<cap;i++)for(let field=0;field<2;field++)check(Math.hypot(...xyz(v,field*cap+i))<30,'no runaway velocity');
    check(p[6]>.6&&p[6]<2.8,'platform supported inside frame');
    if(steps>=120)check(p[6]<1.295&&history[0]>0,'loads compress elastic supports');
    for(const i of [2,3,4])check(p[4*i+2]>.1,'weights above tray');
   }
   if(c===8)check(history[0]===1&&p[6]>.47&&p[6]<.52,'sphere stays on floor');
   if(c===11||c===14||c===24){check(history[0]>0,'board contacts generated');if(steps>=120){let displacement=0;for(let i=4;i<10;i++)displacement=Math.max(displacement,Math.abs(p[4*i]-(.15+Math.floor((i-4)/3)*.7)));check(c!==14?displacement>.05:displacement<.005,c!==14?'pendulum contact transfers motion to tower':'unforced board has no horizontal tower motion');}for(let i=4;i<10;i++)check(p[4*i+2]>-.1,'board blocks above tray');}
   return {c,op,steps,accepted,commandPackets,pointerPackets,commandUniformBytes,commandUniformAlignedBytes,trayMetrics,pileMetrics,sieveMotion,basketMetrics,elasticSieveMetrics,...audit.results.at(-1)};
  });
  for(const field of ['allocations','uploads','maps','readbacks','waits'])assert.equal(report[field],0,JSON.stringify(report));
  // Payload bytes describe the selected 1/4/8/16/32 command class. WebGPU
  // writes the same data from a 256-byte-aligned uniform arena, which is the
  // measured queue traffic intercepted by this audit.
  assert(report.commandUniformBytes<=report.commandUniformAlignedBytes,'Command payload must fit aligned arena');
  assert.equal(report.uniformBytes+report.inputBufferBytes,report.commandUniformAlignedBytes+report.pointerPackets*256,'Exact aligned command/pointer uniform traffic: '+JSON.stringify(report));
  if(process.env.FIDGETS_WORLD_TRAFFIC_REPORT) console.log(JSON.stringify({
   testCase:c,operation:op,steps:report.steps,uniformQueueBytes:report.uniformBytes,
   inputQueueBytes:report.inputBufferBytes,rigidPackets:report.commandPackets,pointerPackets:report.pointerPackets
  }));
  assert(report.dispatches>0,'Device world must execute');reports.push(report);
  const query=new URL(page.url()).searchParams;
  if(c===12 && op===2 && !query.has('gpu-policy')) {
   const width=Number(query.get('iterations-per-dispatch') || 1);
   const observed=[report.contactTileSolves,report.contactTileSolves2,report.contactTileSolves4];
   assert(observed[[1,2,4].indexOf(width)]>0,'Large trajectory must dispatch the requested tile solver width '+width);
  }
  if(report.basketMetrics)console.log(JSON.stringify({basket:report.basketMetrics}));
  if(report.elasticSieveMetrics)console.log(JSON.stringify({elasticSieve:report.elasticSieveMetrics}));
  if(report.sieveMotion)console.log(JSON.stringify({sieveMotion:report.sieveMotion}));
  if(report.pileMetrics)console.log(JSON.stringify({pile:report.pileMetrics}));
  if(report.trayMetrics)console.log(JSON.stringify({trayStability:report.trayMetrics}));
  if(op===2)console.log(`GPU rigid world case ${c} passed`);
 }
 return reports;
};
