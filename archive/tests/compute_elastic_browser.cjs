// Global colored XPBD, CPU equations and exact transactional rejection.
const assert=require('node:assert/strict');
module.exports=async function checkElastic(page){
 const reports=[];
 const first=Number(process.env.FIDGETS_ELASTIC_FIRST_CASE||0);
 assert(Number.isInteger(first)&&first>=0&&first<96,'Invalid elastic first case');
 for(let c=first;c<96;c++)for(let op=0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_elastic_run(c,op),{c,op});
  await page.waitForFunction(()=>window.computeElasticResult);
  const report=await page.evaluate(async()=>{
   const {capacity:n,accepted,error,count,testCase:c,operation:op}=window.computeElasticResult;
   const audit=window.__computeAudit,expected=window.computeElasticExpected;
   const p=await audit.read('physics-state-fixture-elastic-positions'),v=await audit.read('physics-state-fixture-elastic-velocities');
   const m=await audit.read('physics-state-fixture-elastic-meta'),h=await audit.read('physics-state-elastic-history');
   const frozen=await audit.read('physics-state-fixture-elastic-frozen');
   const f=a=>new Float32Array(new Uint32Array(a).buffer),pf=f(p),vf=f(v),ef=f(expected);
   const check=(ok,why)=>{if(!ok)throw Error(`elastic c=${c} op=${op}: ${why}`);};
   check(m[0]===count&&m[1]===(error?0:n)&&m[2]===error&&m[3]===0x10203040,`acceptance metadata ${Array.from(m)}`);
   if(c===87){
    const bounds=f(await audit.read('physics-state-fixture-elastic-stability')),settings=f(await audit.read('physics-state-fixture-elastic-settings'));
    const k=bounds[4*(n-1)],dt=settings[0],limit=settings[7];
    check(dt*Math.sqrt(k)<limit&&dt*Math.sqrt(2*k)>limit,'stiffness halves safe alone but unsafe together');
   }
   let maxPositionError=0,maxVelocityError=0;
   for(let i=0;i<n;i++){
    if(error)for(let k=0;k<4;k++){
     check(p[4*i+k]===frozen[4*i+k],`exact held position ${i}/${k}`);
     check(v[4*i+k]===frozen[4*(n+i)+k],`exact held velocity ${i}/${k}`);
    }
    if(!accepted)continue;
    check(p[4*i+3]===expected[4*i+3]&&v[4*i+3]===(0x12340000^i),'node metadata');
    for(let k=0;k<3;k++){
     const pi=4*i+k,vi=4*(n+i)+k;
     const pe=Math.abs(pf[pi]-ef[pi]),ve=Math.abs(vf[pi]-ef[vi]);
     maxPositionError=Math.max(maxPositionError,pe);maxVelocityError=Math.max(maxVelocityError,ve);
     check(Number.isFinite(pf[pi])&&pe<.0005+5e-6*Math.abs(ef[pi]),`CPU position ${i}/${k}: ${pf[pi]} vs ${ef[pi]}`);
     check(Number.isFinite(vf[pi])&&ve<.008+.01*Math.abs(ef[vi]),`CPU velocity ${i}/${k}: ${vf[pi]} vs ${ef[vi]}`);
     if(p[4*i+3]===0)check(p[pi]===expected[pi],'fixed support bit-exact');
    }
   }
   if(error)for(let i=0;i<h.length;i++)check(h[i]===frozen[8*n+i],'exact held multiplier history');
   const hf=f(h);for(let i=0;i<hf.length;i+=4)check(Number.isFinite(hf[i]),'finite multiplier history');
   const surface=f(window.computeElasticSurfaceExpected),offset=hf.length-surface.length;
   for(let i=0;i<surface.length;i++){
    check(Number.isFinite(hf[offset+i])&&Math.abs(hf[offset+i]-surface[i])<2e-6,'CPU surface multiplier');
    if(i%4===0)check(hf[offset+i]>=0,'unilateral surface normal');
    if(c===28||c===34||c===47||c===64)check(h[offset+i]===0,'separating/inactive surface force');
   }
   if(c===31||c===44){const tangent=Math.hypot(hf[offset+1],hf[offset+2],hf[offset+3]);
    check(tangent<=.00002001,'friction disk bound');if(op===0)check(tangent>.0000199,'sliding reaches disk boundary');}
   if(([19,21,39,56,59,60,62,93].includes(c))&&error)check(hf.some((v,i)=>i%4===0&&v!==0),'late rejection retains nonzero accepted history');
   if(c>=42&&c<68){
    const stats=audit.results.at(-1),steps=op===0?1:op===1?8:64;
    check(stats.dynamicSurfaceSnapshots===steps&&stats.incidenceBuilds===steps,'one dynamic schedule per interval, reused by proximal solves');
   }
   if(c===3)for(let k=0;k<3;k++)check(Math.abs(.5*vf[k]+2*vf[4+k])<3e-5,'internal edge momentum');
   return {c,op,capacity:n,maxPositionError,maxVelocityError,...audit.results.at(-1)};
  });
  for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[field],0,JSON.stringify(report));
  assert(report.dispatches>0,'Elastic solve must execute GPU work');reports.push(report);
  if(op===2)console.log(`GPU elastic case ${c} passed: ${JSON.stringify(report)}`);
 }
 return reports;
};
