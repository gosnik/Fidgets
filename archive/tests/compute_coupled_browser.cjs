// Two-way AVBD/XPBD attachments with an independent CPU world and shared rejection gate.
const assert=require('node:assert/strict');
module.exports=async function checkCoupled(page){
 const reports=[];
 const first=Number(process.env.FIDGETS_COUPLED_FIRST_CASE||0);
 const last=Number(process.env.FIDGETS_COUPLED_LAST_CASE??97);
 assert(Number.isInteger(first)&&first>=0&&first<98,'Invalid coupled first case');
 assert(Number.isInteger(last)&&last>=first&&last<98,'Invalid coupled last case');
 for(let c=first;c<=last;c++)for(let op=0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_coupled_run(c,op),{c,op});
  await page.waitForFunction(()=>window.computeCoupledResult);
  const report=await page.evaluate(async()=>{
   const {bodies:n,nodes:m,accepted,error,assemblyOnly,testCase:c,operation:op,steps}=window.computeCoupledResult;
   const audit=window.__computeAudit,expected=window.computeCoupledExpected;
   const read=name=>audit.read(`physics-state-fixture-coupled-${name}`);
   const p=await read('poses'),v=await read('velocities'),ep=await read('nodes'),ev=await read('node-velocities');
   const rm=await read('rigid-meta'),em=await read('elastic-meta'),frozen=await read('frozen');
   const eh=await audit.read('physics-state-elastic-history'),ah=await audit.read('physics-state-attachment-history');
   const residual=await audit.read('physics-state-attachment-diagnostics');
   const jh=await audit.read('physics-state-joints-history'),cc=await read('cache'),cf=await read('constraint-frozen');
   const contactCount=(await read('contact-meta'))[1];
   const floats=a=>new Float32Array(new Uint32Array(a).buffer);
   const check=(ok,why)=>{if(!ok)throw Error(`coupled c=${c} op=${op}: ${why}`);};
   check(rm[0]===n&&rm[1]===(error?0:n)&&rm[2]===error&&rm[3]===0x12345678,`rigid gate ${Array.from(rm)}`);
   check(em[0]===m&&em[1]===(error?0:m)&&em[2]===error&&em[3]===0x11223344,`elastic gate ${Array.from(em)}`);
   if(c>=40){
    const meta=await read('surface-metadata'),defs=await read('surface-definitions'),values=await read('surface-patches');
    const diag=await audit.read('physics-state-surface-slot-diagnostics');
    const capacity=defs.length/4;
    check(diag[0]===meta[1]&&diag[3]===capacity&&(diag[2]&~error)===0,'dynamic slot diagnostics');
    if(diag[2]===0){
     const graph=await audit.read('physics-state-surface-adjacency'),topology=await audit.read('physics-state-surface-slot-topology');
     const lists=Array.from({length:n},()=>[]);let maximum=0,offset=n;
     for(let i=0;i<capacity;i++){
      const active=i<meta[1]&&values[12*i+11]===1;
      if(active)lists[defs[4*i]].push(i);
      for(let k=0;k<4;k++)check(topology[4*i+k]===(active&&k<3?defs[4*i+k+1]:0xffffffff),'frozen elastic topology');
     }
     for(let body=0;body<n;body++){
      const slots=lists[body];maximum=Math.max(maximum,slots.length);
      check(graph[4*body]===offset&&graph[4*body+1]===offset+slots.length,'complete body adjacency range');
      for(const slot of slots)check(graph[4*offset++]===slot,'stable contact slot ownership');
     }
     check(diag[1]===maximum,'maximum body valence');
    }
   }
   if(c>=25){
    const history=await audit.read('physics-state-surface-history'),saved=await read('surface-frozen');
    const actual=floats(history),reference=floats(window.computeSurfaceHistoryExpected);
    if(c>=92&&c<=96){
     const saved=floats(c===94?jh:c===95?cc:history);
     check(saved.some((v,i)=>v!==0&&(c===94?i%20>=4&&i%4<3:c===95?i%44>=32&&i%44<40&&i%4<3:i%8===0)), 'late failure preserves nonzero accepted history');
    }
    if((c===74||c===75)&&op===0&&accepted)check(actual[0]<-1e-7,'mixed assembly transfers a nonzero surface reaction');
    for(let i=0;i<history.length;i++){
     if(error)check(history[i]===saved[i],'exact surface history rollback');
     if(i%8>=6)check(history[i]===window.computeSurfaceHistoryExpected[i],'surface activation metadata');
     else check(Number.isFinite(actual[i])&&Math.abs(actual[i]-reference[i])<2e-5+2e-5*Math.abs(reference[i]),`CPU surface history ${i}: ${actual[i]} vs ${reference[i]}`);
     if(i%8===0)check(actual[i]<=0,'unilateral interface dual');
    }
    if(c===37){const residual=await audit.read('physics-state-surface-diagnostics'),value=floats(residual);
     const limit=floats(await read('interface-settings'))[1],maximum=Math.max(value[0],value[1]);
     check(residual[2]===(op<2?1:64)&&(error?maximum>limit:maximum<=limit),'retained surface rejection residual');}
    const patches=await read('surface-patches'),material=floats(patches);
    for(let i=0;i<history.length/8;i++)if(patches[12*i+11]===1&&accepted)
     check(Math.hypot(actual[8*i+1],actual[8*i+2],actual[8*i+3])<=material[12*i+3]*-actual[8*i]+1e-6,'surface Coulomb bound');
   }
   if(error||assemblyOnly){let at=0;
    for(const array of [p,v,ep,ev,eh,ah])for(const value of array)check(value===frozen[at++],`exact common rollback at ${at-1}`);
    at=0;for(const array of [jh,cc])for(const value of array)check(value===cf[at++],`exact joint/contact rollback at ${at-1}`);
   }
   if(c>=87){
    for(const [a,b] of [['frozen','prepared-frozen'],['constraint-frozen','prepared-constraints'],['surface-frozen','prepared-surface']]){
     const before=await read(a),after=await read(b);
     check(before.length===after.length&&before.every((v,i)=>v===after[i]),'prepare holds all authoritative state/history');
    }
   }
   let maxPositionError=0,maxVelocityError=0;
   if(c===24&&op===2){
    const actual=floats(v),reference=floats(expected.velocity),pose=floats(p),target=floats(expected.pose);
    const groups=[0,31,32,63,64].map(group=>{
     const body=3*group+1;
     return {group,position:Array.from(pose.slice(4*body,4*body+3)),
      expectedPosition:Array.from(target.slice(4*body,4*body+3)),
      velocity:Array.from(actual.slice(4*body,4*body+3)),
      expectedVelocity:Array.from(reference.slice(4*body,4*body+3)),
      angularVelocity:Array.from(actual.slice(4*(n+body),4*(n+body)+3)),
      expectedAngularVelocity:Array.from(reference.slice(4*(n+body),4*(n+body)+3))};
    });
    console.log('Translated coupled groups: '+JSON.stringify(groups));
   }
   const compare=(actual,reference,velocity)=>{
    const a=floats(actual),b=floats(reference);
    for(let i=0;i<actual.length;i+=4){
     check(actual[i+3]===reference[i+3],`state metadata ${i/4}`);
     for(let k=0;k<3;k++){
      const difference=Math.abs(a[i+k]-b[i+k]);
      if(velocity)maxVelocityError=Math.max(maxVelocityError,difference);else maxPositionError=Math.max(maxPositionError,difference);
      const tolerance=velocity?.004+.01*Math.abs(b[i+k]):.0005+5e-6*Math.abs(b[i+k]);
      check(Number.isFinite(a[i+k])&&difference<tolerance,`CPU ${velocity?'velocity':'position'} ${i/4}/${k}: ${a[i+k]} vs ${b[i+k]}`);
     }
    }
   };
   if(accepted){
    compare(p.slice(0,4*n),expected.pose.slice(0,4*n),false);compare(v,expected.velocity,true);
    compare(ep,expected.nodes,false);compare(ev,expected.nodeVelocity,true);
    const a=floats(p),b=floats(expected.pose);
    for(let i=0;i<n;i++){
     const at=4*(n+i);let dot=0;for(let k=0;k<4;k++)dot+=a[at+k]*b[at+k];
     for(let k=0;k<4;k++)check(Math.abs(a[at+k]-(dot<0?-b[at+k]:b[at+k]))<.0005,'CPU orientation');
    }
    const ja=floats(jh),jb=floats(expected.jointHistory),ca=floats(cc),cb=floats(expected.contactCache);
    for(let i=0;i<jh.length;i+=4){
     if((i/4)%5===0){for(let k=0;k<4;k++)check(jh[i+k]===expected.jointHistory[i+k],'joint history identity');continue;}
     for(let k=0;k<3;k++)check(Number.isFinite(ja[i+k])&&Math.abs(ja[i+k]-jb[i+k])<.02+.02*Math.abs(jb[i+k]),`joint multiplier/penalty ${i/4}/${k}`);
    }
    for(let contact=0;contact<contactCount;contact++)for(let record=8;record<=9;record++)for(let k=0;k<3;k++){
     const i=4*(11*contact+record)+k;check(Number.isFinite(ca[i])&&Math.abs(ca[i]-cb[i])<.02+.02*Math.abs(cb[i]),`contact multiplier/penalty ${record}/${k}`);
    }
   }
   if(c===1||c===2){
    const mass=floats(await read('properties'))[0],a=floats(v)[0],b=floats(ev)[0];
    check(Math.abs(mass*a+b-1)<.002,'conserved linear momentum');
    check(Math.abs(a-1/(mass+1))<.002&&Math.abs(b-1/(mass+1))<.002,'shared impulse');
   }
   if(c===6)check(floats(p)[2]>1.8,'elastic support retains rigid load');
   if([25,38,39,40,53,54].includes(c)){
    const props=floats(await read('properties')),rv=floats(v),nv=floats(ev),np=floats(ep);
    for(let k=0;k<3;k++){let momentum=0,initial=0;
     for(let i=0;i<n;i++){momentum+=props[4*i]*rv[4*i+k];if(k===2)initial-=.2*props[4*i];}
     for(let i=0;i<m;i++)if(np[4*i+3]>0)momentum+=nv[4*i+k]/np[4*i+3];
     check(Math.abs(momentum-initial)<.002,'two-way surface momentum');}
   }
   if(c===28||c===43)check(Math.abs(floats(v)[4*n+1])>.001,'off-centre normal force produces torque');
   if(assemblyOnly){
    const a=floats(await read('probe-forces')),b=floats(expected.forces);
    check(a.length===b.length,'force block size');
    for(let i=0;i<a.length;i++)check(Number.isFinite(a[i])&&Math.abs(a[i]-b[i])<.003+.00003*Math.abs(b[i]),`CPU attachment force/Hessian ${i}`);
   }
   const rf=floats(residual),outer=c>=25?((c===37||c===52)&&op<2?1:64):c===2?128:c===9?64:c===15?[1,8,32][op]:32;
   check(Number.isFinite(rf[0])&&Number.isFinite(rf[1])&&rf[0]>=0&&rf[1]>=0&&residual[2]<=outer,'finite bounded residual');
   if(c===15){const limit=floats(await read('interface-settings'))[1],maximum=Math.max(rf[0],rf[1]);
    check(residual[2]===outer&&(error?maximum>limit:maximum<=limit),'retained rejection residual');
   }
   if(c===11&&error)check([eh,ah].every(a=>a.some((v,i)=>i%4<3&&v!==0)),'nonzero retained multiplier histories');
   return {c,op,steps,bodies:n,nodes:m,maxPositionError,maxVelocityError,residual:Array.from(rf.slice(0,2)),...audit.results.at(-1)};
  });
  for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[field],0,JSON.stringify(report));
  assert(report.dispatches>0,'Coupling must execute GPU work');
  if(c>=40)for(const field of ['surfaceSlotSnapshots','surfaceSlotBuilds','dynamicSurfaceSnapshots','incidenceBuilds'])
   assert.equal(report[field],report.steps,`${field} must run once per interval`);
  if(c>=76&&c<87)assert.equal(report.surfaceOwnerBuilds,report.steps,'owner mapping must run once per interval');
  reports.push(report);
  if(op===2)console.log(`GPU coupled case ${c} passed: ${JSON.stringify(report)}`);
 }
 return reports;
};
