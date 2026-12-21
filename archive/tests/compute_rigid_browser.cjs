// Paused reference trajectories, force cones, color isolation and interval rollback.
const assert=require('node:assert/strict');
module.exports=async function checkRigid(page) {
 const reports=[];
 for(let c=0;c<23;c++)for(let op=0;op<3;op++) {
  await page.evaluate(({c,op})=>Module._compute_rigid_run(c,op),{c,op});
  await page.waitForFunction(()=>window.computeRigidResult);
  const report=await page.evaluate(async()=>{
   const {testCase:c,operation:op,capacity:cap,count,contactCount,jointCount,error,iterations,steps}=window.computeRigidResult;
   const audit=window.__computeAudit,expected=window.computeRigidExpected,initial=window.computeRigidInitial;
   const meta=await audit.read('physics-state-fixture-meta'),pose=await audit.read('physics-state-mixed-pose'),velocity=await audit.read('physics-state-mixed-velocity'),cache=await audit.read('physics-state-mixed-cache'),history=await audit.read('physics-state-joints-history');
   const floats=a=>new Float32Array(new Uint32Array(a).buffer);
   const p=floats(pose),v=floats(velocity),h=floats(cache),ep=floats(expected.pose),ev=floats(expected.velocity),eh=floats(expected.cache);
   const check=(ok,why)=>{if(!ok)throw Error(`rigid c=${c} op=${op}: ${why}`);};
   check(meta[0]===count&&meta[1]===(error?0:count)&&meta[2]===error&&meta[3]===0x12345678,`physics gate ${Array.from(meta)}`);
   if(error){
    for(let k=0;k<pose.length;k++)check(pose[k]===initial.pose[k],'rejected pose bits');
    for(let k=0;k<velocity.length;k++)check(velocity[k]===initial.velocity[k],'rejected velocity bits');
    for(let k=0;k<cache.length;k++)check(cache[k]===initial.cache[k],'rejected contact history');
    for(let k=0;k<history.length;k++)check(history[k]===initial.history[k],'rejected joint history');
   }else{
    for(let i=0;i<cap;i++) {
     const offset=4*i,q=4*(cap+i),mode=initial.velocity[offset+3];
     if(i>=count||mode===0){
      for(let j=0;j<2;j++)for(let k=0;k<4;k++)check(pose[4*(j*cap+i)+k]===initial.pose[4*(j*cap+i)+k],'fixed/inactive pose bits');
      for(let j=0;j<3;j++)for(let k=0;k<4;k++)check(velocity[4*(j*cap+i)+k]===initial.velocity[4*(j*cap+i)+k],'fixed/inactive velocity bits');
      continue;
     }
     check(pose[offset+3]===initial.pose[offset+3],'position reserved word');
     for(let k=0;k<3;k++)check(Number.isFinite(p[offset+k])&&Math.abs(p[offset+k]-ep[offset+k])<3e-4+2e-6*Math.abs(ep[offset+k]),`CPU position ${i}/${k}: ${p[offset+k]} vs ${ep[offset+k]}`);
     let norm=0,dot=0;for(let k=0;k<4;k++){norm+=p[q+k]**2;dot+=p[q+k]*ep[q+k];}
     check(Math.abs(norm-1)<2e-5,'unit quaternion');
     for(let k=0;k<4;k++)check(Number.isFinite(p[q+k])&&Math.abs(p[q+k]-(dot<0?-ep[q+k]:ep[q+k]))<5e-4,'CPU orientation');
     for(let j=0;j<3;j++){const index=4*(j*cap+i);check(velocity[index+3]===initial.velocity[index+3],'velocity reserved word');
      for(let k=0;k<3;k++)check(Number.isFinite(v[index+k])&&Math.abs(v[index+k]-ev[index+k])<2e-3+1e-3*Math.abs(ev[index+k]),`CPU velocity ${i}/${j}/${k}: ${v[index+k]} vs ${ev[index+k]}`);
     }
    }
    for(let i=0;i<contactCount;i++){
     const base=44*i;check(cache[base+31]===expected.cache[base+31],'reference stick/slip');
     for(let field=8;field<=9;field++){
      for(let k=0;k<3;k++){const index=base+4*field+k,tolerance=field===8?.02+.005*Math.abs(eh[index]):.05+.02*Math.abs(eh[index]);
       check(Number.isFinite(h[index])&&Math.abs(h[index]-eh[index])<tolerance,`CPU history ${i}/${field}/${k}: ${h[index]} vs ${eh[index]}, tolerance ${tolerance}`);
      }
      check(cache[base+4*field+3]===0,'history padding');
     }
     const bound=-h[base+32]*h[base+40];
     check(h[base+32]<=0&&Math.hypot(h[base+33],h[base+34])<=bound+1e-4*(1+bound),'unilateral force and Coulomb cone');
     for(let k=0;k<3;k++)check(h[base+36+k]>=1&&h[base+36+k]<=1e10,'penalty limits');
    }
   }
   if(!error){
    const j=floats(history),ej=floats(expected.history);
    for(let i=0;i<jointCount;i++){
     for(let k=0;k<4;k++)check(history[20*i+k]===expected.history[20*i+k],'joint identity');
     for(let field=1;field<5;field++)for(let k=0;k<3;k++){
      const at=20*i+4*field+k,tol=field<3?.002+.003*Math.abs(ej[at]):.02+.02*Math.abs(ej[at]);
      check(Number.isFinite(j[at])&&Math.abs(j[at]-ej[at])<tol,`joint CPU history ${i}/${field}/${k}: ${j[at]} vs ${ej[at]}`);
     }
    }
    const gm=await audit.read('physics-state-rigid-solve-union-meta'),gd=await audit.read('physics-state-rigid-solve-union-graph-diagnostics');
    check(gm[0]===count&&gm[2]===0&&gd[0]===jointCount+contactCount,'union counts');
    if(op===2){
     const steps=await audit.read('physics-state-rigid-guarded-steps');
     for(let color=0;color<steps.length/64;color++)
      check(steps[64*color+4]===Number(color===0||color<gm[1]),'GPU color guard '+color);
     if(gm[1]<steps.length/64){
      const forces=await audit.read('physics-state-rigid-solve-forces');
      const selected=await audit.read('physics-state-rigid-solve-selected-properties');
      check(forces.every(word=>word===0)&&selected.every(word=>word===0),'guarded final scratch');
     }
     if(c===4&&gm[1]===steps.length/64){
      const colors=await audit.read('physics-state-rigid-solve-union-graph-colors-1');
      const selected=await audit.read('physics-state-rigid-solve-selected-properties');
      const properties=await audit.read('physics-state-mixed-properties');let finalBodies=0;
      for(let i=0;i<cap;i++)if(colors[4*i]===gm[1]-1&&colors[4*i+1]===1){
       finalBodies++;for(let lane=0;lane<4;lane++)check(selected[4*i+lane]===properties[4*i+lane],`guarded final color selection ${i}/${lane}`);
      }
      check(finalBodies>0,'guarded final color has selected bodies');
     }
    }
    if(op===1){
     const commands=await audit.read('physics-state-rigid-color-dispatch');
     if(gm[1]<commands.length/12){
      const forces=await audit.read('physics-state-rigid-solve-forces');
      const selected=await audit.read('physics-state-rigid-solve-selected-properties');
      check(forces.every(word=>word===0)&&selected.every(word=>word===0),'empty final color clears scratch');
     }
     const groups=Math.ceil(cap/128);
     for(let color=0;color<commands.length/12;color++){
      const enabled=color<gm[1];
      for(const [slot,width] of [1,groups,Math.ceil(groups/128)].entries()){
       const at=12*color+4*slot;
       check(commands[at]===(enabled?width:0)&&commands[at+1]===1&&commands[at+2]===1,
             `indirect color ${color} slot ${slot}`);
      }
     }
    }
    if(c===4||c===5||c===8||c===20)check(gm[1]===3,'union triangle requires three colors');
    if(c===20){const before=await audit.read('physics-state-mixed-graph-snapshot');check(before[1]===2&&before[2]===0,'device contact insertion recolors union from two to three');}
    if(c===4||c===5||c===8){
     const props=floats(await audit.read('physics-state-mixed-properties')),momentum=[0,0,0];
     for(let i=0;i<count;i++)for(let k=0;k<3;k++)momentum[k]+=v[4*i+k]*props[4*i];
     check(Math.hypot(...momentum)<.01,'isolated assembly momentum');
    }
   }
   return {c,op,iterations,steps,...audit.results.at(-1)};
  });
  for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[field],0,JSON.stringify(report));
  assert(report.dispatches>0,'Combined rigid solve must run on GPU');reports.push(report);
  if(op===2)console.log(`GPU combined rigid case ${c} passed`);
 }
 return reports;
};
