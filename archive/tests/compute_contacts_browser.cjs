// Paused reference trajectories, force cones, color isolation and interval rollback.
const assert=require('node:assert/strict');
module.exports=async function checkContacts(page) {
 const reports=[];
 for(let c=0;c<35;c++)for(let op=0;op<3;op++) {
  await page.evaluate(({c,op})=>Module._compute_contacts_run(c,op),{c,op});
  await page.waitForFunction(()=>window.computeContactsResult);
  const report=await page.evaluate(async()=>{
   const {testCase:c,operation:op,capacity:cap,count,contactCount,error,iterations,steps,pipeline,cacheLabel}=window.computeContactsResult;
   const audit=window.__computeAudit,expected=window.computeContactsExpected,initial=window.computeContactsInitial;
   const meta=await audit.read('physics-state-fixture-meta'),pose=await audit.read('physics-state-fixture-collider-current'),velocity=await audit.read('physics-state-fixture-integration-velocity'),cache=await audit.read(cacheLabel),probe=await audit.read('physics-state-joint-probe-stats');
   const floats=a=>new Float32Array(new Uint32Array(a).buffer);
   const p=floats(pose),v=floats(velocity),h=floats(cache),ep=floats(expected.pose),ev=floats(expected.velocity),eh=floats(expected.cache);
   const check=(ok,why)=>{if(!ok)throw Error(`contacts c=${c} op=${op}: ${why}`);};
   check(meta[0]===count&&meta[1]===(error?0:count)&&meta[2]===error&&meta[3]===0x12345678,`physics gate ${Array.from(meta)}`);
   for(let i=0;i<cap;i++) {
    check(probe[4*i]===0,'color mask and unselected pose preservation');
    if(!error)check(probe[4*i+1]===(i<count&&initial.velocity[4*i+3]===1?steps:0),'one update per color sweep');
   }
   if(error){
    for(let k=0;k<pose.length;k++)check(pose[k]===initial.pose[k],'rejected pose bits');
    for(let k=0;k<velocity.length;k++)check(velocity[k]===initial.velocity[k],'rejected velocity bits');
    if(!pipeline)for(let k=0;k<cache.length;k++)check(cache[k]===initial.cache[k],'rejected cache working history');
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
   if(pipeline){const committed=await audit.read('physics-state-contact-cache-history'),cm=await audit.read('physics-state-contact-cache-history-meta');
    check(cm[0]===(error?0:contactCount),'transactional history count');
    for(let k=0;k<committed.length;k++)check(committed[k]===(error?0:cache[k]),error?'rejected committed history bits':'accepted committed history');
   }
   if(c===1||c===7)for(let k=0;k<3;k++)check(Math.abs(v[k]+v[4+k])<.002,'pair linear momentum');
   if(c===1)check(v[2]<0&&v[6]>0,'two-way separation');
   if(c===4)check(v[4]<.3,'friction slows sliding body');
   if(c===6)check(v[4*(cap+1)+1]<0,'off-center normal contact torque');
   if(c===8)for(let k=0;k<3;k++)check(h[32+k]===0,'separated contact cannot attract');
   if(c===25)check(cache[31]===0,'sliding clears stale stick flag');
   if(c===34){const vx=v[4],wy=v[4*(cap+1)+1];check(vx<.3&&wy>0,'floor friction converts sliding to spin');check(.5*vx*vx+.05*wy*wy<=.046,'floor friction tangential energy budget');}
   if(c===22||c===27){const state=floats(await audit.read('physics-state-contacts-working'));check(state[4*(16+8)]<0&&state[4*(16+9)]>=1,'rejected interval had updated contact history');}
   return {c,op,iterations,steps,...audit.results.at(-1)};
  });
  for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[field],0,JSON.stringify(report));
  assert(report.dispatches>0,'Contacts must run on GPU');reports.push(report);
  if(op===2)console.log(`GPU rigid contacts case ${c} passed`);
 }
 return reports;
};
