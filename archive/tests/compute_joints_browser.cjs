// Paused CPU reference comparisons; all color probes run on the device.
const assert=require('node:assert/strict');
module.exports=async function checkJoints(page) {
  const reports=[];
  for(let c=0;c<41;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_joints_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computeJointsResult);
    const report=await page.evaluate(async()=>{
      const {testCase:c,operation:op,capacity:cap,steps,count,joints,history:label,error}=window.computeJointsResult;
      const audit=window.__computeAudit,meta=await audit.read('physics-state-fixture-meta');
      const pose=await audit.read('physics-state-fixture-collider-current'),velocity=await audit.read('physics-state-fixture-integration-velocity'),history=await audit.read(label),probe=await audit.read('physics-state-joint-probe-stats');
      const expected=window.computeJointsExpected,initial=window.computeJointsInitial;
      const floats=a=>new Float32Array(new Uint32Array(a).buffer);
      const p=floats(pose),v=floats(velocity),h=floats(history),ep=floats(expected.pose),ev=floats(expected.velocity),eh=floats(expected.history);
      const check=(ok,why)=>{if(!ok) throw Error(`joints c=${c} op=${op}: ${why}`);};
      check(meta[0]===count && meta[1]===(error?0:count) && meta[2]===error && meta[3]===0x12345678,`metadata ${Array.from(meta)}`);
      for(let i=0;i<cap;i++) {
        check(probe[4*i]===0,`color mask or nonselected pose changed: body ${i}`);
        if(!error) check(probe[4*i+1]===(i<count && initial.properties[4*i]!==0?steps:0),'each writable body selected once per sweep');
      }
      if(error) {
        for(const [name,actual] of [['pose',pose],['velocity',velocity],['history',history]])
          for(let k=0;k<actual.length;k++) check(actual[k]===initial[name][k],`failure changed ${name} word ${k}`);
      } else {
        for(let i=0;i<cap;i++) {
          const offset=4*i,q=4*(cap+i);
          if(i>=count || initial.properties[offset]===0) {
            for(let j=0;j<2;j++) for(let k=0;k<4;k++) check(pose[4*(j*cap+i)+k]===initial.pose[4*(j*cap+i)+k],'fixed/inactive pose bits');
            for(let j=0;j<3;j++) for(let k=0;k<4;k++) check(velocity[4*(j*cap+i)+k]===initial.velocity[4*(j*cap+i)+k],'fixed/inactive velocity bits');
            continue;
          }
          check(pose[offset+3]===initial.pose[offset+3],'position reserved word');
          for(let k=0;k<3;k++) check(Number.isFinite(p[offset+k]) && Math.abs(p[offset+k]-ep[offset+k])<3e-4+2e-4*Math.abs(ep[offset+k]),`CPU position body ${i}`);
          let norm=0,dot=0;for(let k=0;k<4;k++){norm+=p[q+k]**2;dot+=p[q+k]*ep[q+k];}
          check(Math.abs(norm-1)<2e-5,'unit quaternion');
          for(let k=0;k<4;k++) check(Number.isFinite(p[q+k]) && Math.abs(p[q+k]-(dot<0?-ep[q+k]:ep[q+k]))<5e-4,`CPU rotation body ${i}`);
          for(let j=0;j<3;j++) {
            const index=4*(j*cap+i);check(velocity[index+3]===initial.velocity[index+3],'velocity reserved word');
            for(let k=0;k<3;k++) check(Number.isFinite(v[index+k]) && Math.abs(v[index+k]-ev[index+k])<2e-3+5e-4*Math.abs(ev[index+k]),`CPU velocity ${i}/${j}/${k}: ${v[index+k]} vs ${ev[index+k]}`);
          }
        }
        for(let i=0;i<history.length/20;i++) {
          const offset=20*i;
          if(i>=joints) {
            for(let k=0;k<20;k++) check(history[offset+k]===initial.history[offset+k],'inactive joint history');
            continue;
          }
          for(let k=0;k<4;k++) check(history[offset+k]===expected.history[offset+k],'generation/endpoints/fracture');
          for(let j=1;j<5;j++) {
            check(history[offset+4*j+3]===0,'history padding');
            for(let k=0;k<3;k++) {
              const index=offset+4*j+k,tolerance=j<3?.002+.003*Math.abs(eh[index]):.02+.02*Math.abs(eh[index]);
              check(Number.isFinite(h[index]) && Math.abs(h[index]-eh[index])<tolerance,`CPU history ${i}/${j}/${k}: ${h[index]} vs ${eh[index]}, tolerance ${tolerance}`);
            }
          }
        }
      }
      if(c===1 || c===26) {
        check(p[0]>0 && p[4]<1.2,'two-way joint contraction');
        for(let k=0;k<3;k++) check(Math.abs(v[k]+v[4+k])<.002,'joint pair linear momentum');
      }
      if(c===3) check(v[4*cap+2]>0 && v[4*cap+6]<0 && Math.abs(v[4*cap+2]+v[4*cap+6])<.002,'two-way angular response');
      if(c===11) check(history[0]===2 && history[3]===0,'generation reuse resets broken history');
      if(c===13 || c===14) check(history[3]===1,'persistent fracture');
      if(c===21) {
        const state=floats(await audit.read('physics-state-joints-working'));
        check(state[24*4]>0,'rejected step staged history before commit');
      }
      return {c,op,steps,...audit.results.at(-1)};
    });
    for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
    assert(report.dispatches>0,'Joints must run on GPU');reports.push(report);
    if(op===2) console.log(`GPU rigid joints case ${c} passed`);
  }
  return reports;
};
