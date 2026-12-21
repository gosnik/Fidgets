// Debug-only multi-step CPU parity and independent momentum/ballistic checks.
const assert=require('node:assert/strict');
module.exports=async function checkIntegration(page) {
  const reports=[];
  for(let c=0;c<31;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_integration_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computeIntegrationResult);
    const report=await page.evaluate(async()=>{
      const {testCase:c,operation:op,capacity:cap,steps,diagnostics:label}=window.computeIntegrationResult;
      const audit=window.__computeAudit,meta=await audit.read('physics-state-fixture-meta');
      const pose=await audit.read('physics-state-fixture-collider-current'),velocity=await audit.read('physics-state-fixture-integration-velocity'),diag=await audit.read(label);
      const bits=window.computeIntegrationExpected,initial=window.computeIntegrationInitial;
      const floats=a=>new Float32Array(new Uint32Array(a).buffer);
      const p=floats(pose),v=floats(velocity),ep=floats(bits.pose),ev=floats(bits.velocity),p0=floats(initial.pose),v0=floats(initial.velocity),properties=floats(initial.properties);
      const check=(ok,why)=>{if(!ok) throw Error(`integration c=${c} op=${op}: ${why}`);};
      if(c===30)for(let k=0;k<3;k++)check(velocity[k]===initial.velocity[k],'free velocity survives sub-ULP displacement');
      const count=c===0?0:c===10?127:c===11?128:[9,16,27].includes(c)?129:c===12?16385:c===13?65537:c===24?2:1;
      const error=c===24?1:c===18?131072:c===20?16384:[25,27].includes(c)?32768:c===28?524288:[14,15,16,17,19,26].includes(c)?8192:0;
      check(meta[0]===count && meta[3]===count && meta[1]===(error?0:count) && meta[2]===error,`metadata ${Array.from(meta)}, expected error ${error}`);
      let flags=0;for(let i=0;i<cap;i++) flags|=diag[4*i+3];
      check(flags===error,'hierarchical error flags');
      for(let k=0;k<4;k++) check(diag[4*cap+k]===meta[k],'device commit gate');
      if(error) {
        for(let k=0;k<pose.length;k++) check(pose[k]===initial.pose[k],`failed interval changed pose word ${k}`);
        for(let k=0;k<velocity.length;k++) check(velocity[k]===initial.velocity[k],`failed interval changed velocity word ${k}`);
      } else for(let i=0;i<cap;i++) {
        const offset=4*i,q=4*(cap+i),mode=initial.velocity[offset+3];
        if(i>=count || mode===0) {
          for(let j=0;j<2;j++) for(let k=0;k<4;k++) check(pose[4*(j*cap+i)+k]===initial.pose[4*(j*cap+i)+k],'fixed/inactive pose bits');
          for(let j=0;j<3;j++) for(let k=0;k<4;k++) check(velocity[4*(j*cap+i)+k]===initial.velocity[4*(j*cap+i)+k],'fixed/inactive velocity bits');
          continue;
        }
        check(pose[offset+3]===initial.pose[offset+3],'position reserved word');
        for(let k=0;k<3;k++) check(Number.isFinite(p[offset+k]) && Math.abs(p[offset+k]-ep[offset+k])<2e-4+2e-4*Math.abs(ep[offset+k]),`CPU position at ${i}`);
        let norm=0,dot=0;for(let k=0;k<4;k++) {norm+=p[q+k]**2;dot+=p[q+k]*ep[q+k];}
        check(Math.abs(norm-1)<2e-5,'unit quaternion');
        for(let k=0;k<4;k++) check(Number.isFinite(p[q+k]) && Math.abs(p[q+k]-(dot<0?-ep[q+k]:ep[q+k]))<3e-4,`CPU orientation at ${i}`);
        if(c===1 || c===22) for(let k=0;k<4;k++) check(pose[q+k]===initial.pose[q+k],'exact rest orientation');
        for(let j=0;j<3;j++) {
          const index=4*(j*cap+i);check(velocity[index+3]===initial.velocity[index+3],'velocity reserved word');
          for(let k=0;k<3;k++) check(Number.isFinite(v[index+k]) && Math.abs(v[index+k]-ev[index+k])<1e-3+1e-4*Math.abs(ev[index+k]),`CPU velocity body ${i}, field ${j}/${k}: ${v[index+k]} vs ${ev[index+k]}`);
        }
        if(c>=4 && c<=6) {
          const inertia=(poses,velocities)=>{
            let [x,y,z,w]=poses.slice(q,q+4),n=x*x+y*y+z*z+w*w,s=2/n;
            const r=[[1-s*(y*y+z*z),s*(x*y-w*z),s*(x*z+w*y)],[s*(x*y+w*z),1-s*(x*x+z*z),s*(y*z-w*x)],[s*(x*z-w*y),s*(y*z+w*x),1-s*(x*x+y*y)]];
            const local=[0,0,0],world=[0,0,0];
            for(let a=0;a<3;a++) {for(let b=0;b<3;b++) local[a]+=r[b][a]*velocities[q+b];local[a]*=properties[offset+1+a];}
            for(let a=0;a<3;a++) for(let b=0;b<3;b++) world[a]+=r[a][b]*local[b];
            return world;
          };
          const a=inertia(p0,v0),b=inertia(p,v),length=Math.hypot(...a),delta=Math.hypot(...a.map((x,k)=>x-b[k]));
          check(delta<1e-5+5e-4*length,`free angular momentum drift ${delta}`);
          const e0=a.reduce((s,x,k)=>s+x*v0[q+k],0),e1=b.reduce((s,x,k)=>s+x*v[q+k],0);
          check(Math.abs(e1-e0)<1e-5+2e-3*e0,`free energy drift ${e1-e0}`);
        }
        if([2,3,21,29].includes(c)) {
          const gravity=c===3?[0,0,-Math.fround(9.81)]:c===21?[0,0,-10]:c===29?[Math.fround(.2),Math.fround(-.3),-.5]:[0,0,0],dt=Math.fround(.01);
          for(let k=0;k<3;k++) {
            const expected=p0[offset+k]+steps*dt*v0[offset+k]+steps*(steps+1)*.5*dt*dt*gravity[k];
            check(Math.abs(p[offset+k]-expected)<2e-4+2e-4*Math.abs(expected),'analytic linear integration');
          }
        }
      }
      return {c,op,steps,...audit.results.at(-1)};
    });
    for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
    assert(report.dispatches>0,'Integration must run on GPU');reports.push(report);
    if(op===2) console.log(`GPU rigid integration case ${c} passed`);
  }
  return reports;
};
