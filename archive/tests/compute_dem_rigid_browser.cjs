const assert = require('node:assert/strict');
module.exports = async function checkDemRigid(page) {
  const reports = [];
  for (let c = 0; c < 42; c++) for (let op = 0; op < 3; op++) {
    await page.evaluate(({c,op}) => Module._compute_dem_rigid_run(c,op), {c,op});
    await page.waitForFunction(() => window.computeDemRigidResult, {}, {timeout:120000});
    const report = await page.evaluate(async () => {
      const r = window.computeDemRigidResult, audit = window.__computeAudit;
      const read = name => audit.read('physics-state-fixture-dem-rigid-' + name);
      const floats = a => new Float32Array(new Uint32Array(a).buffer);
      const check = (ok, why) => { if (!ok) throw Error(`DEM rigid c=${r.testCase} op=${r.operation}: ${why}`); };
      const exact = (a,b,why) => { check(a.length===b.length,why+' size'); for(let i=0;i<a.length;i++)check(a[i]===b[i],`${why} at ${i}`); };
      const gm = await read('grain-meta'), bm = await read('body-meta');
      check(gm[2]===r.error && bm[2]===r.error,`shared errors ${gm[2]}/${bm[2]} vs ${r.error}`);
      check(gm[0]===r.grainPrefix && bm[0]===r.bodyPrefix && gm[1]===(r.error?0:gm[0]) && bm[1]===(r.error?0:bm[0]) && gm[3]===0xabcd && bm[3]===0xdcba,'metadata');
      const states = [];
      for(const [i,name] of ['spheres','motion','rotation','poses','velocities'].entries()) {
        states[i] = await read(name); exact(states[i],await read('initial-'+i),'motion state changed '+name);
      }
      const history = await audit.read('physics-state-dem-history-saved'), keys = await audit.read('physics-state-dem-history-keys'), hm = await audit.read('physics-state-dem-history-meta');
      for(const [i,state] of [history,keys,hm].entries()) {
        const before = await read('before-'+i);exact(before,await read('probe-'+i),'prepare published history');
        if(r.error)exact(state,before,'rejection published history');
      }
      const compare = (a,b,offsetA,offsetB,absolute,relative,count,why) => {
        for(let k=0;k<count;k++) check(Number.isFinite(a[offsetA+k]) && Math.abs(a[offsetA+k]-b[offsetB+k])<=absolute+relative*Math.abs(b[offsetB+k]),`${why} ${offsetA+k}: ${a[offsetA+k]} vs ${b[offsetB+k]}`);
      };
      if(!r.error) {
        const ga=floats(await audit.read('physics-state-dem-rigid-grain-accumulated')),ba=floats(await audit.read('physics-state-dem-rigid-body-accumulated'));
        const eg=floats(await read('expected-grains')),eb=floats(await read('expected-bodies')),bt=floats(await read('body-torque-tolerance'));
        const gt=floats(await read('grain-force-tolerance'));
        for(let i=0;i<ga.length/4;i++) {const at=4*Math.floor(i/3),absolute=i%3===0?Math.max(.003,gt[at],gt[at+1],gt[at+2]):.003;compare(ga,eg,4*i,4*i,absolute,1e-4,4,'grain force/torque/stability');}
        for(let i=0;i<ba.length/4;i++) {
          const at=4*Math.floor(i/3),absolute=i%3===1?Math.max(.003,bt[at],bt[at+1],bt[at+2]):.003;
          compare(ba,eb,4*i,4*i,absolute,1e-4,4,'body force/torque/stability');
        }
        const sum=Array(6).fill(0),scale=Array(6).fill(0),dt=floats(await read('grain-settings'))[0];
        const moment=(values,count,bodies) => {
          const positions=floats(states[bodies?3:0]),vel=floats(states[4]);
          for(let i=0;i<count;i++) {
            const p=Array.from(positions.slice(4*i,4*i+3)),f=values.slice(12*i,12*i+3),t=values.slice(12*i+4,12*i+7);
            if([...f,...t].every(v=>v===0))continue;
            if(bodies&&states[4][4*i+3]===2)for(let k=0;k<3;k++)p[k]=Math.fround(p[k]+Math.fround(vel[4*i+k]*dt));
            for(let k=0;k<3;k++) {
              const j=(k+1)%3,l=(k+2)%3;
              sum[k]+=f[k];sum[k+3]+=t[k]+p[j]*f[l]-p[l]*f[j];
              scale[k]+=Math.abs(f[k]);scale[k+3]+=Math.abs(t[k])+Math.abs(p[j]*f[l])+Math.abs(p[l]*f[j]);
            }
          }
        };
        moment(ga,r.grains,false);moment(ba,r.bodies,true);
        for(let k=0;k<6;k++)check(Math.abs(sum[k])<=5e-5*(1+scale[k]),'balanced force/world-origin torque');
      }
      if(!r.error||r.seed) {
        check(hm[0]===r.contacts,`history count ${hm[0]} vs ${r.contacts}`);
        const ek=await read('expected-keys'),eh=floats(await read('expected-history')),h=floats(history),ef=floats(await read('expected-forces')),forces=floats(await audit.read('physics-state-dem-forces'));
        const indices=new Map();for(let j=0;j<r.contacts;j++)indices.set(Array.from(ek.slice(12*j,12*j+12)).join(','),j);
        for(let i=0;i<hm[0];i++) {
          const j=indices.get(Array.from(keys.slice(12*i,12*i+12)).join(','));check(j!==undefined,'full generation/feature key');
          if(!r.error)compare(forces,ef,4*i,4*j,.006,1e-4,4,'per-contact force');
          check(history[8*i+3]===1,'active history');compare(h,eh,8*i,8*j,1e-5,1e-5,3,'history normal');compare(h,eh,8*i+4,8*j+4,1e-6,2e-4,4,'history displacement');
        }
      }
      return {...r,...audit.stats};
    });
    for(const key of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[key],0,`DEM rigid runtime ${key}`);
    assert(report.dispatches>0);reports.push(report);if(op===2)console.log(`GPU DEM rigid case ${c} passed`);
  }
  return reports;
};
