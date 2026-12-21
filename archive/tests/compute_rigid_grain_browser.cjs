const assert = require('node:assert/strict');
module.exports = async function checkRigidGrains(page) {
  const reports=[];
  const first=Number(process.env.FIDGETS_RIGID_GRAIN_FIRST_CASE||0);
  assert(Number.isInteger(first)&&first>=0&&first<60,'Valid rigid/grain first case');
  for(let c=first;c<60;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_rigid_grain_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computeRigidGrainResult,{}, {timeout:120000});
    const report=await page.evaluate(async()=>{
      const r=window.computeRigidGrainResult,audit=window.__computeAudit;
      const read=name=>audit.read('physics-state-fixture-rg-'+name);
      const floats=a=>new Float32Array(new Uint32Array(a).buffer);
      const check=(ok,why)=>{if(!ok)throw Error(`Rigid/grain c=${r.testCase} op=${r.operation}: ${why}`);};
      const exact=(a,b,why)=>{check(a.length===b.length,why+' size');for(let i=0;i<a.length;i++)check(a[i]===b[i],why+' word '+i);};
      const gm=await read('input-7'),bm=await read('input-20');
      check(gm[2]===r.error&&bm[2]===r.error,`shared error ${gm[2]}/${bm[2]} vs ${r.error}`);
      check(gm[0]===r.grainPrefix&&bm[0]===r.bodyPrefix&&gm[1]===(r.error?0:gm[0])&&bm[1]===(r.error?0:bm[0]),'counts');
      check(gm[3]===0xabcd&&bm[3]===0xdcba,'opaque metadata');
      const after=[];
      for(let i=0;i<((r.testCase>=42&&r.testCase<54)?17:13);i++) {
        const before=await read('before-'+i);after[i]=await read('after-'+i);
        exact(before,await read('probe-'+i),'prepare published state/history '+i);
        if(r.error)exact(before,after[i],'rollback changed state/history '+i);
      }
      if((r.testCase>=42&&r.testCase<54)){
        const em=await read('elastic-3'),n=after[13].length/4;
        check(em[0]===n&&em[1]===(r.error?0:n)&&em[2]===r.error&&em[3]===0x51515151,'three-domain gate');
        const seed=r.testCase>=47&&r.testCase<=50;
        if(!r.error||seed)for(let channel=0;channel<2;channel++){
          const expected=await read('expected-'+(5+channel)),a=floats(after[13+channel]),b=floats(expected);
          for(let i=0;i<n;i++){
            check(after[13+channel][4*i+3]===expected[4*i+3],'elastic mass/identity');
            for(let k=0;k<3;k++){const j=4*i+k,tolerance=(channel?.005:.0003)+.001*Math.abs(b[j]);check(Number.isFinite(a[j])&&Math.abs(a[j]-b[j])<tolerance,`elastic CPU ${channel}/${i}/${k}: ${a[j]} vs ${b[j]}`);}
          }
        }
        if(seed){const h=await read('before-15');check(h.some((v,i)=>i%4===0&&(v&0x7fffffff)!==0),'nonzero elastic history before rollback');}
      }
      if(r.testCase>=23&&r.testCase<=25) {
        check((await read('before-9'))[0]===1&&(await read('before-12'))[0]===1,'both contact histories populated');
        check((await read('before-5'))[0]===1,'seeded joint history');
        check(floats(await read('before-6'))[36]>0,'seeded rigid contact penalty');
      }
      const gids=await read('input-4'),bids=await read('input-22'),velocity=await read('input-9');
      if(r.testCase===26) {
        const g=floats(await audit.read('physics-state-dem-rigid-grain-accumulated'));
        const b=floats(await audit.read('physics-state-dem-rigid-body-accumulated'));
        const dt=floats(await read('input-6'))[0];
        for(let i=0;i<r.grainPrefix;i++)check(dt*Math.sqrt(2*g[12*i+8])<.2,'individual grain remains stable');
        check(dt*Math.sqrt(2*b[8])>.2,'summed body stiffness rejects interval');
      }
      if(r.testCase===38||r.testCase===39){
        const base=floats(await audit.read('physics-state-dem-rigid-grain-accumulated')).slice(8,12),extra=floats(await read('external')).slice(8,12);
        const total=floats(await audit.read('physics-state-dem-grain-accumulated')).slice(8,12),settings=floats(await read('input-6')),dt=settings[0],limit=settings[5];
        const stable=b=>dt*Math.sqrt(2*b[0])<=limit&&2*dt*b[1]<=limit;
        check(stable(base)&&stable(extra),'individual external and boundary bounds are safe');
        check(!stable(total),'combined response rejects interval');
        for(let k=0;k<2;k++)check(Math.abs(total[k]-base[k]-extra[k])<.0001*(1+total[k]),'combined K/D includes both inputs');
      }
      if(r.testCase===40){const h=floats(await read('before-10'));check(h[4]**2+h[5]**2+h[6]**2>0,'nonzero friction history before external-load rollback');}
      if(r.testCase===27)check(Math.abs(floats(await audit.read('physics-state-integration-working'))[0])>.025,'post-solve joint travel bound');
      for(let k=0;!r.error&&k<5;k++) {
        const actual=after[k],expected=await read('expected-'+k),a=floats(actual),e=floats(expected);
        for(let i=0;i<actual.length/4;i++) {
          const body=k>=3,slot=body?i%r.bodies:k===1?Math.floor(i/2):i;
          const alive=body?slot<r.bodyPrefix&&bids[4*slot+1]===1:slot<r.grainPrefix&&gids[4*slot+1]===1;
          const fixed=body&&velocity[4*slot+3]===0;
          for(let j=0;j<4;j++) {
            const at=4*i+j,floating=alive&&!fixed&&!(body&&velocity[4*slot+3]===2&&k===4)&&(j<3||k===2||k===3&&i>=r.bodies);
            if(!floating)check(actual[at]===expected[at],`inactive/reserved ${k}/${i}/${j}`);
            else {const tolerance=body&&velocity[4*slot+3]===2?2e-6+2e-7*Math.abs(e[at]):(k===1||k===4?.005:3e-4)+1e-3*Math.abs(e[at]);check(Number.isFinite(a[at])&&Math.abs(a[at]-e[at])<=tolerance,`CPU trajectory ${k}/${i}/${j}: ${a[at]} vs ${e[at]} tolerance ${tolerance}`);}
          }
        }
      }
      if(r.conserves) {
        const g=floats(after[1]),b=floats(after[4]),props=floats(await read('input-10'));
        for(let k=0;k<3;k++)check(Math.abs(g[k]*g[3]+b[k]*props[0])<1e-5,'isolated linear momentum');
        if(r.testCase===32) {
          const gp=floats(after[0]),bp=floats(after[3]),q=Array.from(bp.slice(4*r.bodies,4*r.bodies+4));
          const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
          const rotate=(q,v)=>{const t=cross(q,v).map(x=>2*x),u=cross(q,t);return v.map((x,k)=>x+q[3]*t[k]+u[k]);};
          const w=Array.from(b.slice(4*r.bodies,4*r.bodies+3)),local=rotate([-q[0],-q[1],-q[2],q[3]],w);
          const spin=rotate(q,local.map((x,k)=>x*props[k+1])),gl=cross(gp,g),bl=cross(bp,b);
          const angular=spin.map((x,k)=>x+gl[k]*g[3]+g[4+k]*g[7]+bl[k]*props[0]);
          check(Math.hypot(...angular)<1e-5,'isolated angular momentum');
        }
      }
      return {...r,plateZ:floats(after[3])[2],...audit.stats};
    });
    for(const key of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[key],0,`rigid/grain runtime ${key}`);
    assert(report.dispatches>0);
    if(c===10)assert(report.plateZ-reports.find(r=>r.testCase===9&&r.operation===op).plateZ>1e-9,'grain load increases platform sag');
    reports.push(report);
    if(op===2)console.log(`GPU rigid/grain case ${c} passed`);
  }
  return reports;
};
