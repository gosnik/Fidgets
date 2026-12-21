// Resident sphere/box–triangle queries with an independent CPU geometry oracle.
const assert=require('node:assert/strict');
module.exports=async function checkSurfaces(page){
 const reports=[],first=Number(process.env.FIDGETS_SURFACE_FIRST_CASE||0);
 assert(Number.isInteger(first)&&first>=0&&first<90,'Invalid surface first case');
 for(let c=first;c<90;c++)for(let op=0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_surface_run(c,op),{c,op});
  try { await page.waitForFunction(()=>window.computeSurfaceResult); }
  catch(error){
   console.error('Surface timeout diagnostics', c, op, await page.evaluate(()=>({ready:window.computeFixtureReady,config:window.computeSurfaceConfig,audit:window.__computeAudit.stats,active:window.__computeAudit.active,visibility:document.visibilityState})));
   throw error;
  }
  const report=await page.evaluate(async()=>{
   const {testCase:c,operation:op}=window.computeSurfaceResult,f=window.computeSurfaceConfig;
   const audit=window.__computeAudit,read=name=>audit.read(`physics-state-fixture-surface-${name}`);
   const m=await read('meta'),d=await audit.read('physics-state-surface-narrow-diagnostics');
   const expected=window.computeSurfaceExpected,count=expected.length/24;
   const floats=a=>new Float32Array(new Uint32Array(a).buffer),ref=floats(expected);
   const check=(ok,why)=>{if(!ok)throw Error(`surface c=${c} op=${op}: ${why}`);};
   check(m[0]===f.proxies&&m[3]===f.samples&&m[2]===(f.error|f.motionError|f.reactionError|f.demError|f.keyError|f.reduceError|f.stabilityError|f.loadError)&&d[2]===f.error,`metadata ${Array.from(m)}, expected error ${f.error}`);
   check(m[1]===((f.error|f.motionError|f.reactionError|f.demError|f.keyError|f.reduceError|f.stabilityError|f.loadError)?0:count),`contact count ${m[1]} expected ${count}`);
   check(d[1]===f.capacity&&d[0]===(!f.error||(f.error===512&&op===0)?f.rawCount:0),'required contact capacity');
   check(d[3]===f.pairs||(op===2&&!f.error&&d[3]<f.pairs),'resident candidate count');
   if(f.demCase>=56&&f.demCase<74&&!f.demError&&!f.keyError){
    const packingError=c===64||c===71||c===72?4194304:c===65?4:c===70?1:c===73||c===58?8:0;
    const pm=await audit.read('physics-state-grain-surface-meta'),pg=await audit.read('physics-state-fixture-packing-input-8'),pe=await audit.read('physics-state-fixture-packing-input-9');
    check(pm[2]===packingError&&pg[2]===packingError&&pe[2]===packingError,'packing common error gate');
    check(pg[3]===0x12345678&&pe[3]===0x87654321,'packing opaque words');
    const ng=op===0?1:op===1?129:257;check(pm[0]===2*ng&&pm[1]===0&&pm[3]===4*ng,'packing sample/proxy counts');
    for(let i=0;i<8;i++){
     const b=await audit.read(`physics-state-fixture-packing-before-${i}`),a=await audit.read(`physics-state-fixture-packing-input-${i}`);
     check(a.length===b.length&&a.every((v,k)=>v===b[k]),'packing preserves authoritative motion/materials');
    }
    if(!packingError){const names=['current','motion','grain-motion','proxies','geometry','materials','filters','proxy-ids','node-ids'];
     for(let i=0;i<names.length;i++){
      const a=await audit.read(`physics-state-grain-surface-${names[i]}`),b=await audit.read(`physics-state-fixture-packing-expected-${i}`);
      check(a.length===b.length&&a.every((v,k)=>v===b[k]),`packing conversion ${names[i]}`);
     }
    }
    const sm=await read('step-meta');check(sm[2]===8,'surface transaction late error');
    const histories=['physics-state-dem-history-saved','physics-state-dem-history-keys','physics-state-dem-history-meta'];
    const loads=['physics-state-surface-load-grains','physics-state-surface-load-forces','physics-state-surface-load-stability'];
    const exact=(a,b,why)=>check(a.length===b.length&&a.every((v,i)=>v===b[i]),why);
    for(let i=0;i<3;i++){
     const before=await read(`step-before-${i}`);
     if(c===56&&i===0)check(before.some((v,k)=>k%8>=4&&k%8<7&&(v&0x7fffffff)!==0),'surface transaction retains nonzero friction history');
     exact(before,await read(`step-probe-${i}`),'surface transaction prepare preserves history');
     exact(before,await read(`step-after-${i}`),'surface transaction late failure preserves history');
     exact(before,await audit.read(histories[i]),'surface transaction accepted history matches component chain');
     exact(await read(`step-load-${i}`),await audit.read(loads[i]),'surface transaction routed loads match component chain');
    }
   }
   const rm=await audit.read('physics-state-surface-reaction-meta');
   const re=f.loadError&&op===0?0:m[2];
   check(rm[0]===4*f.capacity&&rm[1]===(re?0:4*count)&&rm[2]===re&&rm[3]===0,'surface reaction gate');
   if(f.demCase){const rd=await audit.read('physics-state-surface-reduce-diagnostics');check(rd[0]===f.rawCount&&rd[1]===(f.reduceError?0:count)&&rd[2]===f.reduceError,'surface reduction diagnostics');}
   if(!f.error&&!f.reduceError){
    const actual=await audit.read(f.demCase?'physics-state-surface-reduce-contacts':'physics-state-surface-narrow-contacts'),a=floats(actual),groups=new Map(),matched=new Set();
    const motion=floats(await audit.read('physics-state-surface-motion-output')),motionExpected=floats(window.computeSurfaceMotionExpected);
    let dk,dm,dr,df,contactKeys,contactHistory;const de=floats(window.computeSurfaceDemExpected);
    if(f.demCase){
     const gate=await audit.read('physics-state-surface-dem-meta');
     check(gate[0]===f.capacity&&gate[1]===m[1]&&gate[2]===m[2]&&gate[3]===0,'surface DEM gate');
     contactKeys=await audit.read('physics-state-surface-key-output');
     contactHistory=await audit.read('physics-state-dem-history-saved');
     if(f.demCase===76&&op){const baseline=await read('key-baseline');check(baseline.length===contactHistory.length&&baseline.every((v,i)=>v===contactHistory[i]),'late invalid key preserves history bitwise');}
     const hm=await audit.read('physics-state-dem-history-meta');
     check(hm[0]===(m[2]&&!(f.demCase===76&&op)?0:count),'surface history only publishes accepted contacts');
     if(!m[2]){
      const matches=await audit.read('physics-state-dem-history-matches');
      for(let i=0;i<count;i++)check((matches[4*i]!==0xffffffff)===(op>0&&!(f.demCase>=74&&f.demCase<=75&&op===1)),'surface history retained or invalidated by generation');
     }
     dk=floats(await audit.read('physics-state-surface-dem-kinematics'));dm=floats(await audit.read('physics-state-surface-dem-materials'));
     dr=floats(await audit.read('physics-state-surface-dem-response'));df=floats(await audit.read('physics-state-dem-forces'));
    }
    const keys=await audit.read('physics-state-surface-reaction-keys'),linear=floats(await audit.read('physics-state-surface-reaction-linear')),angular=floats(await audit.read('physics-state-surface-reaction-angular'));
    const state=floats(await read('state')),geometry=floats(await read('geometry')),sampleCapacity=state.length/8;
    const ownerForces=new Float64Array(3*sampleCapacity),ownerTorques=new Float64Array(3*sampleCapacity),ownerStability=new Float64Array(3*sampleCapacity);
    const sampleMotion=floats(await read('velocities'));
    const add=(a,b)=>a.map((v,k)=>v+b[k]),mul=(a,s)=>a.map(v=>v*s);
    const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
    const rotate=(q,v)=>{const t=mul(cross(q,v),2);return add(v,add(mul(t,q[3]),cross(q,t)));};
    for(let i=0;i<count;i++){const id=expected[24*i];if(!groups.has(id))groups.set(id,[]);groups.get(id).push(i);}
    for(let i=0;i<count;i++){
     const offset=24*i,body=actual[offset],triangle=actual[offset+1];
     check(body<f.proxies&&triangle<f.proxies,'proxy identities');
     const scale=Math.max(...geometry.slice(4*body,4*body+3),1e-6);
     const match=(groups.get(body)||[]).find(j=>{
      if(matched.has(j)||triangle!==expected[24*j+1]||actual[offset+2]!==expected[24*j+2]||actual[offset+3]!==expected[24*j+3])return false;
      for(let k=0;k<4;k++)if(actual[offset+4+k]!==expected[24*j+4+k])return false;
      for(let r=2;r<6;r++)for(let k=0;k<4;k++){
       if(r===4&&k===3){if(actual[offset+4*r+k]!==1)return false;continue;}
       const dimensioned=r===4||(r===2&&k===3)||(r===3&&k===3);
       const got=a[offset+4*r+k],want=ref[24*j+4*r+k],tolerance=r===5?3e-4*scale+4e-6*Math.abs(want):3e-4*(dimensioned?scale:1);
       if(!Number.isFinite(got)||Math.abs(got-want)>tolerance)return false;
      }
      return true;
     });
     check(match!==undefined,`contact ${i} on ${body}/${triangle} differs from CPU manifold`);matched.add(match);
     if(!f.motionError)for(let k=0;k<8;k++){const v=motion[8*i+k],e=motionExpected[8*match+k];check(Number.isFinite(v)&&Math.abs(v-e)<.002+.0002*Math.abs(e),'surface velocity/spin/response matches CPU');}
     if(f.demCase===76&&op){
      const h=floats(contactHistory),e=floats(window.computeSurfaceHistoryExpected);
      for(let k=0;k<8;k++)check(Number.isFinite(h[8*i+k])&&Math.abs(h[8*i+k]-e[8*match+k])<1e-5+.0002*Math.abs(e[8*match+k]),'late invalid key preserves accepted history');
     }
     if(f.demCase&&!m[2]){
      const expectedKeys=window.computeSurfaceKeyExpected,eh=window.computeSurfaceHistoryExpected,hf=floats(contactHistory),ef=floats(eh);
      for(let k=0;k<12;k++)check(contactKeys[12*i+k]===expectedKeys[12*match+k],'canonical generation-aware surface key');
      for(let k=0;k<8;k++){
       if(k===3)check(contactHistory[8*i+k]===eh[8*match+k],'surface history activity');
       else check(Number.isFinite(hf[8*i+k])&&Math.abs(hf[8*i+k]-ef[8*match+k])<1e-5+.0002*Math.abs(ef[8*match+k]),'surface accepted history matches CPU');
      }

      const values=[...dk.slice(8*i,8*i+8),...dm.slice(8*i,8*i+8),...dr.slice(4*i,4*i+4),...df.slice(4*i,4*i+4)];
      for(let k=0;k<24;k++){const v=values[k],e=de[24*match+k];check(Number.isFinite(v)&&Math.abs(v-e)<.002+.0002*Math.abs(e),'surface DEM inputs, stability response and law match CPU');}
     }
     check(a[offset+8]>=0&&a[offset+9]>=0&&a[offset+10]>=0&&Math.abs(a[offset+8]+a[offset+9]+a[offset+10]-1)<1e-4,'barycentric weights');
     check(Math.abs(a[offset+12]**2+a[offset+13]**2+a[offset+14]**2-1)<2e-4,'unit normal');
     const sample=actual[offset+4],p=Array.from(state.slice(4*sample,4*sample+3));
     const q=Array.from(state.slice(4*(sampleCapacity+sample),4*(sampleCapacity+sample)+4));
     const local=Array.from(a.slice(offset+16,offset+19)),surface=Array.from(a.slice(offset+20,offset+23));
     if(!m[2]){
      const force=f.demCase?Array.from(df.slice(4*i,4*i+3)):c===55?[0,0,0]:[1.25,-.75,2];let sum=[0,0,0],moment=[0,0,0];
      for(let k=0;k<4;k++){
       const j=4*i+k,owner=actual[offset+4+k],l=Array.from(linear.slice(4*j,4*j+3)),t=Array.from(angular.slice(4*j,4*j+3));
       check(keys[4*j]===owner&&keys[4*j+1]===j&&keys[4*j+2]===0&&keys[4*j+3]===0,'reaction owner keys');
       const wantL=k?mul(force,-a[offset+7+k]):force,wantT=k?[0,0,0]:cross(add(surface,mul(p,-1)),force);
       for(let d=0;d<3;d++){
        ownerForces[3*owner+d]+=wantL[d];ownerTorques[3*owner+d]+=wantT[d];
        check(Number.isFinite(l[d])&&Math.abs(l[d]-wantL[d])<1e-5,'reaction force');
        check(Number.isFinite(t[d])&&Math.abs(t[d]-wantT[d])<1e-4*(1+Math.abs(wantT[d])),'reaction torque');
       }
       check(linear[4*j+3]===0&&angular[4*j+3]===0,'reaction reserved words');
       if(f.demCase&&!(f.demCase===85&&op)&&sampleMotion[4*owner+3]>0&&(k===0||a[offset+7+k]>0)){
        ownerStability[3*owner]+=dr[4*i];ownerStability[3*owner+1]+=dr[4*i+1];
       }
       sum=add(sum,l);moment=add(moment,add(t,cross(Array.from(state.slice(4*owner,4*owner+3)),l)));
      }
      check(Math.hypot(...sum)<1e-5,'linear momentum balance');
      check(Math.hypot(...moment)<.003*(1+Math.hypot(...surface)),'world angular momentum balance');
     }
     const rigid=add(p,rotate(q,local));let reconstructed=[0,0,0];
     for(let k=0;k<3;k++){
      const node=actual[offset+5+k];
      reconstructed=add(reconstructed,mul(Array.from(state.slice(4*node,4*node+3)),a[offset+8+k]));
     }
     for(let k=0;k<3;k++){
      const tolerance=3e-4*scale+4e-6*Math.max(Math.abs(p[k]),Math.abs(surface[k]));
      check(Math.abs(reconstructed[k]-surface[k])<=tolerance,'surface witness reconstructs from GPU state');
      check(Math.abs(rigid[k]-reconstructed[k]-a[offset+12+k]*a[offset+11])<=tolerance,'contact witnesses reproduce signed gap');
     }
    }
       if(!m[2]){
     const lf=floats(await audit.read('physics-state-surface-reaction-owner-forces')),af=floats(await audit.read('physics-state-surface-reaction-owner-torques')),kd=floats(await audit.read('physics-state-surface-reaction-owner-stability'));
     for(let i=0;i<sampleCapacity;i++){
      for(let k=0;k<3;k++){
       const l=lf[4*i+k],a=af[4*i+k],el=ownerForces[3*i+k],ea=ownerTorques[3*i+k];
       check(Number.isFinite(kd[4*i+k])&&Math.abs(kd[4*i+k]-ownerStability[3*i+k])<.001*(1+Math.abs(ownerStability[3*i+k])),'reduced dynamic-owner stiffness/damping');
       check(Number.isFinite(l)&&Math.abs(l-el)<.001*(1+Math.abs(el)),'reduced owner force');
       check(Number.isFinite(a)&&Math.abs(a-ea)<.001*(1+Math.abs(ea)),'reduced owner torque');
      }
      check(lf[4*i+3]===0&&af[4*i+3]===0&&kd[4*i+3]===0,'reduced reserved words');
     }
    }
   }
   if(f.demCase&&!f.loadError){
    const gf=await audit.read('physics-state-surface-load-grains'),nf=await audit.read('physics-state-surface-load-forces'),nk=await audit.read('physics-state-surface-load-stability');
    const lf=await audit.read('physics-state-surface-reaction-owner-forces'),tf=await audit.read('physics-state-surface-reaction-owner-torques'),kd=await audit.read('physics-state-surface-reaction-owner-stability');
    const gm=await audit.read('physics-state-surface-load-grain-map'),nm=await audit.read('physics-state-surface-load-node-map');
    const same=(out,offset,src,owner)=>{for(let k=0;k<4;k++)check(out[offset+k]===(!m[2]&&owner<m[3]?src[4*owner+k]:0),'routed solver load');};
    for(let i=0;i<gm.length/4;i++){const owner=gm[4*i];same(gf,12*i,lf,owner);same(gf,12*i+4,tf,owner);same(gf,12*i+8,kd,owner);}
    for(let i=0;i<nm.length/4;i++){const owner=nm[4*i];same(nf,4*i,lf,owner);same(nk,4*i,kd,owner);}
   }
   if(op)check((await read('stats'))[0]===(f.error?0:f.before),'resident prior count');
   return {c,op,contacts:m[1],...audit.results.at(-1)};
  });
  for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[field],0,JSON.stringify(report));
  assert(report.dispatches>0);reports.push(report);
  if(op===2)console.log(`GPU surface narrowphase case ${c} passed: ${JSON.stringify(report)}`);
 }
 return reports;
};
