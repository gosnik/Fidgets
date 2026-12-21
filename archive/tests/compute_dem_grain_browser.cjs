const assert=require('node:assert/strict');
module.exports=async function checkDemGrains(page){const reports=[];
 const first=Number(process.env.FIDGETS_DEM_GRAIN_FIRST_CASE||0);
 assert(Number.isInteger(first)&&first>=0&&first<70,'Valid first grain case');
 for(let c=first;c<70;c++)for(let op=0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_dem_grain_run(c,op),{c,op});await page.waitForFunction(()=>window.computeDemGrainResult,{},{timeout:120000});
  const report=await page.evaluate(async()=>{const r=window.computeDemGrainResult,e=window.computeDemGrainExpected,audit=window.__computeAudit;
   const read=name=>audit.read('physics-state-fixture-dem-grains-'+name),floats=a=>new Float32Array(new Uint32Array(a).buffer);
   const meta=await read('meta'),hm=await audit.read('physics-state-dem-history-meta'),spheres=await read('spheres'),motion=await read('motion'),rotation=await read('rotation'),history=await audit.read('physics-state-dem-history-saved');
   const check=(ok,why)=>{if(!ok)throw Error(`DEM grain c=${r.testCase} op=${r.operation}: ${why}`);};
   check(meta[2]===r.error,`error ${meta[2]} vs ${r.error}`);check(meta[0]===r.count&&meta[1]===(r.error?0:r.count)&&meta[3]===0xabcd,'common metadata');if(!r.error)check(hm[0]===r.contacts,`contacts ${hm[0]} vs ${r.contacts}`);
   const exact=(a,b,why)=>{check(a.length===b.length,why+' count');for(let i=0;i<a.length;i++)check(a[i]===b[i],`${why} at ${i}`);};
   for(const name of ['spheres','motion','rotation','history'])exact(await read('before-'+name),await read('probe-'+name),'prepare changed '+name);
   if(r.error){for(const [actual,name] of [[spheres,'spheres'],[motion,'motion'],[rotation,'rotation'],[history,'history'],[await audit.read('physics-state-dem-history-keys'),'keys'],[hm,'hmeta']])exact(actual,await read('before-'+name),'rejection changed '+name);}
   const compare=(actual,expected,stride,why)=>{const a=floats(actual),b=floats(expected);for(let i=0;i<actual.length;i++){const grain=Math.floor(i/(4*stride));if(grain>=r.count||e.ids[4*grain+1]===0||(r.error&&!r.seed))check(actual[i]===expected[i],why+' inactive/rejected state');else check(Number.isFinite(a[i])&&Math.abs(a[i]-b[i])<=3e-5+3e-5*Math.abs(b[i]),`${why} ${i}: ${a[i]} vs ${b[i]}`);}};
   compare(spheres,e.spheres,1,'position');compare(motion,e.motion,2,'velocity/spin');compare(rotation,e.rotation,1,'orientation');
   const totals=(ps,vs)=>{const p=floats(ps),v=floats(vs),sum=Array(7).fill(0);for(let i=0;i<r.count;i++)if(e.ids[4*i+1])for(let k=0;k<3;k++){const j=(k+1)%3,l=(k+2)%3,mass=v[8*i+3],inertia=v[8*i+7];sum[k]+=v[8*i+k]*mass;sum[k+3]+=(p[4*i+j]*v[8*i+l]-p[4*i+l]*v[8*i+j])*mass+v[8*i+4+k]*inertia;sum[6]+=.5*(v[8*i+k]**2*mass+v[8*i+4+k]**2*inertia);}return sum;};
   if(!r.error){const before=totals(e.initialSpheres,e.initialMotion),after=totals(spheres,motion);if(r.conserves)for(let k=0;k<6;k++)check(Math.abs(before[k]-after[k])<2e-4*(1+Math.abs(before[k])+r.count),'conserved linear/angular momentum');if(r.energy)check(Math.abs(before[6]-after[6])<.005*before[6],'elastic collision energy');}
   return {...r,...audit.stats};});
  for(const key of ['allocations','uploads','maps','readbacks','waits','uniformBytes'])assert.equal(report[key],0,`DEM grain runtime ${key}`);assert(report.dispatches>0);reports.push(report);if(op===2)console.log(`GPU DEM grain case ${c} passed`);
 }return reports;};
