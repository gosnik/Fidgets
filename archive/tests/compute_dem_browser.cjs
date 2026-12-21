const assert=require('node:assert/strict');
module.exports=async function checkDem(page){const reports=[];
 for(let c=0;c<20;c++)for(let op=0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_dem_run(c,op),{c,op});await page.waitForFunction(()=>window.computeDemResult);
  const report=await page.evaluate(async()=>{const {testCase:c,operation:op,capacity:n,error}=window.computeDemResult,expected=window.computeDemExpected,audit=window.__computeAudit;
   const meta=await audit.read('physics-state-fixture-dem-metadata'),history=await audit.read('physics-state-fixture-dem-history'),forces=await audit.read('physics-state-dem-forces'),diagnostics=await audit.read('physics-state-dem-diagnostics');
   const check=(ok,why)=>{if(!ok)throw Error(`DEM c=${c} op=${op}: ${why}`);},floats=a=>new Float32Array(new Uint32Array(a).buffer);
   check(meta[2]===error,`acceptance ${meta[2]} vs ${error}`);const h=floats(history),eh=floats(expected.history),f=floats(forces),ef=floats(expected.force),d=floats(diagnostics),ed=floats(expected.diagnostics);
   for(let i=0;i<history.length;i++)if(error)check(history[i]===expected.history[i],'rejected history changed');else if(i%4===3)check(history[i]===expected.history[i],'history flags/padding');else check(Number.isFinite(h[i])&&Math.abs(h[i]-eh[i])<2e-6+2e-5*Math.abs(eh[i]),`history ${i}: ${h[i]} vs ${eh[i]}`);
   if(!error){for(let i=0;i<forces.length;i++)check(Number.isFinite(f[i])&&Math.abs(f[i]-ef[i])<2e-5+2e-5*Math.abs(ef[i]),`force ${i}: ${f[i]} vs ${ef[i]}`);
    for(let i=0;i<n;i++){check(Math.abs(d[4*i]-ed[4*i])<1e-5+2e-5*Math.abs(ed[4*i]),'elastic energy');for(let k=1;k<4;k++)check(diagnostics[4*i+k]===expected.diagnostics[4*i+k],'Coulomb branch/padding');}}
   return {c,op,capacity:n,...audit.stats};});
  for(const key of ['allocations','uploads','maps','readbacks','waits','uniformBytes'])assert.equal(report[key],0,`DEM runtime ${key}`);assert(report.dispatches>0);reports.push(report);if(op===2)console.log(`GPU DEM case ${c} passed`);
 }return reports;};
