const assert=require('node:assert/strict');
module.exports=async function checkDemHistory(page){const reports=[];
 for(let c=0;c<30;c++)for(let op=0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_dem_history_run(c,op),{c,op});await page.waitForFunction(()=>window.computeDemHistoryResult);
  const report=await page.evaluate(async()=>{const r=window.computeDemHistoryResult,audit=window.__computeAudit,e=window.computeDemHistoryExpected;
   const meta=await audit.read('physics-state-fixture-dem-history-meta'),hm=await audit.read('physics-state-dem-history-meta'),keys=await audit.read('physics-state-dem-history-keys'),saved=await audit.read('physics-state-dem-history-saved'),matched=await audit.read('physics-state-fixture-dem-history-probe');
   const check=(ok,why)=>{if(!ok)throw Error(`DEM history c=${r.testCase} op=${r.operation}: ${why}`);};
   check(meta[2]===r.error,`error ${meta[2]} vs ${r.error}`);check(hm[0]===r.count&&hm[1]===0&&hm[2]===0&&hm[3]===0,'accepted history count');check(meta[1]===(r.error?0:r.count)&&meta[3]===0xabcd,'common count/opaque');
   for(let i=0;i<keys.length;i++)check(keys[i]===e.keys[i],`accepted key ${i}`);
   const compare=(actual,expected)=>{const a=new Float32Array(new Uint32Array(actual).buffer),b=new Float32Array(new Uint32Array(expected).buffer);for(let i=0;i<actual.length;i++)if(i%4===3)check(actual[i]===expected[i],'history flags');else check(Number.isFinite(a[i])&&Math.abs(a[i]-b[i])<2e-6+2e-5*Math.abs(b[i]),`history ${i}: ${a[i]} vs ${b[i]}`);};compare(saved,e.saved);if(!r.error)compare(matched,e.matched);
   if(r.error){for(const [actual,label] of [[saved,'before'],[keys,'before-keys'],[hm,'before-meta']]){const before=await audit.read('physics-state-fixture-dem-history-'+label);for(let i=0;i<actual.length;i++)check(actual[i]===before[i],'rejected device history changed');}}
   return {...r,...audit.stats};});
  for(const key of ['allocations','uploads','maps','readbacks','waits','uniformBytes'])assert.equal(report[key],0,`DEM history runtime ${key}`);assert(report.dispatches>0);reports.push(report);if(op===2)console.log(`GPU DEM history case ${c} passed`);
 }return reports;};
