const assert=require('node:assert/strict');
module.exports=async function checkDemNeighbors(page){const reports=[];
 for(let c=0;c<41;c++)for(let op=0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_dem_neighbor_run(c,op),{c,op});await page.waitForFunction(()=>window.computeDemNeighborResult);
  const report=await page.evaluate(async()=>{const r=window.computeDemNeighborResult,audit=window.__computeAudit,expected=window.computeDemNeighborExpected;
   const meta=await audit.read('physics-state-fixture-dem-neighbor-meta'),pairs=await audit.read('physics-state-dem-neighbor-pairs'),diag=await audit.read('physics-state-dem-neighbor-diagnostics');
   const check=(ok,why)=>{if(!ok)throw Error(`DEM neighbours c=${r.testCase} op=${r.operation}: ${why}`);};
   check(meta[0]===r.count&&meta[3]===(r.opaque>>>0),'metadata identity');check(meta[2]===r.error&&diag[2]===r.error,`error ${meta[2]} vs ${r.error}`);check(meta[1]*4===expected.length,`count ${meta[1]} vs ${expected.length/4}`);
   const rows=[];for(let i=0;i<meta[1];i++)rows.push(Array.from(pairs.slice(4*i,4*i+4)));rows.sort((a,b)=>a[0]-b[0]||a[1]-b[1]||a[2]-b[2]||a[3]-b[3]);const flat=rows.flat();for(let i=0;i<flat.length;i++)check(flat[i]===expected[i],`all-pairs oracle at ${i}: ${flat[i]} vs ${expected[i]}`);
   for(const name of ['spheres','ids','filters']){const actual=await audit.read('physics-state-fixture-dem-neighbor-'+name),wanted=window.computeDemNeighborInputs[name];for(let i=0;i<actual.length;i++)check(actual[i]===wanted[i],`${name} input changed at ${i}`);}
   if(r.error&&r.testCase>=30&&r.testCase<=37){const before=await audit.read('physics-state-fixture-dem-neighbor-before-pairs');for(let i=0;i<pairs.length;i++)check(pairs[i]===before[i],'failed search changed old pairs');}
   if(!r.error){const radii=new Float32Array(new Uint32Array(window.computeDemNeighborInputs.spheres).buffer),ids=window.computeDemNeighborInputs.ids;let radius=0;for(let i=0;i<r.count;i++)if(ids[4*i+1])radius=Math.max(radius,radii[4*i+3]);const width=radius?2**Math.ceil(Math.log2(2*radius)):1;check(new Float32Array(new Uint32Array(diag).buffer)[0]===width,'device radius reduction/cell size');}
   return {...r,...audit.stats};});
  for(const key of ['allocations','uploads','maps','readbacks','waits','uniformBytes'])assert.equal(report[key],0,`DEM neighbour runtime ${key}`);assert(report.dispatches>0);reports.push(report);if(op===2)console.log(`GPU DEM neighbour case ${c} passed`);
 }return reports;};
