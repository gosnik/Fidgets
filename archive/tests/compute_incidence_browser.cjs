// Paused oracle comparison and independent checks of actual device incidence.
const assert=require('node:assert/strict');
module.exports=async function checkIncidence(page){
 const reports=[],first=Number(process.env.FIDGETS_INCIDENCE_FIRST_CASE||0);
 assert(Number.isInteger(first)&&first>=0&&first<40,'Invalid incidence first case');
 for(let c=first;c<40;c++)for(let op=0;op<3;op++){
  await page.evaluate(({c,op})=>Module._compute_incidence_run(c,op),{c,op});
  await page.waitForFunction(()=>window.computeIncidenceResult);
  const report=await page.evaluate(async()=>{
   const result=window.computeIncidenceResult,{testCase:c,operation:op}=result;
   const f=window.computeIncidenceConfig,r=window.computeIncidenceExpected,audit=window.__computeAudit;
   const read=name=>audit.read(`physics-state-fixture-incidence-${name}`);
   const m=await read('meta'),d=await audit.read('physics-state-incidence-diagnostics');
   const check=(ok,why)=>{if(!ok)throw Error(`incidence c=${c} op=${op}: ${why}`);};
   check(m[0]===f.nodes&&m[3]===0x87654321&&m[2]===f.error&&m[1]===(f.error?0:r.colorCount),`metadata ${Array.from(m)}, expected error ${f.error}`);
   check(d[0]===f.count&&d[3]===f.error,'constraint count and errors');
   if(!f.error){
    const colors=await audit.read(result.colors),arcs=await audit.read(result.incidence),ranges=await audit.read(result.ranges);
    const nodes=await read('nodes'),topology=await read('topology');
    check(d[1]===r.writable&&d[2]===r.rounds,'writable count and rounds');
    for(let k=0;k<r.colors.length;k++)check(colors[k]===r.colors[k],`CPU priority color/round word ${k}: ${colors[k]} != ${r.colors[k]}`);
    for(let k=0;k<r.incidence.length;k++)check(arcs[k]===r.incidence[k],`stable incidence word ${k}`);
    for(let k=0;k<r.ranges.length;k++)check(ranges[k]===r.ranges[k],`CPU range word ${k}`);
    let visited=0,expectedVisits=0;
    for(let n=0;n<f.nodeCapacity;n++){
     const start=ranges[4*n],end=ranges[4*(f.nodeCapacity+n)],used=new Set();
     check(start<=end&&end<=4*f.count,'bounded range');
     if(n>=f.nodes||nodes[4*n]===0)check(start===0&&end===0,'fixed/inactive node has no write incidence');
     for(let j=start;j<end;j++){
      const slot=arcs[4*j+1],local=arcs[4*j+2];
      check(arcs[4*j]===n&&slot<f.count&&local<4&&arcs[4*j+3]===0,'range ownership');
      check(topology[4*slot+local]===n,'incidence reconstructs device topology');
      const color=colors[4*slot];check(color<r.colorCount&&!used.has(color),'no shared writable node within a color');used.add(color);visited++;
     }
    }
    for(let i=0;i<f.count;i++){
     let writable=false;for(let k=0;k<4;k++){const n=topology[4*i+k];if(n!==0xffffffff&&nodes[4*n]){writable=true;expectedVisits++;}}
     check(colors[4*i+1]===Number(writable)&&(writable||colors[4*i]===0xffffffff),'empty/fixed constraint mask');
    }
    check(visited===expectedVisits,'every writable incidence has one owner');
   }
   if(op){const stats=await read('stats');check(stats[0]===f.beforeColors&&stats[1]===f.beforeError,'device rebuild statistics');}
   if(op===2&&[28,29,31].includes(c))check(m[1]>f.beforeColors,'device edit changes conflict coloring');
   return {c,op,colors:m[1],rounds:d[2],...audit.results.at(-1)};
  });
  for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[field],0,JSON.stringify(report));
  assert(report.dispatches>0);reports.push(report);
  if(op===2)console.log(`GPU incidence case ${c} passed: ${JSON.stringify(report)}`);
 }
 return reports;
};
