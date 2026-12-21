// Paused comparison to sequential priority-ordered greedy coloring, plus direct
// edge conflict and adjacency checks. No oracle or staging read enters execution.
const assert=require('node:assert/strict');
module.exports=async function checkSchedule(page) {
  const reports=[];
  for(let c=0;c<37;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_schedule_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computeScheduleResult);
    const report=await page.evaluate(async()=>{
      const {testCase:c,operation:op,capacity:cap,colors:colorLabel,adjacency:arcLabel,ranges:rangeLabel,diagnostics:diagLabel}=window.computeScheduleResult;
      const audit=window.__computeAudit,meta=await audit.read('physics-state-fixture-meta'),diag=await audit.read(diagLabel),expected=window.computeScheduleExpected;
      const check=(ok,why)=>{if(!ok) throw Error(`schedule c=${c} op=${op}: ${why}`);};
      const count=c>=33?[256,257,512,513][c-33]:c===31?64:c===32?2:c===0?0:c===1?1:c===8?32:[9,10].includes(c)?65:c===7?1089:c===11?65537:c===12?131072:c===13?127:c===14?128:c===20?1024:[16,22,23,24,26].includes(c)?2:c===21?130:129;
      const edgeCount=c===31?2016:c===32?1:c<3?0:c===30?(op===2?128:0):c===7?2112:c===8?496:[9,10].includes(c)?2080:c===12?65536:[16,26].includes(c)?65537:c===20?8192:c===22?2:c===4?129:c===21?128:count-1;
      const error=[21,22].includes(c)?1:[23,24,25,26].includes(c)?4:[9,10,28,29,32].includes(c)?262144:c===27?1048576:0;
      check(meta[0]===count && meta[3]===0x12345678,'preserved metadata');
      check(meta[2]===error && meta[1]===(error?0:expected.colorCount),`published schedule ${Array.from(meta)}, expected error ${error}`);
      check(diag[0]===edgeCount && diag[3]===error,'input edge count and diagnostic error');
      if(!error) {
        check(diag[1]===expected.writable && diag[2]===expected.rounds,'device writable count and assignment rounds');
        const colors=await audit.read(colorLabel),arcs=await audit.read(arcLabel),ranges=await audit.read(rangeLabel);
        const vertices=await audit.read('physics-state-fixture-schedule-vertices'),edges=await audit.read('physics-state-fixture-schedule-edges');
        for(let k=0;k<expected.colors.length;k++) check(colors[k]===expected.colors[k],`CPU greedy color/round word ${k}: ${colors[k]} expected ${expected.colors[k]}`);
        for(let k=0;k<expected.ranges.length;k++) check(ranges[k]===expected.ranges[k],`range word ${k}`);
        for(let k=0;k<expected.adjacency.length;k++) check(arcs[k]===expected.adjacency[k],`stable adjacency word ${k}`);
        for(let i=0;i<edgeCount;i++) {
          const a=edges[4*i],b=edges[4*i+1];
          if(vertices[4*a] && vertices[4*b]) check(colors[4*a]!==colors[4*b],`conflicting edge ${a}/${b}`);
        }
        let visited=0;
        for(let i=0;i<cap;i++) {
          const start=ranges[4*i],end=ranges[4*(cap+i)];
          check(start<=end && end<=edgeCount*2,'bounded adjacency range');
          for(let j=start;j<end;j++) {check(arcs[4*j]===i,'range vertex ownership');visited++;}
          if(i>=count || vertices[4*i]===0) check(colors[4*i]===0xffffffff && colors[4*i+1]===0,'non-writable vertex excluded');
        }
        check(visited===edgeCount*2,'every directed edge has one range owner');
      }
      if(op) {
        const stats=await audit.read('physics-state-fixture-move-stats');
        check(stats[0]===(error?0:c===30?1:expected.colorCount) && stats[1]===error,'resident rebuild statistics');
      }
      if(c===32) {
        const pose=await audit.read('physics-state-fixture-collider-current'),velocity=await audit.read('physics-state-fixture-integration-velocity'),stats=await audit.read('physics-state-fixture-move-stats');
        const initial=window.computeSchedulePhysicsInitial;
        for(let k=0;k<pose.length;k++) check(pose[k]===initial.pose[k],'schedule failure holds rigid pose bits');
        for(let k=0;k<velocity.length;k++) check(velocity[k]===initial.velocity[k],'schedule failure holds rigid velocity bits');
        check(new Float32Array(stats.buffer)[2]<-.0009,'device probe saw solved motion before rejection');
      }
      if(c===30 && op===2) check(meta[1]>1 && edgeCount===128,'device edge edit changes conflict schedule');
      return {c,op,capacity:cap,colors:meta[1],rounds:diag[2],...audit.results.at(-1)};
    });
    for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
    assert(report.dispatches>0,'Constraint scheduling must execute on GPU');
    assert.equal(report.localColorBuilds,report.capacity<=512?(op?2:1):0,'Small graphs use one coloring dispatch per build');
    reports.push(report);
    if(op===2) console.log(`GPU constraint schedule case ${c} passed`);
  }
  return reports;
};
