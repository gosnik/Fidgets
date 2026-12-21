// Independent double-precision sweep oracle for the prescribed AABB fixtures.
// Debug reads occur after execution; the audited build never consumes them.
const assert=require('node:assert/strict');
module.exports=async function checkBroadphases(page) {
  const reports=[];
  for(let c=0;c<31;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_broadphase_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computeBroadphaseResult);
    const report=await page.evaluate(async()=>{
      const {testCase:c,operation:op,capacity:cap,pairs:pairLabel,diagnostics:diagLabel}=window.computeBroadphaseResult;
      const audit=window.__computeAudit;
      const meta=await audit.read('physics-state-fixture-meta'),diag=await audit.read(diagLabel);
      const check=(ok,why)=>{if(!ok) throw Error(`broadphase c=${c} op=${op}: ${why}`);};
      const counts=[0,1,2,3,127,128,129,513,16385,65537,256,129,129,129,129,129,256,129,129,129,129,130,129,6,2,2,2,129,257,512,513];
      const count=counts[c],error=c===16?64:c===17?128:[18,19,20,24].includes(c)?32:(c===21||c===30)?1:c===22?256:0;
      const pairCapacity=c===16?64:65536;
      const visitLimit=Math.min(c===17?1:4096,2*2**Math.ceil(Math.log2(cap))-1);
      check(meta[0]===count && meta[3]===0x12345678,'preserved input count and reserved metadata');
      check(meta[2]===error && diag[2]===error,`error flags ${meta[2]}, ${diag[2]} expected ${error}`);
      check(diag[1]===pairCapacity && diag[3]===visitLimit,'capacity and traversal diagnostics');
      function reference(moved) {
        if(error && error!==64) return [];
        const boxes=[];
        const max=(2-2**-23)*2**127,normal=2**-126;
        for(let i=0;i<count;i++) {
          let p=[i*3,0,0],h=[.5,.5,.5],category=1,mask=0xffffffff,group=0;
          if(c>=4 && c<=7) {
            p=[(i*17)%43*.25,(i*13)%37*.25,(i*7)%31*.25];
            h=[(1+i%5)*.25,(1+i%3)*.125,(1+i%7)*.125];
          }
          if(c===2) p[0]=i;
          if(c===10 || (c>=12 && c<=17)) p=[0,0,0];
          if(c===11) p[0]=Math.floor(i/2)*5+(i%2)*2;
          if(c>=28) { p=[Math.floor(i/4)*3,0,0]; h=[.75,.5,.5]; }
          let low=p.map((v,k)=>Math.fround(v-h[k])),high=p.map((v,k)=>Math.fround(v+h[k]));
          if(c===12) {category=1<<(i%3);mask=1<<(Math.floor(i/3)%3);group=i%5===0?7:i%5===1?-7:0;}
          if(c===13) {category=0;mask=0;group=7;}
          if(c===14) group=-7;
          if(c===15) {category=i%2?2:1;mask=2;}
          if(c>=28) {category=1<<(i&1);mask=1<<(i&1);}
          if(c===23) {
            // Outward rounding of subnormal endpoints is the documented proxy
            // contract; using JS doubles keeps this oracle independent of FTZ.
            low=[[-max,-max,-max],[0,0,0],[0,0,0],[-normal,0,0],[max,0,0],[-max,0,0]][i];
            high=[[max,max,max],[0,0,0],[normal,0,0],[0,0,0],[max,0,0],[-max,0,0]][i];
          }
          if(c===25) {low=[0,0,0];high=[0,0,0];}
          if(c===26) {low=[max,max,max];high=[max,max,max];}
          if(moved && i%2===0) {low[0]=Math.fround(low[0]+1.25);high[0]=Math.fround(high[0]+1.25);}
          boxes.push({i,low,high,category,mask,group});
        }
        boxes.sort((a,b)=>a.low[0]-b.low[0]);
        const pairs=[];
        for(let i=0;i<boxes.length;i++) {
          const a=boxes[i];
          for(let j=i+1;j<boxes.length && boxes[j].low[0]<=a.high[0];j++) {
            const b=boxes[j];
            const allowed=a.group!==0 && a.group===b.group?a.group>0:((a.category&b.mask)!==0 && (b.category&a.mask)!==0);
            if(allowed && a.low[1]<=b.high[1] && b.low[1]<=a.high[1] && a.low[2]<=b.high[2] && b.low[2]<=a.high[2])
              pairs.push([Math.min(a.i,b.i),Math.max(a.i,b.i)]);
          }
        }
        return pairs.sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
      }
      const expected=reference(c===11 && op===2);
      check(meta[1]===(error?0:expected.length),`pair count ${meta[1]} expected ${error?0:expected.length}`);
      const required=!error || (error===64 && op===0)?expected.length:0;
      check(diag[0]===required,`required pair count ${diag[0]} expected ${required}`);
      if(!error) {
        const records=await audit.read(pairLabel),actual=[];
        for(let i=0;i<meta[1];i++) {
          const a=records[i*4],b=records[i*4+1];
          check(a<b && b<count && records[i*4+2]===0 && records[i*4+3]===0,'canonical valid pair');
          actual.push([a,b]);
        }
        if(op===0&&cap<=256)window.smallBroadphaseOrder={c,pairs:JSON.stringify(actual)};
        if(op===1&&cap===512&&c<28&&window.smallBroadphaseOrder?.c===c)
          check(JSON.stringify(actual)===window.smallBroadphaseOrder.pairs,'Fused/general pair order');
        if(op===0&&cap<=512&&c>=28)window.smallBroadphaseOrder={c,pairs:JSON.stringify(actual)};
        if(op===1&&cap===1024&&c>=28&&window.smallBroadphaseOrder?.c===c)
          check(JSON.stringify(actual)===window.smallBroadphaseOrder.pairs,'Fused/general pair order');
        actual.sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
        for(let i=0;i<expected.length;i++) check(actual[i][0]===expected[i][0] && actual[i][1]===expected[i][1],`pair ${i} differs from independent sweep`);
      }
      if(op===2) {
        const stats=await audit.read('physics-state-fixture-move-stats');
        check(stats[0]===(error?0:reference(false).length) && stats[1]===meta[1] && stats[2]===meta[2],'GPU before/after graph counts');
        if(c===11) check(stats[0]===0 && stats[1]===64,'GPU motion must change candidate graph');
      }
      return {c,op,pairs:meta[1],...audit.results.at(-1)};
    });
    for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
    assert(report.dispatches>0,'Broadphase must execute on GPU');
    reports.push(report);
    if(op===2) console.log(`GPU broadphase case ${c} passed`);
  }
  return reports;
};
