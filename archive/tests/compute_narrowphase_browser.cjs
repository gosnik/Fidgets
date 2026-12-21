// Paused parity against the separately compiled retained CPU collision routines.
// The oracle is computed before audit.begin, never from GPU output or in production.
const assert=require('node:assert/strict');
module.exports=async function checkNarrowphase(page) {
  const reports=[];
  for(let c=0;c<42;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_narrow_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computeNarrowResult);
    const report=await page.evaluate(async()=>{
      const {testCase:c,operation:op,capacity:cap,contacts:label,diagnostics:diagLabel}=window.computeNarrowResult;
      const audit=window.__computeAudit,meta=await audit.read('physics-state-fixture-meta'),diag=await audit.read(diagLabel);
      const expected=new Uint32Array(window.computeNarrowExpected),values=new Float32Array(expected.buffer),count=expected.length/16;
      const check=(ok,why)=>{if(!ok) throw Error(`narrow c=${c} op=${op}: ${why}`);};
      let input=c===0?0:c===14?64:c===15?127:c===16?128:[17,20].includes(c)?129:c===18?16385:[19,33].includes(c)?65537:1;
      let proxies=2*input,samples=proxies;
      if(c===21) input++;
      if(c===22) proxies=2*cap+1;
      if(c===23) samples=2*cap+1;
      const error=[21,22,23].includes(c)?1:[24,25,31,39].includes(c)?4:c===26?1024:c===27?256:c===32?512:[28,29,30,33,40,41].includes(c)?32:c===34?4096:0;
      check(meta[0]===proxies && meta[3]===samples,'preserved active counts');
      check(meta[2]===error && diag[2]===error,`error flags ${meta[2]}, ${diag[2]} expected ${error}`);
      check(meta[1]===(error?0:count),`contacts ${meta[1]} expected ${error?0:count}`);
      check(diag[0]===(!error || (error===512 && op===0)?count:0) && diag[1]===(c===32?1:Math.min(262144,cap*4)),`required contact pool: ${Array.from(diag)}, expected contacts ${count}, capacity ${cap}`);
      check(diag[3]===input || (op===2 && !error && diag[3]<input),'resident candidate input count');
      if(!error) {
        const actual=await audit.read(label),floats=new Float32Array(actual.buffer),groups=new Map(),matched=new Set();
        for(let i=0;i<count;i++) {
          const id=expected[i*16];if(!groups.has(id)) groups.set(id,[]);groups.get(id).push(i);
        }
        for(let i=0;i<count;i++) {
          const offset=16*i,a=actual[offset],b=actual[offset+1];
          check(a%2===0 && b===a+1 && b<proxies && actual[offset+3]===0,'canonical contact participants');
          check(actual[offset+7]===0 && actual[offset+11]===0,'witness padding');
          let norm=0,gap=0;
          for(let k=0;k<3;k++) {const n=floats[offset+12+k];norm+=n*n;gap+=(floats[offset+8+k]-floats[offset+4+k])*n;}
          check(Math.abs(norm-1)<2e-4 && Math.abs(gap-floats[offset+15])<1e-3,'unit normal and signed separation');
          const match=(groups.get(a)||[]).find(j=>{
            if(matched.has(j)) return false;
            for(let r=1;r<4;r++) for(let k=0;k<4;k++) {
              const got=floats[offset+4*r+k],ref=values[j*16+4*r+k];
              const tolerance=r===3?1e-3:2e-4+4e-6*Math.abs(ref);
              if(!Number.isFinite(got) || Math.abs(got-ref)>tolerance) return false;
            }
            return true;
          });
          check(match!==undefined,`contact ${i} on proxies ${a}/${b} differs from retained CPU manifold`);
          matched.add(match);
        }
      }
      if(op) {
        const stats=await audit.read('physics-state-fixture-move-stats');
        check(stats[0]===(error || c===35?0:count),'device-captured previous contact count');
        if(c===35) check(meta[1]===1,'GPU motion creates contact');
      }
      return {c,op,contacts:meta[1],...audit.results.at(-1)};
    });
    for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
    assert(report.dispatches>0,'Narrowphase must execute on GPU');
    reports.push(report);
    if(op===2) console.log(`GPU narrowphase case ${c} passed`);
  }
  return reports;
};
