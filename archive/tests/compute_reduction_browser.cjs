// Called by compute_browser.cjs with its capture/audit installed. Independent JS
// reference uses double sums of the prescribed FP32 inputs, never a GPU CPU mirror.
const assert=require('node:assert/strict');
module.exports=async function checkReductions(page) {
  const reports=[];
  for(let c=0;c<102;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_reduction_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computeReductionResult);
    const report=await page.evaluate(async()=>{
      const {testCase:testCase,operation:op,capacity:cap,segments:segmentLabel,sums:sumLabel}=window.computeReductionResult;
      const c=testCase%34;
      const audit=window.__computeAudit,meta=await audit.read('physics-state-fixture-meta');
      const check=(ok,why)=>{if(!ok) throw Error(`reduction c=${c} op=${op}: ${why}`);};
      const counts=[0,1,127,128,129,16383,16384,16385,65537,65537,65537,65537,65537,129,129,129,129,129,129,65538,65537,65536,129,130,65537,1,129,129,2,2,2,2,2,2];
      const count=testCase<34?counts[c]:c===19?cap+1:Math.min(counts[c],cap),error=c===14||c===22?4:c===15||c===16?8:c===17||c===23||c===29||c===33?16:c===18?128:c===19?1:c===27?28:0;
      check(meta[0]===count && meta[3]===0x12345678,'preserved metadata');
      check(meta[2]===error,`error flags ${meta[2]} expected ${error}`);
      const expected=[],keys=[],values=[];
      let maximumError=0;
      if(!error) {
        for(let i=0;i<count;i++) {
          const index=c===25?cap-1:(i*17)%count;
          let key=Math.floor(i/129);
          if(c<=4 || c===8 || c===24 || c>=28) key=0xffffffff;
          if(c===9 || c===26) key=i%7;
          if(c===10) key=0xffffffff-i;
          if(c===11) key=i<127?0:i<129?1:i<16383?2:i<16385?3:4;
          if(c===12) key=((Math.imul(i,1664525)+1013904223)>>>0)%257;
          if(c===20) key=i%13;
          if(c===21) key=(Math.floor(index/2)%61)+(index%2);
          let value=[(index%257-128)/97,(index%61-30)/31,((index*13)%101-50)/113,.125].map(Math.fround);
          if(c===20) value[0]=Math.fround((index%4<2?1000:-1000)+(index%7)/8192);
          if(c===21) {
            const p=Math.floor(index/2),sign=index%2?-1:1;
            value=[sign*(p%257-128)/97,sign*(p%61-30)/31,sign*((p*13)%101-50)/113,sign*.125].map(Math.fround);
          }
          if(c===24) value=[index===0?(2-2**-23)*2**127:0,0,0,0];
          if(c===26) value=[0,0,0,0];
          if(c===28) value=[(2-2**-23)*2**126,0,0,0];
          if(c===30) value=[(index===0?1:-1)*(2-2**-23)*2**127,0,0,0];
          if(c===31) value=[0,0,0,0];
          if(c===32) value=[index===0?2**-126:-(2**-126+2**-149),0,0,0];
          values[index]=value;keys.push([key,index]);
        }
        if(op) keys.sort((a,b)=>a[0]-b[0]);
        for(let i=0;i<count;i++) {
          if(i===0 || keys[i][0]!==keys[i-1][0]) expected.push({descriptor:[keys[i][0],i,0,0],sum:[0,0,0,0],magnitude:[0,0,0,0]});
          const segment=expected.at(-1);segment.descriptor[2]++;
          for(let k=0;k<4;k++) {const v=values[keys[i][1]][k];segment.sum[k]+=v;segment.magnitude[k]+=Math.abs(v);}
        }
      }
      check(meta[1]===expected.length,`resident segment count ${meta[1]} expected ${expected.length}`);
      if(!error) {
        const descriptors=await audit.read(segmentLabel),bits=await audit.read(sumLabel),actual=new Float32Array(bits.buffer),net=[0,0,0,0];
        for(let i=0;i<expected.length;i++) for(let k=0;k<4;k++) {
          check(descriptors[i*4+k]===expected[i].descriptor[k],`segment ${i} range component ${k}`);
          const v=actual[i*4+k],error=Math.abs(v-expected[i].sum[k]);
          const bound=Math.max(2e-6,32*2**-23*expected[i].magnitude[k]);
          check(Number.isFinite(v) && error<=bound,`segment ${i} sum ${k}: ${v} expected ${expected[i].sum[k]}, error ${error}, bound ${bound}`);
          if([24,26,28,30].includes(c)) check(error===0,'exact representable boundary / zero result');
          if(c===31 || c===32) check(v===0,'defined flush-to-zero policy');
          maximumError=Math.max(maximumError,error);net[k]+=v;
        }
        if(c===21) for(const v of net) check(Math.abs(v)<.01,'paired contribution net conservation');
      }
      return {c,op,capacity:cap,maximumError,...audit.results.at(-1)};
    });
    for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
    assert(report.dispatches>0,'Reduction must execute on GPU');
    if(op===0) {
      let levels=1,n=report.capacity;
      while(n>128) {n=Math.ceil(n/128);levels++;}
      assert.equal(report.dispatches,report.capacity<=16384?3:3*levels+2,'Gather is fused into the leaf scan');
    }
    reports.push(report);
    if(op===2) console.log(`GPU reduction case ${c} passed`);
  }
  return reports;
};
