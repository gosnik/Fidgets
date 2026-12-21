// Geometry oracle: prescribed FP32 state, double rotated corners / swept envelopes.
const assert=require('node:assert/strict');
module.exports=async function checkBounds(page) {
  const reports=[];
  for(let c=0;c<41;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_bounds_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computeBoundsResult);
    const report=await page.evaluate(async()=>{
      const {testCase:c,operation:op,capacity:cap,minimum:lowLabel,maximum:highLabel,pairs:pairLabel}=window.computeBoundsResult;
      const audit=window.__computeAudit,meta=await audit.read('physics-state-fixture-meta');
      const check=(ok,why)=>{if(!ok) throw Error(`bounds c=${c} op=${op}: ${why}`);};
      let count=c===0?0:c===10?127:c===11?128:[12,15,40].includes(c)?129:c===13?16385:[14,37].includes(c)?65537:1;
      let samples=count*3;
      if(c===26) count++;
      if(c===27) samples=cap*3+1;
      const error=c===16?256:[17,18,19].includes(c)?4:([20,21,22,23,24,25,29,31,37].includes(c))?32:[26,27].includes(c)?1:c===28?512:0;
      const pairs=c===40 && op===2?64:0;
      check(meta[0]===count && meta[3]===samples,'preserved input counts');
      check(meta[2]===error,`errors ${meta[2]} expected ${error}`);
      check(meta[1]===(error?0:op===2?pairs:count),`output count ${meta[1]}`);
      if(!error) {
        const loBits=await audit.read(lowLabel),hiBits=await audit.read(highLabel);
        const lows=new Float32Array(loBits.buffer),highs=new Float32Array(hiBits.buffer);
        for(let i=0;i<count;i++) {
          const kind=c>=10 && c<=15?i%4:[2,3,7,21,22,24,34,39].includes(c)?1:[4,8,18,33,38].includes(c)?2:[5,9,19].includes(c)?3:0;
          const swept=(c>=6 && c<=9)||c===29||(c>=10 && c<=15 && i%7===0);
          const vertices=kind===2?3:kind===3?2:1;
          let g=kind===1?[.75,.375,.125,.03125]:[.25,0,0,.03125];
          if(c===40) g=[.5,0,0,0];
          if(c===32) g[0]=2**60;
          if(c===33) g=[0,0,0,0];
          if(c===35) g[3]=0;
          if(c===36) g=[2**-149,0,0,0];
          let low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
          for(let j=0;j<vertices;j++) {
            const x=c===40?Math.floor(i/2)*5+(i%2)*2:(i%101)*6;
            let p=[x+(j===1?.75:0),(c===40?0:(Math.floor(i/101)%101)*6)+(j===2?.75:0),Math.floor(i/10201)*6];
            let old=[p[0],p[1]-.5,p[2]];
            if(c===32) p=[2**60,-(2**60),0];
            if(c===33) p=[0,0,0];
            if(c===36) p=[2**-149,-(2**-149),0];
            if(c===40 && op===2 && i%2===0) {p[0]+=1.25;old[0]+=1.25;}
            for(let k=0;k<3;k++) {
              low[k]=Math.min(low[k],p[k]);high[k]=Math.max(high[k],p[k]);
              if(swept) {low[k]=Math.min(low[k],old[k]);high[k]=Math.max(high[k],old[k]);}
            }
          }
          let extent=[0,0,0];
          if(kind===0 || kind===3) extent.fill(g[0]);
          if(kind===1 && swept) extent.fill(Math.hypot(...g.slice(0,3)));
          if(kind===1 && !swept) {
            let q=c===2?[0,0,0,1]:[.2,-.3,.4,.5].map(Math.fround);
            if(c===34) q=[1e30,-2e30,3e30,4e30].map(Math.fround);
            if(c===39) q=[1e-30,-2e-30,3e-30,4e-30].map(Math.fround);
            const norm=Math.hypot(...q);q=q.map(v=>v/norm);
            const [x,y,z,w]=q;
            for(let corner=0;corner<8;corner++) {
              const a=(corner&1?1:-1)*g[0],b=(corner&2?1:-1)*g[1],d=(corner&4?1:-1)*g[2];
              const dot=x*a+y*b+z*d,s=w*w-x*x-y*y-z*z;
              const v=[s*a+2*x*dot+2*w*(y*d-z*b),s*b+2*y*dot+2*w*(z*a-x*d),s*d+2*z*dot+2*w*(x*b-y*a)];
              for(let k=0;k<3;k++) extent[k]=Math.max(extent[k],Math.abs(v[k]));
            }
          }
          extent=extent.map(v=>v+g[3]);
          const magnitude=Math.max(...low.map(Math.abs),...high.map(Math.abs));
          const tolerance=(magnitude+Math.max(...extent))*128*2**-23+4*2**-126;
          check(loBits[i*4+3]===0 && hiBits[i*4+3]===0,'valid per-proxy flags');
          for(let k=0;k<3;k++) {
            const a=lows[i*4+k],b=highs[i*4+k],exactLow=low[k]-extent[k],exactHigh=high[k]+extent[k];
            check(Number.isFinite(a) && Number.isFinite(b),'finite bounds');
            check(a<=exactLow && b>=exactHigh,`proxy ${i} axis ${k} lost geometry: ${a}, ${b}; expected envelope ${exactLow}, ${exactHigh}`);
            check(exactLow-a<=tolerance && b-exactHigh<=tolerance,`proxy ${i} axis ${k} exceeded padding budget`);
          }
        }
        if(pairs) {
          const actual=await audit.read(pairLabel),seen=new Set();
          for(let i=0;i<pairs;i++) {
            const a=actual[i*4],b=actual[i*4+1];
            check(a%2===0 && b===a+1 && a<128 && actual[i*4+2]===0 && actual[i*4+3]===0 && !seen.has(a),'state-to-bounds-to-pairs graph');
            seen.add(a);
          }
        }
      }
      if(op===2) {
        const stats=await audit.read('physics-state-fixture-move-stats');
        check(stats[0]===0 && stats[1]===meta[1] && stats[2]===meta[2],'GPU state motion before/after counts');
      }
      return {c,op,...audit.results.at(-1)};
    });
    for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
    assert(report.dispatches>0,'Bounds must execute on GPU');
    reports.push(report);
    if(op===2) console.log(`GPU bounds case ${c} passed`);
  }
  return reports;
};
