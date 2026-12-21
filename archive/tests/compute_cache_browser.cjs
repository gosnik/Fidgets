// Paused comparisons of resident identity matching, transported history and rollback.
const assert=require('node:assert/strict');
module.exports=async function checkCache(page) {
 const reports=[];
 for(let c=0;c<40;c++)for(let op=0;op<3;op++) {
  await page.evaluate(({c,op})=>Module._compute_cache_run(c,op),{c,op});
  await page.waitForFunction(()=>window.computeCacheResult);
  const report=await page.evaluate(async()=>{
   const {testCase:c,operation:op,capacity:cap,count,error,bodies,historyCount}=window.computeCacheResult;
   const audit=window.__computeAudit,expected=window.computeCacheExpected;
   const meta=await audit.read('physics-state-fixture-meta'),hm=await audit.read('physics-state-contact-cache-history-meta');
   const history=await audit.read('physics-state-contact-cache-history'),working=await audit.read('physics-state-contact-cache-working'),matches=await audit.read('physics-state-contact-cache-matches'),edges=await audit.read('physics-state-contact-cache-edges');
   const floats=a=>new Float32Array(new Uint32Array(a).buffer);
   const check=(ok,why)=>{if(!ok)throw Error(`cache c=${c} op=${op}: ${why}`);};
   check(meta[0]===bodies&&meta[1]===(error?0:bodies)&&meta[2]===error&&meta[3]===0x12345678,`physics gate ${Array.from(meta)}`);
   check(hm[0]===historyCount&&hm[1]===0&&hm[2]===0&&hm[3]===0,'committed history count');
   const compare=(actual,want,n,exact)=>{const a=floats(actual),b=floats(want);
    for(let i=0;i<n;i++)for(let r=0;r<11;r++)for(let k=0;k<4;k++){
     const ix=44*i+4*r+k;
     if(exact||r<2||k===3)check(actual[ix]===want[ix],`exact record ${i}/${r}/${k}: ${actual[ix]} vs ${want[ix]}`);
     else check(Number.isFinite(a[ix])&&Math.abs(a[ix]-b[ix])<2e-5+2e-5*Math.abs(b[ix]),`floating record ${i}/${r}/${k}: ${a[ix]} vs ${b[ix]}`);
    }
   };
   compare(history,expected.history,cap,!!error);
   if(!error){compare(working,expected.working,count,false);const used=new Set(),w=floats(working);
    for(let i=0;i<cap;i++){
     check(matches[4*i]===expected.matches[i]&&matches[4*i+3]===0,`one-to-one CPU match ${i}: ${matches[4*i]} vs ${expected.matches[i]}`);
     if(i>=count)continue;
     const previous=matches[4*i];if(previous!==0xffffffff){check(!used.has(previous),'history cannot have two new owners');used.add(previous);}
     let nn=0,tt=0,nt=0;for(let k=0;k<3;k++){const n=w[44*i+24+k],t=w[44*i+28+k];nn+=n*n;tt+=t*t;nt+=n*t;}
     check(Math.abs(nn-1)<2e-5&&Math.abs(tt-1)<2e-5&&Math.abs(nt)<2e-5,'orthonormal transported frame');
     check(edges[4*i]===working[44*i+4]&&edges[4*i+1]===working[44*i+5]&&edges[4*i+2]===0&&edges[4*i+3]===0,'body graph mapping');
    }
   }
   return {c,op,...audit.results.at(-1)};
  });
  for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits'])assert.equal(report[field],0,JSON.stringify(report));
  assert(report.dispatches>0,'Contact matching must run on GPU');reports.push(report);
  if(op===2)console.log(`GPU contact cache case ${c} passed`);
 }
 return reports;
};
