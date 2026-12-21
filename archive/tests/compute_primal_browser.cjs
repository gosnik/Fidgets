// Paused parity with the retained CPU AVBD primal stage. Neither oracle nor
// staging reads participate in the audited production execution interval.
const assert=require('node:assert/strict');
module.exports=async function checkPrimal(page) {
  const reports=[];
  for(let c=0;c<43;c++) for(let op=0;op<3;op++) {
    await page.evaluate(({c,op})=>Module._compute_primal_run(c,op),{c,op});
    await page.waitForFunction(()=>window.computePrimalResult);
    const report=await page.evaluate(async()=>{
      const {testCase:c,operation:op,capacity:cap,diagnostics:label}=window.computePrimalResult;
      const audit=window.__computeAudit,meta=await audit.read('physics-state-fixture-meta');
      const actual=await audit.read('physics-state-fixture-collider-current'),diag=await audit.read(label);
      const expected=new Uint32Array(window.computePrimalExpected),values=new Float32Array(expected.buffer);
      const floats=new Float32Array(actual.buffer),d=new Float32Array(diag.buffer);
      const check=(ok,why)=>{if(!ok) throw Error(`primal c=${c} op=${op}: ${why}`);};
      const count=[0,39].includes(c)?0:c===9?127:c===10?128:[8,11,14,28,41].includes(c)?129:c===12?16385:[13,29].includes(c)?65537:[15,42].includes(c)?2:1;
      const error=c===15?1:[21,22,23].includes(c)?16384:[26,27].includes(c)?32768:c===28?65536:[16,17,18,19,20,24,25,29,36,38,39,40].includes(c)?8192:c===30?131072:0;
      check(meta[0]===count && meta[3]===count,'preserved active counts');
      check(meta[2]===error,`error ${meta[2]} expected ${error}`);
      check(meta[1]===(error?0:c===42 && op===2?1:count),'published valid count');
      let flags=0;for(let i=0;i<cap;i++) flags|=diag[4*i+3];
      check(flags===error,`diagnostic error reduction ${flags} expected ${error}`);
      check(actual.length===expected.length,'complete pose allocation');
      if(error) {
        for(let i=0;i<actual.length;i++) check(actual[i]===expected[i],`failed batch changed word ${i}`);
      } else for(let i=0;i<cap;i++) {
        const fixed=i>=count || c===7 || (c===8 && i%3===0) || (c===42 && i===1);
        const p=4*i,q=4*(cap+i);
        if(fixed) {
          for(let k=0;k<4;k++) check(actual[p+k]===expected[p+k] && actual[q+k]===expected[q+k],'fixed/inactive pose preserved');
          continue;
        }
        check(actual[p+3]===expected[p+3],'position reserved word');
        for(let k=0;k<3;k++) check(Number.isFinite(floats[p+k]) && Math.abs(floats[p+k]-values[p+k])<=1e-5+5e-6*Math.abs(values[p+k]),`CPU translation at body ${i}`);
        let norm=0,dot=0;
        for(let k=0;k<4;k++) {norm+=floats[q+k]**2;dot+=floats[q+k]*values[q+k];}
        check(Math.abs(norm-1)<2e-5,'unit updated quaternion');
        for(let k=0;k<4;k++) check(Number.isFinite(floats[q+k]) && Math.abs(floats[q+k]-(dot<0?-values[q+k]:values[q+k]))<3e-5,`CPU rotation at body ${i}`);
        check(d[p]<=1e-5 && d[p+1]<=2 && d[p+2]<=.5,'accepted residual and correction budgets');
      }
      if(c===42 && op===2) {
        check(Math.abs(floats[2]-.9)<1e-6 && floats[4*cap+1]>.014 && floats[4*cap+1]<.016,'off-centre GPU load translates and rotates');
        const stats=await audit.read('physics-state-fixture-move-stats');
        check(stats[0]===0x3f800000,'resident pre-load position');
        const contacts=await audit.read('physics-state-narrow-contacts'),contactFloats=new Float32Array(contacts.buffer);
        check(contacts[0]===0 && contacts[1]===1 && Math.abs(contactFloats[15]+.1)<1e-5,'updated pose feeds contact generation');
      }
      return {c,op,bodies:meta[1],...audit.results.at(-1)};
    });
    for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
    assert(report.dispatches>0,'Rigid primal must execute on GPU');
    reports.push(report);
    if(op===2) console.log(`GPU rigid primal case ${c} passed`);
  }
  return reports;
};
