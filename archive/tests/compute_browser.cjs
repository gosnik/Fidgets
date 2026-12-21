const browserLaunch=require('./browser_launch.cjs');
// Explicit paused debug parity. COPY_SRC is added only in this test executable's
// browser harness; normal app buffers and the production residency audit are unchanged.
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const assert=require('node:assert/strict');
const checkReductions=require('./compute_reduction_browser.cjs');
const checkBroadphases=require('./compute_broadphase_browser.cjs');
const checkBounds=require('./compute_bounds_browser.cjs');
const checkNarrowphase=require('./compute_narrowphase_browser.cjs');
const checkSurfaces=require('./compute_surface_browser.cjs');
const checkIncidence=require('./compute_incidence_browser.cjs');
const checkPrimal=require('./compute_primal_browser.cjs');
const checkIntegration=require('./compute_integration_browser.cjs');
const checkSchedule=require('./compute_schedule_browser.cjs');
const checkJoints=require('./compute_joints_browser.cjs');
const checkCache=require('./compute_cache_browser.cjs');
const checkContacts=require('./compute_contacts_browser.cjs');
const checkRigid=require('./compute_rigid_browser.cjs');
const checkWorlds=require('./compute_world_browser.cjs');
const checkDem=require('./compute_dem_browser.cjs');
const checkDemNeighbors=require('./compute_dem_neighbor_browser.cjs');
const checkDemHistory=require('./compute_dem_history_browser.cjs');
const checkDemGrains=require('./compute_dem_grain_browser.cjs');
const checkDemRigid=require('./compute_dem_rigid_browser.cjs');
const checkRigidGrains=require('./compute_rigid_grain_browser.cjs');
const checkElastic=require('./compute_elastic_browser.cjs');
const checkCoupled=require('./compute_coupled_browser.cjs');

(async()=>{
  const [url,chromePath]=process.argv.slice(2);
  assert(url && chromePath,'Usage: node compute_browser.cjs COMPUTE_FIXTURE_URL CHROME_PATH');
  const browser=await chromium.launch(browserLaunch({executablePath:chromePath,headless:process.env.FIDGETS_HEADLESS==='1',args:['--enable-unsafe-webgpu']}));
  try {
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',e=>{errors.push(e.message);console.error(e);});
    page.on('console',m=>{if(process.env.FIDGETS_COMPUTE_TRACE)console.log(`[${m.type()}] ${m.text()}`);if(m.type()==='error') {errors.push(m.text());console.error(m.text());}});
    await page.addInitScript(()=>{
      const audit=window.__computeAudit={buffers:new Map(),active:false,results:[],stats:{}};
      const request=GPUAdapter.prototype.requestDevice;
      GPUAdapter.prototype.requestDevice=function(...args) {
        audit.adapter={vendor:this.info?.vendor,architecture:this.info?.architecture,device:this.info?.device,description:this.info?.description};
        return request.apply(this,args);
      };
      audit.begin=()=>{audit.stats={allocations:0,uploads:0,uniformBytes:0,inputBufferBytes:0,maps:0,readbacks:0,waits:0,dispatches:0,localColorBuilds:0,contactTileSolves:0,contactTileSolves2:0,contactTileSolves4:0,dynamicSurfaceSnapshots:0,incidenceBuilds:0,surfaceSlotSnapshots:0,surfaceSlotBuilds:0,surfaceOwnerBuilds:0};audit.active=true;};
      audit.end=()=>{audit.active=false;audit.results.push({...audit.stats});};
      audit.read=async(label)=>{
        if(audit.active) throw Error('Parity readback must be outside execution');
        const source=audit.buffers.get(label);
        if(!source) throw Error('Missing GPU buffer '+label);
        const staging=audit.device.createBuffer({size:source.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const encoder=audit.device.createCommandEncoder();
        encoder.copyBufferToBuffer(source,0,staging,0,source.size);
        audit.device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const copy=new Uint32Array(staging.getMappedRange()).slice();
        staging.unmap();staging.destroy();return copy;
      };
      const create=GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer=function(desc) {
        if(audit.active) audit.stats.allocations++;
        if(desc.label?.startsWith('physics-state-')) desc={...desc,usage:desc.usage|GPUBufferUsage.COPY_SRC};
        const b=create.call(this,desc);
        if(desc.label?.startsWith('physics-state-')) {audit.buffers.set(desc.label,b);audit.device=this;}
        return b;
      };
      const selectedPipelines=new WeakMap(),setPipeline=GPUComputePassEncoder.prototype.setPipeline;
      GPUComputePassEncoder.prototype.setPipeline=function(p){selectedPipelines.set(this,p.label);return setPipeline.call(this,p);};
      for(const [proto,name,stat] of [
        [GPUQueue.prototype,'writeBuffer','uploads'],[GPUBuffer.prototype,'mapAsync','maps'],
        [GPUCommandEncoder.prototype,'copyBufferToBuffer','readbacks'],
        [GPUQueue.prototype,'onSubmittedWorkDone','waits'],
        [GPUComputePassEncoder.prototype,'dispatchWorkgroups','dispatches'],
        [GPUComputePassEncoder.prototype,'dispatchWorkgroupsIndirect','dispatches']]) {
        const original=proto[name];proto[name]=function(...args){
          if(audit.active) {
            if(name==='dispatchWorkgroupsIndirect')audit.indirectDispatches=(audit.indirectDispatches||0)+1;
            if(name==='dispatchWorkgroups') {
              if(args[0]>1) {
                const label=selectedPipelines.get(this);
                if(label==='rigid_color_solve_tiles_shader')audit.stats.contactTileSolves++;
                if(label==='rigid_color_solve_tiles_2_shader')audit.stats.contactTileSolves2++;
                if(label==='rigid_color_solve_tiles_4_shader')audit.stats.contactTileSolves4++;
              }
              if(selectedPipelines.get(this)==='schedule_local_color_shader')audit.stats.localColorBuilds++;
              if(selectedPipelines.get(this)==='elastic_dynamic_snapshot_shader')audit.stats.dynamicSurfaceSnapshots++;
              if(selectedPipelines.get(this)==='incidence_prepare_shader')audit.stats.incidenceBuilds++;
              if(selectedPipelines.get(this)==='surface_slot_snapshot_shader')audit.stats.surfaceSlotSnapshots++;
              if(selectedPipelines.get(this)==='surface_slot_prepare_shader')audit.stats.surfaceSlotBuilds++;
              if(selectedPipelines.get(this)==='surface_owner_prepare_shader')audit.stats.surfaceOwnerBuilds++;
            }
            if(name==='writeBuffer' && !args[0].label.startsWith('physics-state-')) {
              const elementBytes=args[2].BYTES_PER_ELEMENT || 1;
              const bytes=args[4]!==undefined?args[4]*elementBytes:args[2].byteLength-(args[3]||0)*elementBytes;
              if(args[0].label==='rigid-input-upload')audit.stats.inputBufferBytes+=bytes;
              else audit.stats.uniformBytes+=bytes;
            } else audit.stats[stat]++;
          }
          return original.apply(this,args);
        };
      }
    });
    await page.goto(url);
    await page.waitForFunction(()=>window.computeFixtureReady);
    const results=[];
    const focus=process.env.FIDGETS_COMPUTE_ONLY;
    assert(!focus || ['broadphase','reductions','primitives','rigid_grains','dem_rigid','dem_grains','dem_pipeline','dem_history','dem_neighbors','dem','incidence','surface','narrowphase','primal','integration','schedule','joints','cache','contacts','rigid','world','elastic','coupled'].includes(focus),'Recognised fixture focus');
    for(let c=0;c<(focus&&focus!=='primitives'?0:48);c++) for(let op=0;op<(([8,26,28,29].includes(c)||c>=32) ? 37 : 5);op++) {
      await page.evaluate(({c,op})=>Module._compute_fixture_run(c,op),{c,op});
      await page.waitForFunction(()=>window.computeFixtureResult);
      const report=await page.evaluate(async()=>{
        const {testCase:c,operation:op,label,capacity:cap}=window.computeFixtureResult;
        const audit=window.__computeAudit;
        const read=audit.read;
        const counts=[0,1,127,128,129,16383,16384,16385,65537,65537,65537,65537,65537,65537,65538,129,65537,65537,65537,255,256,257,511,512,513,1023,1024,1025,1024,1024,1025,129,2047,2048,2049,4095,4096,4097,8191,8192,8193,4097,0,8193,4097,31,32,33];
        const count=counts[c],meta=await read('physics-state-fixture-meta');
        let error=(c===15||c===31||c===44?8:0)|(count>cap?1:0),total=0;
        const expected=[];
        const check=(ok,what)=>{if(!ok) throw Error(`case=${c} op=${op}: ${what}`);};
        if(!error) {
          for(let i=0;i<count;i++) {
            let key=((Math.imul(i,1664525)+1013904223)^(i<<16))>>>0,value=i%17,flag=i%3===0?7:0;
            if(c===9||c===29) key=i%7;
            if(c===10) key=(0xffffffff-i)>>>0;
            if(c===11||c===28||c===41) key=0xffffffff;
            if(c===12) flag=0;
            if(c===13) flag=0xffffffff;
            if(c===16) value=i===0?0xffffffff:0;
            if(c===17) value=i===0||i===16384?0x80000000:0;
            if(c===18) value=0xffffffff;
            if(op===0) {expected.push([total>>>0,total>0xffffffff?1:0,0,0]);total+=value;}
            else if((op!==1 && op!==3)||flag) expected.push([key,i,value,flag]);
          }
          if(op===0 && total>0xffffffff) error|=2;
          if(op>=2) {
            const bits=op>=5?op-4:32,mask=bits===32?0xffffffff:2**bits-1;
            expected.sort((a,b)=>((a[0]&mask)>>>0)-((b[0]&mask)>>>0));
          }
        }
        check(meta[2]===error,'sticky error flags');
        check(meta[3]===0x12345678,'reserved metadata');
        check(meta[1]===(error?0:op===0?total:expected.length),`resident output count / total ${Array.from(meta)} expected ${error?0:op===0?total:expected.length}`);
        check(meta[0]===(op===3?(error?0:expected.length):count),'resident promoted count');
        if(!error) {
          const actual=await read(label);
          for(let i=0;i<expected.length;i++) for(let j=0;j<4;j++)
            check(actual[i*4+j]===expected[i][j],`record ${i} component ${j}: ${actual[i*4+j]} != ${expected[i][j]}`);
          if(op===0) for(let i=count;i<cap;i++) check(actual[i*4]===total && actual[i*4+1]===0,'inactive scan lanes');
        }
        return {c,op,capacity:cap,...audit.results.at(-1)};
      });
      for(const field of ['allocations','uploads','uniformBytes','maps','readbacks','waits']) assert.equal(report[field],0,JSON.stringify(report));
      assert(report.dispatches>0,'Actual GPU dispatches required');
      if(report.capacity<=8192 && (op===2 || op===4 || op>=5)) {
        const sortPasses=report.capacity<=2048?1:3+Number(report.capacity>2048)+Number(report.capacity>4096);
        assert.equal(report.dispatches,sortPasses*(op===4?2:1),'Bounded tiled-sort dispatches');
      }
      results.push(report);
      if(op===4) console.log(`GPU primitive case ${c} passed`);
    }
    const reductions=focus && focus!=='reductions'?[]:await checkReductions(page);
    results.push(...reductions);
    const broadphases=focus && focus!=='broadphase'?[]:await checkBroadphases(page);
    results.push(...broadphases);
    const bounds=focus?[]:await checkBounds(page);
    results.push(...bounds);
    const narrowphases=focus && focus!=='narrowphase'?[]:await checkNarrowphase(page);
    results.push(...narrowphases);
    const surfaces=focus && focus!=='surface'?[]:await checkSurfaces(page);
    results.push(...surfaces);
    const incidences=focus && focus!=='incidence'?[]:await checkIncidence(page);
    results.push(...incidences);
    const primals=focus && focus!=='primal'?[]:await checkPrimal(page);
    results.push(...primals);
    const integrations=focus && focus!=='integration'?[]:await checkIntegration(page);
    results.push(...integrations);
    const schedules=focus && focus!=='schedule'?[]:await checkSchedule(page);
    results.push(...schedules);
    const joints=focus && focus!=='joints'?[]:await checkJoints(page);
    results.push(...joints);
    const caches=focus && focus!=='cache'?[]:await checkCache(page);
    results.push(...caches);
    const contacts=focus && focus!=='contacts'?[]:await checkContacts(page);
    results.push(...contacts);
    const rigids=focus && focus!=='rigid'?[]:await checkRigid(page);
    results.push(...rigids);
    const rigidGrains=focus && focus!=='rigid_grains' && focus!=='dem_pipeline'?[]:await checkRigidGrains(page);
    results.push(...rigidGrains);
    const demRigid=focus && focus!=='dem_rigid' && focus!=='dem_pipeline'?[]:await checkDemRigid(page);
    results.push(...demRigid);
    const demGrains=focus && focus!=='dem_grains' && focus!=='dem_pipeline'?[]:await checkDemGrains(page);
    results.push(...demGrains);
    const demHistory=focus && focus!=='dem_history' && focus!=='dem_pipeline'?[]:await checkDemHistory(page);
    results.push(...demHistory);
    const demNeighbors=focus && focus!=='dem_neighbors' && focus!=='dem_pipeline'?[]:await checkDemNeighbors(page);
    results.push(...demNeighbors);
    const dem=focus && focus!=='dem' && focus!=='dem_pipeline'?[]:await checkDem(page);
    results.push(...dem);
    const worlds=focus && focus!=='world'?[]:await checkWorlds(page);
    results.push(...worlds);
    const elastics=focus && focus!=='elastic'?[]:await checkElastic(page);
    results.push(...elastics);
    const coupled=focus && focus!=='coupled'?[]:await checkCoupled(page);
    results.push(...coupled);
    assert.deepEqual(errors,[],'No browser/device validation errors');
    const indirectDispatches=await page.evaluate(()=>window.__computeAudit.indirectDispatches||0);
    if(focus==='world' && ['resident','parallel'].includes(new URL(url).searchParams.get('gpu-policy')))
      assert(indirectDispatches>0,'Resident world must exercise indirect GPU dispatch');
    if(focus==='world' && ['direct','parallel-direct'].includes(new URL(url).searchParams.get('gpu-policy')))
      assert.equal(indirectDispatches,0,'Direct policy must avoid indirect dispatch');
    console.log(JSON.stringify({indirectDispatches,adapter:await page.evaluate(()=>window.__computeAudit.adapter),fixtures:results.length,rigidGrains:rigidGrains.length,demGrains:demGrains.length,demRigid:demRigid.length,demHistory:demHistory.length,demNeighbors:demNeighbors.length,dem:dem.length,reductions:reductions.length,broadphases:broadphases.length,bounds:bounds.length,narrowphases:narrowphases.length,surfaces:surfaces.length,incidences:incidences.length,primals:primals.length,integrations:integrations.length,schedules:schedules.length,joints:joints.length,caches:caches.length,contacts:contacts.length,rigids:rigids.length,worlds:worlds.length,elastics:elastics.length,coupled:coupled.length,dispatches:results.reduce((n,r)=>n+r.dispatches,0),maxUniformUploadBytes:Math.max(...results.map(r=>r.uniformBytes)),allocationsDuringExecution:0,stateUploadsDuringExecution:0,readbacksDuringExecution:0,waitsDuringExecution:0}));
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
