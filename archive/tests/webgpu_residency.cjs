const browserLaunch=require('./browser_launch.cjs');
// Measures actual browser GPU traffic without changing production buffer usage.
// Paused parity readbacks belong in webgpu_parity.cjs, outside this audit.
const {chromium} = require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');

function assertResident(result) {
  assert.equal(result.readMaps, 0, 'GPU readback mapping occurred during simulation');
  assert.equal(result.readbackBytes, 0, 'GPU data was copied to host-readable staging');
  assert.equal(result.queueWaits, 0, 'Host requested GPU queue completion during simulation');
  assert.equal(result.stateUploadBytes, 0, 'Authoritative simulation state was uploaded during steady state');
  assert.equal(result.allocations, 0, 'GPU buffers were allocated during steady state');
  assert(result.dispatches > 0, 'No GPU compute work observed');
}

(async () => {
  const [url, chromePath, output='/tmp/fidgets-residency.json', framesText='600'] = process.argv.slice(2);
  const frames = Number(framesText);
  assert(url && chromePath && Number.isInteger(frames) && frames >= 60,
    'Usage: node webgpu_residency.cjs URL CHROME_PATH [OUTPUT_JSON] [FRAMES>=60]');
  const browser = await chromium.launch(browserLaunch({executablePath:chromePath,
    headless:process.env.FIDGETS_HEADLESS === '1', args:['--enable-unsafe-webgpu']}));
  const reports=[];
  try {
    const scenes=process.env.FIDGETS_RESIDENCY_SCENES ? process.env.FIDGETS_RESIDENCY_SCENES.split(',').map(Number) : [0,13,17,18,19,20];
    assert(scenes.length && scenes.every(scene=>[0,13,17,18,19,20].includes(scene)),'Supported residency scenes');
    for (const scene of scenes) {
      const page=await browser.newPage({viewport:{width:1100,height:800}});
      const errors=[];
      page.on('pageerror', e=>errors.push(e.message));
      page.on('console', m=>{if(m.type()==='error') errors.push(m.text());});
      await page.addInitScript(() => {
        if (!globalThis.GPUDevice) return;
        const buffers=new WeakMap(), pipelines=new WeakMap();
        let device, residentBytes=0, peakBytes=0, recording=false, lastFrame=0, started=0;
        const fresh=()=>({frames:0,dispatches:0,pipelineDispatches:{},renderDraws:{},renderInstances:{},writeBytes:0,writesByBuffer:{},
          stateUploadBytes:0,readMaps:0,readbackBytes:0,queueWaits:0,allocations:0,
          maxUploadBytesPerFrame:0,frameUpload:0,frameMs:[],commandPackets:0,frameCommandPackets:0,pointerPackets:0,framePointerPackets:0,
          maxCommandUploadBytesPerFrame:0});
        let stats=fresh();
        const stateLabels=new Set(['elastic-xpbd-nodes','elastic-xpbd-edges','elastic-xpbd-tets',
          'avbd-cord-nodes','avbd-cord-edges']);
        const isState=label=>stateLabels.has(label) || label.startsWith('physics-state-');
        const audit=globalThis.__residency={
          begin(){stats=fresh();recording=true;lastFrame=0;started=performance.now();},
          report(){return {...stats,frameUpload:undefined,frameCommandPackets:undefined,framePointerPackets:undefined,durationMs:performance.now()-started,device:device ? {
            features:Array.from(device.features),
            limits:Object.fromEntries(['maxBufferSize','maxStorageBufferBindingSize',
              'maxStorageBuffersPerShaderStage','maxComputeInvocationsPerWorkgroup',
              'maxComputeWorkgroupStorageSize','maxComputeWorkgroupsPerDimension'].map(k=>[k,device.limits[k]]))
          }:null,residentBufferBytes:residentBytes,peakBufferBytes:peakBytes};},
          async probeReadback(){
            const source=device.createBuffer({size:16,usage:GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
            const target=device.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
            device.queue.writeBuffer(source,0,new Uint32Array([1,2,3,4]));
            const encoder=device.createCommandEncoder();encoder.copyBufferToBuffer(source,0,target,0,16);
            device.queue.submit([encoder.finish()]);await target.mapAsync(GPUMapMode.READ);
            target.unmap();source.destroy();target.destroy();
          }
        };
        const create=GPUDevice.prototype.createBuffer;
        GPUDevice.prototype.createBuffer=function(desc){
          device=this;const buffer=create.call(this,desc);
          buffers.set(buffer,{size:desc.size,usage:desc.usage,label:desc.label || '(unlabelled)'});
          residentBytes+=desc.size;peakBytes=Math.max(peakBytes,residentBytes);
          if(recording){stats.allocations++;
            if(desc.mappedAtCreation && isState(desc.label || ''))stats.stateUploadBytes+=desc.size;}
          return buffer;
        };
        const destroy=GPUBuffer.prototype.destroy;
        GPUBuffer.prototype.destroy=function(){
          const info=buffers.get(this);
          if(info){residentBytes-=info.size;buffers.delete(this);}
          return destroy.call(this);
        };
        const write=GPUQueue.prototype.writeBuffer;
        GPUQueue.prototype.writeBuffer=function(buffer,offset,data,dataOffset=0,size){
          if(recording){
            const element=data.BYTES_PER_ELEMENT || 1;
            const bytes=size===undefined ? data.byteLength-dataOffset*element : size*element;
            const label=buffers.get(buffer)?.label || '(external)';
            stats.writeBytes+=bytes;stats.frameUpload+=bytes;
            stats.writesByBuffer[label]=(stats.writesByBuffer[label] || 0)+bytes;
            if(isState(label))stats.stateUploadBytes+=bytes;
          }
          return write.apply(this,arguments);
        };
        const map=GPUBuffer.prototype.mapAsync;
        GPUBuffer.prototype.mapAsync=function(mode){
          if(recording && (mode & GPUMapMode.READ)) stats.readMaps++;
          return map.apply(this,arguments);
        };
        const copy=GPUCommandEncoder.prototype.copyBufferToBuffer;
        GPUCommandEncoder.prototype.copyBufferToBuffer=function(source,sourceOffset,target,targetOffset,size){
          if(recording && (buffers.get(target)?.usage & GPUBufferUsage.MAP_READ))stats.readbackBytes+=size;
          return copy.apply(this,arguments);
        };
        const textureCopy=GPUCommandEncoder.prototype.copyTextureToBuffer;
        GPUCommandEncoder.prototype.copyTextureToBuffer=function(source,target){
          if(recording && (buffers.get(target.buffer)?.usage & GPUBufferUsage.MAP_READ))
            stats.readbackBytes+=buffers.get(target.buffer).size;
          return textureCopy.apply(this,arguments);
        };
        const wait=GPUQueue.prototype.onSubmittedWorkDone;
        GPUQueue.prototype.onSubmittedWorkDone=function(){
          if(recording)stats.queueWaits++;
          return wait.apply(this,arguments);
        };
        const bind=GPUComputePassEncoder.prototype.setPipeline;
        GPUComputePassEncoder.prototype.setPipeline=function(pipeline){
          pipelines.set(this,pipeline.label || '(unlabelled)');return bind.apply(this,arguments);
        };
        for(const name of ['dispatchWorkgroups','dispatchWorkgroupsIndirect']){
          const dispatch=GPUComputePassEncoder.prototype[name];
          GPUComputePassEncoder.prototype[name]=function(){
            if(recording){const key=pipelines.get(this) || '(none)';stats.dispatches++;
              if(key.includes('rigid_world_upload')){
                stats.commandPackets++;stats.frameCommandPackets++;
                // A 1,552-byte packet occupies at most 1,792 bytes in the
                // backend's 256-byte-aligned uniform upload arena.
                stats.maxCommandUploadBytesPerFrame=Math.max(stats.maxCommandUploadBytesPerFrame,stats.frameCommandPackets*1792+stats.framePointerPackets*256);
              }
              if(key.includes('pointer_upload')){stats.pointerPackets++;stats.framePointerPackets++;
                stats.maxCommandUploadBytesPerFrame=Math.max(stats.maxCommandUploadBytesPerFrame,stats.frameCommandPackets*1792+stats.framePointerPackets*256);}
              stats.pipelineDispatches[key]=(stats.pipelineDispatches[key] || 0)+1;}
            return dispatch.apply(this,arguments);
          };
        }
        const renderBind=GPURenderPassEncoder.prototype.setPipeline;
        GPURenderPassEncoder.prototype.setPipeline=function(pipeline){pipelines.set(this,pipeline.label || '(unlabelled)');return renderBind.apply(this,arguments);};
        const renderDraw=GPURenderPassEncoder.prototype.draw;
        GPURenderPassEncoder.prototype.draw=function(){
          if(recording){const label=pipelines.get(this)||'(none)';stats.renderDraws[label]=(stats.renderDraws[label]||0)+1;stats.renderInstances[label]=(stats.renderInstances[label]||0)+(arguments[1]??1);}
          return renderDraw.apply(this,arguments);
        };
        const request=globalThis.requestAnimationFrame;
        globalThis.requestAnimationFrame=function(callback){
          return request.call(this,time=>{
            // A test poll and the application can request callbacks for the same
            // presentation timestamp. Count that timestamp once, not as two frames.
            if(recording && time!==lastFrame){stats.frames++;
              if(lastFrame)stats.frameMs.push(time-lastFrame);lastFrame=time;
              stats.maxUploadBytesPerFrame=Math.max(stats.maxUploadBytesPerFrame,stats.frameUpload);
              stats.frameUpload=0;stats.frameCommandPackets=0;stats.framePointerPackets=0;}
            callback(time);
          });
        };
      });
      const target=new URL(url);target.searchParams.set('scene',String(scene));
      await page.goto(target.toString());
      await page.waitForFunction(()=>globalThis.__residency?.report().device);
      await page.waitForTimeout(600);
      const adapter=await page.evaluate(async()=>{
        const adapter=await navigator.gpu.requestAdapter();
        return adapter ? {info:{vendor:adapter.info.vendor,architecture:adapter.info.architecture,
          device:adapter.info.device,description:adapter.info.description},features:Array.from(adapter.features)} : null;
      });
      await page.evaluate(()=>__residency.begin());
      // Drag through the world pointer path; the dedicated pointer test verifies hits.
      await page.mouse.move(scene===0 ? 660 : 550,scene===0 ? 410 : 475);
      await page.mouse.down();await page.mouse.move(730,300,{steps:20});
      await page.waitForTimeout(250);await page.mouse.up();
      if(scene>=17)for(const x of [scene>=19?150:200,75,scene>=19?150:200,75]){
        await page.mouse.click(x,180);await page.waitForTimeout(120);
      }
      await page.waitForFunction(n=>__residency.report().frames>=n,frames,{timeout:Math.max(30000,frames*100)});
      const result=await page.evaluate(()=>__residency.report());
      assertResident(result);
      if(scene>=17)assert(Object.keys(result.pipelineDispatches).some(label=>label.includes('rigid_world_clock')),'Device world clock must execute');
      if(scene>=17){assert(result.pointerPackets>0,'Pointer commands must reach the GPU');assert(result.commandPackets>=4,'Live swing commands must reach the GPU');
        assert(result.maxCommandUploadBytesPerFrame<=16384,'Live command uploads exceeded 16 KiB/frame');}
      if(scene===18||scene===19)assert(Object.entries(result.renderDraws).some(([label,count])=>label.includes('elastic-world-display')&&count>0),'Resident elastic geometry must render');
      if(scene===20){
        const draws=result.renderDraws['grain-world-display'];
        assert(draws>0&&Math.abs(draws-result.frames)<=1,'One grain draw per frame');
        assert.equal(result.renderInstances['grain-world-display'],24*draws,'All grains use one instanced draw');
      }
      assert.deepEqual(errors,[],'Browser validation errors');
      assert.equal(await page.locator('#status').textContent(),'','Runtime reported failure');
      if(scene===17){
        // Separate from frame-time measurements: stall the host for 350 ms,
        // then allow the bounded schedule to drain. A 50/100 ms frame clamp
        // loses dozens of intervals here. Read submission counts, not GPU state.
        await page.evaluate(()=>{
          __residency.begin();const start=performance.now();
          while(performance.now()-start<350){}
        });
        await page.waitForTimeout(600);
        const timing=await page.evaluate(()=>__residency.report());
        assertResident(timing);
        const submitted=Object.entries(timing.pipelineDispatches)
          .filter(([label])=>label.includes('rigid_world_clock')).reduce((sum,[,count])=>sum+count,0);
        const expected=timing.durationMs*120/1000;
        assert(Math.abs(submitted-expected)<=6,
          `Host stall lost elapsed time: ${submitted} submitted intervals, ${expected} expected`);
        result.stallProbe={durationMs:timing.durationMs,submittedIntervals:submitted,
          expectedIntervals:expected,toleranceIntervals:6};
        assert.deepEqual(errors,[],'Browser errors during stall recovery');
      }
      // Prove the detector is live using a separate scratch-buffer transfer.
      await page.evaluate(()=>__residency.probeReadback());
      const contaminated=await page.evaluate(()=>__residency.report());
      assert.throws(()=>assertResident(contaminated),/readback/,'Injected readback escaped detection');
      const sorted=result.frameMs.slice().sort((a,b)=>a-b);
      const percentile=p=>sorted[Math.min(sorted.length-1,Math.floor(sorted.length*p))];
      const intervals=Object.entries(result.pipelineDispatches).filter(([label])=>label.includes('rigid_world_clock')).reduce((sum,[,count])=>sum+count,0);
      reports.push({scene,adapter,...result,frameMs:undefined,submittedIntervals:intervals,intervalsPerSecond:intervals*1000/result.durationMs,
        frameTimeMs:{p50:percentile(.5),p95:percentile(.95),p99:percentile(.99)},readbackProbeDetected:true});
      console.log(`Scene ${scene}: ${result.frames} frames, ${result.dispatches} dispatches, no readback or state upload`);
      await page.close();
    }
    fs.writeFileSync(output,JSON.stringify({scope:'Cord, lattice and authored rigid world with direct device rendering; authored rigid/elastic and rigid/grain boards included; elastic/grain and MPM coupling remain unfinished',
      browser:browser.version(),reports},null,2)+'\n');
    console.log(output);
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
