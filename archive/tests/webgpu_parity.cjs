const browserLaunch=require('./browser_launch.cjs');
// Optional hardware/browser check. See tests/smoke.md for invocation.
const { chromium } = require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const { execFileSync } = require('node:child_process');
const assert = require('node:assert/strict');

(async () => {
  const [url, referenceBinary, chromePath, mode='cord'] = process.argv.slice(2);
  assert(url && referenceBinary && chromePath, 'Usage: node webgpu_parity.cjs URL REFERENCE_BINARY CHROME_PATH');
  const browser = await chromium.launch(browserLaunch({executablePath:chromePath, headless:process.env.FIDGETS_HEADLESS==='1', args:['--enable-unsafe-webgpu']}));
  try {
    const page = await browser.newPage({viewport:{width:1100,height:800}});
    const errors=[];
    page.on('pageerror', error=>errors.push(error.message));
    page.on('console', message=>{if(message.type()==='error') errors.push(message.text());});
    await page.addInitScript((mode) => {
      const capture=window.__avbdCapture={steps:0};
      const create=GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer=function(descriptor) {
        const nodes=descriptor.label===(mode==='elastic' ? 'elastic-xpbd-nodes' : 'avbd-cord-nodes');
        // Test-only asynchronous readback; production buffers need no COPY_SRC.
        if(nodes) descriptor={...descriptor,usage:descriptor.usage|GPUBufferUsage.COPY_SRC};
        const buffer=create.call(this,descriptor);
        if(nodes) {capture.buffer=buffer;capture.device=this;capture.steps=0;}
        return buffer;
      };
      const pipelines=new WeakMap();
      const setPipeline=GPUComputePassEncoder.prototype.setPipeline;
      GPUComputePassEncoder.prototype.setPipeline=function(pipeline) {pipelines.set(this,pipeline.label);return setPipeline.call(this,pipeline);};
      const dispatch=GPUComputePassEncoder.prototype.dispatchWorkgroups;
      GPUComputePassEncoder.prototype.dispatchWorkgroups=function(...args) {
        if(pipelines.get(this)===(mode==='elastic' ? 'elastic-xpbd-step' : 'avbd-cord-predict')) capture.steps++;
        return dispatch.apply(this,args);
      };
    },mode);
    const sceneUrl=new URL(url);sceneUrl.searchParams.set('scene',mode==='elastic' ? '0' : '13');
    if(mode==='elastic')sceneUrl.searchParams.set('shape','0');
    await page.goto(sceneUrl.toString());
    await page.waitForFunction(()=>window.__avbdCapture?.buffer);
    await page.waitForTimeout(300);
    await page.waitForFunction(()=>window.__avbdCapture.steps>=40);
    await page.mouse.click(310,65); // Pause
    await page.waitForTimeout(150);
    const result=await page.evaluate(async(mode)=>{
      const {device,buffer,steps}=window.__avbdCapture;
      await device.queue.onSubmittedWorkDone();
      const staging=device.createBuffer({size:buffer.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const commands=device.createCommandEncoder();
      commands.copyBufferToBuffer(buffer,0,staging,0,buffer.size);
      device.queue.submit([commands.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const data=new Float32Array(staging.getMappedRange());
      const stride=mode==='elastic' ? 12 : 16;
      const positions=Array.from({length:mode==='elastic' ? 27 : 33},(_,i)=>Array.from(data.slice(i*stride,i*stride+3)));
      staging.unmap();staging.destroy();
      return {steps,positions};
    },mode);
    assert.equal(await page.evaluate(()=>window.__avbdCapture.steps),result.steps,'Simulation must be paused during capture');
    const reference=JSON.parse(execFileSync(referenceBinary,[mode==='elastic' ? '--dump-elastic' : '--dump-cord',String(result.steps)],{encoding:'utf8'}));
    let maxError=0;
    for(let i=0;i<reference.length;i++) for(let axis=0;axis<3;axis++) {
      assert(Number.isFinite(result.positions[i][axis]),'GPU output must be finite');
      maxError=Math.max(maxError,Math.abs(result.positions[i][axis]-reference[i][axis]));
    }
    assert.deepEqual(errors,[],'Browser must have no runtime/validation errors');
    assert(maxError<.005,`CPU/GPU position difference exceeds 5 mm: ${maxError}`);
    console.log(JSON.stringify({steps:result.steps,maxPositionError:maxError,tolerance:.005}));
    if(mode==='elastic') {
      await page.mouse.click(310,65); // Resume, then pick a visible upper lattice node.
      await page.mouse.move(660,404);await page.mouse.down();
      await page.mouse.move(740,320,{steps:20});await page.waitForTimeout(350);await page.mouse.up();
      await page.mouse.click(310,65);await page.waitForTimeout(150);
      const moved=await page.evaluate(async()=>{
        const {device,buffer}=window.__avbdCapture;
        await device.queue.onSubmittedWorkDone();
        const staging=device.createBuffer({size:buffer.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const encoder=device.createCommandEncoder();encoder.copyBufferToBuffer(buffer,0,staging,0,buffer.size);
        device.queue.submit([encoder.finish()]);await staging.mapAsync(GPUMapMode.READ);
        const data=new Float32Array(staging.getMappedRange());
        const positions=Array.from({length:27},(_,i)=>Array.from(data.slice(i*12,i*12+3)));
        staging.unmap();staging.destroy();return positions;
      });
      let displacement=0;
      for(let i=0;i<27;i++) for(let axis=0;axis<3;axis++) {
        assert(Number.isFinite(moved[i][axis]),'GPU grab must remain finite');
        const difference=Math.abs(moved[i][axis]-result.positions[i][axis]);
        if(i<9) assert(difference<1e-6,'GPU grab moved a fixed anchor');
        else displacement=Math.max(displacement,difference);
      }
      assert(displacement>.1,'GPU picking/dragging did not deform the lattice');
      assert.deepEqual(errors,[],'GPU grab generated validation errors');
      console.log(JSON.stringify({gpuGrabDisplacement:displacement,anchorsFixed:true}));
    }
    if(process.env.FIDGETS_SCREENSHOT) await page.screenshot({path:process.env.FIDGETS_SCREENSHOT});
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
