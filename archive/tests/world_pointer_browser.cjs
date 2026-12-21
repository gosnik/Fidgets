const browserLaunch=require('./browser_launch.cjs');
// Paused inspection only; the separate residency audit checks the production loop.
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict'),fs=require('node:fs');
function project(point,grain=false){
 const f=[-Math.cos(-1)*Math.cos(.5),-Math.sin(-1)*Math.cos(.5),-Math.sin(.5)];
 const length=Math.hypot(f[0],f[1]),r=[f[1]/length,-f[0]/length,0];
 const u=[r[1]*f[2],-r[0]*f[2],r[0]*f[1]-r[1]*f[0]];
 const d=point.map((v,i)=>v-([0,0,grain?.3:1.5][i]-(grain?5:8)*f[i]));
 const dot=a=>a.reduce((sum,v,i)=>sum+v*d[i],0),z=dot(f),tan=Math.tan(Math.PI/8);
 return [550+528*dot(r)/(z*tan*(1056/492)),494-246*dot(u)/(z*tan)];
}
(async()=>{
 const [url,chrome,output='/tmp/fidgets-world-pointer']=process.argv.slice(2);assert(url&&chrome);
 const gpu=url.includes('/webgpu/');fs.mkdirSync(output,{recursive:true});
 const browser=await chromium.launch(browserLaunch({executablePath:chrome,headless:process.env.FIDGETS_HEADLESS==='1',args:['--enable-unsafe-webgpu']}));
 try{
  const page=await browser.newPage({viewport:{width:1100,height:800}}),errors=[];
  page.on('pageerror',e=>{errors.push(e.message);console.error(e.message);});page.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text());}});
  if(gpu)await page.addInitScript(()=>{
   const buffers=new Map();let device;const create=GPUDevice.prototype.createBuffer;
   GPUDevice.prototype.createBuffer=function(d){const captured=['physics-state-world-clock','physics-state-world-poses','physics-state-world-nodes','physics-state-pointer-selection','physics-state-world-grain-spheres','physics-state-world-grain-meta'].includes(d.label);
    const b=create.call(this,captured?{...d,usage:d.usage|GPUBufferUsage.COPY_SRC}:d);if(captured){buffers.set(d.label,b);device=this;}return b;};
   window.__pointerReady=()=>buffers.has("physics-state-pointer-selection")&&(buffers.has("physics-state-world-nodes")||buffers.has("physics-state-world-grain-spheres"));
   window.__pointerRead=async label=>{const source=buffers.get('physics-state-'+label),target=device.createBuffer({size:source.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const enc=device.createCommandEncoder();enc.copyBufferToBuffer(source,0,target,0,source.size);device.queue.submit([enc.finish()]);await target.mapAsync(GPUMapMode.READ);
    const data=Array.from(new Uint32Array(target.getMappedRange()));target.unmap();target.destroy();return data;};
  });
  const read=async(grain=false)=>page.evaluate(async grain=>{const float=a=>Array.from(new Float32Array(new Uint32Array(a).buffer));return {clock:await __pointerRead('world-clock'),selection:await __pointerRead('pointer-selection'),poses:float(await __pointerRead('world-poses')),nodes:float(await __pointerRead(grain?'world-grain-spheres':'world-nodes')),grainMeta:grain?await __pointerRead('world-grain-meta'):null};},grain);
  // The side node is clear of the floating rigid supports and both balls.
  for(const kind of (process.env.FIDGETS_POINTER_KINDS||'body,node,grain').split(',')){
   const target=new URL(url);target.searchParams.set('scene',kind==='grain'?'20':'19');await page.goto(target.toString());if(gpu)try{await page.waitForFunction(()=>window.__pointerReady?.(),null,{timeout:30000});}catch(e){await page.screenshot({path:`${output}/startup-failure.png`});throw e;}await page.waitForTimeout(1200);
   await page.mouse.click(305,65);await page.waitForTimeout(150);
   const before=gpu?await read(kind==='grain'):null;
   const index=kind==='grain'?14:kind==='body'?4:5,field=kind==='body'?'poses':'nodes';
   const point=gpu?before[field].slice(4*index,4*index+3):kind==='grain'?[-.14,.14,.49]:kind==='body'?[.35,.1,1.72]:[1,0,1.7];
   const [x,y]=project(point,kind==='grain');await page.mouse.click(305,65);await page.mouse.move(x,y);await page.mouse.down();
   await page.mouse.move(x+40,y-45,{steps:20});await page.waitForTimeout(250);
   // Pause via the toolbar while held: move to the pause button, then release/click.
   // Inspect the active drag first by stopping requestAnimationFrame scheduling.
   if(gpu){
    await page.evaluate(()=>{window.__resumeRAF=window.requestAnimationFrame;window.__pendingRAF=[];window.requestAnimationFrame=callback=>{window.__pendingRAF.push(callback);return 0;};});await page.waitForTimeout(150);
    const held=await read(kind==='grain');assert.equal(held.clock[2],0,'Drag rejected the mixed interval');
    assert.equal(held.selection[0],kind==='grain'?6:kind==='body'?1:2,`Selected ${held.selection.slice(0,4)}`);assert.equal(held.selection[1],index);if(kind==='grain')assert.deepEqual(held.grainMeta.slice(0,3),[24,24,0],'Grains must accept the held interval');
    const distance=Math.hypot(...held[field].slice(4*index,4*index+3).map((v,i)=>v-point[i]));assert(distance>.03,'Drag did not move the selected object');
    fs.writeFileSync(`${output}/${kind}-held.json`,JSON.stringify({before,held,distance},null,2));
    await page.screenshot({path:`${output}/${kind}-drag.png`});
    await page.mouse.up();
    await page.evaluate(()=>{const callbacks=window.__pendingRAF;window.__pendingRAF=[];window.requestAnimationFrame=window.__resumeRAF;for(const callback of callbacks)requestAnimationFrame(callback);});
    await page.waitForTimeout(250);
   }else{await page.mouse.up();await page.screenshot({path:`${output}/${kind}-drag.png`});}
   await page.mouse.click(305,65);await page.waitForTimeout(250);
   await page.mouse.move(1090,790);await page.waitForTimeout(150);const sceneClip={x:22,y:248,width:1056,height:492}; // Exclude fading ImGui hover highlights.
   const frozen=await page.screenshot({clip:sceneClip,path:`${output}/${kind}-paused-before.png`});await page.waitForTimeout(250);assert((await page.screenshot({clip:sceneClip,path:`${output}/${kind}-paused-after.png`})).equals(frozen),'Paused scene changed');
   if(gpu){const state=await read(kind==='grain');assert.equal(state.selection[0],0,'Release retained pointer');assert.equal(state.clock[2],0);}
   await page.mouse.click(385,65);await page.waitForTimeout(100);
   assert.equal(await page.locator('#status').textContent(),'');assert.deepEqual(errors,[]);
   console.log(`${kind}: ${gpu?'resident selection, motion, ':''}drag, pause and rebuild passed`);
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
