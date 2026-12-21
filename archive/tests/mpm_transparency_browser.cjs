// Diagnostic-only draw permutation and paused-state edits; production stays resident.
const browserLaunch=require('./browser_launch.cjs');
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
(async()=>{
 const [url,chrome,output='/tmp/fidgets-transparency']=process.argv.slice(2);
 assert(url&&chrome,'Usage: mpm_transparency_browser.cjs WEBGPU_URL CHROME [OUTPUT]');
 fs.mkdirSync(output,{recursive:true});
 const browser=await chromium.launch(browserLaunch({executablePath:chrome,headless:false,args:['--enable-unsafe-webgpu']}));
 try{
  const page=await browser.newPage({viewport:{width:1100,height:800}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  await page.addInitScript(()=>{
   const t=window.__oitTest={frames:0,reverse:false,depth:true,draws:0,reorderedDraws:0,composites:0,buffers:new Map(),alternates:new WeakMap()};
   const raf=window.requestAnimationFrame;window.requestAnimationFrame=cb=>raf.call(window,time=>{++t.frames;cb(time);});
   const createBuffer=GPUDevice.prototype.createBuffer;
   GPUDevice.prototype.createBuffer=function(desc){
    const selected=['physics-state-world-poses','physics-state-world-shapes','physics-state-world-mpm-meta'].includes(desc.label);
    const b=createBuffer.call(this,selected?{...desc,usage:desc.usage|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST}:desc);
    if(selected){t.buffers.set(desc.label,b);t.device=this;}return b;
   };
   const createPipeline=GPUDevice.prototype.createRenderPipeline;
   GPUDevice.prototype.createRenderPipeline=function(desc){
    const pipeline=createPipeline.call(this,desc);
    if(desc.label==='mpm-surface-oit')t.alternates.set(pipeline,createPipeline.call(this,{...desc,label:'test-oit-no-occlusion',depthStencil:{...desc.depthStencil,depthCompare:'always'}}));
    return pipeline;
   };
   const setPipeline=GPURenderPassEncoder.prototype.setPipeline;
   GPURenderPassEncoder.prototype.setPipeline=function(p){this.__oit=p.label==='mpm-surface-oit';this.__resolve=p.label==='mpm-oit-resolve';
    return setPipeline.call(this,this.__oit&&!t.depth?t.alternates.get(p):p);};
   const draw=GPURenderPassEncoder.prototype.draw;
   GPURenderPassEncoder.prototype.draw=function(count,instances=1,first=0,firstInstance=0){
    if(this.__resolve)++t.composites;
    if(this.__oit){++t.draws;if(t.reverse){
      const chunk=192;
      for(let offset=Math.floor((count-1)/chunk)*chunk;offset>=0;offset-=chunk){draw.call(this,Math.min(chunk,count-offset),instances,first+offset,firstInstance);++t.reorderedDraws;}return;
    }}return draw.call(this,count,instances,first,firstInstance);
   };
   t.read=async label=>{
    const source=t.buffers.get(label),staging=t.device.createBuffer({size:source.size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}),encoder=t.device.createCommandEncoder();
    encoder.copyBufferToBuffer(source,0,staging,0,source.size);t.device.queue.submit([encoder.finish()]);await staging.mapAsync(GPUMapMode.READ);
    const data=Array.from(new Uint32Array(staging.getMappedRange()));staging.unmap();staging.destroy();return data;
   };
   t.write=(label,data)=>t.device.queue.writeBuffer(t.buffers.get(label),0,new Uint32Array(data));
  });
  const target=new URL(url);target.searchParams.set('scene','22');await page.goto(target.toString());
  await page.waitForFunction(()=>__oitTest.frames>=30,null,{timeout:60000});
  await page.mouse.click(305,65);await page.mouse.move(1090,790);
  const settle=async()=>{const n=await page.evaluate(()=>__oitTest.frames);await page.waitForFunction(n=>__oitTest.frames>=n+3,n,{timeout:30000});};
  const clip={x:22,y:248,width:1056,height:492};
  const screenshot=async name=>{await settle();return page.screenshot({clip,path:`${output}/${name}.png`});};
  const normal=await screenshot('normal');
  await page.evaluate(()=>__oitTest.reverse=true);const reverse=await screenshot('reverse');
  const difference=await page.evaluate(async({a,b})=>{
    const decode=async data=>{const bitmap=await createImageBitmap(new Blob([new Uint8Array(data)],{type:'image/png'}));const canvas=new OffscreenCanvas(bitmap.width,bitmap.height),context=canvas.getContext('2d');context.drawImage(bitmap,0,0);bitmap.close();return context.getImageData(0,0,canvas.width,canvas.height).data;};
    const x=await decode(a),y=await decode(b);let maximum=0,total=0,channels=0;
    for(let i=0;i<x.length;i++)if(i%4!==3){const d=Math.abs(x[i]-y[i]);maximum=Math.max(maximum,d);total+=d;++channels;}
    return {maximum,mean:total/channels};
  },{a:Array.from(normal),b:Array.from(reverse)});
  assert(difference.maximum<=3&&difference.mean<.2,'Order-independent image within half-float rounding: '+JSON.stringify(difference));
  await page.evaluate(()=>__oitTest.reverse=false);
  assert((await screenshot('restored-order')).equals(normal),'Restoring draw order restores image');
  const saved=await page.evaluate(async()=>{
    const poses=await __oitTest.read('physics-state-world-poses'),shapes=await __oitTest.read('physics-state-world-shapes'),metadata=await __oitTest.read('physics-state-world-mpm-meta');
    const p=new Uint32Array(poses),s=new Uint32Array(shapes);new Float32Array(p.buffer)[2]=1;const size=new Float32Array(s.buffer);size[0]=8;size[1]=8;
    __oitTest.write('physics-state-world-poses',p);__oitTest.write('physics-state-world-shapes',s);
    return {poses,shapes,metadata};
  });
  const occluded=await screenshot('occluded');
  await page.evaluate(()=>__oitTest.write('physics-state-world-mpm-meta',[0,0,0,0]));
  const hidden=await screenshot('empty');assert(occluded.equals(hidden),'Opaque foreground fully occludes material');
  await page.evaluate(metadata=>{__oitTest.write('physics-state-world-mpm-meta',metadata);__oitTest.depth=false;},saved.metadata);
  assert(!(await screenshot('depth-disabled-control')).equals(hidden),'Depth-disabled control reveals the hidden material');
  await page.evaluate(saved=>{__oitTest.depth=true;__oitTest.write('physics-state-world-poses',saved.poses);__oitTest.write('physics-state-world-shapes',saved.shapes);},saved);
  assert((await screenshot('restored-state')).equals(normal),'Restoring opaque geometry restores image');
  await page.mouse.click(253,180);await page.mouse.move(1090,790);
  assert(!(await screenshot('opaque')).equals(normal),'Opaque toggle changes material coverage');
  await page.mouse.click(253,180);await page.mouse.move(1090,790);
  assert((await screenshot('translucent-restored')).equals(normal),'Translucency toggle restores image');
  await page.setViewportSize({width:900,height:650});await settle();await page.screenshot({path:`${output}/resized.png`});
  assert.deepEqual(errors,[]);assert.equal(await page.locator('#status').textContent(),'');
  const stats=await page.evaluate(()=>({draws:__oitTest.draws,reorderedDraws:__oitTest.reorderedDraws,composites:__oitTest.composites}));
  assert(stats.draws>0&&stats.reorderedDraws>0&&stats.composites>0,'Real OIT draw and resolve paths exercised');
  const report={difference,...stats,status:'passed'};fs.writeFileSync(`${output}/report.json`,JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
