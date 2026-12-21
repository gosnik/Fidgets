const browserLaunch=require('./browser_launch.cjs');
// Explicit paused readbacks for shape parity; production rendering stays resident.
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const {execFileSync}=require('node:child_process');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const names=['Cube','Tower','Wide mat','Arch','Ring','Twist','Pyramid','Hourglass','Dome','Helix'];
const counts=[27,45,30,36,48,27,45,45,50,52];
function project(p){
 const f=[-Math.cos(-1)*Math.cos(.5),-Math.sin(-1)*Math.cos(.5),-Math.sin(.5)];
 const r=[Math.cos(0),0,0];let len=Math.hypot(f[0],f[1]);r[0]=f[1]/len;r[1]=-f[0]/len;
 const u=[r[1]*f[2],-r[0]*f[2],r[0]*f[1]-r[1]*f[0]];
 const d=p.map((v,i)=>v-([0,0,.9][i]-5.8*f[i]));
 const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),z=dot(d,f),tan=Math.tan(Math.PI/8);
 return [22+528*(1+dot(d,r)/(z*tan*(1056/494))),246+247*(1-dot(d,u)/(z*tan))];
}
(async()=>{
 const [url,reference,chrome,output='/tmp/fidgets-lattice-shapes']=process.argv.slice(2);
 assert(url&&reference&&chrome,'Usage: lattice_shapes_browser.cjs URL CPU_REFERENCE CHROME [OUTPUT]');
 fs.mkdirSync(output,{recursive:true});const gpu=url.includes('webgpu');
 const browser=await chromium.launch(browserLaunch({executablePath:chrome,headless:false,args:['--enable-unsafe-webgpu']}));
 try{
  const page=await browser.newPage({viewport:{width:1100,height:800}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  if(gpu)await page.addInitScript(()=>{
   const c=window.__lattice={steps:0,generation:0};const create=GPUDevice.prototype.createBuffer;
   GPUDevice.prototype.createBuffer=function(d){const nodes=d.label==='elastic-xpbd-nodes';
    const b=create.call(this,nodes?{...d,usage:d.usage|GPUBufferUsage.COPY_SRC}:d);
    if(nodes){c.device=this;c.buffer=b;c.steps=0;c.generation++;}return b;};
   const pipelines=new WeakMap(),bind=GPUComputePassEncoder.prototype.setPipeline,dispatch=GPUComputePassEncoder.prototype.dispatchWorkgroups;
   GPUComputePassEncoder.prototype.setPipeline=function(p){pipelines.set(this,p.label);return bind.call(this,p);};
   GPUComputePassEncoder.prototype.dispatchWorkgroups=function(...args){if(pipelines.get(this)==='elastic-xpbd-step')c.steps++;return dispatch.apply(this,args);};
   c.read=async()=>{const {device,buffer,steps}=c;const staging=device.createBuffer({size:buffer.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const encoder=device.createCommandEncoder();encoder.copyBufferToBuffer(buffer,0,staging,0,buffer.size);device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);const data=Array.from(new Float32Array(staging.getMappedRange()));staging.unmap();staging.destroy();
    return {steps,nodes:Array.from({length:data.length/12},(_,i)=>data.slice(i*12,i*12+4))};};
  });
  const target=new URL(url);target.searchParams.set('scene','0');target.searchParams.set('shape','4');await page.goto(target.toString());
  await page.waitForTimeout(1200);
  if(gpu)assert.equal(await page.evaluate(()=>__lattice.buffer.size/48),48,'Ring preset URL was ignored');
  await page.screenshot({path:`${output}/preset-ring.png`});
  for(let shape=0;shape<names.length;shape++){
   await page.mouse.click(100,180);await page.waitForTimeout(100);await page.mouse.click(85,224+30*shape);
   if(gpu)await page.waitForFunction(()=>__lattice.steps>=40);else await page.waitForTimeout(700);
   await page.mouse.click(305,65);await page.waitForTimeout(100);
   const initial=JSON.parse(execFileSync(reference,['--dump-elastic','0',String(shape)],{encoding:'utf8'}));
   let positions=initial,maxError=0,anchors=[];
   if(gpu){
    const result=await page.evaluate(()=>__lattice.read());assert.equal(result.nodes.length,counts[shape],`${names[shape]} node count`);
    positions=result.nodes.map(p=>p.slice(0,3));anchors=result.nodes.map(p=>p[3]===0);
    const cpu=JSON.parse(execFileSync(reference,['--dump-elastic',String(result.steps),String(shape)],{encoding:'utf8'}));
    for(let i=0;i<positions.length;i++)for(let k=0;k<3;k++){
     assert(Number.isFinite(positions[i][k]));maxError=Math.max(maxError,Math.abs(positions[i][k]-cpu[i][k]));
     if(anchors[i])assert(Math.abs(positions[i][k]-initial[i][k])<1e-6,'Fixed support moved');
    }
    assert(maxError<.005,`${names[shape]} CPU/GPU position error ${maxError} exceeds 5 mm`);
   }
   await page.screenshot({path:`${output}/shape-${shape}.png`});
   // Changing shape while paused must rebuild without advancing the solver.
   for(const selected of [(shape+1)%names.length,shape]){
    await page.mouse.click(100,180);await page.waitForTimeout(80);await page.mouse.click(85,224+30*selected);
    await page.waitForTimeout(100);
    if(gpu){assert.equal(await page.evaluate(()=>__lattice.buffer.size/48),counts[selected]);
     assert.equal(await page.evaluate(()=>__lattice.steps),0,'Paused shape selection advanced physics');}
   }
   let node=0;for(let i=1;i<positions.length;i++)if(positions[i][2]>positions[node][2])node=i;
   const [x,y]=project(positions[node]);
   await page.mouse.click(305,65);await page.mouse.move(x,y);await page.mouse.down();
   await page.mouse.move(x+75,y-65,{steps:20});await page.waitForTimeout(250);await page.mouse.up();
   await page.mouse.click(305,65);await page.waitForTimeout(100);
   if(gpu){const moved=await page.evaluate(()=>__lattice.read());
    const cpu=JSON.parse(execFileSync(reference,['--dump-elastic',String(moved.steps),String(shape)],{encoding:'utf8'}));let displacement=0;
    for(let i=0;i<positions.length;i++)for(let k=0;k<3;k++){
     assert(Number.isFinite(moved.nodes[i][k]));if(anchors[i])assert(Math.abs(moved.nodes[i][k]-initial[i][k])<1e-6,'Grab moved an anchor');
     else displacement=Math.max(displacement,Math.abs(moved.nodes[i][k]-cpu[i][k]));
    }
    assert(displacement>.08,`${names[shape]} GPU grab did not stretch the lattice (${displacement})`);
   }
   await page.mouse.click(305,65);await page.mouse.click(385,65);await page.waitForTimeout(100);
   if(gpu)assert.equal(await page.evaluate(()=>__lattice.buffer.size/48),counts[shape],'Rebuild lost shape');
   assert.equal(await page.locator('#status').textContent(),'');assert.deepEqual(errors,[]);
   console.log(`${names[shape]}: selection, ${gpu?'GPU parity/grab, ':''}rebuild and rendering passed; max error ${maxError}`);
  }
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:`${output}/portrait.png`});
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
