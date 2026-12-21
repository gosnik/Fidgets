const assert=require('node:assert/strict');
const fs=require('node:fs');
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE||'playwright');
const launch=require('./browser_launch.cjs');
const capture=require('./webgpu_canvas_capture.cjs');
(async()=>{
 const [url,chrome,output='/tmp/fidgets-gpu-sandbox']=process.argv.slice(2);
 fs.mkdirSync(output,{recursive:true});
 const browser=await chromium.launch(launch({executablePath:chrome,headless:process.env.FIDGETS_HEADLESS!=='0',args:['--enable-unsafe-webgpu',...(process.platform==='linux'?['--use-angle=vulkan','--enable-features=Vulkan']:[])]}));
 try{
 const page=await browser.newPage({viewport:{width:1200,height:900}}),errors=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e);});
 page.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text());}});
 await capture.install(page);
 await page.addInitScript(()=>{
  const probe=window.sandboxProbe={buffers:new Map(),held:false,pending:[],count:0,limit:3,active:false,audit:{stateUploads:0,allocations:0,maps:0,readbacks:0,waits:0}};
  const create=GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer=function(d){const tracked=d.label?.startsWith('physics-state-');const b=create.call(this,tracked?{...d,usage:d.usage|GPUBufferUsage.COPY_SRC}:d);if(tracked){if(probe.active)probe.audit.allocations++;probe.device=this;probe.buffers.set(d.label,b);}return b;};
  const tracked=new WeakSet();
  const createTracked=GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer=function(d){const b=createTracked.call(this,d);if(d.label?.startsWith('physics-state-'))tracked.add(b);return b;};
  for(const [proto,name,field] of [[GPUQueue.prototype,'writeBuffer','stateUploads'],[GPUBuffer.prototype,'mapAsync','maps'],[GPUCommandEncoder.prototype,'copyBufferToBuffer','readbacks'],[GPUQueue.prototype,'onSubmittedWorkDone','waits']]){
   const original=proto[name];proto[name]=function(...args){if(probe.active && (name!=='writeBuffer'||tracked.has(args[0])) && (name!=='copyBufferToBuffer'||(args[2].usage&GPUBufferUsage.MAP_READ)))probe.audit[field]++;return original.apply(this,args);};
  }
  const raf=requestAnimationFrame.bind(window);
  window.requestAnimationFrame=cb=>raf(t=>{if(probe.held){probe.pending.push(cb);return;}probe.active=!!window.fidgetsPlayground;try{cb(t);}finally{probe.active=false;}if(window.fidgetsPlayground && ++probe.count>=probe.limit)probe.held=true;});
  probe.resume=n=>{probe.count=0;probe.limit=n;probe.held=false;for(const cb of probe.pending.splice(0))requestAnimationFrame(cb);};
  probe.read=async label=>{assertHeld();const src=probe.buffers.get(label);if(!src)throw Error('Missing '+label);const b=probe.device.createBuffer({size:src.size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});const e=probe.device.createCommandEncoder();e.copyBufferToBuffer(src,0,b,0,src.size);probe.device.queue.submit([e.finish()]);await b.mapAsync(GPUMapMode.READ);const data=Array.from(new Uint32Array(b.getMappedRange()));b.unmap();b.destroy();return data;};
  function assertHeld(){if(!probe.held)throw Error('Readback requires paused diagnostic frames');}
 });
 const target=new URL(url);target.searchParams.set('scene','24');target.searchParams.set('test','1');
 await page.goto(target.toString());
 await page.waitForFunction(()=>sandboxProbe.held,null,{timeout:60000,polling:100});
 console.log('startup',await page.evaluate(()=>({state:window.fidgetsPlayground,buffers:[...sandboxProbe.buffers.keys()].length})));
 assert.equal(await page.evaluate(()=>fidgetsPlayground.backend),'gpu');
 const step=async n=>{if(process.env.FIDGETS_SANDBOX_DIAGNOSTIC_STEPS==='1'&&n>1){let accepted;for(let i=0;i<n;i++)accepted=await step(1);return accepted;}await page.waitForFunction(()=>sandboxProbe.pending.length>0,null,{polling:100});await page.evaluate(n=>sandboxProbe.resume(n),n);await page.waitForFunction(()=>sandboxProbe.held,null,{timeout:180000,polling:100});const clock=await page.evaluate(()=>sandboxProbe.read('physics-state-world-clock'));if(clock[2]){
   const diagnostic=await page.evaluate(async()=>{
    const labels=['physics-state-pointer-selection','physics-state-mpm-transfer-meta','physics-state-mpm-particle-errors','physics-state-world-mpm-points','physics-state-dem-grain-control','physics-state-dem-grain-errors','physics-state-dem-grain-accumulated','physics-state-rigid-grain-errors','physics-state-world-grain-motion','physics-state-world-grain-spheres'];
    const result={};
    for(const label of labels)if(sandboxProbe.buffers.has(label))result[label]=await sandboxProbe.read(label);
    return result;
   }).catch(error=>({diagnosticError:String(error)}));
   console.error('Rejected interval diagnostics',JSON.stringify(diagnostic));
  }
  assert.equal(clock[2],0,'GPU accepted interval');return clock[0];};
 console.log('clock',await step(4));
 const read=label=>page.evaluate(label=>sandboxProbe.read(label),label);
 const floats=a=>new Float32Array(new Uint32Array(a).buffer);
 const initialMaterial=floats(await read('physics-state-world-mpm-points'));
 let materialVolume=0,materialMass=0;
 for(let i=0;i<initialMaterial.length;i+=36){materialMass+=initialMaterial[i+3];materialVolume+=initialMaterial[i+7];}
 if(target.searchParams.get('coarse_material')!=='0')
  assert(materialVolume>.05,'Dish contains a substantial material volume');
 assert(Math.abs(materialMass/materialVolume-100)<.01,'Larger material preserves density');
 console.log(JSON.stringify({materialPoints:initialMaterial.length/36,materialVolume,materialMass}));
 const dragFrames=Number(process.env.FIDGETS_SANDBOX_DRAG_FRAMES||120);
 assert(Number.isInteger(dragFrames)&&dragFrames>=120&&dragFrames<=1200,'Valid sustained drag frame count');
 let materialDragIndex=0;
 const materialDragScale=Number(process.env.FIDGETS_SANDBOX_MATERIAL_DRAG_SCALE||1);
 assert(Number.isFinite(materialDragScale)&&materialDragScale>=1&&materialDragScale<=10,'Valid material drag distance');
 const materialDragX=Number(process.env.FIDGETS_SANDBOX_MATERIAL_DRAG_X??80);
 const materialDragY=Number(process.env.FIDGETS_SANDBOX_MATERIAL_DRAG_Y??-50);
 assert(Number.isFinite(materialDragX)&&Number.isFinite(materialDragY)&&Math.hypot(materialDragX,materialDragY)>0,'Valid material drag direction');
 let materialDrags=Number(process.env.FIDGETS_SANDBOX_MATERIAL_DRAGS||1);
 assert(Number.isInteger(materialDrags)&&materialDrags>=1&&materialDrags<=12,'Valid material drag count');
 const firstStation=Number(process.env.FIDGETS_SANDBOX_FIRST_STATION||0);
 const settleFrames=Number(process.env.FIDGETS_SANDBOX_SETTLE_FRAMES||0);
 assert(Number.isInteger(firstStation)&&firstStation>=0&&firstStation<13,'Valid first station');
 assert(Number.isInteger(settleFrames)&&settleFrames>=0&&settleFrames<=3000,'Valid settling frame count');
 if(settleFrames)console.log('settled',await step(settleFrames));
 for(let station=firstStation;station<13;station++){
  // Exercise the initial overview before testing the other focused stations.
  if(station!==0)await page.evaluate(i=>Module._fidgets_focus_station(i),station);
  await step(1);
  const camera=await page.evaluate(()=>fidgetsPlayground.camera);
  const data=floats(await read(station<11?'physics-state-world-poses':station===11?'physics-state-world-grain-spheres':'physics-state-world-mpm-points'));
  const properties=station<11?floats(await read('physics-state-world-properties')):null;
  const count=station<11?data.length/8:station===11?data.length/4:data.length/36, stride=station===12?36:4;
  const candidates=[];
  for(let i=0;i<count;i++){
   const p=Array.from(data.slice(i*stride,i*stride+3));
   if(station<11 && (properties[4*i]<=0||Math.abs(p[0]-(station%4-1.5)*8.5)>3.8||Math.abs(p[1]-(Math.floor(station/4)-1)*6.5)>2.9))continue;
   const d=p.map((x,k)=>x-camera.eye[k]),dot=v=>v.reduce((sum,x,k)=>sum+x*d[k],0),depth=dot(camera.forward);
   const nx=dot(camera.right)/(depth*camera.tangent*camera.aspect),ny=dot(camera.up)/(depth*camera.tangent);
   if(depth<=0||Math.abs(nx)>.95||Math.abs(ny)>.95)continue;
   const [x,y,w,h]=camera.viewport;candidates.push({x:x+w*(.5+.5*nx),y:y+h*(.5-.5*ny),height:p[2]});
  }
  candidates.sort((a,b)=>b.height-a.height);let hit;
  for(const point of candidates){await page.mouse.move(point.x,point.y);await page.mouse.down();await step(2);
   const selection=await read('physics-state-pointer-selection');
   if(selection[0]===(station<11?1:station===11?6:7)){hit=point;break;}
   await page.mouse.up();await step(1);
  }
  assert(hit,'Device ray selects station '+station);
  const selection=await read('physics-state-pointer-selection');
  const label=station<11?'physics-state-world-poses':station===11?'physics-state-world-grain-spheres':'physics-state-world-mpm-points';
  const offset=selection[1]*stride;
  const before=floats(await read(label)).slice(offset,offset+3);
  const dragScale=station===0?.1:station===12?materialDragScale*(materialDragIndex%2?-1:1):1;
  const dx=station===12?materialDragX:80,dy=station===12?materialDragY:-50;
  const viewport=page.viewportSize();
  await page.mouse.move(Math.max(1,Math.min(viewport.width-1,hit.x+dx*dragScale)),Math.max(1,Math.min(viewport.height-1,hit.y+dy*dragScale)));const accepted=await step(dragFrames);
  const after=floats(await read(label)).slice(offset,offset+3);
  const displacement=Math.hypot(...after.map((value,i)=>value-before[i]));
  assert(displacement>1e-4,'Held object moves at station '+station);
  const towardPointer=after.reduce((sum,value,i)=>sum+(value-before[i])*(dx*camera.right[i]-dy*camera.up[i]),0)/Math.hypot(dx,dy);
  if(station===6||station===11||station===12)
   assert(towardPointer*Math.sign(dragScale)>.005,'Free rigid/grain/material follows drag at station '+station);
  console.log(JSON.stringify({station,displacement,towardPointer}));
  if(station===12 && process.env.FIDGETS_SANDBOX_MATERIAL_RETURN==='1'){
   const anchor=floats(await read('physics-state-pointer-selection')).slice(16,19);
   const gridBits=await read('physics-state-world-mpm-grid'),grid=floats(gridBits);
   for(let axis=0;axis<3;axis++){
    const q=(anchor[axis]-grid[axis])/grid[3];
    assert(q>=.5&&q<gridBits[4+axis]-1.5,'Material grab anchor stays in its grid during an outside drag: axis '+axis+', cell '+q);
   }
   await page.mouse.move(hit.x,hit.y);await step(12);
   const response=floats(await read(label)).slice(offset,offset+3);
   const returnDirection=before.map((value,i)=>value-after[i]);
   const returnMotion=response.reduce((sum,value,i)=>sum+(value-after[i])*returnDirection[i],0)/Math.hypot(...returnDirection);
   assert(returnMotion>.001,'Material responds promptly when returning from an outside drag');
   const returned=await step(dragFrames);
   assert(returned>accepted,'Clock keeps advancing when the pointer returns from outside the tray');
   assert.equal((await read('physics-state-pointer-selection'))[0],7,'Outside drag retains the material grab');
   console.log(JSON.stringify({station,returned}));
  }
  await page.mouse.up();await step(1);assert.equal((await read('physics-state-pointer-selection'))[0],0,'Release pointer');
  console.log(JSON.stringify({station,accepted}));
  if(station===12){materialDragIndex++;if(--materialDrags>0)station--;}
 }
 // Nudge releases the authored trigger through the same UI command path.
 await page.mouse.click(465,65);await step(2);
 const defs=await read('physics-state-world-joint-definitions'),trigger=await page.evaluate(()=>fidgetsPlayground.trigger);
 assert.equal(defs[12*trigger+3],0,'Nudge released trigger');assert.equal(defs[12*trigger+7],0,'Trigger angular release');
 await page.mouse.click(540,65);await step(1);
 const audit=await page.evaluate(()=>sandboxProbe.audit);assert.deepEqual(audit,{stateUploads:0,allocations:0,maps:0,readbacks:0,waits:0});
 console.log(JSON.stringify({audit}));
 const endurance=Number(process.env.FIDGETS_SANDBOX_ENDURANCE_FRAMES||0);
 assert(Number.isInteger(endurance)&&endurance>=0&&endurance<=600,'Valid endurance frame count');
 if(endurance){
  const accepted=await step(endurance),bounds={};
  for(const [family,label,stride,planes,low,high] of [
   ['bodies','physics-state-world-poses',4,2,-.5,10],
   ['grains','physics-state-world-grain-spheres',4,1,0,2],
   ['material','physics-state-world-mpm-points',36,1,.08,1]]){
   const state=floats(await read(label));let min=Infinity,max=-Infinity;
   for(let i=0;i<state.length/planes;i+=stride){
    const point=Array.from(state.slice(i,i+3));
    assert(point.every(Number.isFinite),'Finite '+family+' position');
    assert(point[2]>=low&&point[2]<=high,'Bounded '+family+' height: '+point[2]);
    min=Math.min(min,point[2]);max=Math.max(max,point[2]);
   }
   bounds[family]={min,max};
  }
  console.log(JSON.stringify({enduranceFrames:endurance,accepted,bounds}));
 }
 await page.evaluate(()=>Module._fidgets_focus_station(12));await step(1);
 const materialScreenshot=capture.capture(page);await page.waitForFunction(()=>window.captureNext,null,{polling:100});await step(1);
 fs.writeFileSync(output+'/material-dish.png',await materialScreenshot);
 await page.mouse.click(540,65);await step(1);
 const screenshot=capture.capture(page);await page.waitForFunction(()=>window.captureNext,null,{polling:100});await step(1);
 fs.writeFileSync(output+'/playground.png',await screenshot);
 await page.mouse.click(304,65);await step(2);const pausedClock=(await read('physics-state-world-clock'))[0];
 await step(3);assert.equal((await read('physics-state-world-clock'))[0],pausedClock,'Pause retains accepted clock');
 await page.mouse.click(386,65);await step(2);assert.equal((await read('physics-state-world-clock'))[0],0,'Rebuild while paused resets GPU world');
 await page.mouse.click(304,65);assert((await step(3))>0,'Resume advances rebuilt world');
 console.log('GPU sandbox controls passed');
 assert.deepEqual(errors,[]);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
