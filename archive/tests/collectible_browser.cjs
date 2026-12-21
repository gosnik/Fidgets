const browserLaunch=require('./browser_launch.cjs');
// Optional visible-browser smoke check; run against either web build.
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');

(async()=>{
  const [url,chromePath,output='/tmp/fidgets-scenes']=process.argv.slice(2);
  assert(url && chromePath,'Usage: node collectible_browser.cjs URL CHROME_PATH [SCREENSHOT_DIRECTORY]');
  fs.mkdirSync(output,{recursive:true});
  const browser=await chromium.launch(browserLaunch({executablePath:chromePath,headless:process.env.FIDGETS_HEADLESS==='1',args:url.includes('/webgpu/')?['--enable-unsafe-webgpu']:[]}));
  try {
    const scenes=process.env.FIDGETS_COLLECTIBLE_SCENES
      ? process.env.FIDGETS_COLLECTIBLE_SCENES.split(',').map(Number)
      : Array.from({length:25},(_,i)=>i);
    assert(scenes.length && scenes.every(i=>Number.isInteger(i)&&i>=0&&i<25),'Valid scene subset');
    const page=await browser.newPage({viewport:{width:1100,height:800}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error') errors.push(m.text());});
    await page.addInitScript(()=>{
      window.__frames=0;const request=window.requestAnimationFrame;
      window.requestAnimationFrame=function(callback) {return request.call(window,t=>{window.__frames++;callback(t);});};
    });
    if(url.includes('/webgpu/'))await page.addInitScript(()=>{
      const buffers=new Map();let device;const create=GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer=function(desc){
        const capture=['physics-state-mpm-mesh-metadata','physics-state-world-mpm-points','physics-state-world-mpm-meta','physics-state-world-clock','physics-state-world-poses','physics-state-world-nodes','physics-state-world-elastic-meta','physics-state-world-grain-meta','physics-state-world-grain-spheres','physics-state-world-grain-ids'].includes(desc.label);
        const buffer=create.call(this,capture?{...desc,usage:desc.usage|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST}:desc);
        if(capture){buffers.set(desc.label,buffer);device=this;}return buffer;
      };
      window.__writePausedWorld=(label,values)=>device.queue.writeBuffer(buffers.get(label),0,new Uint32Array(values));
      window.__readPausedWorld=async label=>{
        const source=buffers.get(label),target=device.createBuffer({size:source.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const encoder=device.createCommandEncoder();encoder.copyBufferToBuffer(source,0,target,0,source.size);device.queue.submit([encoder.finish()]);
        await target.mapAsync(GPUMapMode.READ);const values=Array.from(new Uint32Array(target.getMappedRange()));target.unmap();target.destroy();return values;
      };
    });
    for(const scene of scenes) {
      const target=new URL(url);
      if(scene===24)target.searchParams.delete('scene'); // New default entry, with archived IDs retained.
      else target.searchParams.set('scene',String(scene));
      await page.goto(target.toString());
      await page.waitForFunction(()=>window.__frames>=30,{},{timeout:30000});
      await page.mouse.click(465,65); // Nudge / release the ball.
      if(scene===2 || scene===5 || scene===15 || scene===16) await page.mouse.click(65,180); // Light ball.
      if(scene===16) await page.mouse.click(255,180,{delay:80}); // Box / elastic surface contact.
      if(scene===8) await page.mouse.click(90,180); // Compress the blocks.
      if(scene===10) {await page.mouse.click(95,180);await page.mouse.click(95,180);}
      if(scene===11) await page.mouse.click(80,262); // Pour a handful.
      if(scene>=17) await page.mouse.click(35,139); // Orbit the resident rigid world.
      await page.mouse.move(550,475);await page.mouse.down();
      await page.mouse.move(630,405,{steps:12});await page.mouse.up();
      if(scene>=17&&scene<23)for(const x of [scene>=19?150:200,75]){
        await page.mouse.click(x,180);await page.waitForTimeout(150); // Live pendulum impulses.
      }
      await page.waitForTimeout((scene===23||scene===24) ? 12000 : scene===9 ? 8500 : scene===16 || scene>=17 ? 3000 : 700);
      await page.screenshot({path:`${output}/scene-${scene}.png`});
      if(scene>=17){
        await page.mouse.click(305,65); // Pause the device/CPU board.
        await page.mouse.move(1090,790); // Clear toolbar hover/tooltips before image comparison.
        await page.waitForTimeout(200);
        const sceneClip={x:22,y:248,width:1056,height:492}; // Compare physics, excluding animated ImGui hover state.
        const frozen=await page.screenshot({clip:sceneClip,path:`${output}/scene-${scene}-paused-before.png`});
        await page.waitForTimeout(350);
        assert((await page.screenshot({clip:sceneClip,path:`${output}/scene-${scene}-paused-after.png`})).equals(frozen),'Paused rigid board changed visually');
        if((scene===18||scene===19)&&url.includes('/webgpu/')){
          const state=await page.evaluate(async()=>{
            const clock=await __readPausedWorld('physics-state-world-clock'),meta=await __readPausedWorld('physics-state-world-elastic-meta');
            const nodes=await __readPausedWorld('physics-state-world-nodes'),poses=await __readPausedWorld('physics-state-world-poses');
            return {clock,meta,nodes:Array.from(new Float32Array(new Uint32Array(nodes).buffer)),poses:Array.from(new Float32Array(new Uint32Array(poses).buffer))};
          });
          assert(state.clock[0]>0&&state.clock[1]===0&&state.clock[2]===0,'Live mixed scene must keep accepting intervals');
          const count=scene===19?9:19;
          assert.deepEqual(state.meta.slice(0,3),[count,count,0],'Both domains share live acceptance');
          assert(state.poses[6]>.6&&state.poses[6]<2.8,'Live platform remains supported');
          if(scene===19)assert(state.nodes[18]>.8&&state.nodes[18]<1.6,'Live elastic bowl remains supported');
          for(const value of state.nodes)assert(Number.isFinite(value),'Finite live node data');
          fs.writeFileSync(`${output}/scene-${scene}-state.json`,JSON.stringify(state,null,2)+'\n');
        }
        if(scene===23&&url.includes('/webgpu/')){
          const state=await page.evaluate(async()=>({clock:await __readPausedWorld('physics-state-world-clock'),
            poses:await __readPausedWorld('physics-state-world-poses'),mesh:await __readPausedWorld('physics-state-mpm-mesh-metadata'),
            metadata:await __readPausedWorld('physics-state-world-mpm-meta'),points:await __readPausedWorld('physics-state-world-mpm-points')}));
          assert(state.clock[0]>=3250&&state.clock[1]===0&&state.clock[2]===0,'Interactive press completes recovery cycle');
          const poses=new Float32Array(new Uint32Array(state.poses).buffer),points=new Float32Array(new Uint32Array(state.points).buffer);
          assert(poses.length===32,'Interactive press includes its separate joint driver');
          assert(Math.abs(poses[6]-2)<.002,'Dynamic platen settles home');
          assert(Math.abs(poses[10]-2.6)<.0001,'Prescribed driver returns home and stops');
          assert(Math.hypot(poses[8]-poses[4],poses[9]-poses[5],poses[10]-.6-poses[6])<.025,'Interactive actuator joint remains bounded');
          assert(state.metadata[0]===27&&state.metadata[2]===0&&state.mesh[1]>0&&state.mesh[2]===0,'Recovered material remains visible');
          let volume=0;for(let i=0;i<27;i++){
            const p=points.slice(36*i,36*i+36);assert(p.every(Number.isFinite),'Finite recovered material');
            assert(p[0]>.9&&p[0]<2&&p[1]>.9&&p[1]<2&&p[2]>1.3&&p[2]<2.1,'Bounded recovered material');volume+=p[7]*p[32];
          }
          assert(volume>.99*.046656&&volume<1.05*.046656,'Recovered interactive material volume');
          fs.writeFileSync(`${output}/scene-23-state.json`,JSON.stringify({...state,volume},null,2)+'\n');
        }
        if(scene===22&&url.includes('/webgpu/')){
          const state=await page.evaluate(async()=>({clock:await __readPausedWorld('physics-state-world-clock'),
            mesh:await __readPausedWorld('physics-state-mpm-mesh-metadata'),metadata:await __readPausedWorld('physics-state-world-mpm-meta'),points:await __readPausedWorld('physics-state-world-mpm-points')}));
          assert(state.clock[0]>0&&state.clock[1]===0&&state.clock[2]===0,'Material scene must accept intervals');
          assert.equal(state.metadata[0],27);assert.equal(state.metadata[2],0);
          assert(state.mesh[1]>0&&state.mesh[1]<=state.mesh[0]&&state.mesh[2]===0,'Resident material surface is nonempty and valid');
          const points=new Float32Array(new Uint32Array(state.points).buffer);
          for(let i=0;i<27;i++){
            const p=points.slice(36*i,36*i+3);
            assert(p.every(Number.isFinite)&&Math.abs(p[0])<.8&&Math.abs(p[1])<.8&&p[2]>0&&p[2]<1.2,'Bounded material');
          }
          fs.writeFileSync(`${output}/scene-22-state.json`,JSON.stringify(state,null,2)+'\n');
          const accepted=await page.screenshot({clip:sceneClip,path:`${output}/mpm-accepted.png`});
          await page.evaluate(values=>__writePausedWorld('physics-state-world-mpm-meta',values),[27,0,16777216,0]);
          await page.waitForTimeout(150);
          assert((await page.screenshot({clip:sceneClip,path:`${output}/mpm-rejected.png`})).equals(accepted),'Rejected material remains visible');
          await page.evaluate(()=>__writePausedWorld('physics-state-world-mpm-meta',[0,0,0,0]));
          await page.waitForTimeout(150);
          assert(!(await page.screenshot({clip:sceneClip,path:`${output}/mpm-hidden.png`})).equals(accepted),'Active-prefix mask hides material');
          await page.evaluate(values=>__writePausedWorld('physics-state-world-mpm-meta',values),state.metadata);
          await page.waitForTimeout(150);
          assert((await page.screenshot({clip:sceneClip})).equals(accepted),'Restoring material prefix restores image');
        }
        if(scene===21&&url.includes('/webgpu/')){
          const state=await page.evaluate(async()=>({clock:await __readPausedWorld('physics-state-world-clock'),
            grains:await __readPausedWorld('physics-state-world-grain-meta'),elastic:await __readPausedWorld('physics-state-world-elastic-meta'),
            spheres:await __readPausedWorld('physics-state-world-grain-spheres'),nodes:await __readPausedWorld('physics-state-world-nodes')}));
          assert(state.clock[0]>0&&state.clock[1]===0&&state.clock[2]===0,'Three-domain scene keeps accepting intervals');
          assert.deepEqual(state.grains.slice(0,3),[4,4,0],'Grain shared gate');
          assert.deepEqual(state.elastic.slice(0,3),[9,9,0],'Elastic shared gate');
          const spheres=new Float32Array(new Uint32Array(state.spheres).buffer);
          for(let i=0;i<4;i++)assert(Number.isFinite(spheres[4*i+2])&&spheres[4*i+2]>.5&&spheres[4*i+2]<3,'Bounded visible grains');
          fs.writeFileSync(`${output}/scene-${scene}-state.json`,JSON.stringify(state,null,2)+'\n');
        }
        if(scene===20&&url.includes('/webgpu/')){
          const state=await page.evaluate(async()=>{
            const clock=await __readPausedWorld('physics-state-world-clock');
            const meta=await __readPausedWorld('physics-state-world-grain-meta');
            const grains=await __readPausedWorld('physics-state-world-grain-spheres');
            const poses=await __readPausedWorld('physics-state-world-poses');
            return {clock,meta,grains:Array.from(new Float32Array(new Uint32Array(grains).buffer)),poses:Array.from(new Float32Array(new Uint32Array(poses).buffer))};
          });
          assert(state.clock[0]>0&&state.clock[1]===0&&state.clock[2]===0,'Granular scene must keep accepting intervals');
          assert.deepEqual(state.meta.slice(0,3),[24,24,0],'Grains share world acceptance');
          assert(state.poses[2]>.08&&state.poses[2]<.4,'Spring tray remains supported');
          for(let i=0;i<24;i++){
            const [x,y,z,r]=state.grains.slice(4*i,4*i+4);
            assert([x,y,z,r].every(Number.isFinite),'Finite live grain data');
            assert(Math.abs(x)<1.2&&Math.abs(y)<.9&&z>.15&&z<1,'Grains remain in the tray');
            assert(Math.abs(r-(.11+.01*(i%3)))<1e-6,'Render radius retained');
          }
          fs.writeFileSync(`${output}/scene-${scene}-state.json`,JSON.stringify(state,null,2)+'\n');
          // Debug-only mutations while paused: a rejected interval keeps its
          // accepted geometry visible; dead slots must disappear from rendering.
          const grainView={x:22,y:248,width:1056,height:492};
          const accepted=await page.screenshot({clip:grainView,path:`${output}/grain-accepted.png`});
          await page.evaluate(meta=>__writePausedWorld('physics-state-world-grain-meta',[meta[0],0,8388608,meta[3]]),state.meta);
          await page.waitForTimeout(150);
          assert((await page.screenshot({clip:grainView,path:`${output}/grain-rejected.png`})).equals(accepted),'Rejected interval must retain visible accepted grains');
          const identities=await page.evaluate(async()=>{
            const ids=await __readPausedWorld('physics-state-world-grain-ids');
            const dead=ids.slice();for(let i=1;i<dead.length;i+=4)dead[i]=0;
            __writePausedWorld('physics-state-world-grain-ids',dead);return ids;
          });
          await page.waitForTimeout(150);
          assert(!(await page.screenshot({clip:grainView})).equals(accepted),'Inactive grain slots must not render');
          await page.evaluate(({meta,ids})=>{
            __writePausedWorld('physics-state-world-grain-meta',meta);
            __writePausedWorld('physics-state-world-grain-ids',ids);
          },{meta:state.meta,ids:identities});
          await page.waitForTimeout(150);
          assert((await page.screenshot({clip:grainView})).equals(accepted),'Restoring grain identities restores the image');
        }
        await page.mouse.click(305,65); // Resume before rebuilding.
      }
      await page.mouse.click(385,65); // Rebuild after interaction.
      await page.waitForTimeout(150);
      assert.equal(await page.locator('#status').textContent(),'','Runtime status must be clear');
      assert.deepEqual(errors,[],`Scene ${scene} runtime errors`);
      console.log(`Scene ${scene}: frames, interaction, rebuild and rendering passed`);
    }
    await page.mouse.click(110,220,{delay:80}); // Inspect the last scene's physics diagnostics.
    await page.screenshot({path:`${output}/diagnostics.png`});
    await page.mouse.click(110,220,{delay:80});
    await page.setViewportSize({width:390,height:844});
    await page.screenshot({path:`${output}/portrait.png`});
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
