const browserLaunch=require('./browser_launch.cjs');
// UI crash/rebuild resilience under repeated input. Physical acceptance is checked
// separately by world_tests; a safely paused scene is permitted by this smoke test.
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
(async()=>{
 const [url,executablePath,output='/tmp/fidgets-world-stress']=process.argv.slice(2);
 assert(url&&executablePath,'Usage: world_stress_browser.cjs URL CHROME OUTPUT');
 fs.mkdirSync(output,{recursive:true});
 const scenes=(process.env.FIDGETS_WORLD_STRESS_SCENES||'20,21').split(',').map(Number);
 assert(scenes.length&&scenes.every(scene=>scene===20||scene===21),'Supported stress scenes: 20,21');
 const browser=await chromium.launch(browserLaunch({executablePath,headless:false,args:url.includes('/webgpu/')?['--enable-unsafe-webgpu']:[]}));
 try {
  const page=await browser.newPage({viewport:{width:1100,height:800}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.addInitScript(()=>{window.__frames=0;const raf=window.requestAnimationFrame;
   window.requestAnimationFrame=callback=>raf.call(window,time=>{++window.__frames;callback(time);});});
  for(const scene of scenes){
   const target=new URL(url);target.searchParams.set('scene',scene);
   await page.goto(target.toString());
   await page.waitForFunction(()=>window.__frames>=30,null,{timeout:30000});
   for(let i=0;i<60;i++)await page.mouse.click(65,180);
   await page.waitForTimeout(4000);
   const before=await page.evaluate(()=>window.__frames);
   await page.screenshot({path:`${output}/scene-${scene}-stressed.png`});
   await page.waitForFunction(n=>window.__frames>n+5,before,{timeout:10000});
   assert.deepEqual(errors,[],'Physics rejection must not escape the frame callback');
   assert.equal(await page.locator('#status').textContent(),'');
   await page.mouse.click(385,65);
   const rebuilt=await page.evaluate(()=>window.__frames);
   await page.waitForFunction(n=>window.__frames>n+15,rebuilt,{timeout:10000});
   await page.screenshot({path:`${output}/scene-${scene}-rebuilt.png`});
   assert.deepEqual(errors,[],'Rebuild must remain usable after heavy input');
   console.log(`Scene ${scene}: 60 repeated pushes, frame loop and rebuild passed`);
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
