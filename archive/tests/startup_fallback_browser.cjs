const assert=require('node:assert/strict');
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE||'playwright');
const browserLaunch=require('./browser_launch.cjs');
(async()=>{
 const [url,chrome]=process.argv.slice(2);assert(url&&chrome,'WEBGPU_URL CHROME');
 const browser=await chromium.launch(browserLaunch({executablePath:chrome,headless:false}));
 try{
  for(const mode of ['missing','unavailable','rejected']){
   const page=await browser.newPage({viewport:{width:1100,height:800}}),errors=[],scripts=[];
   page.on('pageerror',e=>errors.push(e.message));
   page.on('request',r=>{if(r.resourceType()==='script')scripts.push(r.url());});
   await page.addInitScript(mode=>{
    if(location.pathname.includes('/webgpu/'))Object.defineProperty(navigator,'gpu',{configurable:true,value:mode==='missing'?undefined:{requestAdapter:()=>mode==='rejected'?Promise.reject(Error('diagnostic adapter failure')):Promise.resolve(null)}});
    window.__frames=0;const raf=window.requestAnimationFrame;
    window.requestAnimationFrame=cb=>raf.call(window,t=>{++window.__frames;cb(t);});
   },mode);
   const target=new URL(url);target.searchParams.set('scene','22');await page.goto(target.href);
   await page.waitForURL('**/webgl2/fidgets.html?**',{timeout:30000});
   await page.waitForFunction(()=>window.__frames>=30,null,{timeout:60000});
   const landed=new URL(page.url());assert.equal(landed.searchParams.get('scene'),'22');
   assert.equal(landed.searchParams.get('fallback'),'webgpu-unavailable');
   assert.equal(await page.locator('#status').textContent(),'');
   assert.match(await page.locator('#backend-notice').textContent(),/Running WebGL2/);
   assert(!scripts.some(url=>url.includes('/webgpu/fidgets.js')),'Unavailable WebGPU never starts WASM');
   assert(scripts.some(url=>url.includes('/webgl2/fidgets.js')),'Fallback engine loaded');
   await page.mouse.click(385,65);await page.waitForTimeout(500);assert.equal(await page.locator('#status').textContent(),'');
   assert.deepEqual(errors,[]);console.log(mode+': fallback preserves scene, renders and rebuilds');await page.close();
  }
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
