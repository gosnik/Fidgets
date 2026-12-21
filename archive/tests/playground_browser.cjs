const assert=require('node:assert/strict');
const fs=require('node:fs');
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE||'playwright');
const launch=require('./browser_launch.cjs');
const capture=require('./webgpu_canvas_capture.cjs');
(async()=>{
 const [url,chrome,output='/tmp/fidgets-playground-interactive']=process.argv.slice(2);
 fs.mkdirSync(output,{recursive:true});
 const browser=await chromium.launch(launch({executablePath:chrome,args:url.includes('webgpu')?['--enable-unsafe-webgpu']:[]}));
 try{
  const page=await browser.newPage({viewport:{width:1200,height:900}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  if(url.includes('/webgpu/'))await capture.install(page);
  const target=new URL(url);target.searchParams.set('scene','24');target.searchParams.set('test','1');
  await page.goto(target.toString());
  await page.waitForFunction(()=>window.fidgetsPlayground?.steps>30,null,{timeout:60000});
  const before=await page.evaluate(()=>({...fidgetsPlayground,wall:performance.now()}));
  await page.waitForTimeout(4000);
  const after=await page.evaluate(()=>({...fidgetsPlayground,wall:performance.now()}));
  const rate=(after.steps-before.steps)/(after.wall-before.wall);
  assert(after.steps>before.steps,'Shared clock advances');
  assert.equal(after.fault,'');
  console.log(JSON.stringify({url:page.url(),rate,framesRate:after.rate,steps:after.steps}));
  for(let i=0;i<13;i++){
   // Use the same camera action as the Focus station menu. All grabbing below
   // still uses ordinary mouse events and the real ray-intersection path.
   await page.evaluate(i=>Module._fidgets_focus_station(i),i);
   await page.waitForTimeout(100);
   let sample,held=false;
   for(let attempt=0;attempt<4&&!held;attempt++){
    await page.evaluate(i=>{window.playgroundRaySample=undefined;window.playgroundPickRequest=i;},i);
    await page.waitForFunction(()=>window.playgroundRaySample!==undefined);
    sample=await page.evaluate(()=>playgroundRaySample);
    assert(sample,'Visible ray intersection at station '+i);
    await page.mouse.move(sample.x,sample.y);await page.mouse.down();
    await page.waitForTimeout(100);
    const state=await page.evaluate(()=>fidgetsPlayground);
    assert.equal(state.fault,'','Station '+i+' before grab');held=state.held;
    if(!held)await page.mouse.up();
   }
   assert(held,'Ray click grabs moving geometry at station '+i);
   await page.mouse.move(sample.x+12,sample.y-8,{steps:8});
   await page.waitForTimeout(200);await page.mouse.up();
   await page.waitForFunction(()=>!fidgetsPlayground.held);
   const result=await page.evaluate(()=>({fault:fidgetsPlayground.fault,steps:fidgetsPlayground.steps}));
   assert.equal(result.fault,'','Station '+i+' remains stable');
   console.log(JSON.stringify({station:i,kind:sample.kind,...result}));
  }
  await page.mouse.click(540,65);await page.waitForTimeout(150);
  await page.mouse.move(1180,880);if(page.url().includes('/webgpu/'))fs.writeFileSync(output+'/playground.png',await capture.capture(page));
  else await page.screenshot({path:output+'/playground.png'});
  assert.deepEqual(errors,[]);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
