const assert=require('node:assert/strict');
const {chromium}=require(process.env.FIDGETS_PLAYWRIGHT_MODULE||'playwright');
const browserLaunch=require('./browser_launch.cjs');
(async()=>{
 const [url,chromePath]=process.argv.slice(2);
 assert(url&&chromePath,'Usage: node mpm_compute_browser.cjs FIXTURE_URL CHROME_PATH');
 const browser=await chromium.launch(browserLaunch({executablePath:chromePath,headless:process.env.FIDGETS_HEADLESS==='1',args:['--enable-unsafe-webgpu']}));
 try {
  const page=await browser.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text());}});
  await page.addInitScript(()=>{
   const audit=window.__mpmAudit={buffers:new Map(),active:false,stats:{}};
   audit.begin=()=>{audit.stats={allocations:0,uploads:0,maps:0,copies:0,waits:0,dispatches:0,uploadBytes:0,zeroByteWrites:0};audit.active=true;};
   audit.end=()=>{audit.active=false;};
   audit.read=async label=>{
    if(audit.active)throw Error('Readback during simulation');
    const source=audit.buffers.get(label);if(!source)throw Error('Missing buffer '+label);
    const staging=audit.device.createBuffer({size:source.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const encoder=audit.device.createCommandEncoder();encoder.copyBufferToBuffer(source,0,staging,0,source.size);
    audit.device.queue.submit([encoder.finish()]);await staging.mapAsync(GPUMapMode.READ);
    const out=new Uint32Array(staging.getMappedRange()).slice();staging.unmap();staging.destroy();return out;
   };
   const create=GPUDevice.prototype.createBuffer;
   GPUDevice.prototype.createBuffer=function(desc){
    if(audit.active)audit.stats.allocations++;
    if(desc.label?.startsWith('physics-state-'))desc={...desc,usage:desc.usage|GPUBufferUsage.COPY_SRC};
    const buffer=create.call(this,desc);
    if(desc.label?.startsWith('physics-state-')){audit.buffers.set(desc.label,buffer);audit.device=this;}
    return buffer;
   };
   for(const [proto,name,stat] of [[GPUQueue.prototype,'writeBuffer','uploads'],[GPUBuffer.prototype,'mapAsync','maps'],[GPUCommandEncoder.prototype,'copyBufferToBuffer','copies'],[GPUQueue.prototype,'onSubmittedWorkDone','waits'],[GPUComputePassEncoder.prototype,'dispatchWorkgroups','dispatches']]){
    const original=proto[name];proto[name]=function(...args){if(audit.active){if(name==='writeBuffer'){const width=args[2].BYTES_PER_ELEMENT||1;const bytes=args[4]!==undefined?args[4]*width:args[2].byteLength-(args[3]||0)*width;audit.stats.uploadBytes+=bytes;if(bytes>0)audit.stats.uploads++;else audit.stats.zeroByteWrites++;}else audit.stats[stat]++;}return original.apply(this,args);};
   }
  });
  await page.goto(url);await page.waitForFunction(()=>window.mpmFixtureReady);
  let dispatches=0;
  const first=Number(process.env.FIDGETS_MPM_FIRST_CASE||0);
  assert(Number.isInteger(first)&&first>=0&&first<137,'Valid first MPM fixture');
  for(let c=first;c<137;c++){
   await page.evaluate(c=>Module._mpm_fixture_run(c),c);
   await page.waitForFunction(()=>window.mpmFixtureResult,null,{timeout:600000});
   const result=await page.evaluate(async()=>{
    const a=window.__mpmAudit,e=window.mpmExpected;
    const check=(ok,why)=>{if(!ok)throw Error('MPM case '+window.mpmFixtureResult.testCase+': '+why);};
    const stats={...a.stats};
    for(const k of ['allocations','uploads','maps','copies','waits'])check(stats[k]===0,'runtime '+k+' '+JSON.stringify(stats));
    check(stats.dispatches>0,'missing GPU dispatch');
    if(window.mpmFixtureResult.testCase>=130){
      const c=window.mpmFixtureResult.testCase,clock=await a.read('physics-state-mgs-retry-clock'),status=await a.read('physics-state-retry-state');
      const accepted=[130,134,136].includes(c),error=[131,133].includes(c)?8388608:[132,135].includes(c)?16777216:0;
      check(clock[0]===(accepted?(c===134?2:1):0)&&clock[1]===0&&clock[2]===error&&clock[3]===Number(accepted),'retry clock/error '+clock);
      check(status[2]===(accepted?1:2)&&status[0]===(c===136?4:accepted||c===133?2:c===131?1:0),'retry status/level '+status);
      const names=['mgs-source-points','mgs-source-material-meta','mgs-common','mgs-source-spheres','mgs-source-motion','mgs-source-rotation','mgs-source-grain-meta','mgs-source-settings','mgs-source-finish','mgs-source-grain-settings','mpm-boundary-reactions','dem-history-saved','dem-history-keys','dem-history-sorted','dem-history-meta'];
      if(!accepted)for(const i of [0,3,4,5,7,8,9,10,11,12,13,14]){const actual=await a.read('physics-state-'+names[i]),root=await a.read('physics-state-mgs-retry-root-'+i);check(actual.every((v,j)=>v===root[j]),'failed retry state '+names[i]);}
      else {const pw=await a.read('physics-state-mgs-source-points'),gw=await a.read('physics-state-mgs-source-spheres'),p=new Float32Array(pw.buffer),g=new Float32Array(gw.buffer),shift=c===136?0:c===134?.12:.06;check(Math.abs(p[0]-(c===136?.4:c===134?.6:.8)-shift)<.002&&Math.abs(g[0]-.4-shift)<.002,'whole interval displacement');if(c===136){const h=await a.read('physics-state-dem-history-meta');check(h[0]>=2,'accepted new grain contacts');}}
      const mw=await a.read('physics-state-mgs-source-settings'),gw=await a.read('physics-state-mgs-source-grain-settings');check(mw[0]===981668463&&gw[0]===981668463,'outer dt restored');
      return {case:c,clock:Array.from(clock),retry:Array.from(status),...stats};
    }
    if(window.mpmFixtureResult.testCase>=128){
      const sourceNames=['mgs-source-points','mgs-source-material-meta','mgs-common','mgs-source-spheres','mgs-source-motion','mgs-source-rotation','mgs-source-grain-meta','mgs-source-settings','mgs-source-finish','mgs-source-grain-settings','mpm-boundary-reactions','dem-history-saved','dem-history-keys','dem-history-sorted','dem-history-meta'];
      const failure=await a.read('physics-state-mgs-failure-0');check(failure[2]===4194304,'captured late failure');
      const root=await a.read('physics-state-mgs-root-14'),partial=await a.read('physics-state-mgs-partial-14');
      check(root[0]>0&&partial[0]>root[0],'contact birth '+root[0]+' -> '+partial[0]);
      const oldSort=await a.read('physics-state-mgs-root-13'),newSort=await a.read('physics-state-mgs-partial-13');
      check(oldSort.some((v,i)=>v!==newSort[i]),'persistent lookup changed');
      for(const index of [10,11]){const words=await a.read('physics-state-mgs-root-'+index),values=new Float32Array(words.buffer);check(values.some((v,i)=>i%4<3&&Number.isFinite(v)&&Math.abs(v)>1e-9),'nonzero reaction/history '+index);}
      const prefix=window.mpmFixtureResult.testCase===128?'root':'partial';
      for(let i=0;i<sourceNames.length;i++){const actual=await a.read('physics-state-'+sourceNames[i]),expected=await a.read('physics-state-mgs-'+prefix+'-'+i);check(actual.length===expected.length&&actual.every((v,j)=>v===expected[j]),'bit exact rollback/replay '+sourceNames[i]);}
      return {case:window.mpmFixtureResult.testCase,contacts:[root[0],partial[0]],...stats};
    }
    if(window.mpmFixtureResult.testCase>=117){
      const e=window.mpmExpected,gate=await a.read('physics-state-mgs-common'),points=await a.read('physics-state-mgs-source-points'),spheres=await a.read('physics-state-mgs-source-spheres'),motion=await a.read('physics-state-mgs-source-motion'),rotation=await a.read('physics-state-mgs-source-rotation');
      check(gate[2]===e.error,'combined gate '+gate[2]+' expected '+e.error);
      if(e.error||!e.pair)for(const [actual,expected] of [[points,e.points],[spheres,e.spheres],[motion,e.motion]]){
        const x=new Float32Array(actual.buffer),y=new Float32Array(new Uint32Array(expected).buffer);
        for(let i=0;i<actual.length;i++)check(e.error?actual[i]===expected[i]:Number.isFinite(x[i])&&Math.abs(x[i]-y[i])<3e-5,'combined CPU oracle '+i);
      }
      if(e.error)for(let i=0;i<e.n;i++)check(rotation[4*i]===0&&rotation[4*i+1]===0&&rotation[4*i+2]===0&&rotation[4*i+3]===1065353216,'rejected grain rotation');
      if(!e.error){const p=new Float32Array(points.buffer),m=new Float32Array(motion.buffer),momentum=[p[4],p[5],p[6]],gravity=[118,123].includes(window.mpmFixtureResult.testCase)?-1:0,damping=window.mpmFixtureResult.testCase===123?2:0;
        for(let i=0;i<e.n;i++)for(let k=0;k<3;k++)momentum[k]+=m[8*i+k]*m[8*i+3];
        const initial=window.mpmFixtureResult.testCase===127?[.03,0,0]:gravity?[0,0,0]:[.1,0,-.2],expected=initial.map((v,k)=>(v+(k===2?gravity*.001*(1+2*e.n):0))*Math.exp(-damping*.001));
        check(Math.hypot(...momentum.map((v,k)=>v-expected[k]))<3e-5,'combined momentum/gravity/damping');
        if(e.pair){const values=await a.read('physics-state-dem-grain-accumulated'),f=new Float32Array(values.buffer);check(f[0]<0&&f[12]>0&&Math.abs(f[0]+f[12])<1e-6,'DEM pair equal/opposite repulsion');}
      }
      return {case:window.mpmFixtureResult.testCase,...stats};
    }
    if(window.mpmFixtureResult.testCase>=108){
      const e=window.mpmExpected,gate=await a.read('physics-state-mgb-common'),motion=await a.read('physics-state-mgb-source-motion'),nodes=await a.read('physics-state-mgb-source-nodes');
      check(gate[2]===e.error,'grain bridge common error '+gate[2]);
      for(const [actual,expected,kind] of [[motion,e.motion,'motion'],[nodes,e.nodes,'grid']]){
        const f=new Float32Array(actual.buffer),g=new Float32Array(new Uint32Array(expected).buffer);
        for(let i=0;i<actual.length;i++){
          const numeric=!e.error&&i%4!==3&&(kind==='motion'?i<8:Math.floor(i/4)===13);
          check(numeric?Number.isFinite(f[i])&&Math.abs(f[i]-g[i])<2e-5:actual[i]===expected[i],'grain bridge '+kind+' '+i);
        }
      }
      return {case:window.mpmFixtureResult.testCase,...stats};
    }
    if(window.mpmFixtureResult.testCase>=104&&window.mpmFixtureResult.testCase<=105){
      const accepted=window.mpmFixtureResult.testCase===105,clock=await a.read('physics-state-world-clock'),poses=await a.read('physics-state-world-poses'),vel=await a.read('physics-state-world-velocities'),p=new Float32Array(poses.buffer),v=new Float32Array(vel.buffer);
      check(clock[0]===(accepted?1:0)&&clock[1]===0&&clock[2]===(accepted?0:33554432),'scheduled retry clock');
      check(Math.abs(p[0]-(accepted?3.01:3))<2e-6&&p[1]===3&&p[2]===3,'scheduled retry pose');
      check(Math.abs(v[0]-(accepted?.1:0))<1e-7&&v[1]===0&&v[2]===0&&vel[3]===2,'scheduled retry linear command');
      check(v[8]===0&&v[9]===0&&Math.abs(v[10]-(accepted?.2:0))<1e-7,'scheduled retry angular command');
      return {case:window.mpmFixtureResult.testCase,accepted,...stats};
    }
    if(window.mpmFixtureResult.testCase>=101){
      const bits=await a.read('physics-state-press-history'),f=new Float32Array(bits.buffer),mechanism=window.mpmFixtureResult.testCase>=106,loaded=window.mpmFixtureResult.testCase===107,cycle=window.mpmFixtureResult.testCase===103||mechanism,driven=window.mpmFixtureResult.testCase>=102,steps=cycle?3250:1000;
      check(bits[0]===steps,'every press interval sampled');let work=0,reaction=0,expectedWork=0,jointImpulse=0,compressed=0,volume=0,minJ=1,maxSpeed=0,maxForce=0;
      for(let step=0;step<steps;step++){
        const o=4+36*step;
        check(bits[o]===step+1&&bits[o+1]===0&&bits[o+2]===0&&bits[o+3]===27,'accepted press clock and state at '+step+' '+Array.from(bits.slice(o,o+4)));
        const v=f.slice(o,o+36);check(v.slice(4).every(Number.isFinite),'finite press diagnostics');
        check(v[4]>(cycle?.9:1)&&v[5]>(cycle?.9:1)&&v[6]>1.3&&v[8]<(cycle?2:1.9)&&v[9]<(cycle?2:1.9)&&v[10]<(cycle?2.1:1.9)&&v[7]>=.2&&v[11]<=5&&v[12]<3&&v[10]<v[26]-.05,'press stability envelope at '+step);
        const elapsed=step+1,z=!driven?2:!cycle||elapsed<=1000?2-.00012*elapsed:elapsed<=1250?1.88:elapsed<=2250?1.88+.00012*(elapsed-1250):2;
        const velocity=!driven?0:!cycle||step<1000?-.12:step<1250?0:step<2250?.12:0;
        check(Math.abs((mechanism?v[30]-.6:v[26])-z)<.0001,'prescribed press trajectory');expectedWork-=velocity*v[18];
        if(mechanism){check(v[35]<.025,'bounded actuator joint separation');if(step<1250)jointImpulse-=v[34]*.001;if(step===3249)check(Math.abs(v[26]-2)<.002,'mechanical platen settles home');}
        check(v[19]>=0,'press dissipation bound');work+=v[23];reaction+=v[18];volume=v[13];if(step===999)compressed=volume;minJ=Math.min(minJ,v[7]);maxSpeed=Math.max(maxSpeed,v[12]);maxForce=Math.max(maxForce,Math.abs(v[18])/.001);
      }
      check(mechanism?Math.abs(work)<1e-6:Math.abs(work-expectedWork)<1e-5*(1+Math.abs(work)),'prescribed work/reaction balance');
      if(mechanism){
        if(loaded)check(jointImpulse>window.__mechanismUnloadedImpulse+.05&&reaction>.05&&compressed<.99*.046656&&volume>1.01*compressed&&volume<1.05*.046656,'material load reaches actuator and recovers');
        else {window.__mechanismUnloadedImpulse=jointImpulse;check(Math.abs(reaction)<1e-6,'uncoupled control has no material load');}
      }
      else if(cycle)check(volume>1.01*compressed&&volume<1.05*.046656,'scheduled retraction volume recovery');
      else if(driven)check(window.__pressControlVolume>0&&volume<.99*window.__pressControlVolume&&work>0&&reaction>0,'press compression and load relative to control');else window.__pressControlVolume=volume;
      return {case:window.mpmFixtureResult.testCase,driven,cycle,mechanism,loaded,jointImpulse,compressed,volume,work,reaction,minJ,maxSpeed,maxForce,...stats};
    }
    if(window.mpmFixtureResult.testCase>=98 || (window.mpmFixtureResult.testCase>=56 && window.mpmFixtureResult.testCase<=60)) {
      const c=window.mpmFixtureResult.testCase, bits=await a.read('physics-state-mpm-boundary-reactions'), r=new Float32Array(bits.buffer);
      const j=c===99||e.worldError?0:c>=98?-.6:2*e.bodyV;
      for(let i=0;i<2;i++) {
        const v=r.slice(8*i,8*i+8);check(v.every(Number.isFinite),'finite reaction');
        check(Math.abs(v[2]-j)<2e-5,'summed impulse and rejected history');
        check([0,1,4,6].every(k=>Math.abs(v[k])<2e-5),'symmetric reaction');
        check(Math.abs(v[5]-(c===100?.06:0))<2e-5,'off-centre torque');
        check(v[3]>=0&&Math.abs(v[7]-((c===98||c===100)?.12:0))<2e-5,'dissipation and prescribed work');
        if(c===98||c===100)check(Math.abs(v[3]-.36)<2e-5,'driven dissipation balance');
      }
      if(c>=98){const bits=await a.read('physics-state-mpm-solve-nodes'),body=await a.read('physics-state-mpm-solve-velocities'),n=new Float32Array(bits.buffer),v=new Float32Array(body.buffer);
        check(Math.abs(n[54]-.2)<2e-5&&body.every((x,i)=>x===e.velocities[i]),'driven grid and preserved kinematic velocity');
        const gate=await a.read(c===98?'physics-state-mpm-reaction-reject':'physics-state-mpm-solve-common');check(gate[2]===(c===98?8:0),'second solve gate');
        return {case:c,reactions:Array.from(r),...stats};}
    }
    if(window.mpmFixtureResult.testCase>=95){
      const bits=await a.read('physics-state-mpm-mesh-vertices'),metadata=await a.read('physics-state-mpm-mesh-metadata'),source=await a.read('physics-state-surface-fixture-points'),vertices=new Float32Array(bits.buffer),edges=new Map();
      check(metadata[2]===0&&(e.empty?metadata[1]===0:metadata[1]>0),'curved active prefix');check(source.every((v,i)=>v===e.initial[i]),'curved source preserved');
      const dot=(a,b)=>a.reduce((s,v,k)=>s+v*b[k],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];let area=0,volume=0;
      for(let i=0;i<vertices.length/24;i++){const v=Array.from(vertices.slice(24*i,24*(i+1)));if(i>=metadata[1]){check(v.every(x=>x===0),'curved unused output cleared');continue;}
        const p=[],normals=[],keys=[];for(let j=0;j<3;j++){const a=v.slice(8*j,8*j+8);check(a.every(Number.isFinite)&&a[3]===1&&a[7]===0,'curved vertex ABI');p.push(a.slice(0,3));normals.push(a.slice(4,7));keys.push(a.slice(0,3).map(x=>Math.round(x*1e6)));
          const r=Math.hypot(...p[j]);check(Math.abs(r-e.radius)<.02,'curved analytic radius');check(Math.abs(Math.hypot(...normals[j])-1)<2e-5&&dot(p[j],normals[j])/r>.95,'curved outward normal');}
        const face=cross(p[1].map((v,k)=>v-p[0][k]),p[2].map((v,k)=>v-p[0][k]));check(dot(face,normals[0].map((v,k)=>v+normals[1][k]+normals[2][k]))>0,'curved outward winding');area+=.5*Math.hypot(...face);volume+=dot(p[0],cross(p[1],p[2]))/6;
        for(let j=0;j<3;j++){const key=JSON.stringify([keys[j],keys[(j+1)%3]].sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b))));edges.set(key,(edges.get(key)||0)+1);}
      }
      check([...edges.values()].every(n=>n===2),'closed curved manifold edges');if(!e.empty){const a=4*Math.PI*e.radius**2,vol=a*e.radius/3;check(Math.abs(area/a-1)<.1&&Math.abs(volume/vol-1)<.1,'curved area/enclosed volume');}
      return {case:window.mpmFixtureResult.testCase,triangles:metadata[1],area,volume,...stats};
    }
    if(window.mpmFixtureResult.testCase>=88){
      const bits=await a.read('physics-state-mpm-mesh-vertices'),metadata=await a.read('physics-state-mpm-mesh-metadata'),source=await a.read('physics-state-mesh-fixture-field');
      check(metadata[0]===e.capacity&&metadata[2]===e.error&&metadata[1]<=e.capacity,'mesh metadata');
      check(source.every((v,i)=>v===e.initial[i]),'mesh input preserved');
      const count=metadata[1],vertices=new Float32Array(bits.buffer),edges=new Map();let area=0;
      check(e.error?count===0:e.area>0?count>0:count===0,'mesh active prefix');if(window.mpmFixtureResult.testCase===88)check(count===8,'plane triangle count');
      const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
      for(let i=0;i<e.capacity;i++){
        const data=vertices.slice(24*i,24*(i+1));if(i>=count||e.error){check(data.every(v=>v===0),'mesh unused/failed output cleared');continue;}
        const p=[],normal=[],keys=[];
        for(let j=0;j<3;j++){const v=Array.from(data.slice(8*j,8*j+8));check(v.every(Number.isFinite)&&v[3]===1&&v[7]===0,'vertex ABI');p.push(v.slice(0,3));normal.push(v.slice(4,7));keys.push(v.slice(0,3).map(x=>Math.round(x*1e6)));
          check(v.slice(0,3).every(x=>x>=-1e-6&&x<=1+1e-6),'vertex in grid');
          check(Math.abs((e.diagonal?v[0]+v[1]+v[2]:v[0])-e.iso)<2e-6,'analytic isoplane');
          const c=e.diagonal?-1/Math.sqrt(3):-1;check(Math.abs(Math.hypot(...normal[j])-1)<2e-5&&Math.abs(v[4]-c)<2e-5&&Math.abs(v[5]-(e.diagonal?c:0))<2e-5&&Math.abs(v[6]-(e.diagonal?c:0))<2e-5,'outward unit normal');
        }
        const face=cross(p[1].map((v,k)=>v-p[0][k]),p[2].map((v,k)=>v-p[0][k]));check(face.reduce((s,v,k)=>s+v*normal[0][k],0)>0,'outward nondegenerate winding');area+=.5*Math.hypot(...face);
        for(let j=0;j<3;j++){const endpoints=[keys[j],keys[(j+1)%3]].sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b))),key=JSON.stringify(endpoints);const old=edges.get(key);edges.set(key,{count:(old?.count||0)+1,endpoints});}
      }
      check(Math.abs(area-e.area)<2e-5,'analytic area '+area);
      for(const {count,endpoints:[a,b]} of edges.values()){check(count<=2,'nonmanifold edge');if(count===1)check(a.some((v,k)=>(v===0&&b[k]===0)||(v===1000000&&b[k]===1000000)),'unmatched interior edge');}
      return {case:window.mpmFixtureResult.testCase,triangles:count,area,...stats};
    }
    if(window.mpmFixtureResult.testCase>=82){
      const bits=await a.read('physics-state-mpm-surface-field'),metadata=await a.read('physics-state-mpm-surface-metadata'),source=await a.read('physics-state-surface-fixture-points'),field=new Float32Array(bits.buffer);
      check(metadata[0]===175&&metadata[1]===(e.error?0:175)&&metadata[2]===e.error&&metadata[3]===e.count,'surface field metadata');
      check(source.every((v,i)=>v===e.initial[i]),'surface preserves source particles');
      for(let i=0;i<field.length;i++){check(Number.isFinite(field[i])&&Math.abs(field[i]-e.field[i])<.001+.0002*Math.abs(e.field[i]),'density/finite-difference gradient '+i);if(e.error||!e.count)check(field[i]===0,'empty/failed field cleared');}
      return {case:window.mpmFixtureResult.testCase,...stats};
    }
    if(window.mpmFixtureResult.testCase===81){
      const clock=await a.read('physics-state-world-clock'),metadata=await a.read('physics-state-world-mpm-meta'),bits=await a.read('physics-state-world-mpm-points'),poseBits=await a.read('physics-state-world-poses');
      check(clock[0]===2000&&clock[1]===0&&clock[2]===0&&clock[3]===1&&metadata[0]===27&&metadata[2]===0,'sustained accepted clock '+Array.from(clock)+' material '+Array.from(metadata));
      const p=new Float32Array(bits.buffer),poses=new Float32Array(poseBits.buffer);let maxSpeed=0,minZ=100,maxZ=-100;
      check(p.every(Number.isFinite),'finite sustained state');
      for(let i=0;i<27;i++){const k=36*i;
        check(Math.abs(p[k])<.8&&Math.abs(p[k+1])<.8&&p[k+2]>-.1&&p[k+2]<1.2,'sustained particle bounds');
        check(bits[k+3]===e.initial[k+3]&&bits[k+7]===e.initial[k+7]&&p[k+32]>=.2&&p[k+32]<=5,'sustained mass/volume/J');
        const speed=Math.hypot(p[k+4],p[k+5],p[k+6]);check(speed<2,'sustained speed');maxSpeed=Math.max(maxSpeed,speed);minZ=Math.min(minZ,p[k+2]);maxZ=Math.max(maxZ,p[k+2]);
      }
      check(Math.abs(poses[0])<.3&&Math.abs(poses[1])<.3&&poses[2]>-.15&&poses[2]<.5,'supported sustained plate');
      return {case:81,minZ,maxZ,maxSpeed,...stats};
    }
    if(window.mpmFixtureResult.testCase>=77){const state=await a.read('physics-state-world-mpm-points'),previous=await a.read('physics-state-world-mpm-previous'),clock=await a.read('physics-state-world-clock'),metadata=await a.read('physics-state-world-metadata');check(previous.every((v,i)=>v===e.initial[i]),'previous material outer interval');if(window.mpmFixtureResult.testCase===80){const retry=await a.read('physics-state-retry-state');check(retry[0]===1&&retry[1]===2&&retry[2]===1&&retry[3]===3&&retry[4]===1&&retry[6]===0,'MPM split retry');}if(e.rejected)check(clock[0]===0&&clock[2]!==0&&metadata[2]!==0&&state.every((v,i)=>v===e.initial[i]),'resident rejected material');else{check(clock[0]===e.steps&&clock[1]===0&&clock[2]===0&&clock[3]===1&&metadata[2]===0,'resident material clock '+Array.from(clock)+' meta '+Array.from(metadata));const p=new Float32Array(state.buffer);check(state[3]===e.initial[3]&&state[7]===e.initial[7],'resident material mass/volume');if(window.mpmFixtureResult.testCase===78){const bodyBits=await a.read('physics-state-world-velocities'),body=new Float32Array(bodyBits.buffer);check(body[2]<0&&p[6]>-1&&Math.abs(p[6]+2*body[2]+1)<3e-5,'resident two-way momentum');}else check(Math.abs(p[2]-e.z)<2e-5&&Math.abs(p[6]-(window.mpmFixtureResult.testCase===80?-1:-.1))<2e-5,'resident material translation');}return {case:window.mpmFixtureResult.testCase,...stats};}
    if(window.mpmFixtureResult.testCase>=74){const gate=await a.read('physics-state-mpm-mechanism-common'),particles=await a.read('physics-state-mpm-mechanism-points'),poses=await a.read('physics-state-mpm-mechanism-poses'),velocity=await a.read('physics-state-mpm-mechanism-velocity'),history=await a.read(window.mpmFixtureResult.historyLabel);check(gate[0]===2&&gate[1]===(e.error?0:2)&&gate[2]===e.error&&gate[3]===1234,'mechanism gate');if(e.error){for(const [actual,expected] of [[particles,e.particles],[poses,e.poses],[velocity,e.velocity],[history,e.history]])check(actual.every((v,i)=>v===expected[i]),'rejected mechanism state/history');}else{const z=new Float32Array(poses.buffer)[2];check(Number.isFinite(z)&&z<=0&&z>-.001,'bounded loaded body');for(const index of [1,3])for(let k=0;k<4;k++)check(poses[4*index+k]===e.poses[4*index+k],'fixed anchor');check(particles[3]===e.particles[3]&&particles[7]===e.particles[7],'particle mass/volume');if(window.mpmFixtureResult.testCase===74){check(z<-1e-6,'free material reaction');window.mpmFreeBodyZ=z;}else{check(window.mpmFreeBodyZ<-1e-6&&Math.abs(z)<.5*Math.abs(window.mpmFreeBodyZ),'joint restrains material load');const penalties=new Float32Array(history.buffer);check(penalties[14]-penalties[12]>4*Math.abs(z)*1e10,'material-loaded joint receives repeated dual updates');const reaction=penalties[14]*z;check(Number.isFinite(reaction)&&Math.abs(reaction)>1e-4,'joint carries material reaction');check(history.some((v,i)=>v!==e.history[i]),'joint history responds');}}return {case:window.mpmFixtureResult.testCase,...stats};}
    if(window.mpmFixtureResult.testCase>=61){const local=await a.read('physics-state-mpm-transfer-meta'),contact=await a.read('physics-state-mpm-solve-gate'),gate=await a.read('physics-state-mpm-material-common');check(local[2]===e.error&&contact[2]===e.contactError&&gate[2]===e.worldError&&gate[0]===(e.integrate?1:41)&&gate[1]===(e.integrate?(e.worldError?0:1):19)&&gate[3]===1234,'material common acceptance');for(const [label,initial,expected] of [['points',e.initial,e.particles],['body',e.initialBody,e.body]]){const bits=await a.read('physics-state-mpm-material-'+label);if(e.worldError)check(bits.every((v,i)=>v===initial[i]),'material rejected source');else{const actual=new Float32Array(bits.buffer),ref=new Float32Array(new Uint32Array(expected).buffer);for(let i=0;i<actual.length;i++)check(Number.isFinite(actual[i])&&Math.abs(actual[i]-ref[i])<3e-5+3e-5*Math.abs(ref[i]),'material CPU response '+label+'/'+i+': '+actual[i]+' vs '+ref[i]);}}if(e.integrate){const bits=await a.read('physics-state-mpm-material-poses');if(e.worldError)check(bits.every((v,i)=>v===e.initialPoses[i]),'rejected rigid pose');else{const actual=new Float32Array(bits.buffer),expected=new Float32Array(new Uint32Array(e.poses).buffer);check((window.mpmFixtureResult.testCase===72?actual[2]===0:actual[2]<0)&&Math.abs(actual[2]-expected[2])<2e-6,'material reaction advances rigid pose');}}return {case:window.mpmFixtureResult.testCase,...stats};}
    if(window.mpmFixtureResult.testCase>=56){const local=await a.read('physics-state-mpm-solve-gate'),gate=await a.read('physics-state-mpm-solve-common'),nodes=await a.read('physics-state-mpm-solve-nodes'),body=await a.read('physics-state-mpm-solve-velocities');check(local[2]===e.error&&gate[2]===e.worldError&&gate[0]===41&&gate[1]===19&&gate[3]===1234,'composed gate');if(e.worldError)check(nodes.every((v,i)=>v===e.nodes[i])&&body.every((v,i)=>v===e.velocities[i]),'composed rejection');else{const n=new Float32Array(nodes.buffer),b=new Float32Array(body.buffer);check(Math.abs(n[54]-e.gridV)<2e-5&&Math.abs(b[2]-e.bodyV)<2e-5&&Math.abs(b[6]-e.bodyV)<2e-5,'refreshed contact response');}return {case:window.mpmFixtureResult.testCase,...stats};}
    if(window.mpmFixtureResult.testCase>=49){const metadata=await a.read('physics-state-mpm-energy-meta'),gate=await a.read('physics-state-mpm-energy-common');check(metadata[0]===1&&metadata[1]===(e.error?0:1)&&metadata[2]===e.error&&metadata[3]===1234,'energy acceptance');check(gate[0]===41&&gate[1]===19&&gate[2]===e.error&&gate[3]===4321,'energy common gate');
     for(const [name,trial,original] of [['nodes','grid',e.nodes],['velocities','body',e.velocities]]){const state=await a.read('physics-state-mpm-energy-'+name),expected=e.error?original:await a.read('physics-state-mpm-trial-'+trial);check(state.length===expected.length&&state.every((v,i)=>v===expected[i]),'energy gated publication');if(!e.error&&name==='nodes')check(state.some((v,i)=>v!==original[i]),'accepted response changes state');}return {case:window.mpmFixtureResult.testCase,...stats};
    }
    if(window.mpmFixtureResult.testCase>=37){
     const meta=await a.read('physics-state-mpm-boundary-meta');check(meta[2]===e.error,'boundary error gate '+meta[2]);
     const packMeta=await a.read('physics-state-mpm-packed-meta');check(packMeta[2]===e.error&&packMeta[0]===(e.error?0:e.pairs.length/4),'packed metadata '+Array.from(packMeta)+' expected '+e.error+'/'+e.pairs.length/4);
     if(!e.error){const bits=await a.read('physics-state-mpm-packed-contacts'),actual=new Float32Array(bits.buffer),expected=new Float32Array(new Uint32Array(e.packed).buffer);check(actual.length===expected.length,'packed size');for(let i=0;i<actual.length;i++)check(Number.isFinite(actual[i])&&Math.abs(actual[i]-expected[i])<2e-5,'packed contact field '+i);}
     check(packMeta[1]===(e.error?0:e.pairs.length/4),'discovered exchange valid count');
     if(!e.error){const bits=await a.read('physics-state-mpm-exchange-output'),actual=new Float32Array(bits.buffer),expected=new Float32Array(new Uint32Array(e.impulses).buffer);check(actual.length===expected.length,'discovered response size');for(let i=0;i<actual.length;i++)check(Number.isFinite(actual[i])&&Math.abs(actual[i]-expected[i])<3e-5+3e-5*Math.abs(expected[i]),'discovered exchange response '+i);}
     {const bits=await a.read('physics-state-mpm-relaxed-output'),actual=new Float32Array(bits.buffer),reference=new Float32Array(new Uint32Array(e.impulses).buffer),gd=new Map(),bd=new Map();
      for(let i=0;i<e.pairs.length;i+=4){gd.set(e.pairs[i],(gd.get(e.pairs[i])||0)+1);if(e.velocities[4*e.pairs[i+1]+3]!==0)bd.set(e.pairs[i+1],(bd.get(e.pairs[i+1])||0)+1);}
      for(let i=0;i<actual.length/12;i++){const weight=i<e.pairs.length/4?1/Math.max(gd.get(e.pairs[4*i]),(bd.get(e.pairs[4*i+1])||0)):0;for(let k=0;k<12;k++)check(Number.isFinite(actual[12*i+k])&&Math.abs(actual[12*i+k]-reference[12*i+k]*weight)<3e-5+3e-5*Math.abs(reference[12*i+k]*weight),'relaxed response');}
      const gridCount=e.nodes.length/4,ownerCount=gridCount+e.poses.length/8,linear=new Float64Array(ownerCount*4),angular=new Float64Array(ownerCount*4);
      for(let i=0;i<e.pairs.length/4;i++){const g=e.pairs[4*i],b=gridCount+e.pairs[4*i+1];for(let k=0;k<4;k++){linear[4*g+k]+=actual[12*i+k];linear[4*b+k]+=actual[12*i+4+k];angular[4*b+k]+=actual[12*i+8+k];}}
      for(const [name,expected] of [['linear',linear],['angular',angular]]){const bits=await a.read('physics-state-mpm-owner-'+name),sums=new Float32Array(bits.buffer);check(sums.length===expected.length,'owner count');for(let i=0;i<sums.length;i++)check(Number.isFinite(sums[i])&&Math.abs(sums[i]-expected[i])<2e-5+2e-5*Math.abs(expected[i]),'owner '+name+' sum '+i);}
      if(!e.error){const packed=new Float32Array(new Uint32Array(e.packed).buffer),nodes=new Map(),bodies=new Map();let work=0,lowerLoss=0;
       for(let i=0;i<e.pairs.length/4;i++){const p=32*i,r=12*i,node=e.pairs[4*i],body=e.pairs[4*i+1];
        if(!nodes.has(node))nodes.set(node,{mass:packed[p+3],v:Array.from(packed.slice(p,p+3)),j:[0,0,0]});
        if(!bodies.has(body))bodies.set(body,{mass:packed[p+7],v:Array.from(packed.slice(p+4,p+7)),w:Array.from(packed.slice(p+8,p+11)),inertia:Array.from(packed.slice(p+24,p+27)),q:Array.from(packed.slice(p+28,p+32)),j:[0,0,0],l:[0,0,0]});
        for(let k=0;k<3;k++){nodes.get(node).j[k]+=actual[r+k];bodies.get(body).j[k]+=actual[r+4+k];bodies.get(body).l[k]+=actual[r+8+k];check(Math.abs(actual[r+k]+actual[r+4+k])<1e-6,'opposite relaxed impulses');}
        work+=actual[r+11];lowerLoss+=actual[r+7];
       }
       const dot=(a,b)=>a.reduce((v,x,k)=>v+x*b[k],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
       const rotate=(q,v)=>{const xyz=q.slice(0,3),t=cross(xyz,v).map(x=>2*x),u=cross(xyz,t);return v.map((x,k)=>x+q[3]*t[k]+u[k]);};
       let change=0;for(const n of nodes.values())change+=dot(n.v,n.j)+dot(n.j,n.j)/(2*n.mass);
       for(const b of bodies.values())if(b.mass>0){const norm=Math.hypot(...b.q),q=b.q.map(x=>x/norm),local=rotate([-q[0],-q[1],-q[2],q[3]],b.l);change+=dot(b.v,b.j)+dot(b.j,b.j)/(2*b.mass)+dot(b.w,b.l)+local.reduce((v,x,k)=>v+x*x/(2*b.inertia[k]),0);}
       check(change<=work-lowerLoss+2e-5*(1+Math.abs(work)+lowerLoss),'simultaneous kinetic energy bound '+change+' work '+work+' lower loss '+lowerLoss);
      }

     }
     {const sourceBody=await a.read('physics-state-mpm-boundary-velocities');if(!e.committed)check(sourceBody.length===e.velocities.length&&sourceBody.every((v,i)=>v===e.velocities[i]),'source rigid velocities changed');
      const gridBits=await a.read('physics-state-mpm-trial-grid'),bodyBits=await a.read('physics-state-mpm-trial-body'),linearBits=await a.read('physics-state-mpm-owner-linear'),angularBits=await a.read('physics-state-mpm-owner-angular');
      const grid=new Float32Array(gridBits.buffer),body=new Float32Array(bodyBits.buffer),expectedGrid=new Float32Array(new Uint32Array(e.nodes).buffer),expectedBody=new Float32Array(new Uint32Array(e.velocities).buffer),linear=new Float32Array(linearBits.buffer),angular=new Float32Array(angularBits.buffer),poses=new Float32Array(new Uint32Array(e.poses).buffer),g=e.nodes.length/4,b=e.poses.length/8;
      if(!e.error){for(let i=0;i<g;i++)if(expectedGrid[4*i+3]>0)for(let k=0;k<3;k++)expectedGrid[4*i+k]+=linear[4*i+k]/expectedGrid[4*i+3];
       const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],rotate=(q,v)=>{const xyz=q.slice(0,3),t=cross(xyz,v).map(x=>2*x),u=cross(xyz,t);return v.map((x,k)=>x+q[3]*t[k]+u[k]);};
       for(let i=0;i<b;i++)if(e.velocities[4*i+3]===1){let q=Array.from(poses.slice(4*(b+i),4*(b+i+1)));const norm=Math.hypot(...q);q=q.map(x=>x/norm);const l=Array.from(angular.slice(4*(g+i),4*(g+i)+3)),local=rotate([-q[0],-q[1],-q[2],q[3]],l),dw=rotate(q,local.map((x,k)=>x/[3,4,5][k]));for(let k=0;k<3;k++){expectedBody[4*i+k]+=linear[4*(g+i)+k]/2;expectedBody[4*(b+i)+k]+=dw[k];}}
      }
      if(window.mpmFixtureResult.testCase===38)check(gridBits.some((v,i)=>v!==e.nodes[i])&&bodyBits.some((v,i)=>v!==e.velocities[i]),'external gate rejects nontrivial proposals');
      for(const [bits,actual,expected] of [[gridBits,grid,expectedGrid],[bodyBits,body,expectedBody]]){const expectedBits=new Uint32Array(expected.buffer);check(actual.length===expected.length,'trial size');for(let i=0;i<actual.length;i++){if(e.error||i%4===3)check(bits[i]===expectedBits[i],'trial preserved bits');else check(Number.isFinite(actual[i])&&Math.abs(actual[i]-expected[i])<2e-5+2e-5*Math.abs(expected[i]),'trial velocity '+i);}}
     }
     const commonGate=await a.read('physics-state-mpm-contact-common-gate');check(commonGate[0]===41&&commonGate[1]===19&&commonGate[2]===e.worldError&&commonGate[3]===1234,'common contact gate');
     if(e.committed){for(const [sourceName,trialName] of [['physics-state-mpm-boundary-fixture-nodes','physics-state-mpm-trial-grid'],['physics-state-mpm-boundary-velocities','physics-state-mpm-trial-body']]){const source=await a.read(sourceName),trial=await a.read(trialName);check(source.length===trial.length&&source.every((v,i)=>v===trial[i]),'published trial state');}}
     for(const name of ['nodes','poses']){if(e.committed&&name==='nodes')continue;const source=await a.read('physics-state-mpm-boundary-fixture-'+name);check(source.length===e[name].length&&source.every((v,i)=>v===e[name][i]),'boundary '+name+' source changed');}
     if(!e.error){check(meta[1]*4===e.pairs.length,'boundary count '+meta[1]+' vs '+e.pairs.length/4);const pairs=await a.read(window.mpmFixtureResult.label),normalBits=await a.read('physics-state-mpm-boundary-normals'),normals=new Float32Array(normalBits.buffer),expected=new Float32Array(new Uint32Array(e.normals).buffer);
      for(let i=0;i<meta[1];i++){for(let k=0;k<4;k++)check(pairs[4*i+k]===e.pairs[4*i+k],'boundary owner pair');for(let k=0;k<4;k++)check(Number.isFinite(normals[4*pairs[4*i+2]+k])&&Math.abs(normals[4*pairs[4*i+2]+k]-expected[4*i+k])<2e-5,'boundary normal/distance');}}
     return {case:window.mpmFixtureResult.testCase,...stats};
    }
    if(window.mpmFixtureResult.testCase>=27){
     const metadata=await a.read('physics-state-mpm-exchange-meta'),input=await a.read('physics-state-mpm-exchange-input');
     check(metadata[0]===e.count&&metadata[1]===(e.error?0:e.count)&&metadata[2]===e.error&&metadata[3]===4321,'exchange gate');
     check(input.length===e.input.length&&input.every((v,i)=>v===e.input[i]),'exchange source changed');
     if(!e.error){const bits=await a.read('physics-state-mpm-exchange-output'),output=new Float32Array(bits.buffer),expected=new Float32Array(new Uint32Array(e.output).buffer);
      check(output.length===expected.length,'exchange output length');for(let i=0;i<output.length;i++)check(Number.isFinite(output[i])&&Math.abs(output[i]-expected[i])<3e-5+3e-5*Math.abs(expected[i]),'CPU exchange '+i+': '+output[i]+' vs '+expected[i]);}
     return {case:window.mpmFixtureResult.testCase,...stats};
    }
    const metadata=await a.read('physics-state-mpm-transfer-meta');
    check(metadata[2]===e.error,'error gate '+metadata[2]);
    check(metadata[3]===1234,'opaque metadata');
    const worldGate=await a.read('physics-state-mpm-fixture-world-gate');check(worldGate[2]===e.worldError,'common MPM error propagation');check(worldGate[0]===41&&worldGate[1]===19&&worldGate[3]===1234,'common gate metadata preserved');
    const particles=await a.read('physics-state-mpm-fixture-points');
    if(e.committed){const proposal=await a.read('physics-state-mpm-proposed');check(particles.length===proposal.length&&particles.every((v,i)=>v===proposal[i]),'exact committed proposal');}else check(particles.length===e.particles.length&&particles.every((v,i)=>v===e.particles[i]),'rejected/uncommitted particles changed');
    if(!e.error&&e.intervals>1){
     const state=new Float32Array(particles.buffer),initial=new Float32Array(new Uint32Array(e.particles).buffer);let mass=0;const momentum=[0,0,0];
     for(let i=0;i<e.count;i++){const at=36*i;check(particles[at+3]===e.particles[at+3]&&particles[at+7]===e.particles[at+7],'sustained mass/rest volume');
      for(let k=0;k<3;k++){check(Number.isFinite(state[at+k])&&Math.abs(state[at+k]-(initial[at+k]+initial[at+4+k]*(.001*e.intervals)))<.001&&Math.abs(state[at+4+k]-initial[at+4+k])<.001,'sustained translation');momentum[k]+=state[at+4+k]*state[at+3];}
      check(state[at+32]>.95&&state[at+32]<1.05,'sustained volume');mass+=state[at+3];
     }
     const velocity=[.1,.02,-.01];check(Math.hypot(...momentum.map((v,k)=>v-velocity[k]*mass))<.001*(1+mass),'sustained momentum');
    }
    if(!e.error&&e.intervals===1){
     const proposedBits=await a.read('physics-state-mpm-proposed'),proposed=new Float32Array(proposedBits.buffer),reference=new Float32Array(new Uint32Array(e.proposal).buffer);
     check(proposed.length===reference.length,'particle proposal length');
     for(let i=0;i<proposed.length;i++)check(Number.isFinite(proposed[i])&&Math.abs(proposed[i]-reference[i])<2e-5+2e-5*Math.abs(reference[i]),'CPU particle '+i+': '+proposed[i]+' vs '+reference[i]);

     const velocityBits=await a.read('physics-state-mpm-transfer-velocity'),velocity=new Float32Array(velocityBits.buffer);
     check(velocity.length===e.velocity.length,'grid velocity length');
     for(let i=0;i<velocity.length;i++)check(Number.isFinite(velocity[i])&&Math.abs(velocity[i]-e.velocity[i])<2e-5+2e-5*Math.abs(e.velocity[i]),'CPU velocity '+i+': '+velocity[i]+' vs '+e.velocity[i]);

     const bits=await a.read('physics-state-mpm-transfer-grid'),grid=new Float32Array(bits.buffer);
     check(grid.length===e.grid.length,'grid length');
     const sum=[0,0,0,0],expected=[0,0,0,0];
     for(let i=0;i<grid.length;i++){
      check(Number.isFinite(grid[i])&&Math.abs(grid[i]-e.grid[i])<2e-5+2e-5*Math.abs(e.grid[i]),'CPU grid '+i+': '+grid[i]+' vs '+e.grid[i]);
      sum[i%4]+=grid[i];expected[i%4]+=e.grid[i];
     }
     for(let k=0;k<4;k++)check(Math.abs(sum[k]-expected[k])<1e-4*(1+expected[3]),'mass/momentum '+k);
    }
    return {case:window.mpmFixtureResult.testCase,...stats};
   });
   dispatches+=result.dispatches;console.log(JSON.stringify(result));
  }
  assert.deepEqual(errors,[]);console.log(JSON.stringify({fixtures:137-first,dispatches,status:'passed'}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
