// Instrumented WebGPU timing probe. Clock reads happen only with RAF held;
// no state inspection or GPU wait occurs inside the measured frame callbacks.
const browserLaunch = require('./browser_launch.cjs');
const {chromium} = require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
(async () => {
  const [url, chrome, output = '/tmp/fidgets-frame-budget.json'] = process.argv.slice(2);
  assert(url && chrome, 'Usage: world_frame_budget_browser.cjs WEBGPU_URL CHROME [JSON_OUTPUT]');
  const frames = Number(process.env.FIDGETS_BENCH_FRAMES || 60);
  const timestep = Number(process.env.FIDGETS_BENCH_TIMESTEP || .000125);
  assert(Number.isInteger(frames) && frames >= 10 && frames <= 600, 'Frame count must be 10–600');
  assert(Number.isFinite(timestep) && timestep > 0, 'Positive authored timestep required');
  const browser = await chromium.launch(browserLaunch({executablePath: chrome,
    headless: process.env.FIDGETS_HEADLESS === '1', args: ['--enable-unsafe-webgpu']}));
  try {
    const page = await browser.newPage({viewport: {width: 1100, height: 800}});
    const errors = [];
    page.on('pageerror', error => {errors.push(error.message);console.error(error.message);});
    page.on('console', message => {if (message.type() === 'error') {errors.push(message.text());console.error(message.text());}});
    await page.addInitScript(timestamps => {
      let querySet, queryDevice, queryCount = 0;
      const timedPasses = [];
      if (timestamps) {
        const requestDevice = GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice = async function(desc = {}) {
          if (!this.features.has("timestamp-query")) throw Error("GPU timestamps unavailable");
          const d = await requestDevice.call(this, {...desc, requiredFeatures: [...new Set([...(desc.requiredFeatures || []), "timestamp-query"])]});
          queryDevice = d;
          querySet = d.createQuerySet({type: "timestamp", count: 4096});
          return d;
        };
        const beginPass = GPUCommandEncoder.prototype.beginComputePass;
        GPUCommandEncoder.prototype.beginComputePass = function(desc = {}) {
          if (!window.__frameProbe?.measuring || window.__frameProbe.count !== 0) return beginPass.call(this, desc);
          if (queryCount + 2 > 4096) throw Error("Timestamp query capacity exceeded");
          const index = queryCount; queryCount += 2;
          const pass = beginPass.call(this, {...desc, timestampWrites: {querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1}});
          pass.__timed = {index, labels: new Set()}; timedPasses.push(pass.__timed);
          return pass;
        };
      }
      let computePasses=0;
      const beginComputePass=GPUCommandEncoder.prototype.beginComputePass;
      GPUCommandEncoder.prototype.beginComputePass=function(...args){
        if(window.__frameProbe?.measuring)computePasses++;
        return beginComputePass.apply(this,args);
      };
      let device, clock;
      const diagnosticBuffers=new Map();
      const workspaces = new Map();
      const create = GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer = function(desc) {
        if (desc.label?.endsWith("-values")) workspaces.set(desc.label, desc.size / 16);
        const selected = desc.label === 'physics-state-world-clock';
        const diagnostic=['physics-state-world-mpm-points','physics-state-world-mpm-grid'].includes(desc.label);
        const buffer = create.call(this, (selected||diagnostic) ? {...desc, usage: desc.usage | GPUBufferUsage.COPY_SRC} : desc);
        if (selected) {device = this; clock = buffer;}
        if(diagnostic)diagnosticBuffers.set(desc.label,buffer);
        return buffer;
      };
      let bindGroupsCreated = 0;
      const createBindGroup = GPUDevice.prototype.createBindGroup;
      GPUDevice.prototype.createBindGroup = function(desc) {
        if (window.__frameProbe?.measuring) bindGroupsCreated++;
        return createBindGroup.call(this, desc);
      };
      const pipelineCounts = new Map();
      const labels = new WeakMap();
      const createPipeline = GPUDevice.prototype.createComputePipeline;
      GPUDevice.prototype.createComputePipeline = function(desc) {
        const pipeline = createPipeline.call(this, desc);
        labels.set(pipeline, desc.label || desc.compute.entryPoint || 'unnamed');
        return pipeline;
      };
      const setPipeline = GPUComputePassEncoder.prototype.setPipeline;
      GPUComputePassEncoder.prototype.setPipeline = function(pipeline) {
        this.__profileLabel = labels.get(pipeline) || pipeline.label || 'unnamed';
        if (timestamps) this.__timed?.labels.add(this.__profileLabel);
        return setPipeline.call(this, pipeline);
      };
      for (const name of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect']) {
        const dispatch = GPUComputePassEncoder.prototype[name];
        GPUComputePassEncoder.prototype[name] = function(...args) {
          if(window.__frameProbe?.measuring) pipelineCounts.set(this.__profileLabel, (pipelineCounts.get(this.__profileLabel)||0)+1);
          return dispatch.apply(this,args);
        };
      }
      const raf = window.requestAnimationFrame.bind(window);
      const probe = window.__frameProbe = {held: false, count: 0, limit: 10, pending: [], times: [], costs: []};
      window.requestAnimationFrame = callback => raf(time => {
        if (probe.held) {probe.pending.push(callback); return;}
        const start = performance.now();
        probe.measuring=true;
        try { callback(time); } finally { probe.measuring=false; }
        probe.times.push(start); probe.costs.push(performance.now() - start);
        if (clock && ++probe.count >= probe.limit) {probe.held = true; probe.end = performance.now();}
      });
      probe.bindGroupsCreated = () => bindGroupsCreated;
      probe.computePasses = () => computePasses;
      probe.gpuProfile = async () => {
        if (!timestamps) return undefined;
        if (!probe.held) throw Error('GPU profiling requires held frames');
        const resolve = queryDevice.createBuffer({size: queryCount * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
        const staging = queryDevice.createBuffer({size: queryCount * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        const encoder = queryDevice.createCommandEncoder();
        encoder.resolveQuerySet(querySet, 0, queryCount, resolve, 0);
        encoder.copyBufferToBuffer(resolve, 0, staging, 0, queryCount * 8);
        queryDevice.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const times = new BigUint64Array(staging.getMappedRange()), groups = new Map();
        for (const pass of timedPasses) {
          const label = [...pass.labels].join(' + '), ms = Number(times[pass.index + 1] - times[pass.index]) / 1e6;
          const entry = groups.get(label) || {passes: 0, ms: 0}; entry.passes++; entry.ms += ms; groups.set(label, entry);
        }
        staging.unmap(); staging.destroy(); resolve.destroy(); querySet.destroy();
        return Object.fromEntries([...groups].sort((a,b) => b[1].ms - a[1].ms));
      };
      probe.workspaces = () => Object.fromEntries(workspaces);
      probe.pipelines = () => Object.fromEntries([...pipelineCounts].sort((a,b)=>b[1]-a[1]));
      probe.hasBuffer = label => diagnosticBuffers.has(label);
      probe.read = async (label) => {
        const source=label?diagnosticBuffers.get(label):clock;
        if (!probe.held || !clock) throw Error('Clock inspection requires held frames and a GPU world');
        const staging = device.createBuffer({size: source.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(source, 0, staging, 0, source.size);
        const start = performance.now(); device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const data = Array.from(new Uint32Array(staging.getMappedRange()));
        const drainMs = performance.now() - start;
        staging.unmap(); staging.destroy(); return {data, drainMs};
      };
      probe.resume = limit => {
        pipelineCounts.clear();
        bindGroupsCreated = 0;computePasses=0;
        queryCount = 0; timedPasses.length = 0;
        probe.count = 0; probe.limit = limit; probe.times = []; probe.costs = [];
        probe.start = performance.now(); probe.held = false;
        for (const callback of probe.pending.splice(0)) window.requestAnimationFrame(callback);
      };
    }, process.env.FIDGETS_BENCH_GPU_TIMESTAMPS === "1");
    const target = new URL(url); if (!target.searchParams.has('scene')) target.searchParams.set('scene', '21');
    await page.goto(target.toString());
    await page.waitForFunction(() => window.__frameProbe?.held, null, {timeout: 180000, polling: 100});
    const configuration = await page.evaluate(() => window.fidgetsSimulationSettings);
    assert(configuration && Math.abs(configuration.timestep-timestep)<1e-12,
      'Benchmark timestep must match the running simulation');
    const before = await page.evaluate(() => __frameProbe.read());
    // Allow the already scheduled callback to enter the held queue before resuming.
    await page.waitForFunction(() => __frameProbe.pending.length > 0, null, {timeout: 30000, polling: 100});
    await page.evaluate(frames => __frameProbe.resume(frames), frames);
    await page.waitForFunction(() => __frameProbe.held, null, {timeout: 600000, polling: 100});
    const sample = await page.evaluate(async () => {
      const after = await __frameProbe.read();
      return {after, workspaces:__frameProbe.workspaces(), pipelines:__frameProbe.pipelines(), times: __frameProbe.times, costs: __frameProbe.costs,
        frameWallMs: __frameProbe.end - __frameProbe.start,
        completedWallMs: performance.now() - __frameProbe.start};
    });
    const computePasses = await page.evaluate(() => __frameProbe.computePasses());
    const bindGroupsCreated = await page.evaluate(() => __frameProbe.bindGroupsCreated());
    const gpuProfile = await page.evaluate(() => __frameProbe.gpuProfile());
    assert.deepEqual(errors, [], 'Application errors during timing probe');
    if(before.data[2]||sample.after.data[2]) {
      const material=await page.evaluate(async()=>{
        if(!__frameProbe.hasBuffer('physics-state-world-mpm-points'))return [];
        const points=await __frameProbe.read('physics-state-world-mpm-points');
        const values=new Float32Array(new Uint32Array(points.data).buffer);
        const data=[];for(let i=0;i<values.length;i+=36)data.push({position:Array.from(values.slice(i,i+3)),velocity:Array.from(values.slice(i+4,i+7)),volume:values[i+32]});
        return data;
      });
      fs.writeFileSync(output,JSON.stringify({configuration,before:before.data,after:sample.after.data,material},null,2)+'\n');
    }
    assert.equal(before.data[2], 0, 'Warmup physics rejected');
    assert.equal(sample.after.data[2], 0, 'Measured physics rejected');
    const counter = data => BigInt(data[0]) + (BigInt(data[1]) << 32n);
    const accepted = Number(counter(sample.after.data) - counter(before.data));
    const stats = values => {
      const sorted = [...values].sort((a,b) => a-b);
      return {mean: values.reduce((a,b) => a+b,0)/values.length,
        p50: sorted[Math.floor((sorted.length-1)*.5)], p95: sorted[Math.floor((sorted.length-1)*.95)], max: sorted.at(-1)};
    };
    const intervals = sample.times.slice(1).map((time,i) => time - sample.times[i]);
    const report = {configuration, computePasses, bindGroupsCreated, gpuProfile, workspaces:sample.workspaces, pipelines:sample.pipelines, url: target.toString(), frames: sample.times.length, authoredTimestep: timestep,
      acceptedIntervals: accepted, simulatedSeconds: accepted*timestep,
      frameWallMs: sample.frameWallMs, completedWallMs: sample.completedWallMs,
      finalDrainMs: sample.after.drainMs, frameIntervalMs: stats(intervals), callbackMs: stats(sample.costs),
      simulatedSecondsPerCompletedWallSecond: accepted*timestep/(sample.completedWallMs/1000)};
    fs.writeFileSync(output, JSON.stringify(report, null, 2)+'\n');
    console.log(JSON.stringify(report));
    if (process.env.FIDGETS_BENCH_MIN_RATE) {
      const minimum=Number(process.env.FIDGETS_BENCH_MIN_RATE);
      assert(Number.isFinite(minimum)&&minimum>0,'Positive throughput target required');
      assert(report.simulatedSecondsPerCompletedWallSecond>=minimum,
        `Simulation throughput ${report.simulatedSecondsPerCompletedWallSecond.toFixed(3)}x is below ${minimum}x`);
    }
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
