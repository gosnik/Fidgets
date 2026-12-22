// Plays scenes of the built page (`trunk build`) in a headless browser:
//   node tests/browser.cjs [FOLDER FOR PICTURES] [webgpu|gl|box3d] [SCENE,...]
// `box3d` wants the page that `web/build-box3d.sh` builds. FIDGETS_PAGE names another
// folder than `dist`.
// FIDGETS_PLAYWRIGHT_MODULE names Playwright if `require` can't find it,
// FIDGETS_BROWSER another Chromium.
const {chromium} = require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const root = path.resolve(process.env.FIDGETS_PAGE || path.join(__dirname, '../dist'));
const types = {'.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm'};
const pictures = process.argv[2] || undefined;
const webgpu = ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan'];

const server = http.createServer((request, response) => {
  const name = new URL(request.url, 'http://localhost').pathname;
  if (name === '/blank') return response.writeHead(200, {'content-type': 'text/html'}).end();
  const file = path.join(root, path.normalize(name === '/' ? '/index.html' : name));
  if (!fs.existsSync(file)) return response.writeHead(404).end();
  response.writeHead(200, {'content-type': types[path.extname(file)] || 'text/plain'});
  fs.createReadStream(file).pipe(response);
});

// Every scene with compute shaders, and one of each kind without.
const runs = [
  {backend: 'webgpu', query: '', scenes: [0, 3, 8, 10, 11, 12, 13, 17, 18, 19, 20, 21, 22, 23, 24]},
  {backend: 'gl', query: '&renderer=webgl2', scenes: [0, 1, 3, 6, 8, 10, 11, 12, 13, 16, 18, 20, 22, 23, 24]},
];
if (process.argv[3] === 'box3d') {
  runs.push({backend: 'gl', query: '&renderer=webgl2&physics=box3d', scenes: [1, 3, 4, 5, 6, 7, 9, 14], box3d: true});
}

// Headless compositors may show WebGPU canvases as white, so copy their pixels.
// After archive/tests/webgpu_canvas_capture.cjs.
const copyFrames = () => {
  if (typeof GPUCanvasContext === 'undefined') return;
  const context = GPUCanvasContext.prototype;
  const {configure, getCurrentTexture} = context;
  const submit = GPUQueue.prototype.submit;
  let device, format, texture;
  context.configure = function (description) {
    ({device, format} = description);
    const usage = (description.usage || GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC;
    return configure.call(this, {...description, usage});
  };
  context.getCurrentTexture = function () {
    const current = getCurrentTexture.call(this);
    if (window.wanted) texture = current;
    return current;
  };
  GPUQueue.prototype.submit = function (commands) {
    submit.call(this, commands);
    if (!texture) return;
    const {width, height} = texture, bytesPerRow = (width * 4 + 255) & ~255;
    const usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ;
    const buffer = device.createBuffer({size: bytesPerRow * height, usage});
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({texture}, {buffer, bytesPerRow}, {width, height});
    submit.call(this, [encoder.finish()]);
    texture = undefined;
    const wanted = window.wanted;
    window.wanted = undefined;
    buffer.mapAsync(GPUMapMode.READ).then(() => {
      const data = new Uint8Array(buffer.getMappedRange());
      const pixels = new Uint8ClampedArray(width * height * 4);
      for (let y = 0; y < height; ++y) {
        pixels.set(data.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
      }
      if (format.startsWith('bgra')) {
        for (let i = 0; i < pixels.length; i += 4) [pixels[i], pixels[i + 2]] = [pixels[i + 2], pixels[i]];
      }
      const canvas = document.createElement('canvas');
      Object.assign(canvas, {width, height});
      canvas.getContext('2d').putImageData(new ImageData(pixels, width, height), 0, 0);
      buffer.destroy();
      wanted(canvas.toDataURL());
    });
  };
};

async function picture(page, run) {
  if (run.backend !== 'webgpu') return page.screenshot();
  const url = await page.evaluate(() => new Promise(resolve => { window.wanted = resolve; }));
  return Buffer.from(url.split(',')[1], 'base64');
}

async function play(browser, run, scene, origin) {
  const page = await browser.newPage({viewport: {width: 900, height: 760}});
  const log = [];
  let started;
  const start = new Promise(resolve => { started = resolve; });
  page.on('console', message => {
    log.push([message.type(), message.text()]);
    if (/ took /.test(message.text())) started();
  });
  page.on('pageerror', error => { log.push(['error', String(error)]); started(); });
  await page.addInitScript(copyFrames);
  await page.goto(`${origin}/?scene=${scene}${run.query}`);
  const late = new Promise((_, reject) => setTimeout(() => reject(new Error('no start')), 60000).unref());
  await Promise.race([start, late]).catch(error => log.push(['error', String(error)]));
  await page.waitForTimeout(run.backend === 'webgpu' && scene >= 17 ? 6000 : 700);
  const first = await picture(page, run);
  // Grab in the middle of the picture and pull, then let go.
  await page.mouse.move(450, 560);
  await page.mouse.down();
  await page.mouse.move(500, 500, {steps: 8});
  await page.waitForTimeout(300);
  await page.mouse.up();
  await page.mouse.move(300, 700);
  await page.mouse.down({button: 'right'});
  await page.mouse.move(380, 680, {steps: 6});
  await page.mouse.up({button: 'right'});
  await page.waitForTimeout(500);
  const last = await picture(page, run);
  if (pictures) fs.writeFileSync(path.join(pictures, `${run.box3d ? 'box3d' : run.backend}-${String(scene).padStart(2, '0')}.png`), last);
  await page.close();
  const name = `${run.backend}, scene ${scene}`;
  const text = log.map(entry => entry.join(': ')).join('\n');
  assert(!log.some(([kind, text]) => kind === 'error' || /WGSL|Invalid|validat/i.test(text)), `${name}\n${text}`);
  assert(text.includes(`(${run.backend})`), `${name} should use that backend\n${text}`);
  assert(!first.equals(last), `${name} stands still`);
  assert(last.length > 40000, `${name} is empty: ${last.length}`);
}

(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://localhost:${server.address().port}`;
  const executable = process.env.FIDGETS_BROWSER;
  const program = executable ? {executablePath: executable} : {channel: 'chromium'};
  const browser = await chromium.launch({headless: true, args: webgpu, ...program});
  // The first adapter of a new browser may take a while.
  const first = await browser.newPage();
  await first.goto(`${origin}/blank`);
  const adapter = await first.evaluate(async () => {
    for (let i = 0; i < 20; ++i) {
      if (await navigator.gpu?.requestAdapter()) return true;
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    return false;
  });
  assert(adapter, 'this browser has no WebGPU here');
  await first.close();
  const failures = [];
  for (const run of runs.filter(run => !process.argv[3] || (run.box3d ? 'box3d' : run.backend) === process.argv[3])) {
    const chosen = process.argv[4]?.split(',').map(Number);
    const rest = [...(chosen || run.scenes)];
    const worker = async () => {
      while (rest.length) {
        const scene = rest.shift();
        await play(browser, run, scene, origin).catch(error => failures.push(error.message));
      }
    };
    await Promise.all([worker(), worker(), worker()]);
    console.log(`${run.backend}: ${chosen?.length ?? run.scenes.length} scenes, ${failures.length} failures so far`);
  }
  await browser.close();
  server.close();
  failures.forEach(failure => console.error(failure));
  process.exitCode = failures.length ? 1 : 0;
})();
