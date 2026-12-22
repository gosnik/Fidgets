// Plays the level of `web/build.sh` in a headless browser with WebGPU:
//   node tests/browser.cjs [FOLDER FOR PICTURES] [SECONDS]
// FIDGETS_PLAYWRIGHT_MODULE names Playwright if `require` can't find it,
// FIDGETS_BROWSER another Chromium.
const {chromium} = require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const root = path.join(__dirname, '../web/dist');
const types = {'.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm'};
const pictures = process.argv[2];
const seconds = Number(process.argv[3] || 16);
const args = ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan'];

const server = http.createServer((request, response) => {
  const name = new URL(request.url, 'http://localhost').pathname;
  const file = path.join(root, path.normalize(name === '/' ? '/index.html' : name));
  if (!fs.existsSync(file)) return response.writeHead(404).end();
  response.writeHead(200, {'content-type': types[path.extname(file)] || 'text/plain'});
  fs.createReadStream(file).pipe(response);
});

// Counts frames, and copies the canvas when asked: headless compositors may
// show it as white.
const watch = () => {
  window.frames_ = [];
  const count = (time) => { window.frames_.push(time); requestAnimationFrame(count); };
  requestAnimationFrame(count);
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
    if (window.wanted && !texture) { texture = current; window.age = 0; }
    return current;
  };
  // The last commands of a frame come before the next one starts.
  const copy = () => {
    const {width, height} = texture, bytesPerRow = (width * 4 + 255) & ~255;
    const buffer = device.createBuffer({size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({texture}, {buffer, bytesPerRow}, {width, height});
    submit.call(device.queue, [encoder.finish()]);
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
  GPUQueue.prototype.submit = function (commands) {
    submit.call(this, commands);
    if (texture) copy();
  };
};

(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const executable = process.env.FIDGETS_BROWSER;
  const program = executable ? {executablePath: executable} : {channel: 'chromium'};
  const browser = await chromium.launch({headless: true, args, ...program});
  const page = await browser.newPage({viewport: {width: 1280, height: 720}});
  const log = [];
  let started;
  const start = new Promise(resolve => { started = resolve; });
  page.on('console', message => {
    log.push([message.type(), message.text()]);
    if (/frames\/s/.test(message.text())) started();
  });
  page.on('pageerror', error => {
    // Bevy leaves its start function this way.
    if (!/Using exceptions for control flow/.test(String(error))) log.push(['error', String(error)]);
  });
  await page.addInitScript(watch);
  await page.goto(`http://localhost:${server.address().port}`);
  const late = new Promise(resolve => setTimeout(() => resolve('late'), 90000).unref());
  const text = () => log.map(entry => entry.join(': ')).join('\n');
  assert.notEqual(await Promise.race([start, late]), 'late', `it didn't start\n${text()}`);
  const shots = [];
  const middle = [];
  for (let second = 0; second < seconds; ++second) {
    await page.evaluate(() => { window.frames_ = []; });
    await page.waitForTimeout(1000);
    const times = await page.evaluate(() => window.frames_);
    const steps = times.slice(1).map((time, k) => time - times[k]).sort((a, b) => a - b);
    middle.push(steps.length);
    console.log(`${second + 1} s: ${steps.length} frames, longest ${steps.at(-1)?.toFixed(1)} ms`);
    const url = await page.evaluate(() => new Promise(resolve => { window.wanted = resolve; }));
    shots.push(Buffer.from(url.split(',')[1], 'base64'));
    if (pictures) fs.writeFileSync(path.join(pictures, `picture_${String(second).padStart(2, '0')}.png`), shots.at(-1));
  }
  await browser.close();
  server.close();
  console.log(log.filter(([, text]) => /frames\/s/.test(text)).at(-1)?.[1]);
  const wrong = log.filter(([kind, text]) => kind === 'error' || /WGSL|Invalid|validat/i.test(text));
  assert.equal(wrong.length, 0, text());
  assert(shots.every(shot => shot.length > 40000), 'a picture is empty');
  assert(!shots[0].equals(shots.at(-1)), 'it stands still');
  middle.sort((a, b) => a - b);
  assert(middle[middle.length >> 1] >= 55, `too slow: ${middle}`);
})().catch(error => { console.error(error.message); process.exit(1); });
