// Has a browser with WebGPU compile the shaders, since browsers are stricter
// about WGSL than wgpu:
//   node tests/browser.cjs
// FIDGETS_PLAYWRIGHT_MODULE names Playwright if `require` can't find it,
// FIDGETS_BROWSER another Chromium.
const {chromium} = require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const folder = path.join(__dirname, '../src/gpu');
const read = name => fs.readFileSync(path.join(folder, name), 'utf8');
const all = names => names.map(name => read(`${name}.wgsl`)).join('');
const colors = read('mod.rs').concat(read('world.rs'), read('solve.rs')).match(/const COLORS: \w+ = (\d+)/)[1];
const world = names => `const COLORS: u32 = ${colors}u;\n`
  + all(['types', 'shapes', 'triangles', ...names, 'world', 'guide']);
// As `world_module`, `Stages::new`, `Solve::new` and `Pipelines::new` do it.
const sources = {
  'world without hulls': world(['no_hulls']),
  'world with hulls': world(['hulls']),
  matter: world(['hulls', 'matter', 'soft', 'slime']),
  solver: all(['types', 'solve', 'joints']),
  sums: all(['scan']),
};
const used = [...['mod', 'world', 'solve', 'matter'].map(name => read(`${name}.rs`)).join('')
  .matchAll(/include_str!\("(.*?)\.wgsl"\)/g)].map(match => match[1]);
const there = fs.readdirSync(folder).filter(name => name.endsWith('.wgsl'));
if (new Set(used).size !== 13 || there.length !== 13) throw new Error('there are new shaders; add them here');

(async () => {
  const server = http.createServer((_, response) => response.writeHead(200, {'content-type': 'text/html'}).end());
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const executable = process.env.FIDGETS_BROWSER;
  const browser = await chromium.launch({
    headless: true,
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan'],
    ...(executable ? {executablePath: executable} : {channel: 'chromium'}),
  });
  const page = await browser.newPage();
  await page.goto(`http://localhost:${server.address().port}`);
  const found = await page.evaluate(async sources => {
    let adapter;
    for (let i = 0; i < 20 && !adapter; ++i) {
      adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) await new Promise(resolve => setTimeout(resolve, 250));
    }
    if (!adapter) return {browser: ['has no WebGPU here']};
    const device = await adapter.requestDevice();
    const found = {};
    for (const [name, code] of Object.entries(sources)) {
      device.pushErrorScope('validation');
      const module = device.createShaderModule({code});
      const {messages} = await module.getCompilationInfo();
      const error = await device.popErrorScope();
      const lines = code.split('\n');
      found[name] = messages.filter(({type}) => type === 'error')
        .map(({message, lineNum}) => `${message}: ${lines[lineNum - 1]}`);
      if (error && !found[name].length) found[name].push(error.message);
    }
    return found;
  }, sources);
  await browser.close();
  server.close();
  for (const [name, errors] of Object.entries(found)) {
    console.log(`${name}: ${errors.length ? errors.join('\n  ') : 'ok'}`);
    if (errors.length) process.exitCode = 1;
  }
})();
