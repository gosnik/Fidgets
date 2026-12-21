// Narrow Box3D browser smoke test. It reads the exported diagnostic only at
// interaction boundaries, never from the render or physics loop.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require(process.env.FIDGETS_PLAYWRIGHT_MODULE || 'playwright');
const browserLaunch = require('./browser_launch.cjs');

const defaultUrl = 'http://localhost:8095/box3d-webgl2/fidgets.html?physics=box3d&scene=14';

const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

(async () => {
    let [url = defaultUrl, chromePath, output = '/tmp/fidgets-box3d'] = process.argv.slice(2);
    // Allow the common short form: node box3d_browser.cjs CHROME_PATH [OUTPUT].
    if (!/^https?:\/\//.test(url)) {
        output = chromePath || output;
        chromePath = url;
        url = defaultUrl;
    }
    assert(chromePath, 'Usage: node box3d_browser.cjs [URL] CHROME_PATH [SCREENSHOT_DIRECTORY]');
    fs.mkdirSync(output, {recursive: true});

    const browser = await chromium.launch(browserLaunch({
        executablePath: chromePath,
        headless: process.env.FIDGETS_HEADLESS === '1',
    }));
    try {
        const page = await browser.newPage({viewport: {width: 1100, height: 800}});
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        page.on('console', message => {if (message.type() === 'error') errors.push(message.text());});

        const snapshot = async () => page.evaluate(() => {
            Module._fidgets_box3d_snapshot();
            return window.fidgetsBox3dSnapshot;
        });
        const waitForRuntime = async () => {
            await page.waitForFunction(() => typeof Module !== 'undefined' &&
                typeof Module._fidgets_box3d_snapshot === 'function', null, {timeout: 60000});
        };
        const readySnapshot = async () => {
            await page.waitForFunction(() => {
                if (typeof Module === 'undefined' || typeof Module._fidgets_box3d_snapshot !== 'function') return false;
                Module._fidgets_box3d_snapshot();
                return window.fidgetsBox3dSnapshot?.ready && window.fidgetsBox3dSnapshot.bodies?.length;
            }, null, {timeout: 60000});
            return snapshot();
        };

        await page.bringToFront();
        await page.goto(url);
        await waitForRuntime();
        // Focus the canvas before sending toolbar clicks in a visible window.
        await page.mouse.click(1040, 760);
        const initial = await readySnapshot();
        assert(initial.enabled && initial.ready, 'Box3D scene must initialize');
        assert.equal(initial.paused, false, 'Default Box3D scene must start running');
        assert.equal(initial.fault, '', 'Supported Box3D scene must have no fault');
        assert(Number.isFinite(initial.stepMs) && initial.stepMs >= 0, 'Box3D step timing must be finite');
        const dynamic = initial.bodies.map((body, index) => body.mass > 0 ? index : -1).filter(index => index >= 0);
        assert(dynamic.length, 'Box3D scene must have a dynamic body');

        await page.mouse.click(668, 149); // Nudge.
        await page.waitForTimeout(350);
        const nudged = await snapshot();
        const moved = dynamic.some(index =>
            distance(initial.bodies[index].position, nudged.bodies[index].position) > 1e-5 ||
            Math.hypot(...nudged.bodies[index].velocity) > 1e-4);
        assert(moved, 'Nudge must move a dynamic Box3D body');

        await page.mouse.click(505, 149); // Pause.
        await page.waitForTimeout(100);
        const paused = await snapshot();
        assert.equal(paused.paused, true, 'Pause control must pause Box3D');
        await page.waitForTimeout(300);
        const frozen = await snapshot();
        assert.equal(frozen.bodies.length, paused.bodies.length, 'Paused body count changed');
        for (let i = 0; i < paused.bodies.length; ++i)
            assert(distance(paused.bodies[i].position, frozen.bodies[i].position) < 1e-7,
                'Paused Box3D positions must remain frozen');

        await page.mouse.click(586, 149); // Rebuild.
        await page.waitForTimeout(150);
        const rebuilt = await readySnapshot();
        assert(rebuilt.enabled && rebuilt.ready && rebuilt.bodies.length === initial.bodies.length,
            'Rebuild must create a fresh supported Box3D world');
        assert.equal(rebuilt.fault, '', 'Rebuilt Box3D world must have no fault');
        assert(dynamic.some(index => distance(nudged.bodies[index].position, rebuilt.bodies[index].position) > 1e-5),
            'Rebuild must replace the disturbed Box3D state');
        await page.screenshot({path: `${output}/box3d-smoke.png`});

        for (const [scene, expected] of [[10, /gear/i], [16, /rigid.*only/i]]) {
            const target = new URL(url);
            target.searchParams.set('scene', String(scene));
            await page.goto(target.toString());
            await waitForRuntime();
            await page.waitForFunction(() => {
                Module._fidgets_box3d_snapshot();
                return window.fidgetsBox3dSnapshot && !window.fidgetsBox3dSnapshot.ready && window.fidgetsBox3dSnapshot.fault.length > 0;
            }, null, {timeout: 60000});
            const unsupported = await snapshot();
            assert.equal(unsupported.ready, false, `Scene ${scene} must be rejected by Box3D`);
            assert.match(unsupported.fault, expected, `Scene ${scene} must explain its unsupported feature`);
        }
        assert.deepEqual(errors, [], 'Browser runtime reported errors');
        console.log(`Box3D browser smoke passed; screenshot: ${output}/box3d-smoke.png`);
    } finally {
        await browser.close();
    }
})().catch(error => {console.error(error); process.exitCode = 1;});
