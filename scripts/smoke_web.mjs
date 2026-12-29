// Run a complete offline session in a temporary Chromium profile. Compiling
// wasm alone cannot detect startup panics or re-entrant egui context locks.
import { chromium } from 'playwright-core';
import { readFile, mkdir } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

const [file, screenshots] = process.argv.slice(2);
assert(file, 'Usage: node scripts/smoke_web.mjs FILE.html [SCREENSHOT_DIR]');
const online = file.startsWith('https://');
const url = online ? file : pathToFileURL(resolve(file)).href;
const browser = await chromium.launch({
  headless: true,
  ...(process.env.CHROME_BIN ? {executablePath: process.env.CHROME_BIN} : {channel:'chrome'}),
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--enable-webgl'],
});
try {
  if (screenshots) await mkdir(screenshots,{recursive:true});
  const context = await browser.newContext({
    viewport: {width: 1440, height: 900}, deviceScaleFactor: 1, acceptDownloads: true,
    offline: !online,
  });
  const page = await context.newPage();
  const failures = [];
  const requests = [];
  page.on('pageerror', e => failures.push(e.message));
  page.on('console', msg => {
    if (msg.type() === 'error' && !msg.text().includes('favicon.ico')) failures.push(msg.text());
  });
  page.on('request', req => {
    if (/^https?:/.test(req.url())) requests.push(req.url());
  });
  const checked = () => assert.equal(failures.length, 0, failures.join('\n').slice(0,2000));
  // Wait for actual animation frames even on slow software-rendered runners.
  async function frames(count = 4) {
    await page.evaluate(async n => {
      for (let i=0; i<n; i++) await new Promise(done => requestAnimationFrame(done));
    },count);
    checked();
  }
  async function shot(name) {
    await frames();
    const png = await page.screenshot(screenshots ? {path:join(screenshots,name+'.png')} : {});
    assert(png.length > 18000, name+' canvas appears empty');
    console.log(name, png.length, "bytes");
    return png;
  }
  async function command(text) {
    console.log('Opening command',text);
    await page.keyboard.press('Control+k');
    await frames(3);
    await page.keyboard.type(text, {delay:25});
    await frames(2);
    console.log('Submitting',text);
    await page.keyboard.press('Enter');
    await frames(3);
  }
  page.setDefaultTimeout(90000);
  await page.goto(url,{waitUntil:'load',timeout:90000});
  await page.locator('#loading').waitFor({state:'hidden',timeout:45000});
  await page.locator('#nmr_read_canvas').focus();
  console.log("Loaded",await page.title());
  const start = await shot('integrals');
  await command('qnmr demo');
  const demo = await shot('qnmr');
  assert(!demo.equals(start),'Opening the synthetic mixture did not change the canvas');
  const downloads = [];
  page.on('download',download=>downloads.push(download));
  await command('report json');
  if (!downloads.length && screenshots) await shot('post-command');
  const download = downloads[0] ?? await page.waitForEvent('download',{timeout:30000});
  const report = JSON.parse(await readFile(await download.path(),'utf8'));
  const q = report.qnmr;
  assert(q, 'Export omitted the selected qNMR assay');
  assert.equal(q.audit.windows.length,3);
  assert.equal(q.audit.local_baseline,false);
  assert(Math.abs(q.purity_percent-98)<0.12,'Synthetic purity differs from its known target');
  assert(Math.abs(q.concentration_mm-140)<0.2,'Synthetic concentration differs from its known target');
  assert.equal(report.integrals.length,3);
  assert(report.svg_markup.includes('<svg'));
  await page.setViewportSize({width: 960, height: 640});
  await shot('qnmr-compact');
  if (!online) assert.deepEqual(requests, [], 'Offline build attempted network access');
  checked();
  console.log('Web Studio OK', JSON.stringify({
    mode:online?'web':'offline',requests:requests.length,windows:q.audit.windows.length,
    purity_percent:q.purity_percent,concentration_mm:q.concentration_mm,
  }));
  await context.close();
} finally {
  await browser.close();
}
