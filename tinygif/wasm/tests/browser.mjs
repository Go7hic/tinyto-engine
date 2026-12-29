// Real-browser Worker tests; the HTTP page is an empty test host, not a demo UI.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile, readdir, mkdir, writeFile } from 'node:fs/promises';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, firefox, webkit } from 'playwright';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const output = resolve(process.env.TINYGIF_WASM_OUTPUT ?? `${root}/.validation/wasm-browser`);
const browserName = process.env.TINYGIF_BROWSER ?? 'chromium';
const browserType = { chromium, firefox, webkit }[browserName];
assert(browserType, `Unknown browser: ${browserName}`);
await mkdir(output, { recursive: true });

// Assert a bounded, unshared linear memory without actually allocating 512 MiB.
const binary = new Uint8Array(await readFile(`${root}/wasm/pkg/tinygif_wasm_bg.wasm`));
let cursor = 8;
function leb() {
  let n = 0, shift = 0, byte;
  do { byte = binary[cursor++]; n += (byte & 127) * 2 ** shift; shift += 7; } while (byte & 128);
  return n;
}
let boundedMemory = false;
while (cursor < binary.length) {
  const section = binary[cursor++];
  const size = leb();
  const end = cursor + size;
  if (section === 5) {
    assert.equal(leb(), 1);
    assert.equal(leb(), 1, 'Memory must have a maximum and must not be shared');
    const initial = leb();
    assert.equal(leb(), 8192, 'Linear memory cap must be 512 MiB');
    assert(initial <= 8192);
    boundedMemory = true;
  }
  cursor = end;
}
assert(boundedMemory, 'Missing bounded memory section');

const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.gif': 'image/gif' };
const server = createServer(async (req, res) => {
  try {
    const pathname = new URL(req.url, 'http://localhost').pathname;
    if (pathname === '/favicon.ico') { res.writeHead(204).end(); return; }
    if (pathname === '/') {
      res.setHeader('Content-Type', 'text/html');
      res.end('<!doctype html><meta charset="utf-8"><title>tinygif WASM test host</title>');
      return;
    }
    const path = resolve(root, `.${decodeURIComponent(pathname)}`);
    if (!path.startsWith(root + sep) || !['/wasm/pkg/', '/wasm/tests/', '/tests/fixtures/'].some(prefix => pathname.startsWith(prefix))) {
      res.writeHead(404).end();
      return;
    }
    res.setHeader('Content-Type', types[extname(path)] ?? 'application/octet-stream');
    res.end(await readFile(path));
  } catch { res.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
let browser;
try {
  console.log(`Starting ${browserName} Worker tests`);
  browser = await browserType.launch({
    timeout: 60000,
    ...(process.env.TINYGIF_BROWSER_CHANNEL ? { channel: process.env.TINYGIF_BROWSER_CHANNEL } : {}),
  });
  console.log(`Browser ready: ${browser.version()}`);
  const page = await browser.newPage();
  const failures = [];
  page.on('pageerror', error => failures.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') failures.push(message.text()); });
  const manifest = ['source\toutput\tmode\ttarget'];
  await page.exposeFunction('saveResult', async ({ source, name, bytes, mode, target }) => {
    const destination = resolve(output, name);
    await writeFile(destination, Buffer.from(bytes));
    manifest.push([resolve(root, source), destination, mode, target ?? ''].join('\t'));
  });
  const fixtureNames = (await readdir(`${root}/tests/fixtures`)).filter(name => name.endsWith('.gif')).sort();
  const sources = fixtureNames.map(name => `tests/fixtures/${name}`);
  sources.push('tests/fixtures/reader-boundaries/interlaced-row-boundary.gif');
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  console.log('Running fixture and resource-limit checks');
  const summary = await page.evaluate(async ({ sources }) => {
    function check(condition, message) { if (!condition) throw new Error(message); }
    let id = 0;
    async function spawn() {
      const worker = new Worker('/wasm/tests/worker.mjs', { type: 'module' });
      const ready = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Worker init timed out')), 30000);
        worker.onerror = error => { clearTimeout(timer); reject(new Error(error.message)); };
        worker.onmessage = ({ data }) => {
          clearTimeout(timer);
          data.type === 'ready' ? resolve(data) : reject(new Error(JSON.stringify(data)));
        };
      });
      check(!ready.shared, 'WASM memory is shared');
      return { worker, limits: ready.limits };
    }
    function call(worker, bytes, mode = 'exact', target) {
      const request = ++id;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error(`Compression ${request} timed out`)), 120000);
        worker.onerror = error => { clearTimeout(timer); reject(new Error(error.message)); };
        worker.onmessage = ({ data }) => {
          if (data.id !== request || data.type === 'started') return;
          clearTimeout(timer);
          resolve(data);
        };
        worker.postMessage({ id: request, bytes, mode, target }, [bytes.buffer]);
        check(bytes.byteLength === 0, 'Input was not transferred');
      });
    }
    check(!crossOriginIsolated, 'Test must run without cross-origin isolation headers');
    const { worker, limits } = await spawn();
    check(limits.maxInputBytes === 20 * 1024 * 1024 && limits.maxFrames === 500, 'Unexpected limits');
    let heartbeats = 0;
    const heartbeat = setInterval(() => heartbeats++, 5);
    const cases = [];
    const results = [];
    let responsiveDuringCompression = false;
    for (const source of sources) {
      const response = await fetch(`/${source}`);
      check(response.ok, `Missing fixture ${source}`);
      const input = new Uint8Array(await response.arrayBuffer());
      cases.push({ source, input });
      for (const target of [null, 75, 88]) {
        const start = performance.now();
        const beatsBefore = heartbeats;
        const data = await call(worker, input.slice(), target === null ? 'exact' : 'lossy', target);
        if (heartbeats - beatsBefore >= 2) responsiveDuringCompression = true;
        check(data.type === 'result', `${source} T${target}: ${JSON.stringify(data)}`);
        const result = data.result;
        check(result.bytes instanceof Uint8Array, 'Output is not a Uint8Array');
        check(result.outputBytes === result.bytes.length && result.inputBytes === input.length && result.outputBytes <= input.length, 'Size contract failed');
        check(result.width > 0 && result.height > 0 && result.frames > 0, 'Invalid metadata');
        check(result.target === target, 'Target metadata mismatch');
        check(data.memoryBytes <= 512 * 1024 * 1024, 'Memory exceeded cap');
        if (result.mode === 'lossy') {
          check(result.meanScore >= target && result.worstScore >= target - 10, 'Lossy score failed');
        }
        if (result.mode === 'original') check(result.bytes.every((b, i) => b === input[i]), 'Original fallback changed bytes');
        await window.saveResult({ source, name: `${source.split('/').at(-1)}-${target ?? 'exact'}.gif`, bytes: Array.from(result.bytes), mode: result.mode, target });
        results.push({ source, target, mode: result.mode, input: input.length, output: result.outputBytes, ms: performance.now() - start });
      }
    }
    check(results.some(r => r.mode === 'lossy'), 'No lossy path was exercised');
    check(results.some(r => r.mode === 'exact' && r.output < r.input), 'No exact improvement');
    check(heartbeats > 0, 'Main thread did not make progress');
    check(responsiveDuringCompression, 'No main-thread heartbeat during a compression call');

    const tiny = new Uint8Array([71,73,70,56,57,97,1,0,1,0,128,0,0,0,0,0,255,255,255,33,249,4,0,5,0,0,0,44,0,0,0,0,1,0,1,0,0,2,2,68,1,0,59]);
    const small = await call(worker, tiny.slice(), 'lossy', 75);
    check(small.type === 'result' && small.result.mode !== 'lossy' && small.result.meanScore === null && small.result.width === 1, `Small-canvas fallback: ${JSON.stringify(small)}`);
    const largeCanvas = tiny.slice();
    largeCanvas.set([232, 3, 232, 3], 6); // 1000x1000 logical canvas, one stored pixel.
    const oversizedCanvas = tiny.slice();
    oversizedCanvas.set([255, 255, 255, 255], 6);
    const errors = [
      [new Uint8Array([1, 2, 3]), 'exact', null, 'DECODE_FAILED'],
      [cases[0].input.slice(0, 20), 'exact', null, 'DECODE_FAILED'],
      [oversizedCanvas, 'exact', null, 'DECODE_FAILED'],
      [largeCanvas, 'lossy', 75, 'MEMORY_LIMIT'],
      [new Uint8Array(limits.maxInputBytes + 1), 'exact', null, 'INPUT_TOO_LARGE'],
      ...[NaN, Infinity, -1, 101].map(target => [tiny.slice(), 'lossy', target, 'INVALID_TARGET']),
    ];
    for (const [bytes, mode, target, code] of errors) {
      const data = await call(worker, bytes, mode, target);
      check(data.type === 'error' && data.error.code === code && data.error.name === 'TinygifError', `Expected ${code}, received ${JSON.stringify(data)}`);
    }
    // A typed error must not poison the instance, and repeated calls own separate buffers.
    const a = await call(worker, cases[0].input.slice());
    const snapshot = a.result.bytes.slice();
    await call(worker, cases[1].input.slice());
    check(a.result.bytes.every((b, i) => b === snapshot[i]), 'A later call changed a returned buffer');
    worker.terminate();

    // Terminate after dispatch reaches WASM, then prove a fresh Worker is usable.
    const cancelled = await spawn();
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Cancel dispatch timed out')), 30000);
      cancelled.worker.onmessage = ({ data }) => {
        if (data.type === 'started') { clearTimeout(timer); cancelled.worker.terminate(); resolve(); }
      };
      cancelled.worker.postMessage({ id: ++id, bytes: cases.at(-2).input.slice(), mode: 'lossy', target: 88 });
    });
    const restarted = await spawn();
    check((await call(restarted.worker, cases[0].input.slice())).type === 'result', 'Restart after cancellation failed');
    restarted.worker.terminate();
    clearInterval(heartbeat);
    return { cases: results.length, errors: errors.length, heartbeats, crossOriginIsolated, limits, results };
  }, { sources });
  assert.deepEqual(failures, [], 'Browser errors');
  await writeFile(`${output}/manifest.tsv`, manifest.join('\n') + '\n');
  await writeFile(`${output}/report.json`, JSON.stringify({ browser: browserName, version: browser.version(), wasmBytes: binary.length, ...summary }, null, 2) + '\n');
  console.log(JSON.stringify({ browser: browserName, version: browser.version(), wasmBytes: binary.length, cases: summary.cases, errors: summary.errors, manifest: `${output}/manifest.tsv` }));
} finally {
  await browser?.close();
  await new Promise(resolve => server.close(resolve));
}
