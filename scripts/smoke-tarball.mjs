import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const REPO_ROOT = resolve(import.meta.dirname, '..');
const scratchRoot = mkdtempSync(join(tmpdir(), 'evb-pdf-rs-smoke-'));

/**
 * @param {string} command
 * @param {string[]} args
 * @param {string} cwd
 */
function run(command, args, cwd) {
    return execFileSync(command, args, {
        cwd,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'inherit'],
    });
}

try {
    // 1. Pack tarball into scratch directory.
    const packDir = join(scratchRoot, 'pack');
    const consumerDir = join(scratchRoot, 'consumer');
    mkdirSync(packDir, { recursive: true });
    mkdirSync(consumerDir, { recursive: true });

    run('npm', ['pack', '--pack-destination', packDir], REPO_ROOT);
    const tarballName = readdirSync(packDir).find((entry) => entry.endsWith('.tgz'));
    if (typeof tarballName !== 'string') {
        throw new Error(`npm pack did not produce a .tgz file in ${packDir}`);
    }
    const tarballPath = join(packDir, tarballName);
    const tarballBytes = readFileSync(tarballPath);
    const tarballSha = createHash('sha256').update(tarballBytes).digest('hex');
    console.log(`[smoke] Packed ${tarballName} (${tarballBytes.byteLength} B, sha256=${tarballSha})`);

    // 2. Install tarball into a fresh isolated external project with esbuild + vite.
    writeFileSync(
        join(consumerDir, 'package.json'),
        JSON.stringify(
            {
                name: 'evb-pdf-rs-external-consumer-smoke',
                private: true,
                type: 'module',
            },
            null,
            2,
        ),
    );
    run('npm', ['install', '--no-audit', '--no-fund', tarballPath], consumerDir);

    // 3. Verify Node ESM consumption with default bundled WASM paths.
    const fixtures = {
        tagged: resolve(REPO_ROOT, 'tests/fixtures/pdf-text/tagged-prose-table.pdf'),
        outline: resolve(REPO_ROOT, 'tests/fixtures/release/packaged-core-smoke.pdf'),
        encrypted: resolve(REPO_ROOT, 'tests/fixtures/pdf-raster/encrypted.pdf'),
        passwordB64: resolve(REPO_ROOT, 'tests/fixtures/electron/password-protected.pdf.b64'),
    };
    const passwordPdfPath = join(consumerDir, 'password-protected.pdf');
    writeFileSync(passwordPdfPath, Buffer.from(readFileSync(fixtures.passwordB64, 'utf8').trim(), 'base64'));

    const nodeSmokeScript = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { openFile, openBytes } from 'evb-pdf-rs/node';
import { PdfEngineError } from 'evb-pdf-rs';

// Default WASM paths (no explicit readerWasm / tileWasm).
const taggedDoc = await openFile(${JSON.stringify(fixtures.tagged)});
try {
  assert.ok(taggedDoc.numPages >= 1);
  const [meta, page] = await Promise.all([taggedDoc.getMetadata(), taggedDoc.getPage(1)]);
  assert.equal(meta.isEncrypted, false);
  const [text, rgba] = await Promise.all([
    page.getTextContent(),
    page.renderToRGBA({ viewport: page.getViewport({ scale: 1 }) }),
  ]);
  assert.ok(text.items.length > 0);
  assert.equal(rgba.data.byteLength, rgba.width * rgba.height * 4);
} finally {
  await taggedDoc.loadingTask.destroy();
}

const outlineDoc = await openBytes(new Uint8Array(readFileSync(${JSON.stringify(fixtures.outline)})));
try {
  const outline = await outlineDoc.getOutline();
  assert.ok(Array.isArray(outline) && outline.length >= 2);
} finally {
  await outlineDoc.loadingTask.destroy();
}

const ownerLockedDoc = await openFile(${JSON.stringify(fixtures.encrypted)});
try {
  const meta = await ownerLockedDoc.getMetadata();
  assert.equal(meta.isEncrypted, true);
  const page = await ownerLockedDoc.getPage(1);
  const rgba = await page.renderToRGBA({ viewport: page.getViewport({ scale: 1 }) });
  assert.ok(rgba.width > 0 && rgba.height > 0);
} finally {
  await ownerLockedDoc.loadingTask.destroy();
}

let needsPasswordErr = null;
try {
  await openFile(${JSON.stringify(passwordPdfPath)});
} catch (error) {
  needsPasswordErr = error;
}
assert.ok(needsPasswordErr instanceof PdfEngineError && needsPasswordErr.code === 'needs-password');

const unlockedDoc = await openFile(${JSON.stringify(passwordPdfPath)}, { password: 'frame-secret' });
try {
  const page = await unlockedDoc.getPage(1);
  const text = await page.getTextContent();
  assert.ok(text.items.length > 0);
} finally {
  await unlockedDoc.loadingTask.destroy();
}

console.log('[smoke] Node ESM default WASM + RGBA + text + outline + metadata + encrypted PDF PASSED');
`;
    writeFileSync(join(consumerDir, 'smoke-node.mjs'), nodeSmokeScript);
    console.log(run('node', ['smoke-node.mjs'], consumerDir).trim());

    // A consumer may import the library inside its own Worker. Only the
    // dedicated entry point may listen and reply on that worker's channel.
    const workerSmokeScript = `
import assert from 'node:assert/strict';
const replies = [];
globalThis.WorkerGlobalScope = class extends EventTarget {
  postMessage(reply) { replies.push(reply); }
};
globalThis.self = new WorkerGlobalScope();
const send = async (id) => {
  self.dispatchEvent(new MessageEvent('message', { data: { type: 'cleanup', id } }));
  await new Promise(setImmediate);
};
await import('evb-pdf-rs');
await send(1);
assert.deepEqual(replies, [], 'A library import must leave the host worker in control');
await import('evb-pdf-rs/worker');
await send(2);
assert.deepEqual(replies, [{ type: 'cleanup-result', id: 2, ok: true }]);
console.log('[smoke] Worker entry point owns exactly one message handler PASSED');
`;
    writeFileSync(join(consumerDir, 'smoke-worker.mjs'), workerSmokeScript);
    console.log(run('node', ['smoke-worker.mjs'], consumerDir).trim());

    // 4. Verify esbuild browser bundle of evb-pdf-rs (zero node:* leakage).
    const browserEntry = join(consumerDir, 'browser-entry.js');
    writeFileSync(
        browserEntry,
        `import { openDocument, createPdfPageViewport, getDefaultReaderWasmUrl, getDefaultTileWasmUrl, getDefaultWorkerUrl } from 'evb-pdf-rs';
export { openDocument, createPdfPageViewport, getDefaultReaderWasmUrl, getDefaultTileWasmUrl, getDefaultWorkerUrl };
`,
    );
    const esbuildBin = resolve(REPO_ROOT, 'node_modules/.bin/esbuild');
    const esbuildOut = join(consumerDir, 'bundle-esbuild.js');
    run(
        esbuildBin,
        [
            browserEntry,
            '--bundle',
            '--format=esm',
            '--platform=browser',
            '--target=es2022',
            '--minify',
            `--outfile=${esbuildOut}`,
        ],
        consumerDir,
    );
    const esbuildBundle = readFileSync(esbuildOut, 'utf8');
    if (/\bnode:[a-z0-9/_-]+/iu.test(esbuildBundle)) {
        throw new Error('esbuild browser bundle contains forbidden node:* reference');
    }
    console.log(`[smoke] esbuild browser bundle PASSED (${esbuildBundle.length} minified bytes, 0 node:* imports)`);

    // 5. Verify Vite browser bundle of evb-pdf-rs (including WASM and Worker URL resolution).
    writeFileSync(
        join(consumerDir, 'index.html'),
        '<!doctype html><html><body><script type="module" src="./browser-entry.js"></script></body></html>\n',
    );
    const viteBin = resolve(REPO_ROOT, 'node_modules/.bin/vite');
    run(viteBin, ['build', '--outDir', 'dist-vite'], consumerDir);
    const viteAssets = run('ls', ['-la', join(consumerDir, 'dist-vite/assets')], consumerDir);
    if (!viteAssets.includes('evb-pdf-reader') || !viteAssets.includes('evb-pdf-tile')) {
        throw new Error(`Vite build did not emit bundled WASM assets:\n${viteAssets}`);
    }
    console.log('[smoke] Vite browser bundle PASSED (emitted reader + tile WASM assets)');
} finally {
    rmSync(scratchRoot, { recursive: true, force: true });
}
