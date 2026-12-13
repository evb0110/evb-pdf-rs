import { spawnSync } from 'node:child_process';
import { mkdirSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'esbuild';

const REPO_ROOT = resolve(import.meta.dirname, '..');
const DIST_DIR = resolve(REPO_ROOT, 'dist');

rmSync(DIST_DIR, { recursive: true, force: true });
mkdirSync(DIST_DIR, { recursive: true });

await Promise.all([
    // Build universal (`dist/index.js`) and Node (`dist/node.js`) entrypoints together
    // with code splitting so error classes (`PdfEngineError`, etc.) and session ID counters
    // share a single module identity across `evb-pdf-rs` and `evb-pdf-rs/node`.
    build({
        entryPoints: [resolve(REPO_ROOT, 'src/index.ts'), resolve(REPO_ROOT, 'src/node.ts')],
        outdir: DIST_DIR,
        bundle: true,
        splitting: true,
        format: 'esm',
        platform: 'neutral',
        mainFields: ['module', 'main'],
        target: ['es2022'],
        packages: 'external',
        external: ['node:*'],
        sourcemap: false,
        logLevel: 'info',
    }),
    // Self-contained dedicated Web Worker module (bundles valibot so plain browser ESM works without import maps).
    build({
        entryPoints: [resolve(REPO_ROOT, 'src/rangeWorker.ts')],
        outfile: resolve(DIST_DIR, 'rangeWorker.js'),
        bundle: true,
        format: 'esm',
        platform: 'browser',
        target: ['es2022'],
        sourcemap: false,
        logLevel: 'info',
    }),
]);

// Verify zero Node builtin leakage in dist/index.js, shared chunks, and dist/rangeWorker.js.
for (const fileName of readdirSync(DIST_DIR)) {
    if (!fileName.endsWith('.js') || fileName === 'node.js') {
        continue;
    }
    const content = readFileSync(resolve(DIST_DIR, fileName), 'utf8');
    if (/\bnode:[a-z0-9/_-]+/iu.test(content)) {
        throw new Error(`Browser-reachable bundle dist/${fileName} contains a forbidden node:* import`);
    }
}

// Emit TypeScript declaration files into dist/.
const tscPath = resolve(REPO_ROOT, 'node_modules/.bin/tsc');
const tsc = spawnSync(tscPath, ['-p', resolve(REPO_ROOT, 'tsconfig.build.json')], {
    cwd: REPO_ROOT,
    stdio: 'inherit',
});
if (tsc.error) {
    throw tsc.error;
}
if (tsc.status !== 0) {
    process.exit(tsc.status ?? 1);
}

console.log('[js] Built dist/index.js, dist/node.js, dist/rangeWorker.js, shared chunk, and TypeScript declarations.');
