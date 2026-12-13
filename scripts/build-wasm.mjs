import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, readFileSync } from 'node:fs';
import { basename, dirname, resolve } from 'node:path';
import { brotliCompressSync, constants as zlibConstants, gzipSync } from 'node:zlib';
import { assertWasmBinaryAbi } from './lib/wasm-binary-abi.mjs';
import { assertWasmImportContract } from './lib/wasmImportContracts.mjs';
import { MAX_COMBINED_BROTLI_BYTES, WASM_ARTIFACTS } from './wasm-artifacts.mjs';

const REPO_ROOT = resolve(import.meta.dirname, '..');
const verifyOnly = process.argv.includes('--verify-only');

/**
 * @param {string[]} args
 * @param {Record<string, string | undefined>} env
 */
function runCargo(args, env) {
    const result = spawnSync('cargo', args, {
        cwd: REPO_ROOT,
        stdio: 'inherit',
        env,
    });
    if (result.error) {
        throw result.error;
    }
    if (result.status !== 0) {
        process.exit(result.status ?? 1);
    }
}

/** @param {number} bytes */
function formatMb(bytes) {
    return `${(bytes / 1_000_000).toFixed(2)} MB (${(bytes / (1024 * 1024)).toFixed(2)} MiB)`;
}

if (!verifyOnly) {
    for (const artifact of WASM_ARTIFACTS) {
        const cargoArgs = [
            'build',
            '--locked',
            '--release',
            '--target',
            artifact.rustTarget,
            '-p',
            artifact.packageName,
            '--lib',
        ];
        if (artifact.cargoFeatures && artifact.cargoFeatures.length > 0) {
            cargoArgs.push('--features', artifact.cargoFeatures.join(','));
        }
        const rustflags = artifact.rustflags.join(' ');
        console.log(`[wasm] Building ${artifact.label} (${artifact.packageName})...`);
        runCargo(cargoArgs, {
            ...process.env,
            RUSTFLAGS: rustflags,
        });

        const builtPath = resolve(REPO_ROOT, 'target', artifact.rustTarget, 'release', artifact.builtFileName);
        const destPath = resolve(REPO_ROOT, artifact.outputRelativePath);
        mkdirSync(dirname(destPath), { recursive: true });
        copyFileSync(builtPath, destPath);
    }
}

let totalRaw = 0;
let totalGzip = 0;
let totalBrotli = 0;

for (const artifact of WASM_ARTIFACTS) {
    const wasmPath = resolve(REPO_ROOT, artifact.outputRelativePath);
    const rawBuffer = readFileSync(wasmPath);
    const bytes = new Uint8Array(rawBuffer.buffer.slice(rawBuffer.byteOffset, rawBuffer.byteOffset + rawBuffer.byteLength));
    const fileName = basename(wasmPath);

    assertWasmBinaryAbi(bytes, artifact.abi, fileName);
    assertWasmImportContract(fileName, bytes);

    const gzipBytes = gzipSync(rawBuffer, { level: 9 }).byteLength;
    const brotliBytes = brotliCompressSync(rawBuffer, {
        params: {
            [zlibConstants.BROTLI_PARAM_QUALITY]: 11,
        },
    }).byteLength;
    const sha256 = createHash('sha256').update(rawBuffer).digest('hex');

    totalRaw += bytes.byteLength;
    totalGzip += gzipBytes;
    totalBrotli += brotliBytes;

    console.log(
        `[wasm] Verified ${fileName}: raw=${bytes.byteLength} B (${formatMb(bytes.byteLength)}), gzip-9=${gzipBytes} B (${formatMb(gzipBytes)}), brotli-11=${brotliBytes} B (${formatMb(brotliBytes)}), sha256=${sha256}`,
    );
}

console.log(
    `[wasm] Combined: raw=${totalRaw} B (${formatMb(totalRaw)}), gzip-9=${totalGzip} B (${formatMb(totalGzip)}), brotli-11=${totalBrotli} B (${formatMb(totalBrotli)})`,
);

if (totalBrotli > MAX_COMBINED_BROTLI_BYTES) {
    throw new Error(
        `Combined brotli-11 WASM size (${totalBrotli} B) exceeds budget (${MAX_COMBINED_BROTLI_BYTES} B)`,
    );
}
