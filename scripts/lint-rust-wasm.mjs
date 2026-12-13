import { spawnSync } from 'node:child_process';
import { resolve } from 'node:path';
import { WASM_TARGET, WASM_TARGET_RUSTFLAGS } from './wasm-artifacts.mjs';

const REPO_ROOT = resolve(import.meta.dirname, '..');
const env = {
    ...process.env,
    RUSTFLAGS: WASM_TARGET_RUSTFLAGS.join(' '),
};

const invocations = [
    [
        'clippy',
        '--locked',
        '--target',
        WASM_TARGET,
        '-p',
        'evb-pdf-wasm-support',
        '-p',
        'evb-pdf-tile',
        '-p',
        'evb-pdf-reader',
        '--lib',
        '--',
        '-D',
        'warnings',
    ],
    [
        'clippy',
        '--locked',
        '--target',
        WASM_TARGET,
        '-p',
        'evb-pdf-reader',
        '--lib',
        '--features',
        'wasm',
        '--',
        '-D',
        'warnings',
    ],
];

for (const args of invocations) {
    const result = spawnSync('cargo', args, { cwd: REPO_ROOT, stdio: 'inherit', env });
    if (result.error) {
        throw result.error;
    }
    if (result.status !== 0) {
        process.exit(result.status ?? 1);
    }
}
