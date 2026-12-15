import { resolve } from 'node:path';
import { defineConfig } from 'vitest/config';

const rootDir = import.meta.dirname;

export default defineConfig({
    resolve: {
        alias: {
            'evb-pdf-rs/node': resolve(rootDir, 'src/node.ts'),
            'evb-pdf-rs/worker': resolve(rootDir, 'src/workerEntry.ts'),
            'evb-pdf-rs': resolve(rootDir, 'src/index.ts'),
        },
    },
    test: {
        environment: 'node',
        include: ['tests/**/*.test.ts'],
        testTimeout: 60_000,
        hookTimeout: 60_000,
    },
});
