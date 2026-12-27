/** Target triple for the shipped browser/Node WASM binaries. */
export const WASM_TARGET = 'wasm32-unknown-unknown';

/** Maximum combined brotli-11 size budget across reader + tile WASM binaries (3.02 MB: temporary headroom while stacked on perf/layer-spans before rebasing onto main's PR #28 cmap savings; new codecs are already excluded on wasm). */
export const MAX_COMBINED_BROTLI_BYTES = 3_020_000;

/**
 * @typedef {import('./lib/wasm-binary-abi.mjs').IWasmAbiSpec} IWasmAbiSpec
 * @typedef {{
 *   id: string,
 *   label: string,
 *   packageName: string,
 *   builtFileName: string,
 *   outputRelativePath: string,
 *   cargoFeatures?: string[],
 *   rustTarget: string,
 *   rustflags: string[],
 *   abi: IWasmAbiSpec,
 *   requiredExports: string[],
 * }} IWasmArtifact
 */

/**
 * @param {import('./lib/wasm-binary-abi.mjs').TValType[]} params
 * @param {import('./lib/wasm-binary-abi.mjs').TValType[]} [results]
 * @returns {import('./lib/wasm-binary-abi.mjs').IFunction}
 */
function wasmFunction(params, results = ['i32']) {
    return { kind: 'func', params, results };
}

/**
 * @param {string} module
 * @param {Record<string, import('./lib/wasm-binary-abi.mjs').IFunction>} functions
 */
function functionImports(module, functions) {
    return Object.entries(functions).map(([name, signature]) => ({ module, name, ...signature }));
}

/**
 * @param {string} prefix
 * @param {string} entryPoint
 * @param {{exports?: IWasmAbiSpec['exports'], imports?: IWasmAbiSpec['imports'], memory?: IWasmAbiSpec['memory']}} [extra]
 * @returns {IWasmAbiSpec}
 */
function createStandardWasmToolAbi(prefix, entryPoint, extra = {}) {
    const pointerOrLength = wasmFunction([]);
    return {
        exports: {
            memory: { kind: 'memory' },
            evb_wasm_request_allocation_abi_version: wasmFunction([]),
            [`${prefix}_alloc`]: wasmFunction(['i32']),
            [`${prefix}_free`]: wasmFunction(['i32', 'i32'], []),
            [`${prefix}_${entryPoint}`]: wasmFunction(['i32', 'i32']),
            [`${prefix}_output_ptr`]: pointerOrLength,
            [`${prefix}_output_len`]: pointerOrLength,
            [`${prefix}_error_ptr`]: pointerOrLength,
            [`${prefix}_error_len`]: pointerOrLength,
            ...extra.exports,
        },
        imports: extra.imports ?? [],
        memory: extra.memory ?? { direction: 'defined', shared: false, memory64: false },
    };
}

export const WASM_TARGET_RUSTFLAGS = ['--cfg', 'getrandom_backend="custom"', '-C', 'target-feature=+simd128'];

/** @type {Record<string, IWasmAbiSpec>} */
const ABIS = {
    'wasm/evb-pdf-reader.wasm': createStandardWasmToolAbi('evb_pdf_reader', 'run', {
        exports: {
            __getrandom_v03_custom: wasmFunction(['i32', 'i32']),
        },
        imports: functionImports('evb_host', {
            evb_host_source_read: wasmFunction(['i32', 'f64', 'i32', 'i32']),
            evb_host_source_len: wasmFunction(['i32'], ['f64']),
        }),
    }),
    'wasm/evb-pdf-tile.wasm': createStandardWasmToolAbi('evb_pdf_tile', 'run'),
};

/** @type {IWasmArtifact[]} */
export const WASM_ARTIFACTS = [
    {
        id: 'pdf-reader',
        label: 'PDF reader WASM',
        packageName: 'evb-pdf-reader',
        builtFileName: 'evb_pdf_reader.wasm',
        outputRelativePath: 'wasm/evb-pdf-reader.wasm',
        cargoFeatures: ['wasm'],
        rustTarget: WASM_TARGET,
        rustflags: WASM_TARGET_RUSTFLAGS,
        abi: ABIS['wasm/evb-pdf-reader.wasm'],
        requiredExports: Object.keys(ABIS['wasm/evb-pdf-reader.wasm'].exports),
    },
    {
        id: 'pdf-tile',
        label: 'PDF tile renderer WASM',
        packageName: 'evb-pdf-tile',
        builtFileName: 'evb_pdf_tile.wasm',
        outputRelativePath: 'wasm/evb-pdf-tile.wasm',
        rustTarget: WASM_TARGET,
        rustflags: WASM_TARGET_RUSTFLAGS,
        abi: ABIS['wasm/evb-pdf-tile.wasm'],
        requiredExports: Object.keys(ABIS['wasm/evb-pdf-tile.wasm'].exports),
    },
];
