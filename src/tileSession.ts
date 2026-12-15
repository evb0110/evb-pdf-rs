import { PdfEngineError, createPdfEngineErrorFromEnvelope } from './errors';
import { PDF_PAGE_IMAGE_MAX_PIXELS, PDF_VIEWER_SLICE_MAX_BYTES, type TPdfPageTileRequest } from './schemas';
import {
    DEFAULT_WASM_MEMORY_HIGH_WATER_BYTES,
    callWasmToolWithWriter,
    exceedsWasmMemoryHighWater,
    instantiateWasmTool,
    type IWasmToolExports,
} from './wasmTool';
import { PDF_TILE_WIRE } from './wire';

const MAX_DIMENSION = 32_768;
const MAX_SUBTILE_PIXELS = 8_500_000;
const GUTTER = 2;
const DEFAULT_TILE_RUNNER_HIGH_WATER_BYTES = Math.min(DEFAULT_WASM_MEMORY_HIGH_WATER_BYTES, 64 * 1024 * 1024);

export interface ISubtileGrid {
    readonly innerWidth: number;
    readonly innerHeight: number;
    readonly total: number;
    readonly seamPixels: number;
}

/**
 * Minimizes page interpretations, then overlapping seam length. A full-width
 * row always fits within `MAX_SUBTILE_PIXELS`, so no grid with more columns
 * than that first candidate's tile count can improve the result.
 */
export function chooseSubtileGrid(width: number, height: number): ISubtileGrid {
    let best: ISubtileGrid = { innerWidth: width, innerHeight: height, total: Infinity, seamPixels: Infinity };
    for (let cols = 1; cols <= Math.min(width, best.total); cols += 1) {
        const innerWidth = Math.ceil(width / cols);
        const subWidth = Math.min(width, innerWidth + (cols > 1 ? 2 * GUTTER : 0));
        const maxHeight = Math.floor(MAX_SUBTILE_PIXELS / subWidth);
        const rows = height <= maxHeight ? 1 : Math.ceil(height / (maxHeight - 2 * GUTTER));
        const total = cols * rows;
        const seamPixels = (cols - 1) * height + (rows - 1) * width;
        if (total < best.total || (total === best.total && seamPixels < best.seamPixels)) {
            best = { innerWidth, innerHeight: Math.ceil(height / rows), total, seamPixels };
        }
    }
    return best;
}

export type TPdfPageTileRenderRequest = Pick<TPdfPageTileRequest, 'width' | 'height' | 'opaque' | 'matrix'>;

export interface IPdfPageTileSession {
    render(request: TPdfPageTileRenderRequest, signal?: AbortSignal): Uint8Array<ArrayBuffer>;
    close(): void;
    readonly memory: WebAssembly.Memory | null;
    readonly closed: boolean;
}

export interface IPdfPageTileRunner {
    openSlice(slice: Uint8Array): IPdfPageTileSession;
    dispose(): void;
}

function invokeTileTool(
    tool: IWasmToolExports,
    operation: number,
    size: number,
    expected: number,
    write?: (target: Uint8Array, view: DataView) => void,
): Uint8Array<ArrayBuffer> {
    const result = callWasmToolWithWriter(
        tool,
        {
            label: 'PDF tile',
            maxRequestBytes: PDF_VIEWER_SLICE_MAX_BYTES + PDF_TILE_WIRE.headerBytes,
            maxOutputBytes: expected,
        },
        size,
        (bytes) => {
            bytes.set(PDF_TILE_WIRE.magicBytes);
            const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
            view.setUint32(4, PDF_TILE_WIRE.version, true);
            view.setUint32(8, operation, true);
            write?.(bytes, view);
        },
    );
    if (result.status === 'failed') {
        throw createPdfEngineErrorFromEnvelope(result.error);
    }
    if (result.output.byteLength !== expected) {
        throw new PdfEngineError('native-failure', 'Unexpected PDF tile length');
    }
    return result.output;
}

function renderSubtile(
    tool: IWasmToolExports,
    opaque: boolean,
    matrix: TPdfPageTileRequest['matrix'],
    x: number,
    y: number,
    w: number,
    h: number,
): Uint8Array<ArrayBuffer> {
    return invokeTileTool(tool, PDF_TILE_WIRE.opRender, PDF_TILE_WIRE.renderFrameBytes, w * h * 4, (_, view) => {
        view.setUint32(12, w, true);
        view.setUint32(16, h, true);
        view.setUint32(20, Number(opaque), true);
        for (let i = 0; i < matrix.length; i += 1) {
            const origin = i === 4 ? x : i === 5 ? y : 0;
            view.setFloat64(24 + i * 8, matrix[i]! - origin, true);
        }
    });
}

function renderFromTool(
    tool: IWasmToolExports,
    { width, height, opaque, matrix }: TPdfPageTileRenderRequest,
    signal?: AbortSignal,
): Uint8Array<ArrayBuffer> {
    signal?.throwIfAborted();
    if (
        !Number.isSafeInteger(width) ||
        !Number.isSafeInteger(height) ||
        width < 1 ||
        height < 1 ||
        width > MAX_DIMENSION ||
        height > MAX_DIMENSION ||
        width * height > PDF_PAGE_IMAGE_MAX_PIXELS
    ) {
        throw new PdfEngineError('invalid-request', 'Invalid PDF tile dimensions');
    }
    if (matrix.length !== 6 || matrix.some((value) => !Number.isFinite(value))) {
        throw new PdfEngineError('invalid-request', 'Invalid PDF tile matrix');
    }

    if (width * height <= MAX_SUBTILE_PIXELS) {
        return renderSubtile(tool, opaque, matrix, 0, 0, width, height);
    }

    // Preserve antialiasing across subtile seams by rendering a 2px gutter and cropping.
    const { innerWidth, innerHeight } = chooseSubtileGrid(width, height);
    const pixels = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y += innerHeight) {
        const top = Math.max(0, y - GUTTER);
        const bottom = Math.min(height, y + innerHeight + GUTTER);
        const outHeight = Math.min(height - y, innerHeight);
        for (let x = 0; x < width; x += innerWidth) {
            signal?.throwIfAborted();
            const left = Math.max(0, x - GUTTER);
            const right = Math.min(width, x + innerWidth + GUTTER);
            const w = right - left;
            const tile = renderSubtile(tool, opaque, matrix, left, top, w, bottom - top);
            if (innerWidth === width) {
                const start = (y - top) * width * 4;
                pixels.set(tile.subarray(start, start + outHeight * width * 4), y * width * 4);
            } else {
                const lineLength = Math.min(width - x, innerWidth) * 4;
                for (let row = y; row < y + outHeight; row += 1) {
                    const start = ((row - top) * w + x - left) * 4;
                    pixels.set(tile.subarray(start, start + lineLength), (row * width + x) * 4);
                }
            }
        }
    }
    return pixels;
}

/**
 * Reusable single-instance `evb-pdf-tile` WASM pool. Reuses one linear-memory
 * WASM instance across page slice changes via `OP_CLOSE` + `OP_OPEN` so fast
 * scrolling never leaks or churns `WebAssembly.Instance` allocations, while
 * recycling the instance whenever linear memory exceeds `highWaterBytes` or
 * after any trap/error.
 */
export function createPdfPageTileRunner(
    module: WebAssembly.Module,
    options?: { readonly highWaterBytes?: number | undefined },
): IPdfPageTileRunner {
    const highWaterBytes = options?.highWaterBytes ?? DEFAULT_TILE_RUNNER_HIGH_WATER_BYTES;
    let pooledTool: IWasmToolExports | null = null;
    let activeEpoch = 0;

    function dropPooledTool(): void {
        const current = pooledTool;
        pooledTool = null;
        current?.dispose?.();
    }

    function ensureTool(): IWasmToolExports {
        if (pooledTool !== null) {
            if (exceedsWasmMemoryHighWater(pooledTool.memory, highWaterBytes)) {
                dropPooledTool();
            } else {
                return pooledTool;
            }
        }
        const instance = instantiateWasmTool(module, { prefix: 'evb_pdf_tile', runExport: 'run' });
        if (!instance) {
            throw new PdfEngineError('native-failure', 'Incompatible PDF tile renderer');
        }
        pooledTool = instance;
        return instance;
    }

    function closeSliceOnTool(current: IWasmToolExports): void {
        try {
            invokeTileTool(current, PDF_TILE_WIRE.opClose, PDF_TILE_WIRE.headerBytes, 0);
        } catch {
            if (pooledTool === current) {
                dropPooledTool();
            }
            return;
        }
        if (pooledTool === current && exceedsWasmMemoryHighWater(current.memory, highWaterBytes)) {
            dropPooledTool();
        }
    }

    return {
        openSlice(slice: Uint8Array): IPdfPageTileSession {
            activeEpoch += 1;
            const myEpoch = activeEpoch;
            const tool = ensureTool();
            try {
                invokeTileTool(tool, PDF_TILE_WIRE.opOpen, PDF_TILE_WIRE.headerBytes + slice.byteLength, 0, (bytes) => {
                    bytes.set(slice, PDF_TILE_WIRE.headerBytes);
                });
            } catch (error) {
                if (pooledTool === tool) {
                    dropPooledTool();
                }
                throw error;
            }
            let sessionClosed = false;

            function close(): void {
                if (sessionClosed) {
                    return;
                }
                sessionClosed = true;
                if (activeEpoch === myEpoch && pooledTool === tool) {
                    closeSliceOnTool(tool);
                }
            }

            function render(request: TPdfPageTileRenderRequest, signal?: AbortSignal): Uint8Array<ArrayBuffer> {
                if (sessionClosed || activeEpoch !== myEpoch || pooledTool !== tool) {
                    throw new PdfEngineError('invalid-request', 'PDF tile session is closed');
                }
                try {
                    return renderFromTool(tool, request, signal);
                } catch (error) {
                    sessionClosed = true;
                    if (pooledTool === tool) {
                        dropPooledTool();
                    }
                    throw error;
                }
            }

            return {
                render,
                close,
                get memory() {
                    return !sessionClosed && activeEpoch === myEpoch && pooledTool === tool ? tool.memory : null;
                },
                get closed() {
                    return sessionClosed || activeEpoch !== myEpoch || pooledTool !== tool;
                },
            };
        },
        dispose(): void {
            activeEpoch += 1;
            const current = pooledTool;
            pooledTool = null;
            if (current !== null) {
                try {
                    invokeTileTool(current, PDF_TILE_WIRE.opClose, PDF_TILE_WIRE.headerBytes, 0);
                } catch {
                    // Dropping the instance releases linear memory even if CLOSE fails.
                } finally {
                    current.dispose?.();
                }
            }
        },
    };
}

/**
 * Opens a reusable `evb-pdf-tile` WASM instance for one prepared page slice.
 * Repeated `render()` calls reuse the parsed page until `close()` or any error.
 */
export function openPdfPageTileSession(module: WebAssembly.Module, slice: Uint8Array): IPdfPageTileSession {
    const instance = instantiateWasmTool(module, { prefix: 'evb_pdf_tile', runExport: 'run' });
    if (!instance) {
        throw new PdfEngineError('native-failure', 'Incompatible PDF tile renderer');
    }
    invokeTileTool(instance, PDF_TILE_WIRE.opOpen, PDF_TILE_WIRE.headerBytes + slice.byteLength, 0, (bytes) => {
        bytes.set(slice, PDF_TILE_WIRE.headerBytes);
    });

    let tool: IWasmToolExports | null = instance;

    function dropTool() {
        const current = tool;
        tool = null;
        current?.dispose?.();
    }

    function close() {
        const current = tool;
        if (current === null) {
            return;
        }
        tool = null;
        try {
            invokeTileTool(current, PDF_TILE_WIRE.opClose, PDF_TILE_WIRE.headerBytes, 0);
        } catch {
            // Dropping the instance releases linear memory even if CLOSE fails.
        } finally {
            current.dispose?.();
        }
    }

    function render(request: TPdfPageTileRenderRequest, signal?: AbortSignal): Uint8Array<ArrayBuffer> {
        const current = tool;
        if (current === null) {
            throw new PdfEngineError('invalid-request', 'PDF tile session is closed');
        }
        try {
            return renderFromTool(current, request, signal);
        } catch (error) {
            // Discard the instance on any error or trap so poisoned state is never reused.
            dropTool();
            throw error;
        }
    }

    return {
        render,
        close,
        get memory() {
            return tool?.memory ?? null;
        },
        get closed() {
            return tool === null;
        },
    };
}

/** Opens a single-use tile session, renders one tile, and closes the session. */
export function renderPdfPageTile(
    module: WebAssembly.Module,
    slice: Uint8Array,
    request: TPdfPageTileRenderRequest,
): Uint8Array<ArrayBuffer> {
    const session = openPdfPageTileSession(module, slice);
    try {
        return session.render(request);
    } finally {
        session.close();
    }
}
