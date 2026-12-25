import { PdfEngineError, createAbortError, createPdfEngineErrorFromEnvelope } from './errors';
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
    /** Whether the last tile shows a picture whose data ends early. Its last rows are blank. */
    readonly partial: boolean;
    readonly memory: WebAssembly.Memory | null;
    readonly closed: boolean;
}

export interface IPdfPageTileRunner {
    /** The active or idle instance, for host memory accounting. */
    readonly memory: WebAssembly.Memory | null;
    openSlice(slice: Uint8Array): IPdfPageTileSession;
    dispose(): void;
}

interface ITileOutput {
    readonly output: Uint8Array<ArrayBuffer>;
    readonly partial: boolean;
}

function invokeTileTool(
    tool: IWasmToolExports,
    operation: number,
    size: number,
    expected: number,
    write?: (target: Uint8Array, view: DataView) => void,
): ITileOutput {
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
    return { output: result.output, partial: result.partial === true };
}

function renderSubtile(
    tool: IWasmToolExports,
    opaque: boolean,
    matrix: TPdfPageTileRequest['matrix'],
    x: number,
    y: number,
    w: number,
    h: number,
): ITileOutput {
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
): ITileOutput {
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
    let partial = false;
    for (let y = 0; y < height; y += innerHeight) {
        const top = Math.max(0, y - GUTTER);
        const bottom = Math.min(height, y + innerHeight + GUTTER);
        const outHeight = Math.min(height - y, innerHeight);
        for (let x = 0; x < width; x += innerWidth) {
            signal?.throwIfAborted();
            const left = Math.max(0, x - GUTTER);
            const right = Math.min(width, x + innerWidth + GUTTER);
            const w = right - left;
            const { output: tile, partial: cut } = renderSubtile(tool, opaque, matrix, left, top, w, bottom - top);
            partial ||= cut;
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
    return { output: pixels, partial };
}

/**
 * One instance can serve successive pages. OPEN replaces the previous page
 * in Rust. CLOSE releases the page and keeps only a bounded idle instance.
 * Session handles never hold a retired instance alive.
 */
export function createPdfPageTileRunner(
    module: WebAssembly.Module,
    options?: { readonly highWaterBytes?: number | undefined },
): IPdfPageTileRunner {
    const highWaterBytes = options?.highWaterBytes ?? DEFAULT_TILE_RUNNER_HIGH_WATER_BYTES;
    let tool: IWasmToolExports | null = null;
    let active: IPdfPageTileSession | null = null;

    function discard() {
        const previous = tool;
        active = null;
        tool = null;
        previous?.dispose?.();
    }

    function releaseLargeInstance() {
        if (tool && exceedsWasmMemoryHighWater(tool.memory, highWaterBytes)) {
            discard();
        }
    }

    function createSession(): IPdfPageTileSession {
        let partial = false;
        const session: IPdfPageTileSession = {
            render(request, signal) {
                if (active !== session || !tool) {
                    throw new PdfEngineError('invalid-request', 'PDF tile session is closed');
                }
                try {
                    const tile = renderFromTool(tool, request, signal);
                    partial = tile.partial;
                    return tile.output;
                } catch (error) {
                    // The cancellation checkpoints are outside WASM. No call
                    // was interrupted and the next tile can reuse the page.
                    if (signal?.aborted && error === signal.reason) {
                        throw createAbortError(error);
                    }
                    discard();
                    throw error;
                }
            },
            close() {
                if (active !== session || !tool) {
                    return;
                }
                active = null;
                try {
                    invokeTileTool(tool, PDF_TILE_WIRE.opClose, PDF_TILE_WIRE.headerBytes, 0);
                    releaseLargeInstance();
                } catch {
                    discard();
                }
            },
            get partial() {
                return partial;
            },
            get memory() {
                return active === session && tool ? tool.memory : null;
            },
            get closed() {
                return active !== session;
            },
        };
        return session;
    }

    return {
        get memory() {
            return tool?.memory ?? null;
        },
        openSlice(slice) {
            releaseLargeInstance();
            tool ??= instantiateWasmTool(module, { prefix: 'evb_pdf_tile', runExport: 'run' });
            if (!tool) {
                throw new PdfEngineError('native-failure', 'Incompatible PDF tile renderer');
            }
            try {
                invokeTileTool(tool, PDF_TILE_WIRE.opOpen, PDF_TILE_WIRE.headerBytes + slice.byteLength, 0, (bytes) => {
                    bytes.set(slice, PDF_TILE_WIRE.headerBytes);
                });
            } catch (error) {
                discard();
                throw error;
            }
            active = createSession();
            return active;
        },
        dispose() {
            active?.close();
            discard();
        },
    };
}

/** A standalone session releases its entire instance when closed. */
export function openPdfPageTileSession(module: WebAssembly.Module, slice: Uint8Array): IPdfPageTileSession {
    return createPdfPageTileRunner(module, { highWaterBytes: 0 }).openSlice(slice);
}

/** Opens a single-use tile session, renders one tile, and closes the session. */
export function renderPdfPageTile(
    module: WebAssembly.Module,
    slice: Uint8Array,
    request: TPdfPageTileRenderRequest,
    signal?: AbortSignal,
): Uint8Array<ArrayBuffer> {
    const session = openPdfPageTileSession(module, slice);
    try {
        return session.render(request, signal);
    } finally {
        session.close();
    }
}
