# `evb-pdf-rs`

Headless Rust/WASM PDF reading, text extraction, metadata, outline, and tiled RGBA rendering engine with a pdf.js-shaped TypeScript API.

`evb-pdf-rs` is a standalone, framework-agnostic document engine extracted from [EVB Viewer](https://github.com/evb0110/evb-viewer). It is **not** a drop-in full pdf.js UI viewer (it does not bundle viewer chrome, DOM text/annotation layers, XFA, or interactive PDF form scripting). It owns binary PDF parsing, sparse range reading, bounded ISO 32000-1/2 decryption, text extraction, outline/metadata/label/annotation/structure-tree inspection, viewport math, and headless RGBA or Canvas 2D tiled rasterization, with `valibot` as its sole npm runtime dependency.

## Installation

Install from a GitHub Release tarball (npm registry publication is planned after `0.1.x` stabilization):

```bash
npm install https://github.com/evb0110/evb-pdf-rs/releases/download/v0.1.5/evb-pdf-rs-0.1.5.tgz
```

Or consume the Rust crates directly via Cargo git dependency:

```toml
[dependencies]
evb-pdf-wasm-support = { git = "https://github.com/evb0110/evb-pdf-rs", tag = "v0.1.5" }
evb-pdf-reader = { git = "https://github.com/evb0110/evb-pdf-rs", tag = "v0.1.5" }
evb-pdf-tile = { git = "https://github.com/evb0110/evb-pdf-rs", tag = "v0.1.5" }
```

Cargo only applies dependency patches from the workspace root. Rust consumers of the tile crate should add this patch there for the sequential multi-scan JPEG decoder used by the packaged WASM.

```toml
[patch.crates-io]
zune-jpeg = { git = "https://github.com/evb0110/evb-pdf-rs", tag = "v0.1.5" }
```

## Quick Start

Both `evb-pdf-reader.wasm` and `evb-pdf-tile.wasm` ship inside the package under `wasm/` and resolve automatically via `import.meta.url`. You can also pass explicit `readerWasm` / `tileWasm` (`WebAssembly.Module | Uint8Array | ArrayBuffer | URL | string`) and `workerFactory` / `workerUrl` overrides.

Importing `evb-pdf-rs` inside your own worker leaves its message channel under your control. Only the dedicated worker entry point (`evb-pdf-rs/worker`, also returned by `getDefaultWorkerUrl()`) installs a message handler.

### Browser: `Uint8Array` (universal baseline, no JSPI or Worker required)

```ts
import { openDocument } from 'evb-pdf-rs';

const doc = await openDocument({
  data: pdfBytes,
  password: optionalPassword, // omit for unencrypted or owner-locked PDFs
});

try {
  const [metadata, outline, labels] = await Promise.all([
    doc.getMetadata(),
    doc.getOutline(),
    doc.getPageLabels(),
  ]);

  const page = await doc.getPage(1);
  const viewport = page.getViewport({ scale: 1.5 });
  const text = await page.getTextContent();
  const rgba = await page.renderToRGBA({ viewport });
  console.log({ pages: doc.numPages, metadata, outline, labels, text, rgba });
} finally {
  await doc.loadingTask.destroy();
}
```

### Browser: `Blob` in a Dedicated Worker (`FileReaderSync`, no JSPI required)

```ts
import { getDefaultWorkerUrl, openDocument } from 'evb-pdf-rs';

const doc = await openDocument({
  blob: fileInput.files[0]!,
  workerUrl: getDefaultWorkerUrl(),
});
```

### Browser: Sparse HTTP `Range` Streaming via WebAssembly JSPI

```ts
import { openDocument } from 'evb-pdf-rs';

const doc = await openDocument({
  range: {
    length: contentLength,
    maxRangeBytes: 256 * 1024,
    allowMaterializeFallback: false, // opt in to bounded full fetch when JSPI is absent
    async readRange(offset, length, signal) {
      const end = offset + length - 1;
      const res = await fetch(pdfUrl, {
        headers: { Range: `bytes=${offset}-${end}` },
        signal,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return new Uint8Array(await res.arrayBuffer());
    },
  },
});
```

### Node.js (`evb-pdf-rs/node`)

Positional `fs.openSync` / `fs.readSync` with a bounded 1 MiB LRU block cache (never buffers whole files into RAM):

```ts
import { openFile } from 'evb-pdf-rs/node';

const doc = await openFile('/path/to/document.pdf', {
  password: optionalPassword,
});

try {
  const page = await doc.getPage(1);
  const rgba = await page.renderToRGBA({ viewport: page.getViewport({ scale: 1 }) });
  console.log(`${rgba.width}x${rgba.height} (${rgba.data.byteLength} bytes)`);
} finally {
  await doc.loadingTask.destroy();
}
```

A picture whose data ends early is shown with blank last rows. The result then has `partial: true`, and so has the task of `page.render`. Tell the reader, and do not store such a page as if it were complete.

### Password-Protected Documents

- **Owner-locked PDFs (empty user password)** decrypt automatically on `evb-pdf-reader.wasm` without supplying `password`.
- **User-password PDFs** throw `PdfEngineError` with `error.code === 'needs-password'` when `password` is omitted or incorrect. Retry `openDocument` / `openFile` with the user password.
- Unsupported crypt filters throw `PdfEngineError` with `error.code === 'unsupported-filter'`.
- Passwords are never logged and are scrubbed from temporary request buffers and WASM linear memory after each call.

## Measured WASM Footprint

| Artifact | Crate | Raw | Gzip-9 | Brotli-11 | Host Imports | Purpose |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `evb-pdf-reader.wasm` | `crates/pdf-reader` | 4.28 MB (4.08 MiB) | 1.69 MB (1.61 MiB) | 1.26 MB (1.20 MiB) | 2 (`evb_host_source_len`, `evb_host_source_read`) | Sparse xref/page parsing, bounded decryption, text extraction, annotations, structure tree, outline, metadata, labels, page slicing |
| `evb-pdf-tile.wasm` | `crates/pdf-tile` | 5.03 MB (4.80 MiB) | 2.05 MB (1.95 MiB) | 1.60 MB (1.53 MiB) | 0 | Pure-compute Hayro 0.10.0 + Vello CPU tiled RGBA rasterization with embedded Foxit Type 1 fallback fonts and Adobe CMaps |
| **Combined** | | **9.31 MB (8.88 MiB)** | **3.73 MB (3.56 MiB)** | **2.86 MB (2.73 MiB)** | **2** | Complete headless PDF read + text + render stack (CI budget <= 3.0 MB brotli-11) |

## Feature, Admission Limit, and Browser Compatibility Matrix

### Runtime and Browser Support

| Transport Tier | Runtime Requirement | Browser / Runtime Floor |
| --- | --- | --- |
| `data: Uint8Array` | WebAssembly `+simd128` | Modern Chromium, Firefox, Safari/WebKit, Node 22+ |
| `blob: Blob` (Worker `FileReaderSync`) | Dedicated Worker + `FileReaderSync` + `+simd128` | Modern Chromium, Firefox, Safari/WebKit (no JSPI needed) |
| `range: IPdfRangeSource` (sparse streaming) | WebAssembly JSPI (`WebAssembly.Suspending` + `WebAssembly.promising`) + `+simd128` | Chrome / Edge 137+, Firefox 153+, Safari / iOS 27+, Node 24+ (or opt-in `allowMaterializeFallback: true` bounded download on older runtimes) |
| Node `openFile` | `node:fs` positional reads + `+simd128` | Node 22+ |

### Capabilities and Explicit Non-Goals

| Area | Status | Bounds / Notes |
| --- | --- | --- |
| Sparse range reading | Supported | Reads only trailer, xref, catalog, and requested page subgraphs |
| Encryption (ISO 32000-1/2 RC4 / AES-128 / AES-256) | Supported (bounded) | Bounded decryption up to **512 MiB** source size; empty-password owner-locked PDFs unlock automatically; user-password PDFs require `password` |
| Text extraction (`getTextContent`, `streamTextContent`) | Supported | RTL/Semitic BiDi, CJK predefined Adobe CMaps, Type 1/TrueType/CID metrics, ActualText; limits: **1 MiB** JSON output, **4 MiB** content stream per page, **200,000** glyphs per page |
| Outline (`getOutline`) | Supported | Bounded up to **5,000** items and **64** nesting levels |
| Metadata (`getMetadata`) | Supported | `/Info` fields (`title`, `author`, `subject`, `keywords`, `creator`, `producer`, `creationDate`, `modDate`), `pdfVersion`, `isEncrypted` |
| Page labels, named destinations, annotations, struct tree | Supported | Bounded Valibot validation at every WASM/Worker trust boundary |
| Tiled RGBA & Canvas 2D rendering | Supported | A tile request allows **16,777,216** pixels and up to 32,768 per side. The host partitions it into overlapping WASM tiles of up to **8,500,000** pixels each. |
| Large line drawings | Supported for a subset of PDF graphics | Up to **512 MiB** of streamed page instructions and **8 million** retained line segments. Other page instructions must fit the **16 MiB** ordinary limit. |
| Interactive AcroForm editing, XFA forms, PDF JavaScript actions | Not supported | Read-only engine; annotations are inspected as data and rendered statically |
| `crates.io` publication | Deferred | `evb-pdf-tile` currently tracks `zune-jpeg` `0.5.16-rc4` via git revision (`crates/jpeg-decoder-compat`) for sequential multi-scan JPEG chroma correctness; `crates.io` publishing waits on `zune-jpeg` `0.5.16+` stable |

### Large drawings and repeated views

For a dense page of straight strokes, the tile session can stream unfiltered or Flate-compressed page content into spatially indexed runs. Clips, fills, text, images and supported compound paths remain in paint order. Each subsequent view reuses the prepared page and skips offscreen blocks. Reuse the session for pans and zooms, then close it to release the page. A runner can retain a small idle WASM instance across pages, up to 64 MiB by default.

This path has independent limits for inflation, dash expansion, graphics-state nesting, remaining instructions and raster work. Unsupported large programs return a typed error. Forms and patterns keep their original limits. A page that renders successfully can still exceed the separate text-extraction limits.

## Repository Layout

1. `crates/pdf-wasm-support` (`evb-pdf-wasm-support`): Shared WASM request allocation ABI, bounded JSON deserialization, `NativeErrorCode` envelopes, and catalog/bookmark wire types.
2. `crates/pdf-reader` (`evb-pdf-reader`): Read-only sparse PDF reader, bounded decryptor, text/outline/metadata/annotation/structure extractor, and page slicer (`evb-pdf-reader.wasm`).
3. `crates/pdf-tile` (`evb-pdf-tile`): Zero-import Hayro 0.10.0 + Vello CPU tiled RGBA renderer (`evb-pdf-tile.wasm`).
4. `crates/jpeg-decoder-compat`: Workspace `[patch.crates-io]` shim pinning `zune-jpeg` `0.5.16-rc4` until `0.5.16+` stable ships.
5. `crates/hayro-interpret-compat`: Local Hayro interpreter with stencil access, invisible-text skipping and page-local continuation for large drawings.
6. `crates/hayro-cmap-compat`: Workspace `[patch.crates-io]` copy of `hayro-cmap` 0.1.2 that unpacks its cmaps at build time, so the WASM modules need no Brotli decoder for them.
7. `src/`: TypeScript API, Valibot wire schemas, viewport geometry, sync/Worker/JSPI/Node hosts (compiled into `dist/`).

## Building from Source

```bash
rustup target add wasm32-unknown-unknown
npm install
npm run build        # compiles wasm/evb-pdf-{reader,tile}.wasm + dist/{index,node,rangeWorker}.js + .d.ts
npm run lint:rust    # rustfmt + host clippy + wasm32 clippy
npm run test:rust    # cargo test --workspace --locked
npm run typecheck    # tsc --noEmit
npm run lint         # oxlint
npm run test:ts      # vitest unit + pdfjs-dist differential parity suite
npm run test:smoke   # packs npm tarball and tests Node, esbuild, and Vite consumers in /tmp
```

## License and Attribution

- Licensed under the MIT License ([LICENSE](./LICENSE)).
- See [NOTICE](./NOTICE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for third-party copyright notices, embedded font/CMap/ICC resource terms, and Apache-2.0 Section 4(b) modification notices.
