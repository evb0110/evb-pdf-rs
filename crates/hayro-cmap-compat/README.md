# hayro-cmap

> **Local copy of `hayro-cmap` 0.1.2 from crates.io.** The only change: `build.rs`
> unpacks `assets/cmaps.brotli` when the crate is built, where upstream does it at
> run time. The asset is the upstream file. The changes are in `build.rs`,
> `src/bcmap/embedded.rs` and `Cargo.toml` (`build`, `publish`, and `brotli` as a
> build dependency).
>
> To renew it: unpack the new release from crates.io over this folder (without its
> `Cargo.lock`, `Cargo.toml.orig` and `CHANGELOG.md`), commit that alone, make the
> change again, and set the new version in `Cargo.lock` and in the notices. The
> copy can go when upstream can embed the maps unpacked.

[![Crates.io](https://img.shields.io/crates/v/hayro-cmap.svg)](https://crates.io/crates/hayro-cmap)
[![Documentation](https://docs.rs/hayro-cmap/badge.svg)](https://docs.rs/hayro-cmap)

<!-- cargo-rdme start -->

A parser for cmap files, as they are found in PDFs.

This crate provides a parser for CMap files and allows you to
- Map character codes from text-showing operators to CID identifiers.
- Map CIDs to Unicode characters or strings.

### Safety
This crate forbids unsafe code via a crate-level attribute.

<!-- cargo-rdme end -->

## License
Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.
