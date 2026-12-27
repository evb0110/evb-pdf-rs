//! Unpacks the bundled cmaps when the crate is built, so that a program that
//! uses them does not need a Brotli decoder.

use std::path::Path;
use std::{env, fs};

fn main() {
    println!("cargo:rerun-if-changed=assets/cmaps.brotli");
    let compressed = fs::read("assets/cmaps.brotli").expect("the cmap bundle is missing");
    let mut data = Vec::new();
    brotli::BrotliDecompress(&mut compressed.as_slice(), &mut data)
        .expect("the cmap bundle is damaged");
    let out = env::var_os("OUT_DIR").expect("cargo sets OUT_DIR");
    fs::write(Path::new(&out).join("cmaps.bin"), data).expect("the cmap bundle cannot be written");
}
