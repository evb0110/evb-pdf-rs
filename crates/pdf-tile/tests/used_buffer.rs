//! Alone in its process, because all pages share the one used buffer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use evb_pdf_tile::{buffers, ImageBudget, SinglePageSlice, TileBackground};

#[test]
fn a_used_buffer_is_taken_by_the_next_tile_but_not_by_the_first_one_of_a_page() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pdf = std::fs::read(root.join("tests/fixtures/pdf-raster/crop.pdf")).unwrap();
    let open = || SinglePageSlice::open(pdf.clone()).unwrap();
    let len = 64 * 64 * 4;
    // Whether the tile is drawn into the buffer given back just before.
    let reuses = |page: &mut SinglePageSlice| {
        buffers::give(Vec::with_capacity(3 * len));
        let matrix = [1., 0., 0., -1., 0., 64.];
        let tile = page.render_tile(64, 64, TileBackground::OpaqueWhite, matrix);
        tile.unwrap().shown().0.capacity() == 3 * len
    };
    let (mut first, mut second) = (open(), open());
    assert!(!reuses(&mut first), "nothing is drawn yet");
    assert!(reuses(&mut first));
    assert!(!reuses(&mut second), "the first tile of a page");
    assert!(reuses(&mut second));
    assert!(reuses(&mut first), "a page that was drawn before");
    buffers::release();
    assert!(!reuses(&mut first), "no tile since the release");
    assert!(reuses(&mut first));

    // A first tile that fails refuses the buffer only until any tile is drawn.
    let stop = Arc::new(AtomicBool::new(false));
    let asked = stop.clone();
    let budget = ImageBudget::new(64 << 20, move || asked.load(Ordering::Relaxed));
    let mut failing = SinglePageSlice::open_with_image_budget(pdf.clone(), budget).unwrap();
    stop.store(true, Ordering::Relaxed);
    let matrix = [1., 0., 0., -1., 0., 64.];
    assert!(failing
        .render_tile(64, 64, TileBackground::OpaqueWhite, matrix)
        .is_err());
    assert!(!reuses(&mut first), "the first tile of another page failed");
    for _ in 0..3 {
        assert!(reuses(&mut first) && reuses(&mut second), "pages in turn");
    }
}
