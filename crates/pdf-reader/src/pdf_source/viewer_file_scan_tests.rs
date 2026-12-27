use super::{appearances, layers, read_selected_page_slice, FileScan, ViewerSourceSession};
use crate::pdf_source::{ByteSource, TargetedLoader};
use crate::types::Result;
use evb_pdf_wasm_support::{NativeError, NativeErrorCode};
use lopdf::{dictionary, Dictionary, Document, Object, ObjectId, Stream};
use std::cell::Cell;

#[derive(Default)]
struct Tile(Cell<Option<FileScan>>);

impl appearances::SliceHooks for Tile {
    fn file_scan(&self) -> Option<&Cell<Option<FileScan>>> {
        Some(&self.0)
    }

    fn print(&self) -> bool {
        false
    }

    fn layer_config(&self) -> layers::LayerConfig {
        appearances::ReaderSliceOptions::default().layer_config()
    }

    fn select<S: ByteSource + ?Sized>(
        &self,
        _: &mut TargetedLoader<'_, '_, S>,
        _: ObjectId,
        _: u32,
        _: &mut Dictionary,
    ) -> Result<()> {
        Ok(())
    }
}

fn pdf(image: Stream) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let scan = doc.add_object(image);
    let content = doc.add_object(Stream::new(
        dictionary! {},
        b"q 100 0 0 100 0 0 cm /Scan Do Q".to_vec(),
    ));
    let pages = doc.new_object_id();
    let page = doc.add_object(dictionary! {
        "Type"=>"Page","Parent"=>pages,"MediaBox"=>vec![0.into(),0.into(),100.into(),100.into()],
        "Resources"=>dictionary!{"XObject"=>dictionary!{"Scan"=>scan}},"Contents"=>content,
    });
    doc.set_object(
        pages,
        dictionary! {"Type"=>"Pages","Count"=>1,"Kids"=>vec![page.into()]},
    );
    let root = doc.add_object(dictionary! {"Type"=>"Catalog","Pages"=>pages});
    doc.trailer.set("Root", root);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

fn slice(bytes: &[u8], max_bytes: usize, hooks: &impl appearances::SliceHooks) -> Result<Vec<u8>> {
    let mut session = ViewerSourceSession::request(bytes, bytes.len() as u64)?;
    read_selected_page_slice(
        &session.source,
        session.len,
        &mut session.indexes,
        1,
        max_bytes,
        0,
        hooks,
    )
    .map(|s| s.bytes)
}

#[test]
fn a_text_page_omits_the_single_large_picture_it_inherits_but_does_not_draw() {
    let mut doc = Document::with_version("1.7");
    let image = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 8100, "Height" => 8000,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 1,
        },
        vec![0; 1013 * 8000],
    ));
    let pages = doc.new_object_id();
    let text = b"BT /F 12 Tf 10 50 Td (Chapter) Tj ET";
    let mark = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Form",
            "BBox" => vec![0.into(),0.into(),20.into(),10.into()],
            "Resources" => dictionary! {
                "ExtGState" => dictionary! { "GS" => dictionary! { "BM" => "Multiply" } },
            },
        },
        b"/GS gs 1 1 0 rg 0 0 20 10 re f".to_vec(),
    ));
    let annot = doc.add_object(dictionary! {
        "Type" => "Annot", "Subtype" => "Highlight", "F" => 4,
        "Rect" => vec![10.into(),50.into(),30.into(),60.into()],
        "AP" => dictionary! { "N" => mark },
    });
    let mut kids = Vec::new();
    for body in [text.as_slice(), b"q 100 0 0 100 0 0 cm /Scan Do Q"] {
        let contents = doc.add_object(Stream::new(dictionary! {}, body.to_vec()));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages, "Contents" => contents,
        });
        kids.push(Object::Reference(page));
    }
    doc.get_dictionary_mut(kids[0].as_reference().unwrap())
        .unwrap()
        .set("Annots", vec![Object::Reference(annot)]);
    doc.set_object(pages, dictionary! {
        "Type" => "Pages", "Count" => 2, "Kids" => kids,
        "MediaBox" => vec![0.into(),0.into(),100.into(),100.into()],
        "Resources" => dictionary! {
            "XObject" => dictionary! { "Scan" => image },
            "Font" => dictionary! { "F" => dictionary! { "Subtype" => "Type1", "BaseFont" => "Helvetica" } },
        },
    });
    let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    doc.trailer.set("Root", root);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    for intent in [appearances::Intent::None, appearances::Intent::Display] {
        let options = appearances::ReaderSliceOptions {
            intent,
            ..Default::default()
        };
        let bytes = slice(&bytes, 64 * 1024, &options).unwrap();
        let page = Document::load_mem(&bytes).unwrap();
        let content = page.get_page_content(page.get_pages()[&1]);
        assert!(content.windows(text.len()).any(|w| w == text));
        assert!(!bytes.windows(6).any(|w| w == b"/Image"));
        assert_eq!(
            bytes.windows(8).any(|w| w == b"1 1 0 rg"),
            intent == appearances::Intent::Display,
        );
    }
}

#[test]
fn a_long_content_array_still_draws_its_inherited_scan() {
    let raw = b"scan bytes".repeat(100);
    let mut doc = Document::load_mem(&pdf(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 100, "Height" => 10,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
        },
        raw.clone(),
    )))
    .unwrap();
    let page = doc.get_dictionary_mut(doc.get_pages()[&1]).unwrap();
    let parent = page.get(b"Parent").unwrap().as_reference().unwrap();
    let resources = page.remove(b"Resources").unwrap();
    let draw = page.get(b"Contents").unwrap().clone();
    page.set("Contents", vec![draw; 33]);
    doc.get_dictionary_mut(parent)
        .unwrap()
        .set("Resources", resources);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    let out = slice(
        &bytes,
        64 * 1024,
        &appearances::ReaderSliceOptions::default(),
    )
    .unwrap();
    assert!(out.windows(raw.len()).any(|window| window == raw));
}

#[test]
fn file_scan_is_only_detached_when_the_complete_slice_would_overflow() {
    // Slice extraction does not inflate image bytes. The tile engine does
    // that against the checked range before it admits the page.
    let mut raw = vec![0x9b; 128 * 1024];
    raw[..8].copy_from_slice(b"abcdefgh");
    let bytes = pdf(Stream::new(
        dictionary! {
            "Type"=>"XObject","Subtype"=>"Image","Width"=>4961,"Height"=>7016,
            "ColorSpace"=>"DeviceRGB","BitsPerComponent"=>8,"Filter"=>"FlateDecode",
        },
        raw.clone(),
    ));
    let standalone = appearances::ReaderSliceOptions::default();
    let tile = Tile::default();
    assert!(slice(&bytes, 64 * 1024, &standalone).is_err());
    let small = slice(&bytes, 64 * 1024, &tile).unwrap();
    let range = tile.0.get().unwrap();
    assert_eq!(range.len, raw.len() as u64);
    assert_eq!(
        &bytes[range.offset as usize..(range.offset + range.len) as usize],
        raw
    );
    let doc = Document::load_mem(&small).unwrap();
    let image = doc
        .get_object((range.object, 0))
        .unwrap()
        .as_stream()
        .unwrap();
    assert!(image.content.is_empty());
    assert_eq!(image.dict.get(b"Width").unwrap().as_i64().unwrap(), 4961);
    let ordinary = slice(&bytes, 192 * 1024, &standalone).unwrap();
    assert_eq!(slice(&bytes, 192 * 1024, &tile).unwrap(), ordinary);
    assert!(tile.0.get().is_none());
}

#[test]
fn packed_fax_over_120mp_is_desktop_only_and_requires_every_row() {
    let fax = |w: i64, h: i64, count: usize| {
        let mut bits = vec![0xff; count];
        // Group 4 white rows are one V(0) bit each, followed by EOFB.
        bits.extend_from_slice(&[0, 16, 1]);
        pdf(Stream::new(
            dictionary! {
                "Type"=>"XObject","Subtype"=>"Image","Width"=>w,"Height"=>h,
                "ColorSpace"=>"DeviceGray","BitsPerComponent"=>1,"Filter"=>"CCITTFaxDecode",
                "DecodeParms"=>dictionary!{"K"=>-1,"Columns"=>w,"Rows"=>h},
            },
            bits,
        ))
    };
    let is_tiled = |bytes: &[u8], desktop| {
        let bytes = if desktop {
            slice(bytes, 1 << 20, &Tile::default())
        } else {
            slice(bytes, 1 << 20, &appearances::ReaderSliceOptions::default())
        }
        .unwrap();
        Document::load_mem(&bytes)
            .unwrap()
            .objects
            .values()
            .any(|obj| {
                obj.as_stream().is_ok_and(|stream| {
                    stream.dict.get(b"Subtype").and_then(|o| o.as_name()).ok()
                        == Some(b"Form".as_slice())
                })
            })
    };
    let good = fax(9921, 14032, 1754);
    assert!(!is_tiled(&good, false));
    assert!(is_tiled(&good, true));
    assert!(!is_tiled(&fax(9921, 14032, 1753), true));
    assert!(is_tiled(&fax(13423, 19067, 2384), true));
    assert!(is_tiled(&fax(12800, 40000, 5000), true));
    assert!(!is_tiled(&fax(12800, 40001, 5001), true));
}

#[test]
fn large_flate_bilevel_scans_are_split_like_faxes_and_keep_their_good_rows() {
    use zlib_rs::{compress_bound, compress_slice, DeflateConfig, ReturnCode};
    let scan = |w: usize, h: usize, rows: usize, color: Object, png: bool| {
        let stride = w.div_ceil(8);
        let mut plane = Vec::new();
        for y in 0..rows {
            if png {
                plane.push(2); // Up: every row repeats the first one.
            }
            plane.resize(plane.len() + stride, if png && y > 0 { 0 } else { 0xaa });
        }
        let mut packed = vec![0; compress_bound(plane.len())];
        let (packed, result) = compress_slice(&mut packed, &plane, DeflateConfig::new(1));
        assert_eq!(result, ReturnCode::Ok);
        let mut dict = dictionary! {
            "Type"=>"XObject","Subtype"=>"Image","Width"=>w as i64,"Height"=>h as i64,
            "ColorSpace"=>color,"BitsPerComponent"=>1,"Filter"=>"FlateDecode",
        };
        if png {
            dict.set(
                "DecodeParms",
                dictionary! {"Predictor"=>15,"Columns"=>w as i64,"BitsPerComponent"=>1},
            );
        }
        pdf(Stream::new(dict, packed.to_vec()))
    };
    // The packed samples that the tiles of the slice hold, and whether every
    // tile says that rows are missing.
    let tiled_rows = |bytes: &[u8], viewer: bool| -> Option<(i64, bool)> {
        let bytes = if viewer {
            slice(bytes, 64 << 20, &Tile::default())
        } else {
            slice(bytes, 64 << 20, &appearances::ReaderSliceOptions::default())
        }
        .unwrap();
        let doc = Document::load_mem(&bytes).unwrap();
        let images: Vec<_> = doc
            .objects
            .values()
            .filter_map(|object| object.as_stream().ok())
            .filter(|stream| stream.dict.has(b"Width"))
            .collect();
        if images.len() == 1 {
            return None;
        }
        let mut bits = 0;
        let marked = |image: &Stream| image.dict.has(b"EVBPartial");
        let partial = images.iter().all(|image| marked(image));
        assert_eq!(partial, images.iter().any(|image| marked(image)));
        for image in images {
            assert!(image.content.iter().all(|&byte| byte == 0xaa));
            let side = |key: &[u8]| image.dict.get(key).unwrap().as_i64().unwrap();
            assert!(side(b"Width") <= 1024 && side(b"Height") <= 1024);
            bits += side(b"Width") * side(b"Height");
        }
        Some((bits, partial))
    };
    let gray = || Object::from("DeviceGray");
    let cal = || {
        Object::Array(vec![
            "CalGray".into(),
            dictionary! {"WhitePoint"=>vec![1.into(),1.into(),1.into()]}.into(),
        ])
    };
    let full = Some((10_000 * 10_000, false));
    for png in [false, true] {
        assert_eq!(
            tiled_rows(&scan(10_000, 10_000, 10_000, gray(), png), false),
            full
        );
        // The viewer's tile renderer streams this one itself.
        assert_eq!(
            tiled_rows(&scan(10_000, 10_000, 10_000, gray(), png), true),
            None
        );
        assert_eq!(
            tiled_rows(&scan(10_000, 10_000, 10_000, cal(), png), true),
            full
        );
        assert_eq!(
            tiled_rows(&scan(10_000, 10_000, 1500, gray(), png), false),
            Some((10_000 * 1500, true))
        );
    }
    assert_eq!(
        tiled_rows(&scan(16_000, 16_000, 16_000, gray(), false), true),
        Some((16_000 * 16_000, false))
    );
    // Beyond the packed limits of a standalone slice, and an unreadable stream.
    assert_eq!(
        tiled_rows(&scan(11_000, 11_000, 11_000, gray(), false), false),
        None
    );
    let empty = scan(10_000, 10_000, 0, gray(), false);
    let error = slice(
        &empty,
        64 << 20,
        &appearances::ReaderSliceOptions::default(),
    )
    .unwrap_err();
    assert_eq!(
        error.downcast_ref::<NativeError>().unwrap().code,
        NativeErrorCode::DamagedImage
    );
}

#[test]
fn desktop_jbig2_uses_packed_rows_and_checks_its_own_dimensions() {
    check_desktop_jbig2(9921, 14032);
    check_desktop_jbig2(12800, 40000);
}

fn check_desktop_jbig2(width: u32, height: u32) {
    // A single all-white MMR generic region in an embedded JBIG2 page.
    let mut data = Vec::new();
    let mut segment = |id: u32, ty: u8, body: &[u8]| {
        data.extend(id.to_be_bytes());
        data.extend([ty, 0, 1]);
        data.extend((body.len() as u32).to_be_bytes());
        data.extend(body);
    };
    let mut info = [0; 19];
    info[..4].copy_from_slice(&width.to_be_bytes());
    info[4..8].copy_from_slice(&height.to_be_bytes());
    info[16] = 1;
    segment(0, 48, &info);
    let mut region = vec![0; 18];
    region[..8].copy_from_slice(&info[..8]);
    region[17] = 1;
    region.resize(18 + height as usize / 8, 0xff);
    region.extend([0, 16, 1]);
    segment(1, 39, &region);
    segment(2, 49, &[]);
    for declared in [width, width + 1] {
        let bytes = pdf(Stream::new(
            dictionary! {
                "Type"=>"XObject","Subtype"=>"Image","Width"=>declared,"Height"=>height,
                "ColorSpace"=>"DeviceGray","BitsPerComponent"=>1,"Filter"=>"JBIG2Decode",
            },
            data.clone(),
        ));
        let raw = slice(&bytes, 1 << 20, &Tile::default()).unwrap();
        let doc = Document::load_mem(&raw).unwrap();
        let tiled = doc.objects.values().any(|obj| {
            obj.as_stream().is_ok_and(|stream| {
                stream.dict.get(b"Subtype").and_then(|o| o.as_name()).ok()
                    == Some(b"Form".as_slice())
            })
        });
        assert_eq!(tiled, declared == width);
    }
}
