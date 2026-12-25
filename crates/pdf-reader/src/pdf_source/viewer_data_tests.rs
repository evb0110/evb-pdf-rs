use super::{ViewerSourceSession, MAX_OUTPUT_JSON_BYTES};
use lopdf::{dictionary, Dictionary, Document, Object, ObjectId, Stream};
use serde_json::Value;
use std::fmt::Write;

fn document(
    pages: u32,
    configure: impl FnOnce(&mut Document, ObjectId, &mut Dictionary),
) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let root = doc.new_object_id();
    let kids: Vec<Object> = (0..pages)
        .map(|_| {
            doc.add_object(dictionary! {
                "Type" => "Page", "Parent" => root,
                "MediaBox" => vec![0.into(),0.into(),1000.into(),1000.into()],
            })
            .into()
        })
        .collect();
    let first = kids[0].as_reference().unwrap();
    doc.set_object(
        root,
        dictionary! {"Type"=>"Pages", "Kids"=>kids, "Count"=>pages},
    );
    let mut catalog = dictionary! {"Type"=>"Catalog","Pages"=>root};
    configure(&mut doc, first, &mut catalog);
    let id = doc.add_object(catalog);
    doc.trailer.set("Root", id);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

fn reply(bytes: &[u8], query: &[u8], desktop: bool) -> Value {
    let mut session = ViewerSourceSession::persistent(bytes, bytes.len() as u64).unwrap();
    if desktop {
        session.use_desktop_limits();
    }
    let raw = session.read_viewer_data(query).unwrap();
    serde_json::from_slice(&raw).unwrap()
}

#[test]
fn desktop_reads_all_bookmarks_over_one_mib() {
    let bytes = document(1, |doc, page, catalog| {
        let root = doc.new_object_id();
        let entries: Vec<_> = (0..4500).map(|_| doc.new_object_id()).collect();
        for (i, &id) in entries.iter().enumerate() {
            let mut item = dictionary! {
                "Title"=>Object::string_literal(format!("Chapter {i:04} - Detailed Reference Section Specification and Compliance Appendix Entry")),
                "Parent"=>root,
                "Dest"=>vec![page.into(),"XYZ".into(),0.into(),792.into(),Object::Null],
            };
            if i > 0 {
                item.set("Prev", entries[i - 1]);
            }
            if let Some(next) = entries.get(i + 1) {
                item.set("Next", *next);
            }
            doc.set_object(id, item);
        }
        doc.set_object(
            root,
            dictionary! {
                "Type"=>"Outlines","First"=>entries[0],"Last"=>entries[4499],"Count"=>4500,
            },
        );
        catalog.set("Outlines", root);
    });
    let query = br#"{"kind":"outline"}"#;
    assert_eq!(reply(&bytes, query, false)["kind"], "unsupported");
    let result = reply(&bytes, query, true);
    assert_eq!(result["kind"], "outline");
    assert_eq!(result["items"].as_array().unwrap().len(), 4500);
    assert!(result["items"][4499]["title"]
        .as_str()
        .unwrap()
        .starts_with("Chapter 4499"));
    assert_eq!(result["items"][4499]["pageIndex"], 0);
    assert!(serde_json::to_vec(&result).unwrap().len() > MAX_OUTPUT_JSON_BYTES);
}

#[test]
fn desktop_reads_expanded_labels_without_losing_the_last_number() {
    let prefix = "A".repeat(2048);
    let bytes = document(520, |_, _, catalog| {
        catalog.set(
            "PageLabels",
            dictionary! {
                "Nums"=>vec![0.into(),dictionary!{
                    "S"=>"D","P"=>Object::string_literal(prefix.as_bytes())
                }.into()]
            },
        );
    });
    let query = br#"{"kind":"labels"}"#;
    let mut standard = ViewerSourceSession::request(bytes.as_slice(), bytes.len() as u64).unwrap();
    assert!(standard
        .read_viewer_data(query)
        .unwrap_err()
        .to_string()
        .contains("Materialized page labels"));
    let result = reply(&bytes, query, true);
    let labels = result["labels"].as_array().unwrap();
    assert_eq!(labels.len(), 520);
    assert_eq!(labels[0], format!("{prefix}1"));
    assert_eq!(labels[519], format!("{prefix}520"));
}

const TEXT: &[u8] = br#"{"kind":"text","pageNumber":1,"options":{}}"#;

fn text_page(font_count: usize, count: usize) -> Vec<u8> {
    document(1, |doc, page, _| {
        let mut fonts = Dictionary::new();
        for i in 0..font_count {
            fonts.set(format!("F{i}"),doc.add_object(dictionary!{
                "Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica","Encoding"=>"WinAnsiEncoding"
            }));
        }
        let mut content = String::new();
        for i in 0..count {
            writeln!(
                content,
                "BT /F{} 2 Tf {} {} Td (x) Tj ET",
                i % font_count,
                8 * (i % 100),
                4 * (i / 100 % 240)
            )
            .unwrap();
        }
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.into_bytes()));
        let page = doc.get_dictionary_mut(page).unwrap();
        page.set("Resources", dictionary! {"Font"=>fonts});
        page.set("Contents", content_id);
    })
}

// The interpreter emits separate synthetic spaces between marks, but
// never between rows. Check each source glyph and its actual location.
fn check_marks(result: &Value, count: usize) {
    let items = result["content"]["items"].as_array().unwrap();
    assert_eq!(items.len(), count * 2 - count.div_ceil(100));
    let mut marks = 0;
    for item in items {
        if item["str"] == " " {
            continue;
        }
        assert_eq!(item["str"], "x");
        assert_eq!(
            item["transform"][4].as_f64(),
            Some((8 * (marks % 100)) as f64)
        );
        assert_eq!(
            item["transform"][5].as_f64(),
            Some((4 * (marks / 100 % 240)) as f64)
        );
        marks += 1;
    }
    assert_eq!(marks, count);
}

#[test]
fn desktop_reads_all_active_fonts_and_keeps_a_per_page_bound() {
    let bytes = text_page(130, 130);
    assert_eq!(reply(&bytes, TEXT, false)["kind"], "unsupported");
    let result = reply(&bytes, TEXT, true);
    assert_eq!(result["kind"], "text");
    check_marks(&result, 130);
    let too_many = text_page(1025, 1025);
    assert_eq!(reply(&too_many, TEXT, true)["kind"], "unsupported");
}

#[test]
fn desktop_returns_every_text_item_over_one_mib() {
    let bytes = text_page(1, 12000);
    assert_eq!(reply(&bytes, TEXT, false)["kind"], "unsupported");
    let result = reply(&bytes, TEXT, true);
    assert_eq!(result["kind"], "text");
    check_marks(&result, 12000);
    assert!(serde_json::to_vec(&result).unwrap().len() > MAX_OUTPUT_JSON_BYTES);
}

#[test]
fn desktop_reads_a_page_with_more_than_a_hundred_thousand_text_items() {
    let bytes = text_page(1, 60_000);
    assert_eq!(reply(&bytes, TEXT, false)["kind"], "unsupported");
    check_marks(&reply(&bytes, TEXT, true), 60_000);
}

#[test]
fn desktop_reads_the_text_of_a_drawing_over_sixteen_mib() {
    let bytes = document(1, |doc, page, _| {
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
        });
        let mut content = "100.125 200.25 m 300.5 400.75 l S\n".repeat(550_000);
        content.push_str("BT /F 8 Tf 2 4 Td (title) Tj ET");
        assert!(content.len() > 16 << 20);
        let id = doc.add_object(Stream::new(dictionary! {}, content.into_bytes()));
        let page = doc.get_dictionary_mut(page).unwrap();
        page.set(
            "Resources",
            dictionary! { "Font" => dictionary! { "F" => font } },
        );
        page.set("Contents", id);
    });
    assert_eq!(reply(&bytes, TEXT, false)["kind"], "unsupported");
    let result = reply(&bytes, TEXT, true);
    assert_eq!(result["content"]["items"][0]["str"], "title");
}

#[test]
fn desktop_reads_text_from_repeated_forms_on_a_dense_page() {
    let bytes = document(1, |doc, page, _| {
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
        });
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 20.into(), 20.into()],
                "Resources" => dictionary! { "Font" => dictionary! { "F" => font } },
            },
            b"BT /F 8 Tf 2 4 Td (x) Tj ET".to_vec(),
        ));
        let mut content = String::new();
        for i in 0..300 {
            writeln!(
                content,
                "q 1 0 0 1 {} {} cm /Mark Do Q",
                (i % 20) * 40,
                (i / 20) * 40
            )
            .unwrap();
        }
        let id = doc.add_object(Stream::new(dictionary! {}, content.into_bytes()));
        let page = doc.get_dictionary_mut(page).unwrap();
        page.set(
            "Resources",
            dictionary! { "XObject" => dictionary! { "Mark" => form } },
        );
        page.set("Contents", id);
    });
    assert_eq!(reply(&bytes, TEXT, false)["kind"], "unsupported");
    let result = reply(&bytes, TEXT, true);
    assert_eq!(result["kind"], "text");
    assert_eq!(result["content"]["items"].as_array().unwrap().len(), 300);
}

#[test]
fn desktop_reads_a_large_structure_tree() {
    let bytes = document(1, |doc, page, catalog| {
        let root = doc.new_object_id();
        let alt = "a".repeat(MAX_OUTPUT_JSON_BYTES + 100);
        let elem = doc.add_object(dictionary! {
            "Type" => "StructElem", "S" => "P", "P" => root, "Pg" => page,
            "Alt" => Object::string_literal(alt), "K" => 0,
        });
        let parent = doc.add_object(dictionary! {
            "Nums" => vec![0.into(), Object::Array(vec![elem.into()])]
        });
        doc.set_object(
            root,
            dictionary! {
                "Type" => "StructTreeRoot", "K" => vec![elem.into()], "ParentTree" => parent,
            },
        );
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("StructParents", 0);
        catalog.set("StructTreeRoot", root);
    });
    let query = br#"{"kind":"structure","pageNumber":1}"#;
    assert_eq!(reply(&bytes, query, false)["kind"], "unsupported");
    let result = reply(&bytes, query, true);
    assert_eq!(result["kind"], "structure");
    assert!(serde_json::to_vec(&result).unwrap().len() > MAX_OUTPUT_JSON_BYTES);
}

#[test]
fn desktop_text_bounds_the_operands_of_an_ignored_graphics_operation() {
    // A tiny number can occupy hundreds of bytes as a lopdf operand. The
    // interpreter ignores path operands, so its operation count cannot help.
    let page = |content: String| {
        document(1, |doc, page, _| {
            let id = doc.add_object(Stream::new(dictionary! {}, content.into_bytes()));
            doc.get_dictionary_mut(page).unwrap().set("Contents", id);
        })
    };
    for content in [
        format!("{} m", "0 ".repeat(150_000)),
        format!("[{}] 0 d", "0 ".repeat(150_000)),
        format!("<< /Inner [{}] >> scn", "0 ".repeat(150_000)),
    ] {
        assert_eq!(reply(&page(content), TEXT, true)["kind"], "unsupported");
    }
}

#[test]
fn desktop_text_keeps_its_state_through_a_long_page_and_rejects_an_unread_tail() {
    let page = |tail: &str| {
        document(1, |doc, page, _| {
            let font = doc.add_object(dictionary!{
                "Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica","Encoding"=>"WinAnsiEncoding"
            });
            let content = format!(
                "q BT /F 8 Tf 8 10 Td (one) Tj {} (two) Tj ET {} Q {tail}",
                "0 Tc % (q) BI\n".repeat(6000),
                "q Q ".repeat(126_000),
            );
            let id = doc.add_object(Stream::new(dictionary! {}, content.into_bytes()));
            let page = doc.get_dictionary_mut(page).unwrap();
            page.set("Resources", dictionary! {"Font"=>dictionary!{"F"=>font}});
            page.set("Contents", id);
        })
    };
    let result = reply(&page(""), TEXT, true);
    let marks = result["content"]["items"].as_array().unwrap();
    assert_eq!(
        marks
            .iter()
            .filter_map(|v| v["str"].as_str())
            .collect::<String>(),
        "onetwo"
    );
    for tail in ["(unterminated", "123", "[(no)]", "q"] {
        assert_eq!(reply(&page(tail), TEXT, true)["kind"], "unsupported");
    }
}

/// Each `/Pages` node holds one page and the node with all later pages.
fn chained_pages(pages: usize) -> Vec<u8> {
    let mut doc = Document::with_version("1.7");
    let nodes: Vec<_> = (0..pages).map(|_| doc.new_object_id()).collect();
    let mut last_page = None;
    for (index, &node) in nodes.iter().enumerate() {
        let page = doc.add_object(dictionary! {
            "Type"=>"Page","Parent"=>node,
            "MediaBox"=>vec![0.into(),0.into(),(index as i64 + 1).into(),1000.into()],
        });
        last_page = Some(page);
        let mut kids = vec![page.into()];
        kids.extend(nodes.get(index + 1).map(|&next| next.into()));
        let mut dict = dictionary! {
            "Type"=>"Pages","Kids"=>kids,"Count"=>(pages - index) as i64,
        };
        if index > 0 {
            dict.set("Parent", nodes[index - 1]);
        }
        doc.set_object(node, dict);
    }
    let outlines = doc.new_object_id();
    let item = doc.add_object(dictionary! {
        "Title"=>Object::string_literal("End"),"Parent"=>outlines,
        "Dest"=>vec![last_page.unwrap().into(),"Fit".into()],
    });
    doc.set_object(
        outlines,
        dictionary! {"Type"=>"Outlines","First"=>item,"Last"=>item,"Count"=>1},
    );
    let id = doc.add_object(dictionary! {
        "Type"=>"Catalog","Pages"=>nodes[0],"Outlines"=>outlines,
    });
    doc.trailer.set("Root", id);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn the_viewer_reads_a_page_tree_as_deep_as_the_document_is_long() {
    use crate::pdf_source::viewer::slice::read_viewer_page_slice;
    use crate::types::PageTreeResolver;

    // Deep enough to end the call stack of a thread, were the walk recursive.
    for pages in [300_usize, 20_000] {
        let bytes = chained_pages(pages);
        let slice =
            read_viewer_page_slice(&bytes[..], bytes.len() as u64, pages as u32, 1 << 20).unwrap();
        let shown = Document::load_mem(&slice).unwrap();
        let page = shown.get_dictionary(shown.get_pages()[&1]).unwrap();
        let page_box = page.get(b"MediaBox").unwrap().as_array().unwrap();
        assert_eq!(page_box[2].as_float().unwrap(), pages as f32);
        let outline = reply(&bytes, br#"{"kind":"outline"}"#, true);
        assert_eq!(outline["items"][0]["pageIndex"], pages - 1);

        // Edits and signatures still refuse such a tree.
        let document = Document::load_mem(&bytes).unwrap();
        for refused in [
            PageTreeResolver::validated(&document).unwrap_err(),
            PageTreeResolver::with_both_ends(&document).unwrap_err(),
            PageTreeResolver::new(&document)
                .unwrap()
                .for_each_page_id(&document, |_| Ok(()))
                .unwrap_err(),
        ] {
            assert!(refused.to_string().contains("depth limit"), "{refused}");
        }
    }
}

#[test]
fn the_viewer_stops_at_a_loop_in_the_page_tree() {
    use crate::types::PageTreeResolver;

    let mut document = Document::load_mem(&chained_pages(300)).unwrap();
    let resolver = PageTreeResolver::for_viewer(&document).unwrap();
    let (_, chain) = resolver.page_id_with_ancestors(&document, 300).unwrap();
    let chain = chain.unwrap();
    let looped = document.get_dictionary_mut(chain[270]).unwrap();
    looped.set("Kids", vec![chain[0].into()]);
    let resolver = PageTreeResolver::for_viewer(&document).unwrap();
    for refused in [
        resolver.page_id(&document, 300).unwrap_err(),
        resolver
            .for_each_page_id(&document, |_| Ok(()))
            .unwrap_err(),
    ] {
        assert!(refused.to_string().contains("cycle"), "{refused}");
    }
}
