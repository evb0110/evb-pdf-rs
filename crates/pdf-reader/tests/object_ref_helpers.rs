//! Compile-time and behavioral verification of both the additive neutral PDF
//! object-ref helper names and their source-compatible legacy aliases.

mod old_name_client {
    use evb_pdf_reader::types::{
        format_pdfjs_annotation_ref, normalize_pdfjs_annotation_id,
        parse_pdfjs_annotation_object_id,
    };

    #[test]
    fn old_name_client_compiles_and_preserves_boundary_rules() {
        assert_eq!(format_pdfjs_annotation_ref((10, 0)), "10R");
        assert_eq!(format_pdfjs_annotation_ref((10, 2)), "10R2");
        assert_eq!(
            format_pdfjs_annotation_ref((u32::MAX, u16::MAX)),
            "4294967295R65535"
        );
        // A formatter taking an ObjectId is not a validator.
        assert_eq!(format_pdfjs_annotation_ref((0, 0)), "0R");
        assert_eq!(format_pdfjs_annotation_ref((0, 2)), "0R2");

        for (input, expected_id, expected_norm) in [
            ("10R", (10, 0), "10R"),
            ("10R0", (10, 0), "10R"),
            ("10R2", (10, 2), "10R2"),
            ("10 0 R", (10, 0), "10R"),
            ("10 2 R", (10, 2), "10R2"),
            ("0010R", (10, 0), "10R"),
            ("0010R00", (10, 0), "10R"),
            ("0010R02", (10, 2), "10R2"),
            ("0010 0002 R", (10, 2), "10R2"),
            ("  10R  ", (10, 0), "10R"),
            ("\t10\t2\nR\r\n", (10, 2), "10R2"),
            ("4294967295R65535", (u32::MAX, u16::MAX), "4294967295R65535"),
            (
                "4294967295 65535 R",
                (u32::MAX, u16::MAX),
                "4294967295R65535",
            ),
        ] {
            assert_eq!(
                parse_pdfjs_annotation_object_id(input),
                Some(expected_id),
                "parse({input:?})"
            );
            assert_eq!(
                normalize_pdfjs_annotation_id(input).as_deref(),
                Some(expected_norm),
                "normalize({input:?})"
            );
        }

        for rejected in [
            "",
            "   ",
            "0R",
            "0R0",
            "0R2",
            "0 0 R",
            "0 2 R",
            "4294967296R",
            "4294967296 0 R",
            "10R65536",
            "10 65536 R",
            "10r",
            "10r2",
            "10 2 r",
            "10\u{00a0}2 R",
            "10R2 extra",
            "10 2 R extra",
            "R",
            "R0",
            "10",
            "-10R",
            "+10R",
            "10R+2",
            "10R-2",
            "inline_1_0",
            "pdfjs_internal_id_10R",
            "opaque-key",
        ] {
            assert_eq!(
                parse_pdfjs_annotation_object_id(rejected),
                None,
                "expected None for parse({rejected:?})"
            );
            assert_eq!(
                normalize_pdfjs_annotation_id(rejected),
                None,
                "expected None for normalize({rejected:?})"
            );
        }
    }
}

mod new_name_client {
    use evb_pdf_reader::types::{
        format_pdf_object_ref, normalize_pdf_object_ref, parse_pdf_object_ref,
    };

    #[test]
    fn new_name_client_compiles_and_preserves_boundary_rules() {
        assert_eq!(format_pdf_object_ref((10, 0)), "10R");
        assert_eq!(format_pdf_object_ref((10, 2)), "10R2");
        assert_eq!(
            format_pdf_object_ref((u32::MAX, u16::MAX)),
            "4294967295R65535"
        );
        // A formatter taking an ObjectId is not a validator.
        assert_eq!(format_pdf_object_ref((0, 0)), "0R");
        assert_eq!(format_pdf_object_ref((0, 2)), "0R2");

        for (input, expected_id, expected_norm) in [
            ("10R", (10, 0), "10R"),
            ("10R0", (10, 0), "10R"),
            ("10R2", (10, 2), "10R2"),
            ("10 0 R", (10, 0), "10R"),
            ("10 2 R", (10, 2), "10R2"),
            ("0010R", (10, 0), "10R"),
            ("0010R00", (10, 0), "10R"),
            ("0010R02", (10, 2), "10R2"),
            ("0010 0002 R", (10, 2), "10R2"),
            ("  10R  ", (10, 0), "10R"),
            ("\t10\t2\nR\r\n", (10, 2), "10R2"),
            ("4294967295R65535", (u32::MAX, u16::MAX), "4294967295R65535"),
            (
                "4294967295 65535 R",
                (u32::MAX, u16::MAX),
                "4294967295R65535",
            ),
        ] {
            assert_eq!(
                parse_pdf_object_ref(input),
                Some(expected_id),
                "parse({input:?})"
            );
            assert_eq!(
                normalize_pdf_object_ref(input).as_deref(),
                Some(expected_norm),
                "normalize({input:?})"
            );
        }

        for rejected in [
            "",
            "   ",
            "0R",
            "0R0",
            "0R2",
            "0 0 R",
            "0 2 R",
            "4294967296R",
            "4294967296 0 R",
            "10R65536",
            "10 65536 R",
            "10r",
            "10r2",
            "10 2 r",
            "10\u{00a0}2 R",
            "10R2 extra",
            "10 2 R extra",
            "R",
            "R0",
            "10",
            "-10R",
            "+10R",
            "10R+2",
            "10R-2",
            "inline_1_0",
            "pdfjs_internal_id_10R",
            "opaque-key",
        ] {
            assert_eq!(
                parse_pdf_object_ref(rejected),
                None,
                "expected None for parse({rejected:?})"
            );
            assert_eq!(
                normalize_pdf_object_ref(rejected),
                None,
                "expected None for normalize({rejected:?})"
            );
        }
    }
}

#[test]
fn old_and_new_helper_names_are_behaviorally_identical() {
    use evb_pdf_reader::types::{
        format_pdf_object_ref, format_pdfjs_annotation_ref, normalize_pdf_object_ref,
        normalize_pdfjs_annotation_id, parse_pdf_object_ref, parse_pdfjs_annotation_object_id,
    };

    for id in [
        (0, 0),
        (0, 2),
        (1, 0),
        (10, 0),
        (10, 2),
        (u32::MAX, u16::MAX),
    ] {
        assert_eq!(format_pdf_object_ref(id), format_pdfjs_annotation_ref(id));
    }
    for sample in [
        "10R",
        "10R0",
        "10R2",
        "10 2 R",
        "0010R02",
        "  10 2 R ",
        "4294967295R65535",
        "4294967296R",
        "10R65536",
        "0R",
        "10r",
        "inline_1_0",
        "opaque-key",
    ] {
        assert_eq!(
            parse_pdf_object_ref(sample),
            parse_pdfjs_annotation_object_id(sample)
        );
        assert_eq!(
            normalize_pdf_object_ref(sample),
            normalize_pdfjs_annotation_id(sample)
        );
    }
}
