use super::*;

fn compile(inputs: &[scan::Input<'_>], parsers: usize) -> Option<Drawing> {
    read(
        &HashSet::from([Name::new_unescaped(b"Half")]),
        inputs,
        parsers,
        &Stop::default(),
    )
}

/// Several megabytes of short dashed lines between everything else a page can
/// hold, in an order that differs for each seed.
fn page(seed: u32) -> Vec<u8> {
    let mut state = seed;
    let mut random = |below: u32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) % below
    };
    let strokes_in_text = format!("BT ({}) Tj ET ", " S\n1 2 m 3 4 l S\n".repeat(2000));
    let mut text = b"[8 3] 0 d\r1 J\r".to_vec();
    while text.len() < 5 << 20 {
        let part = match random(500) {
            0 => "q 0 0 1 RG 3 w [] 0 d\n5 5 m 9 9 l S\nQ\n",
            1 => "q 2 0 0 2 0 0 cm 1 2 m 3 4 l S\n[8 3] 2 d\n5 6 m 7 8 l S\nQ ",
            2 => "BT /F1 9 Tf (1 2 m 3 4 l S\r\\) S\n(S )) Tj ET\n",
            3 => &strokes_in_text,
            4 => "0 0 m 5 5 l 9 0 l h f\n",
            5 => "/Half gs\n1 2 m 3 4 l\n5 6 l S\n",
            6 => "[1 2 3] 0 d 0 0 m 9 9 l S\n[8 3] 1 d\n",
            7 => "[4 2] 1 d\r0 0 m 90 0 l S\r[8 3] 1 d\r",
            8 => "0.25 w\n",
            9 => "2 J\n0 1 0 RG\n",
            10 => "1 J\n0 0 0 RG\n[8 3] 0 d\n",
            11 => "1 2 m 3 4 l 5 6 m 7 8 l S\n",
            _ => "",
        };
        text.extend_from_slice(part.as_bytes());
        if random(2) == 0 {
            text.extend_from_slice(format!("[8 3] {}.5 d\r", random(11)).as_bytes());
        }
        let (x, y) = (random(90_000), random(90_000));
        let line = format!(
            "{}.{:02} {y} m\r{}.{:02} {y}.5 l\rS\r\n",
            x / 100,
            x % 100,
            x / 100 + random(4),
            random(100),
        );
        text.extend_from_slice(line.as_bytes());
    }
    text
}

#[test]
fn reading_on_several_threads_compiles_the_same_drawing() {
    for seed in 0..4 {
        let text = page(seed);
        let (first, second) = text.split_at(text.len() / 3 + seed as usize);
        let deflated = miniz_oxide::deflate::compress_to_vec_zlib(second, 1);
        // An arbitrary cut can end up inside a number, which damages the page
        // in the same way for both readers.
        for inputs in [
            &[(text.as_slice(), false)][..],
            &[(first, false), (deflated.as_slice(), true)],
        ] {
            let serial = compile(inputs, 0);
            assert!(serial.is_some() || inputs.len() == 2, "seed {seed}");
            assert!(compile(inputs, 3) == serial, "seed {seed}");
            assert!(compile(inputs, 1) == serial, "seed {seed}");
        }
    }
}

/// The parallel reader looks only so far back for the end of a stroke, and
/// takes the one in this string.
#[test]
fn a_long_string_with_a_stroke_inside_does_not_refuse_the_page() {
    let mut text = Vec::new();
    while text.len() < 990 << 10 {
        text.extend_from_slice(b"1 2 m 3 4 l S\n");
    }
    text.extend_from_slice(b"BT (");
    text.resize(1070 << 10, b'x');
    text.extend_from_slice(b" S ");
    text.resize(1100 << 10, b'x');
    text.extend_from_slice(b") Tj ET\n");
    text.extend_from_slice(&b"1 2 m 3 4 l S\n".repeat(100_000));
    let serial = compile(&[(&text, false)], 0);
    assert!(serial.is_some());
    assert!(compile(&[(&text, false)], 3) == serial);
}

#[test]
fn reading_on_several_threads_refuses_the_same_pages() {
    let good = page(9);
    let deflated = miniz_oxide::deflate::compress_to_vec_zlib(&good, 1);
    let with_tail = |tail: &[u8]| [good.as_slice(), tail].concat();
    for damaged in [
        with_tail(b"BT (unclosed Tj ET"),
        with_tail(b"1.0.0 0 m 10 10 l S "),
        with_tail(b"0 0 m 10 10 l"),
        with_tail(b"Q "),
        // The rest of the page is one string that never ends.
        [&good[..], b"( ", &good[..]].concat(),
    ] {
        assert!(compile(&[(&damaged, false)], 0).is_none());
        assert!(compile(&[(&damaged, false)], 3).is_none());
    }
    let cut = &deflated[..deflated.len() / 2];
    assert!(compile(&[(cut, true)], 0).is_none());
    assert!(compile(&[(cut, true)], 3).is_none());
}
