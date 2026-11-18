/*
 * Copyright (c) 2026.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! A grey frame (one component) with sampling factors other than 1×1 at the largest size a
//! frame header can give, 65535 samples wide or high. The decoder treats such a frame as if
//! its factors were 1×1 and counts its blocks again from the width and height; that count
//! must not overflow the 16-bit size (a panic in a debug build, and in a release build a count
//! of 0 that drops every row or column). The image decodes whole, in strict and in lenient
//! mode, coded sequentially or progressively.

mod common;

use common::color::{Coding, Frame};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

const FILL: u8 = 200;

fn decode(data: &[u8], strict: bool) -> Vec<u8> {
    let options = DecoderOptions::default()
        .set_strict_mode(strict)
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX))
        .jpeg_set_out_colorspace(ColorSpace::Luma);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    decoder.decode().unwrap()
}

/// A grey frame of `width` × `height`, sampling factors `h`×`v`, every sample [`FILL`].
fn check(width: u16, height: u16, h: u8, v: u8) {
    for coding in [Coding::Interleaved, Coding::Progressive] {
        let mut frame = Frame::new(width, height, &[(1, h, v)], FILL);
        frame.coding = coding;
        let file = frame.encode();
        for strict in [true, false] {
            let pixels = decode(&file, strict);
            let what = format!("{width}x{height}, {h}x{v}, {coding:?}, strict {strict}");
            assert_eq!(
                pixels.len(),
                usize::from(width) * usize::from(height),
                "{what}"
            );
            assert!(
                pixels.iter().all(|&p| p == FILL),
                "{what}: a sample is not {FILL}"
            );
        }
    }
}

#[test]
fn height_65535_with_factors_4x1() {
    check(32, u16::MAX, 4, 1);
}

#[test]
fn width_65535_with_factors_4x1() {
    check(u16::MAX, 8, 4, 1);
}

#[test]
fn both_65535_rows_and_columns_with_factors_2x2() {
    check(16, u16::MAX, 2, 2);
    check(u16::MAX, 16, 2, 2);
}
