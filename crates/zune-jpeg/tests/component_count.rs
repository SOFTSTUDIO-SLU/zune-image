/*
 * Copyright (c) 2026.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! A colour space never needs more components than the frame has. An Adobe APP14 flag of 2
//! (YCCK) read after the frame header of a one- or two-component frame once settled on YCbCr,
//! three components, and the progressive decode then indexed a component past the frame's
//! last one (a panic). Now strict mode fails such a frame, and lenient mode decodes a single
//! component as grey and two as two bands; a sequential frame follows the same rule.

mod common;

use core::num::NonZeroU32;

use common::color::{flat, Coding, Frame};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

/// An Adobe APP14 segment with colour transform flag `transform`.
fn app14(transform: u8) -> Vec<u8> {
    let mut segment = vec![0xFF, 0xEE, 0, 14];
    segment.extend(b"Adobe");
    // version 100, flags0, flags1, then the transform flag
    segment.extend([0, 100, 0, 0, 0, 0, transform]);
    segment
}

/// A 16×16 frame of `components` components without subsampling, coded as `coding`, whose
/// component `c` is flat with `60 + 50 * c`; Adobe segments with the flags `before` come right
/// after SOI and those with `after` right after the frame header, and `lead` bytes of junk come
/// before SOI.
fn file(components: usize, coding: Coding, before: &[u8], after: &[u8], lead: usize) -> Vec<u8> {
    let layout: Vec<(u8, u8, u8)> = (1..=components as u8).map(|id| (id, 1, 1)).collect();
    let mut frame = Frame::new(16, 16, &layout, 0);
    for (c, component) in frame.components.iter_mut().enumerate() {
        for b in &mut component.blocks {
            *b = flat(60 + 50 * c as u8);
        }
    }
    frame.coding = coding;
    let data = frame.encode();
    let length = |at: usize| 2 + usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
    let mut at = 2;
    while !matches!(data[at + 1], 0xC0 | 0xC2) {
        at += length(at);
    }
    let sof_end = at + length(at);
    let mut out = vec![0x55; lead];
    out.extend(&data[..2]);
    for &t in before {
        out.extend(app14(t));
    }
    out.extend(&data[2..sof_end]);
    for &t in after {
        out.extend(app14(t));
    }
    out.extend(&data[sof_end..]);
    out
}

#[test]
fn a_ycck_flag_after_the_frame_header_of_one_or_two_components_does_not_panic() {
    // The flags of the Adobe segments before and after the frame header; the last one read is
    // YCCK and comes after the header, so the header's grey for one component does not hold.
    let flags: [(&[u8], &[u8]); 4] = [(&[], &[2]), (&[0], &[2]), (&[1], &[2]), (&[], &[0, 2])];
    let outputs = [
        ColorSpace::Luma,
        ColorSpace::RGB,
        ColorSpace::RGBA,
        ColorSpace::YCbCr,
        ColorSpace::CMYK
    ];
    for coding in [Coding::Progressive, Coding::Interleaved] {
        for components in [1, 2] {
            for (before, after) in flags {
                for (strict, lead) in [(true, 0), (false, 0), (false, 3)] {
                    let data = file(components, coding, before, after, lead);
                    for out in outputs {
                        let what = format!(
                            "{coding:?}, {components} components, flags {before:?} {after:?}, \
                             strict {strict}, {lead} bytes before SOI, {out:?}"
                        );
                        let options = DecoderOptions::default()
                            .set_strict_mode(strict)
                            .jpeg_set_out_colorspace(out);
                        let mut decoder =
                            JpegDecoder::new_with_options(ZCursor::new(&data[..]), options);
                        decoder.set_skip_before_soi(lead > 0);
                        if strict {
                            let err = decoder.decode_headers().unwrap_err();
                            let expected =
                                format!("Expected 4 number of components but found {components}");
                            assert!(format!("{err:?}").contains(&expected), "{what}: {err:?}");
                            assert!(decoder.decode().is_err(), "{what}");
                            continue;
                        }
                        decoder.decode_headers().unwrap_or_else(|e| panic!("{what}: {e:?}"));
                        let result = decoder.decode();
                        if components == 2 {
                            let bands = ColorSpace::MultiBand(NonZeroU32::new(2).unwrap());
                            assert_eq!(decoder.input_colorspace(), Some(bands), "{what}");
                            assert!(result.is_ok(), "{what}: {result:?}");
                            continue;
                        }
                        assert_eq!(decoder.input_colorspace(), Some(ColorSpace::Luma), "{what}");
                        match out {
                            ColorSpace::Luma | ColorSpace::RGB | ColorSpace::RGBA => {
                                let samples =
                                    result.unwrap_or_else(|e| panic!("{what}: {e:?}"));
                                assert_eq!(samples.len(), 16 * 16 * out.num_components(), "{what}");
                                for px in samples.chunks_exact(out.num_components()) {
                                    assert!(px[..px.len().min(3)].iter().all(|&s| s == 60), "{what}");
                                }
                            }
                            // Grey has no conversion to these: an error, as for any grey frame.
                            _ => assert!(result.is_err(), "{what}")
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_ycck_flag_on_three_components_is_still_taken_as_ycbcr() {
    // The case the YCCK fallback is for: three components behind a YCCK flag decode as YCbCr,
    // in strict mode too.
    for coding in [Coding::Progressive, Coding::Interleaved] {
        for (before, after) in [(&[2u8][..], &[][..]), (&[][..], &[2u8][..])] {
            for strict in [false, true] {
                let data = file(3, coding, before, after, 0);
                let options =
                    DecoderOptions::default().set_strict_mode(strict).jpeg_set_out_colorspace(ColorSpace::YCbCr);
                let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data[..]), options);
                let samples = decoder.decode().unwrap();
                assert_eq!(decoder.input_colorspace(), Some(ColorSpace::YCbCr));
                for px in samples.chunks_exact(3) {
                    assert_eq!(px, [60, 110, 160]);
                }
            }
        }
    }
}
