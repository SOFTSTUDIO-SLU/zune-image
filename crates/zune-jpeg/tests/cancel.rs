/*
 * Copyright (c) 2026.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! A decode stops once the check set with `JpegDecoder::set_cancel` answers yes. The decoder
//! asks it in every scan and in every pass over the decoded rows, before a row of MCUs, about once
//! per 65,536 samples of work (at least once per row of MCUs), whatever the image size or coding.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use common::color::{Coding, Frame};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::{CancelHandle, JpegDecoder};

const CODINGS: [Coding; 3] = [
    Coding::Interleaved,
    Coding::ScanPerComponent,
    Coding::Progressive,
];

/// A 3-component frame of `width` x `height`, the first component sampled 2x2.
fn file(width: u16, height: u16, coding: Coding) -> Vec<u8> {
    let mut frame = Frame::new(width, height, &[(1, 2, 2), (2, 1, 1), (3, 1, 1)], 100);
    frame.coding = coding;
    frame.encode()
}

/// Decode `data` with `cancel` as the check, to RGB.
fn decode(
    data: &[u8], strict: bool, cancel: Option<CancelHandle>,
) -> Result<Vec<u8>, DecodeErrors> {
    let options = DecoderOptions::default()
        .set_strict_mode(strict)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    decoder.set_cancel(cancel);
    decoder.decode()
}

/// A check that counts how often it is asked and answers yes from its `cancel_at`-th time
/// on, and that count.
fn counting(cancel_at: usize) -> (CancelHandle, Arc<AtomicUsize>) {
    let asked = Arc::new(AtomicUsize::new(0));
    let counter = asked.clone();
    let handle =
        CancelHandle::new(move || counter.fetch_add(1, Ordering::Relaxed) + 1 >= cancel_at);
    (handle, asked)
}

#[test]
fn a_check_that_answers_yes_stops_the_decode() {
    for coding in CODINGS {
        let data = file(64, 64, coding);
        for strict in [true, false] {
            let result = decode(&data, strict, Some(CancelHandle::new(|| true)));
            assert!(
                matches!(result, Err(DecodeErrors::Cancelled)),
                "{coding:?}, strict {strict}: {:?}",
                result.err()
            );
        }
    }
}

#[test]
fn a_check_that_never_answers_yes_changes_nothing() {
    // 512 x 512 with a 2x2 first component: 32 rows of MCUs, 393,216 samples.
    for coding in CODINGS {
        let data = file(512, 512, coding);
        for strict in [true, false] {
            let (handle, asked) = counting(usize::MAX);
            let with_check = decode(&data, strict, Some(handle)).unwrap();
            assert_eq!(
                with_check,
                decode(&data, strict, None).unwrap(),
                "{coding:?}"
            );
            let asked = asked.load(Ordering::Relaxed);
            assert!(
                asked >= 393_216 / 65_536,
                "{coding:?}, strict {strict}: asked {asked} times"
            );
        }
    }
}

#[test]
fn the_decode_stops_at_the_check_that_answers_yes() {
    // The check answers yes on its 10th time; the decode asks it no more after that, so the
    // work after a yes is at most what is left of one row of MCUs.
    for coding in CODINGS {
        let data = file(512, 512, coding);
        for strict in [true, false] {
            let (handle, asked) = counting(10);
            let result = decode(&data, strict, Some(handle));
            assert!(matches!(result, Err(DecodeErrors::Cancelled)), "{coding:?}");
            assert_eq!(
                asked.load(Ordering::Relaxed),
                10,
                "{coding:?}, strict {strict}"
            );
        }
    }
}

#[test]
fn a_narrow_image_asks_the_check_by_its_samples_not_its_rows() {
    // 16 x 65535 with a 2x2 first component: 4096 rows of MCUs of one MCU each, 1,572,840
    // samples. The check is asked about once per 65,536 samples of work, not once per row of
    // MCUs, so it costs the same per sample as for a wide image.
    let data = file(16, u16::MAX, Coding::Interleaved);
    let options = DecoderOptions::default()
        .set_max_height(usize::from(u16::MAX))
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data), options);
    let (handle, asked) = counting(usize::MAX);
    decoder.set_cancel(Some(handle));
    decoder.decode().unwrap();
    let asked = asked.load(Ordering::Relaxed);
    assert!(asked >= 1_572_840 / 65_536, "asked {asked} times");
    assert!(asked < 4096 / 8, "asked {asked} times");
}
