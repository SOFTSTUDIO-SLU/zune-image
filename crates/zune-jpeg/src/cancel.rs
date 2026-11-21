//! A check that lets the caller stop a decode.

use alloc::sync::Arc;
use core::fmt::{Debug, Formatter};

use crate::errors::DecodeErrors;

/// A shared check that the decoder asks whether to stop, set with
/// [`JpegDecoder::set_cancel`](crate::JpegDecoder::set_cancel)
///
/// The decoder asks it in every scan and in every pass over the decoded rows
/// after the scans (the inverse DCT of a progressive image, upsampling and
/// colour conversion), before a row of MCUs, about once per 65,536 samples of
/// work, and stops with [`DecodeErrors::Cancelled`] once it answers yes.
#[derive(Clone)]
pub struct CancelHandle(Arc<dyn Fn() -> bool + Send + Sync>);

impl CancelHandle {
    /// A handle for `check`, which answers `true` once decoding should stop
    pub fn new(check: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self(Arc::new(check))
    }

    /// Whether decoding should stop
    #[inline]
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        (self.0)()
    }
}

impl Debug for CancelHandle {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CancelHandle").finish_non_exhaustive()
    }
}

/// About this many samples of work lie between two checks
const CHUNK: usize = 1 << 16;

/// How many rows of `samples` samples each make about [`CHUNK`] samples of work: a row loop
/// asks the check before every `every(samples)`-th row, so the check costs the same per sample
/// for wide and narrow images
#[inline]
pub(crate) fn every(samples: usize) -> usize {
    (CHUNK / samples.max(1)).max(1)
}

/// `Err(Cancelled)` once the decoder's check, if any, answers yes; asked before row `row` of a
/// loop when `row` is a multiple of `step` (from [`every`])
#[inline]
pub(crate) fn check(cancel: Option<&CancelHandle>, row: usize, step: usize) -> Result<(), DecodeErrors> {
    if row % step == 0 && cancel.is_some_and(CancelHandle::is_cancelled) {
        return Err(DecodeErrors::Cancelled);
    }
    Ok(())
}
