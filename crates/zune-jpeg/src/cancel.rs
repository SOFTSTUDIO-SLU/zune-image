//! A check that lets the caller stop a decode.

use alloc::sync::Arc;
use core::fmt::{Debug, Formatter};

use crate::errors::DecodeErrors;

/// A shared check that the decoder asks whether to stop, set with
/// [`JpegDecoder::set_cancel`](crate::JpegDecoder::set_cancel)
///
/// The decoder asks it once per row of MCUs in every scan and in every pass
/// over the decoded rows after the scans (the inverse DCT of a progressive
/// image, upsampling and colour conversion), and stops with
/// [`DecodeErrors::Cancelled`] once it answers yes.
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

/// `Err(Cancelled)` once the decoder's check, if any, answers yes
#[inline]
pub(crate) fn check(cancel: Option<&CancelHandle>) -> Result<(), DecodeErrors> {
    if cancel.is_some_and(CancelHandle::is_cancelled) {
        return Err(DecodeErrors::Cancelled);
    }
    Ok(())
}
