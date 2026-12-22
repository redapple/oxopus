//! Per-frame work buffers without per-frame allocation: a small pool of `f32` buffers per thread.
//!
//! [`Buf::new`] hands out a buffer of the asked length with unspecified contents (whatever its last
//! user left; NaN in builds with debug assertions, so that a read before a write shows up in the
//! tests); dropping it gives it back. The caller writes every element it reads.

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};

/// More buffers than one frame holds at a time; any beyond are freed.
const POOL: usize = 16;

thread_local! {
    static FREE: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
}

/// A pooled buffer; derefs to its `len` elements.
#[derive(Default)]
pub(crate) struct Buf {
    v: Vec<f32>, // at least `len` long; keeps its longest length, so it is zeroed only when it grows
    len: usize,
}

impl Buf {
    /// `len` elements with unspecified contents.
    pub(crate) fn new(len: usize) -> Self {
        let mut v = FREE.with(|f| f.borrow_mut().pop()).unwrap_or_default();
        if v.len() < len {
            v.resize(len, 0.0);
        }
        if cfg!(debug_assertions) {
            v.fill(f32::NAN);
        }
        Buf { v, len }
    }

    /// `ch` buffers of `len` elements (1 or 2; the second is empty for mono).
    pub(crate) fn channels(ch: usize, len: usize) -> [Buf; 2] {
        [Buf::new(len), if ch == 2 { Buf::new(len) } else { Buf::default() }]
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.v.capacity() == 0 {
            return;
        }
        let v = std::mem::take(&mut self.v);
        // `try_with`: the thread's pool may already be gone when it exits
        let _ = FREE.try_with(|f| {
            let mut f = f.borrow_mut();
            if f.len() < POOL {
                f.push(v);
            }
        });
    }
}

impl Deref for Buf {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        &self.v[..self.len]
    }
}

impl DerefMut for Buf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.v[..self.len]
    }
}
