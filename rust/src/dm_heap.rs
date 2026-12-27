//! The engine's own heap, counted: a global allocator over the system's that keeps the bytes
//! the crate holds now and the most it held since `heap_reset`, so that the memory model's
//! measurements (tests/emulator/test_memory.py) see the engine's buffers beside torch's
//! tensors. Two relaxed atomic operations an allocation; numpy's and torch's memory isn't
//! the crate's, so it isn't counted here.

use pyo3::prelude::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(bytes: usize) {
    let now = NOW.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(now, Relaxed);
}

fn shrink(bytes: usize) {
    NOW.fetch_sub(bytes, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grow(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grow(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        shrink(layout.size());
    }

    /// Counted as the old and the new block both held while it moves, then the old freed.
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        grow(size);
        let q = unsafe { System.realloc(p, layout, size) };
        shrink(if q.is_null() { size } else { layout.size() });
        q
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// (the bytes the engine holds now, the most it held since the last `heap_reset`)
#[pyfunction]
pub(crate) fn heap() -> (usize, usize) {
    (NOW.load(Relaxed), PEAK.load(Relaxed))
}

/// Starts a new peak, at what the engine holds now.
#[pyfunction]
pub(crate) fn heap_reset() {
    PEAK.store(NOW.load(Relaxed), Relaxed);
}
