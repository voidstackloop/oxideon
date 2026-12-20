//! Short data-parallel loops on warm threads.
//!
//! A tensor op on a few hundred thousand elements takes 10-60 us of work, about what it costs to wake rayon's sleeping
//! workers: they nod off a few microseconds after their last job, the gap between two ops of a Python program, and a
//! parallel iterator then wakes them one split at a time while the caller blocks on an OS event (measured here: a 256K
//! element multiply took 27-40 us through `par_chunks` against 44 us on one thread; the reference library's spinning
//! OpenMP threads do it in about 11 us).
//!
//! After a parallel op the rayon workers therefore keep polling for a short window ([`window`], `OXIDEON_KEEP_WARM_US`,
//! default 1000 us, 0 turns all of this off). They poll a shared slot in which [`for_each`] / [`for_chunks_mut`] publish
//! their loops, and now and then rayon's own queues ([`rayon::yield_now`], so other rayon work runs on them as usual) and
//! the OS (so a thread waiting for the core, a preempted worker or another program, gets it). The caller works through the
//! loop itself, the warm workers claim the rest, and the caller spins until all of it is done instead of sleeping on an
//! event (the 256K multiply: about 12 us). With no worker warm, the loop runs through rayon as before. After every loop,
//! the workers that have left (their window passed without work) are warmed up again for the next one.
//!
//! Only some of the workers are kept warm ([`warm_workers`], `OXIDEON_KEEP_WARM_THREADS`): the caller is a spinning thread
//! too, and with one per logical CPU polling, it never had a core of its own.
//!
//! Each thread claims from a home range of the indices first (the same indices in every loop of that length, so the data
//! its cache holds from the last op), in batches of about an eighth of a range: a 4M-element loop costs a few dozen
//! atomic operations, and the counters sit on cache lines of their own. (Claiming every 8K-element chunk singly, with
//! workers polling rayon's queues between polls of the slot, made such a loop 1.7x slower than rayon's on a loaded
//! machine.)
//!
//! Every index runs exactly once whichever thread claims it, so results do not depend on the thread count or timing.

#![cfg_attr(not(feature = "rayon"), allow(dead_code, unused_imports))]

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst}};
use std::time::{Duration, Instant};

/// Keep-warm jobs started and not yet finished (pending or polling).
static WARM: AtomicUsize = AtomicUsize::new(0);

/// Bumped by [`cool_down`]; a keep-warm loop stops once it differs from the value it started with.
static GEN: AtomicUsize = AtomicUsize::new(0);

/// Sends the warm workers back to sleep now instead of at the end of their window, for code about to run threads of its
/// own: a recurrent layer's spinning step team shared the cores with 16 polling workers for the first millisecond of every
/// layer (2-layer LSTM step 10.2 -> 12.4 ms).
pub fn cool_down() {
    GEN.fetch_add(1, Relaxed);
}

thread_local! {
    /// Set on a worker running a keep-warm loop and on a thread dispatching a loop: nested loops take the plain path.
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

/// How long a worker keeps polling after its last piece of work; `None` when keeping warm is off.
pub fn window() -> Option<Duration> {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let us = *US.get_or_init(|| std::env::var("OXIDEON_KEEP_WARM_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000));
    (us > 0).then(|| Duration::from_micros(us))
}

/// Workers kept warm (`OXIDEON_KEEP_WARM_THREADS`, default three quarters of the logical CPUs, at most the pool's size).
/// With every worker of a pool as big as the logical CPU count polling, the caller made one runnable thread too many: its
/// own work between two ops always shared a core with a spinner, and a worker descheduled while holding a batch held up
/// the loop (transformer encoder step 13.5 -> 20-23 ms on 16 logical CPUs). With 5, 9, 12 or 15 of the 16 polling it was
/// faster than with none (17.4-18.4 ms -> 14.3-17.3); 12 and 15 were best, and 12 leaves cores to other programs.
#[cfg(feature = "rayon")]
fn warm_workers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *N.get_or_init(|| {
        let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
        std::env::var("OXIDEON_KEEP_WARM_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(avail * 3 / 4)
    });
    n.clamp(1, rayon::current_num_threads())
}

/// Whether this thread runs inside a parallel loop: on a rayon worker, or as the caller of a loop on warm threads (where
/// `rayon::current_thread_index` says no). Code that keeps nested work serial asks this.
pub fn in_parallel() -> bool {
    #[cfg(feature = "rayon")]
    if rayon::current_thread_index().is_some() {
        return true;
    }
    BUSY.with(Cell::get)
}

/// Whether the pool's workers are warm (polling for loops), so a loop started here now would not wait for a wake-up; false
/// inside a parallel loop, where a nested one would only queue.
pub fn warm() -> bool {
    WARM.load(Relaxed) != 0 && !in_parallel()
}

/// A value on cache lines of its own (two: the adjacent-line prefetcher pairs them).
#[repr(align(128))]
struct Own<T>(T);

/// Most home ranges a loop is split into (one per worker plus one for the caller; a bigger pool shares them).
const MAX_HOMES: usize = 64;

/// [`run_chunks`] on the thread that published the loop, whose home range is the last.
const CALLER: usize = usize::MAX;

/// The published loop: `call(data, i)` for every `i < n`, claimed `grain` indices at a time. The indices are split into
/// `homes` contiguous ranges and each thread claims from its own range first, so consecutive loops of the same length hand
/// a thread the same indices, and with them the data its cache still holds from the last loop (the reference library's
/// static OpenMP schedule gets this for free; claiming from one shared counter made a chain of 1M-element multiplies 1.5x
/// slower than there). A thread out of work then claims from the others' ranges, so a slow or busy thread holds no one up.
struct Slot {
    /// Bumped for every loop; the polling workers read it constantly, so nothing that changes during a loop shares its line.
    epoch: Own<AtomicUsize>,
    open: AtomicBool,
    data: AtomicUsize,
    call: AtomicUsize,
    n: AtomicUsize,
    grain: AtomicUsize,
    homes: AtomicUsize,
    /// Next unclaimed index of each home range.
    next: [Own<AtomicUsize>; MAX_HOMES],
    done: Own<AtomicUsize>,
    /// Threads that may be reading the slot (incremented before `open` is checked, so the caller can wait them out).
    active: Own<AtomicUsize>,
}

static SLOT: Slot = Slot {
    epoch: Own(AtomicUsize::new(0)),
    open: AtomicBool::new(false),
    data: AtomicUsize::new(0),
    call: AtomicUsize::new(0),
    n: AtomicUsize::new(0),
    grain: AtomicUsize::new(1),
    homes: AtomicUsize::new(2),
    next: [const { Own(AtomicUsize::new(0)) }; MAX_HOMES],
    done: Own(AtomicUsize::new(0)),
    active: Own(AtomicUsize::new(0)),
};

/// One loop at a time owns the slot; a second thread meanwhile takes the plain path.
static DISPATCH: Mutex<()> = Mutex::new(());

/// The first panic of the current loop, re-raised on the caller as rayon would.
static PANIC: Mutex<Option<Box<dyn std::any::Any + Send>>> = Mutex::new(None);

fn trampoline<F: Fn(usize) + Sync>(data: usize, i: usize) {
    // SAFETY: `data` is the `&F` published by `try_run`, which does not return (so the closure lives) until every thread
    // that read the slot has left it
    unsafe { (*(data as *const F))(i) }
}

/// Claims and runs batches of the open loop until none are left (by a worker only while it is counted in `active`): from
/// the home range of worker `me` (or of the [`CALLER`]) first, then from the others.
fn run_chunks(me: usize) {
    let data = SLOT.data.load(Acquire);
    // SAFETY: `call` holds a `trampoline::<F>` stored by `try_run` for the closure behind `data`
    let call = unsafe { std::mem::transmute::<usize, fn(usize, usize)>(SLOT.call.load(Acquire)) };
    let (n, grain, homes) = (SLOT.n.load(Acquire), SLOT.grain.load(Acquire), SLOT.homes.load(Acquire));
    let me = if me == CALLER { homes - 1 } else { me % (homes - 1) };
    for k in 0..homes {
        let h = (me + k) % homes;
        let end = (h + 1) * n / homes;
        // a plain read first: a late thread looks over every range, and a failed claim would still take the line
        while SLOT.next[h].0.load(Relaxed) < end {
            let lo = SLOT.next[h].0.fetch_add(grain, AcqRel);
            if lo >= end {
                break;
            }
            let hi = (lo + grain).min(end);
            if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (lo..hi).for_each(|i| call(data, i)))) {
                PANIC.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(p);
            }
            SLOT.done.0.fetch_add(hi - lo, Release);
        }
    }
}

/// Spin, then let the OS run something else (a preempted worker holding a batch, say).
fn backoff(spins: &mut u32) {
    *spins += 1;
    if *spins < 2048 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

#[cfg(feature = "rayon")]
fn keep_warm(window: Duration) {
    if !BUSY.with(|b| b.replace(true)) {
        let generation = GEN.load(Relaxed);
        let mut seen = usize::MAX;
        let mut last = Instant::now();
        let mut idle = 0u32;
        loop {
            let e = SLOT.epoch.0.load(Acquire);
            if e != seen {
                seen = e;
                SLOT.active.0.fetch_add(1, SeqCst);
                if SLOT.open.load(SeqCst) {
                    run_chunks(rayon::current_thread_index().unwrap_or(0));
                }
                SLOT.active.0.fetch_sub(1, SeqCst);
                last = Instant::now();
                idle = 0;
                continue;
            }
            idle = idle.wrapping_add(1);
            // rayon's queues (a look tries to steal from every worker's deque) and `cool_down` every 32 polls, the clock and the
            // OS every 1024
            if idle % 32 == 0 {
                if GEN.load(Relaxed) != generation {
                    break;
                }
                if matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
                    last = Instant::now();
                    idle = 0;
                    continue;
                }
            }
            if idle % 1024 == 0 {
                if last.elapsed() > window {
                    break;
                }
                std::thread::yield_now();
            }
            std::hint::spin_loop();
        }
        BUSY.with(|b| b.set(false));
    }
    WARM.fetch_sub(1, SeqCst);
}

/// Keeps the first [`warm_workers`] workers of the global pool polling for [`window`] (asynchronously; a no-op while they
/// all are, on a rayon worker, or when keeping warm is off). The others go back to sleep.
///
/// Called after every loop, also one that ran on warm workers: a worker leaves when its window passes without a piece of
/// work, which happens during a loop too (one with fewer pieces than workers, or with pieces longer than the window), and
/// the ones that left are brought back here. (Topping up only once every worker had left let a pool shrink to the few
/// that stayed busy: 48 pieces of 1.8 ms ran on 4 of 12 workers plus the caller, 3x the time of plain rayon.) A worker
/// that is still polling runs the extra job as a no-op.
#[cfg(feature = "rayon")]
pub fn warm_up() {
    let Some(w) = window() else { return };
    if WARM.load(Relaxed) >= warm_workers() || rayon::current_thread_index().is_some() || BUSY.with(Cell::get) {
        return;
    }
    let k = warm_workers();
    WARM.fetch_add(k, SeqCst);
    rayon::spawn_broadcast(move |ctx| {
        if ctx.index() < k {
            keep_warm(w);
        }
    });
}

/// Runs `f(i)` for `i < n` on this thread and the warm workers; `false` (nothing run) when no worker is warm, this thread is
/// a rayon worker or already inside a loop, or another thread owns the slot.
#[cfg(feature = "rayon")]
fn try_run<F: Fn(usize) + Sync>(n: usize, f: &F) -> bool {
    if WARM.load(Relaxed) == 0 || rayon::current_thread_index().is_some() || BUSY.with(Cell::get) {
        return false;
    }
    let Ok(slot) = DISPATCH.try_lock() else { return false };
    BUSY.with(|b| b.set(true));
    let homes = (warm_workers() + 1).min(MAX_HOMES);
    // about eight claims per range: few atomic operations on big loops, and a late claim still holds little work
    let grain = (n / (8 * homes)).max(1);
    SLOT.data.store(f as *const F as usize, Relaxed);
    SLOT.call.store(trampoline::<F> as fn(usize, usize) as usize, Relaxed);
    SLOT.n.store(n, Relaxed);
    SLOT.grain.store(grain, Relaxed);
    SLOT.homes.store(homes, Relaxed);
    for (h, next) in SLOT.next[..homes].iter().enumerate() {
        next.0.store(h * n / homes, Relaxed);
    }
    SLOT.done.0.store(0, Relaxed);
    SLOT.open.store(true, SeqCst);
    SLOT.epoch.0.fetch_add(1, SeqCst);
    run_chunks(CALLER);
    let mut spins = 0;
    while SLOT.done.0.load(Acquire) < n {
        backoff(&mut spins);
    }
    SLOT.open.store(false, SeqCst);
    // a worker that saw `open` registered in `active` first, so once this reads 0 none can still reach `f`
    while SLOT.active.0.load(SeqCst) != 0 {
        backoff(&mut spins);
    }
    BUSY.with(|b| b.set(false));
    let panic = PANIC.lock().unwrap_or_else(|e| e.into_inner()).take();
    // released first: a panic while holding it would poison it and keep every later loop off the warm threads
    drop(slot);
    if let Some(p) = panic {
        std::panic::resume_unwind(p);
    }
    true
}

/// `f(i)` for every `i < n`, in parallel: on warm workers when there are any, otherwise through rayon (which then keeps its
/// workers warm).
#[cfg(feature = "rayon")]
pub fn for_each(n: usize, f: impl Fn(usize) + Sync + Send) {
    use rayon::prelude::*;
    if n == 1 {
        // nothing to share, and rayon would still hand it to a worker and wait for it
        return f(0);
    }
    if n == 0 {
        return;
    }
    if !try_run(n, &f) {
        (0..n).into_par_iter().for_each(f);
    }
    warm_up();
}

/// [`for_each`] without a thread pool: the indices in order on this thread.
#[cfg(not(feature = "rayon"))]
pub fn for_each(n: usize, f: impl Fn(usize) + Sync + Send) {
    (0..n).for_each(f);
}

/// `f(i, chunk)` over the `chunk`-sized pieces of `dst` (the last may be shorter), `i` counting from 0, in parallel as in
/// [`for_each`].
pub fn for_chunks_mut<T: Send>(dst: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    let chunk = chunk.max(1);
    let (len, n) = (dst.len(), dst.len().div_ceil(chunk));
    struct Ptr<T>(*mut T);
    // SAFETY: each index hands out its own disjoint piece of `dst` (see below), and `T: Send`
    unsafe impl<T: Send> Sync for Ptr<T> {}
    impl<T> Ptr<T> {
        fn at(&self, i: usize) -> *mut T {
            self.0.wrapping_add(i)
        }
    }
    let p = Ptr(dst.as_mut_ptr());
    for_each(n, |i| {
        let lo = i * chunk;
        // SAFETY: `i < n` runs once, and `[lo, min(lo + chunk, len))` lies inside `dst` and overlaps no other index's piece
        f(i, unsafe { std::slice::from_raw_parts_mut(p.at(lo), chunk.min(len - lo)) });
    });
}

/// `f(i, &mut items[i])` for every item, in parallel as in [`for_each`] (items are typically the disjoint pieces of several
/// buffers that one task works on).
pub fn for_each_mut<T: Send>(items: &mut [T], f: impl Fn(usize, &mut T) + Sync + Send) {
    for_chunks_mut(items, 1, |i, item| f(i, &mut item[0]));
}
