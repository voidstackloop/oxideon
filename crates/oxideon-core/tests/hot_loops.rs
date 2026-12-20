//! `hot::for_chunks_mut`: every piece runs exactly once whichever thread takes it (warm workers, rayon, or the caller), from
//! several dispatching threads at once and from inside a piece, and a panicking piece reaches the caller. `in_parallel` holds
//! inside every index of a shared loop, the caller's own included (GEMM keeps nested products serial on it).
use oxideon_core::hot::{for_chunks_mut, for_each, in_parallel};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[test]
fn every_chunk_runs_once_from_many_threads_and_nested_calls() {
    let mut handles = Vec::new();
    for t in 0..4u32 {
        handles.push(std::thread::spawn(move || {
            for round in 0..300usize {
                let len = 1 + (round * 7919 + t as usize * 31) % 100_000;
                let mut v = vec![0u32; len];
                for_chunks_mut(&mut v, 4096, |i, c| {
                    for (k, x) in c.iter_mut().enumerate() {
                        *x += (i * 4096 + k) as u32 + 1;
                    }
                    if i == 0 && round % 50 == 0 {
                        // a loop inside a loop takes the plain path and still covers everything
                        let mut w = vec![0u8; 20_000];
                        for_chunks_mut(&mut w, 1000, |_, d| d.iter_mut().for_each(|x| *x += 1));
                        assert!(w.iter().all(|&x| x == 1));
                    }
                });
                assert!(v.iter().enumerate().all(|(k, &x)| x == k as u32 + 1), "len {len}");
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn a_panicking_chunk_reaches_the_caller() {
    let mut v = vec![0u8; 1 << 16];
    for _ in 0..3 {
        for_chunks_mut(&mut v, 4096, |_, _| {}); // warm the workers
    }
    for _ in 0..3 {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for_chunks_mut(&mut v, 4096, |i, _| assert!(i != 5, "chunk five"));
        }));
        // the piece's own message, as rayon would pass it on
        let p = r.expect_err("the panic should reach the caller");
        let msg = p.downcast_ref::<&str>().copied().or_else(|| p.downcast_ref::<String>().map(String::as_str));
        assert_eq!(msg, Some("chunk five"));
    }
    // the slot is usable afterwards
    for_chunks_mut(&mut v, 4096, |_, c| c.iter_mut().for_each(|x| *x = 7));
    assert!(v.iter().all(|&x| x == 7));
    // and loops still reach the warm workers (a lock poisoned by the panic would send them all through rayon, where the
    // calling thread never runs a piece itself)
    if oxideon_core::hot::window().is_some() {
        let me = std::thread::current().id();
        let on_caller = AtomicUsize::new(0);
        for _ in 0..500 {
            for_chunks_mut(&mut v, 4096, |_, _| {
                if std::thread::current().id() == me {
                    on_caller.fetch_add(1, Relaxed);
                }
            });
        }
        assert!(on_caller.load(Relaxed) > 0);
    }
}

#[test]
fn for_each_runs_every_index_once_and_reports_in_parallel() {
    for round in 0..400usize {
        let n = 1 + round % 300;
        let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        let inside = AtomicUsize::new(0);
        for_each(n, |i| {
            hits[i].fetch_add(1, Relaxed);
            if in_parallel() {
                inside.fetch_add(1, Relaxed);
            }
        });
        assert!(hits.iter().all(|h| h.load(Relaxed) == 1), "round {round}");
        // a single index runs inline on this thread, which is then not inside a parallel loop
        assert_eq!(inside.load(Relaxed), if n == 1 { 0 } else { n }, "round {round}");
    }
    assert!(!in_parallel());
}
