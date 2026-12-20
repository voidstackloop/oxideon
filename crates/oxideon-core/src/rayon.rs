//! Stands in for the `rayon` crate when that feature is off (WebAssembly): the few of its methods used without a `cfg`, run
//! in order on the calling thread.

pub(crate) fn current_num_threads() -> usize {
    1
}

pub(crate) mod prelude {
    use std::slice::{Chunks, ChunksMut, Iter, IterMut};

    pub(crate) trait ParSlice<T> {
        fn par_iter(&self) -> Iter<'_, T>;
        fn par_iter_mut(&mut self) -> IterMut<'_, T>;
        fn par_chunks(&self, n: usize) -> Chunks<'_, T>;
        fn par_chunks_mut(&mut self, n: usize) -> ChunksMut<'_, T>;
    }

    impl<T> ParSlice<T> for [T] {
        fn par_iter(&self) -> Iter<'_, T> {
            self.iter()
        }
        fn par_iter_mut(&mut self) -> IterMut<'_, T> {
            self.iter_mut()
        }
        fn par_chunks(&self, n: usize) -> Chunks<'_, T> {
            self.chunks(n)
        }
        fn par_chunks_mut(&mut self, n: usize) -> ChunksMut<'_, T> {
            self.chunks_mut(n)
        }
    }

    pub(crate) trait IntoPar: IntoIterator + Sized {
        fn into_par_iter(self) -> Self::IntoIter {
            self.into_iter()
        }
    }

    impl<I: IntoIterator> IntoPar for I {}

    pub(crate) trait ParIter: Iterator + Sized {
        #[cfg(feature = "fast-gemm")]
        fn with_min_len(self, _: usize) -> Self {
            self
        }
        fn for_each_init<S>(self, init: impl FnOnce() -> S, mut f: impl FnMut(&mut S, Self::Item)) {
            let mut state = init();
            self.for_each(|x| f(&mut state, x));
        }
    }

    impl<I: Iterator> ParIter for I {}
}
