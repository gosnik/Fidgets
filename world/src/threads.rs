//! Loops that run on several threads, cheap enough to start hundreds of them
//! per step: the helpers wait for the next loop without going to sleep while
//! a step lasts.

use std::ops::Range;

/// Lets loop bodies write different elements of a slice from several threads.
pub(crate) struct Shared<'a, T> {
    data: *mut T,
    len: usize,
    lifetime: std::marker::PhantomData<&'a mut [T]>,
}

unsafe impl<T: Send> Send for Shared<'_, T> {}
unsafe impl<T: Send> Sync for Shared<'_, T> {}

impl<'a, T> Shared<'a, T> {
    pub fn new(data: &'a mut [T]) -> Self {
        Self { data: data.as_mut_ptr(), len: data.len(), lifetime: std::marker::PhantomData }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// # Safety
    /// No other thread may use this element at the same time, and the caller
    /// may hold only one reference to it.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub unsafe fn at(&self, index: usize) -> &mut T {
        assert!(index < self.len);
        unsafe { &mut *self.data.add(index) }
    }

    /// # Safety
    /// As for [`Self::at`], for all elements of the range.
    #[allow(clippy::mut_from_ref)]
    #[cfg(test)]
    pub unsafe fn range(&self, range: Range<usize>) -> &mut [T] {
        assert!(range.start <= range.end && range.end <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.data.add(range.start), range.len()) }
    }
}

type Work<'a> = &'a (dyn Fn(Range<usize>) + Sync);

#[cfg(all(feature = "threads", not(target_family = "wasm")))]
mod native {
    use super::Work;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
    use std::sync::{Arc, Condvar, Mutex};

    /// A loop is published in the fields, then `ticket` opens it. The high
    /// half of the ticket counts loops, the low half the blocks nobody has
    /// taken yet. The fields only change once every block is done, so whoever
    /// takes a block has read the fields of its loop.
    #[derive(Default)]
    struct State {
        ticket: AtomicU64,
        done: AtomicUsize,
        work: [AtomicUsize; 2],
        count: AtomicUsize,
        grain: AtomicUsize,
        panicked: AtomicBool,
        awake: AtomicBool,
        quit: AtomicBool,
        sleep: Mutex<()>,
        bell: Condvar,
    }

    impl State {
        /// Take part in the open loop until no block is left.
        fn help(&self) {
            let mut ticket = self.ticket.load(Acquire);
            while ticket as u32 > 0 {
                let work = [self.work[0].load(Relaxed), self.work[1].load(Relaxed)];
                let (count, grain) = (self.count.load(Relaxed), self.grain.load(Relaxed));
                match self.ticket.compare_exchange_weak(ticket, ticket - 1, AcqRel, Acquire) {
                    Ok(_) => {
                        // SAFETY: `run` keeps the closure alive until all
                        // blocks are done, and this one isn't.
                        let work: Work = unsafe { std::mem::transmute(work) };
                        let start = (ticket as u32 as usize - 1) * grain;
                        let call = || work(start..(start + grain).min(count));
                        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).is_err() {
                            self.panicked.store(true, Relaxed);
                        }
                        self.done.fetch_add(1, Release);
                        ticket = self.ticket.load(Acquire);
                    }
                    Err(current) => ticket = current,
                }
            }
        }

        fn serve(&self) {
            loop {
                while self.awake.load(Acquire) {
                    self.help();
                    std::hint::spin_loop();
                }
                let mut guard = self.sleep.lock().unwrap();
                while !self.awake.load(Acquire) {
                    if self.quit.load(Acquire) {
                        return;
                    }
                    guard = self.bell.wait(guard).unwrap();
                }
            }
        }
    }

    pub(crate) struct Pool {
        state: Arc<State>,
        helpers: Vec<std::thread::JoinHandle<()>>,
    }

    impl Pool {
        pub fn new(threads: usize) -> Self {
            let state = Arc::new(State::default());
            let helpers = (1..threads.max(1))
                .map_while(|index| {
                    let state = state.clone();
                    std::thread::Builder::new()
                        .name(format!("fidgets {index}"))
                        .spawn(move || state.serve())
                        .ok()
                })
                .collect();
            Self { state, helpers }
        }

        pub fn threads(&self) -> usize {
            self.helpers.len() + 1
        }

        /// Keep the helpers ready for loops, or let them sleep.
        pub fn set_awake(&self, awake: bool) {
            if self.helpers.is_empty() {
                return;
            }
            let guard = self.state.sleep.lock().unwrap();
            self.state.awake.store(awake, Release);
            drop(guard);
            if awake {
                self.state.bell.notify_all();
            }
        }

        pub fn run(&mut self, count: usize, grain: usize, work: Work) {
            let blocks = count.div_ceil(grain);
            if blocks <= 1 || self.helpers.is_empty() || !self.state.awake.load(Relaxed) {
                if count > 0 {
                    work(0..count);
                }
                return;
            }
            let state = &*self.state;
            let words: [usize; 2] = unsafe { std::mem::transmute(work) };
            state.work[0].store(words[0], Relaxed);
            state.work[1].store(words[1], Relaxed);
            state.count.store(count, Relaxed);
            state.grain.store(grain, Relaxed);
            state.done.store(0, Relaxed);
            let turn = (state.ticket.load(Relaxed) >> 32).wrapping_add(1);
            state.ticket.store(turn << 32 | blocks as u64, Release);
            state.help();
            let mut waits = 0u32;
            while state.done.load(Acquire) < blocks {
                waits += 1;
                // A helper lost its core: let it have this one.
                if waits > 10_000 { std::thread::yield_now() } else { std::hint::spin_loop() }
            }
            if state.panicked.swap(false, Relaxed) {
                panic!("a physics thread panicked");
            }
        }
    }

    impl Drop for Pool {
        fn drop(&mut self) {
            self.set_awake(false);
            let guard = self.state.sleep.lock().unwrap();
            self.state.quit.store(true, Release);
            drop(guard);
            self.state.bell.notify_all();
            for helper in self.helpers.drain(..) {
                let _ = helper.join();
            }
        }
    }
}

#[cfg(not(all(feature = "threads", not(target_family = "wasm"))))]
mod native {
    pub(crate) struct Pool;

    impl Pool {
        pub fn new(_: usize) -> Self {
            Self
        }

        pub fn threads(&self) -> usize {
            1
        }

        pub fn set_awake(&self, _: bool) {}

        pub fn run(&mut self, count: usize, _: usize, work: super::Work) {
            if count > 0 {
                work(0..count);
            }
        }
    }
}

pub(crate) use native::Pool;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_element_is_visited_once_in_many_short_loops() {
        let mut pool = Pool::new(4);
        pool.set_awake(true);
        let mut seen = vec![0u32; 1003];
        for turn in 1..3000 {
            let shared = Shared::new(&mut seen);
            pool.run(1003, 1 + turn % 40, &|range| {
                for value in unsafe { shared.range(range) } {
                    *value += 1;
                }
            });
        }
        pool.set_awake(false);
        assert!(seen.iter().all(|&count| count == 2999));
    }

    #[cfg(feature = "threads")]
    #[test]
    #[should_panic(expected = "a physics thread panicked")]
    fn a_panic_reaches_the_caller() {
        let mut pool = Pool::new(4);
        pool.set_awake(true);
        pool.run(100, 1, &|range| assert!(range.start != 50));
    }
}
