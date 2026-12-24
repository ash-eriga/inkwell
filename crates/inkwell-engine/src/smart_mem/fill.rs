use super::{Key, SmartMemory};
use std::{sync::mpsc, thread};

impl SmartMemory {
    pub(crate) fn has_hit(&self, key: Key) -> bool {
        self.keys.contains_key(&key)
    }

    pub(crate) fn touch_hit_deferred(&mut self, key: Key) -> Option<usize> {
        let slot = self.keys[&key];
        let was_touched = std::mem::replace(&mut self.slots[slot].as_mut().expect("resident slot").1, true);
        (was_touched && !self.direct.is_pinned(slot)).then_some(slot)
    }

    pub(crate) fn touch_hit(&mut self, key: Key) {
        if let Some(slot) = self.touch_hit_deferred(key) {
            self.promote_if_hot(slot);
        }
    }

    pub(crate) fn resident_bytes(&self, key: Key, len: usize) -> &[u8] {
        let slot = self.keys[&key];
        if let Some(bytes) = self.direct.bytes(slot, len) { return bytes; }
        #[cfg(unix)]
        { &self.slab.map[slot * self.slab.stride..slot * self.slab.stride + len] }
        #[cfg(not(unix))]
        {
            let bytes = self.slab.map[slot].as_deref().expect("resident slot");
            assert_eq!(bytes.len(), len);
            bytes
        }
    }
}

struct Job(*const u8, *mut u8, usize);

// SAFETY: jobs are private to CopyPool::copy_wave, which joins each
// dispatched byte copy before the borrowed buffers can be reused.
unsafe impl Send for Job {}

impl Job {
    fn copy(self) {
        // SAFETY: constructed from live, disjoint slices; the sending
        // wave retains their borrows through completion.
        unsafe { std::ptr::copy_nonoverlapping(self.0, self.1, self.2); }
    }
}

#[derive(Debug)]
struct Worker {
    dispatch: Option<mpsc::Sender<Job>>,
    done: mpsc::Receiver<()>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.dispatch.take();
        let _ = self.thread.take().expect("worker handle").join();
    }
}

#[derive(Debug)]
pub(crate) struct CopyPool(Vec<Worker>);

struct Pending<'a> {
    workers: &'a [Worker],
    count: usize,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        for worker in &self.workers[..self.count] {
            let _ = worker.done.recv();
        }
    }
}

impl CopyPool {
    pub(crate) fn new(threads: usize) -> std::io::Result<Self> {
        let mut pool = Self(Vec::new());
        for _ in 1..threads {
            let (dispatch, jobs) = mpsc::channel::<Job>();
            let (completed, done) = mpsc::channel();
            let thread = thread::Builder::new().name("expert-copy".into()).spawn(move || {
                while let Ok(job) = jobs.recv() {
                    job.copy();
                    if completed.send(()).is_err() { break; }
                }
            })?;
            pool.0.push(Worker { dispatch: Some(dispatch), done, thread: Some(thread) });
        }
        Ok(pool)
    }

    /// Copy a single large slice in parallel across all threads in the pool.
    #[cfg(feature = "cuda")]
    pub(crate) fn copy_slice(&mut self, src: &[u8], dst: &mut [u8]) {
        assert_eq!(src.len(), dst.len());
        let threads = self.0.len() + 1;
        if threads <= 1 || src.len() < 128 * 1024 {
            dst.copy_from_slice(src);
            return;
        }
        let chunk = src.len().div_ceil(threads).next_multiple_of(64);
        self.copy_wave(src.chunks(chunk).zip(dst.chunks_mut(chunk)));
    }

    pub(crate) fn copy_wave<'a>(&mut self, pairs: impl IntoIterator<Item = (&'a [u8], &'a mut [u8])>) {
        let mut pairs = pairs.into_iter();
        let Some((first_src, first_dst)) = pairs.next() else { return; };
        let mut pending = Pending { workers: &self.0, count: 0 };
        for (src, dst) in pairs {
            assert_eq!(src.len(), dst.len());
            if let Some(worker) = pending.workers.get(pending.count) {
                let job = Job(src.as_ptr(), dst.as_mut_ptr(), src.len());
                if worker.dispatch.as_ref().expect("live worker").send(job).is_ok() {
                    pending.count += 1;
                    continue;
                }
            }
            dst.copy_from_slice(src);
        }
        first_dst.copy_from_slice(first_src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smart_mem::MemoryTier;

    #[test]
    fn waves_preserve_bytes_across_sizes_and_repeated_reuse() {
        let mut cache = SmartMemory::new("all", 16, 4096).unwrap();
        cache.tier = Some(MemoryTier::RamActive);
        cache.target = 16;
        for id in 0..16_u8 {
            cache.admit((0, u32::from(id)), &[id; 4096]);
        }
        for _ in 0..8 {
            for n in [0, 1, 3, 4, 7, 8, 16] {
                for threads in [1, 2, 4] {
                    let mut pool = CopyPool::new(threads).unwrap();
                    let mut out = vec![[255; 4096]; n];
                    for (wave, chunks) in out.chunks_mut(threads).enumerate() {
                        let ids = (wave * threads)..;
                        pool.copy_wave(ids.zip(chunks).map(|(i, dst)| (
                            cache.resident_bytes((0, u32::try_from(i).unwrap()), dst.len()), dst.as_mut_slice(),
                        )));
                    }
                    for (i, dst) in out.iter().enumerate() {
                        assert_eq!(*dst, [u8::try_from(i).unwrap(); 4096]);
                    }
                }
            }
        }
    }

    #[test]
    fn a_miss_can_evict_a_later_resident_before_its_turn() {
        let build = || {
            let mut cache = SmartMemory::new("all", 5, 4096).unwrap();
            cache.tier = Some(MemoryTier::RamActive);
            cache.target = 5;
            for id in 0..5_u8 {
                cache.admit((0, u32::from(id)), &[id; 4096]);
            }
            cache
        };
        let keys = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 0)];
        let mut serial = build();
        let mut candidate = build();
        let mut reference = vec![[0; 4096]; 6];
        let mut out = vec![[0; 4096]; 6];
        for (key, dst) in keys.into_iter().zip(&mut reference) {
            if !serial.copy_hit(key, dst) {
                dst.fill(99);
                serial.admit(key, dst);
            }
        }
        let prefix = keys.iter().take_while(|&&key| candidate.has_hit(key)).count();
        assert_eq!(prefix, 4);
        for &key in &keys[..prefix] { candidate.touch_hit(key); }
        CopyPool::new(4).unwrap().copy_wave(keys[..prefix].iter().copied().zip(&mut out[..prefix])
            .map(|(key, dst)| (candidate.resident_bytes(key, dst.len()), dst.as_mut_slice())));
        for (key, dst) in keys[prefix..].iter().copied().zip(&mut out[prefix..]) {
            assert!(!candidate.copy_hit(key, dst));
            dst.fill(99);
            candidate.admit(key, dst);
        }
        assert_eq!(reference, out);
        assert_eq!(serial.keys, candidate.keys);
        assert_eq!(serial.slots, candidate.slots);
        assert_eq!(serial.hand, candidate.hand);
    }
}
