//! The device-independent half of the startup expert preload: when to give the
//! checkpoint's page cache back, and parallel reads consumed in index order.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::thread;

use inkwell_core::{Error, Result};

/// Threads reading images ahead of the consumer.
const READERS: usize = 4;
/// Finished images each reader may queue before it blocks.
const QUEUED_PER_READER: usize = 2;
/// The most images read past the one the consumer stopped at: every reader's
/// queue, plus the image it is holding.
pub(crate) const READ_AHEAD: usize = READERS * (QUEUED_PER_READER + 1);

/// RAM that must stay spare, beyond the reserve and the experts still to be
/// copied, for the page cache to be worth keeping.
const CACHE_HEADROOM: usize = 2 << 30;

/// Whether copied checkpoint pages must leave the page cache.
///
/// Keeping them makes the next start read from RAM, but is only safe while
/// `available` covers `reserve`, the `remaining` expert bytes and 2 GiB more.
pub(crate) fn should_drop_page_cache(available: usize, reserve: usize, remaining: usize) -> bool {
    available
        .checked_sub(reserve)
        .and_then(|free| free.checked_sub(remaining))
        .is_none_or(|spare| spare < CACHE_HEADROOM)
}

/// Tracks which loaded images still have their source pages cached.
///
/// Dropping is sticky: once RAM was short, the rest of the load drops too,
/// and the pages kept until then are due at once.
#[derive(Debug)]
pub(crate) struct CacheRelease {
    reserve: usize,
    image_bytes: usize,
    total: usize,
    released: usize,
    dropping: bool,
}

impl CacheRelease {
    pub(crate) fn new(reserve: usize, image_bytes: usize, total: usize) -> Self {
        Self { reserve, image_bytes, total, released: 0, dropping: false }
    }

    /// Re-evaluate the policy with `loaded` images copied, and return the
    /// images whose source pages must be dropped now.
    pub(crate) fn due(&mut self, loaded: usize, available: usize) -> Range<usize> {
        let remaining = self.total.saturating_sub(loaded).saturating_mul(self.image_bytes);
        self.dropping = self.dropping || should_drop_page_cache(available, self.reserve, remaining);
        let start = self.released;
        if self.dropping {
            self.released = loaded;
        }
        start..self.released
    }

    pub(crate) fn dropping(&self) -> bool {
        self.dropping
    }
}

struct Lane {
    images: Receiver<Result<Vec<u8>>>,
    spent: Sender<Vec<u8>>,
}

/// Images read in parallel, handed out strictly in index order.
pub(crate) struct OrderedImages {
    lanes: Vec<Lane>,
    next: usize,
}

impl OrderedImages {
    /// Pass the next image to `admit`, then recycle its buffer.
    ///
    /// A read failure surfaces here, at the index that failed.
    pub(crate) fn next_image<R>(&mut self, admit: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let lane = &self.lanes[self.next % self.lanes.len()];
        let image = lane.images.recv()
            .map_err(|_| Error::Invalid(format!("no reader for expert image {}", self.next)))??;
        self.next += 1;
        let admitted = admit(&image);
        // The reader may already have finished its last image.
        let _ = lane.spent.send(image);
        Ok(admitted)
    }
}

/// Run `consume` over images `0..total` of `image_bytes` each, while a small
/// thread pool reads ahead of it.
///
/// `read` fills a recycled buffer that may still hold an earlier image. Reader
/// `n` owns every `READERS`th index from `n`, so taking the lanes in turn
/// restores the serial order without a reorder buffer. `consume` may return at
/// any point; the readers have exited by the time this function returns.
pub(crate) fn with_ordered_reads<R>(
    total: usize,
    image_bytes: usize,
    read: impl Fn(usize, &mut [u8]) -> Result<()> + Sync,
    consume: impl FnOnce(&mut OrderedImages) -> Result<R>,
) -> Result<R> {
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let mut lanes = Vec::with_capacity(READERS);
        for first in 0..READERS {
            let (filled, images) = mpsc::sync_channel(QUEUED_PER_READER);
            let (spent, recycled) = mpsc::channel();
            let (read, stop) = (&read, &stop);
            thread::Builder::new().name("expert-preload".into()).spawn_scoped(scope, move || {
                let indices = (first..total).step_by(READERS);
                read_lane(indices, image_bytes, read, stop, &filled, &recycled);
            })?;
            lanes.push(Lane { images, spent });
        }
        let mut images = OrderedImages { lanes, next: 0 };
        let result = consume(&mut images);
        stop.store(true, Ordering::Relaxed);
        // Closing the queues wakes every reader blocked on a full one.
        drop(images);
        result
    })
}

fn read_lane(
    indices: impl Iterator<Item = usize>,
    image_bytes: usize,
    read: &impl Fn(usize, &mut [u8]) -> Result<()>,
    stop: &AtomicBool,
    filled: &SyncSender<Result<Vec<u8>>>,
    recycled: &Receiver<Vec<u8>>,
) {
    for index in indices {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let mut image = recycled.try_recv().unwrap_or_else(|_| vec![0; image_bytes]);
        let item = read(index, &mut image).map(|()| image);
        let failed = item.is_err();
        if filled.send(item).is_err() || failed {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::smart_mem::{Key, MemoryTier, SmartMemory};

    const MIB: usize = 1 << 20;
    const GIB: usize = 1 << 30;
    const RESERVE: usize = 3 * GIB;
    /// 40 layers of 256 experts, about 7.7 GiB.
    const EXPERTS: usize = 7884 * MIB;
    const IMAGE: usize = 4096;
    const PER_LAYER: usize = 16;

    fn key(index: usize) -> Key {
        (
            u32::try_from(index / PER_LAYER).expect("layer fits u32"),
            u32::try_from(index % PER_LAYER).expect("expert fits u32"),
        )
    }

    /// An image that identifies its index, zero-padded like a real slot.
    fn stamp(index: usize, image: &mut [u8]) {
        image.fill(0);
        image[..8].copy_from_slice(&(index as u64).to_le_bytes());
    }

    fn stamped(index: usize) -> Vec<u8> {
        let mut image = vec![0; IMAGE];
        stamp(index, &mut image);
        image
    }

    /// Finish neighbouring reads out of order.
    fn jitter(index: usize) {
        thread::sleep(Duration::from_micros(((index * 7) % 5) as u64 * 40));
    }

    fn cache_with_room_for(target: usize, slots: usize) -> SmartMemory {
        let mut cache = SmartMemory::new("all", slots, IMAGE).expect("cache");
        cache.tier = Some(MemoryTier::RamActive);
        cache.target = target;
        cache
    }

    #[test]
    fn a_16_gib_desktop_drops_and_a_32_gib_one_keeps() {
        for available in [0, 4 * GIB, 8 * GIB, 11 * GIB, 12 * GIB] {
            assert!(should_drop_page_cache(available, RESERVE, EXPERTS), "{available}");
        }
        for available in [16 * GIB, 24 * GIB, 28 * GIB] {
            assert!(!should_drop_page_cache(available, RESERVE, EXPERTS), "{available}");
        }
    }

    #[test]
    fn the_threshold_is_exact_and_never_overflows() {
        for remaining in [0, 1, EXPERTS] {
            let threshold = RESERVE + remaining + 2 * GIB;
            assert!(!should_drop_page_cache(threshold, RESERVE, remaining));
            assert!(should_drop_page_cache(threshold - 1, RESERVE, remaining));
        }
        assert!(should_drop_page_cache(RESERVE - 1, RESERVE, 0));
        assert!(should_drop_page_cache(0, 0, 0));
        assert!(should_drop_page_cache(usize::MAX, usize::MAX, 0));
        assert!(should_drop_page_cache(usize::MAX, 1, usize::MAX));
        assert!(should_drop_page_cache(GIB, usize::MAX, usize::MAX));
        assert!(!should_drop_page_cache(usize::MAX, 0, 0));
    }

    #[test]
    fn losing_ram_mid_load_drops_the_kept_pages_and_keeps_dropping() {
        let mut release = CacheRelease::new(RESERVE, MIB, 1024);
        assert!(release.due(0, 28 * GIB).is_empty());
        assert!(release.due(256, 28 * GIB).is_empty());
        assert!(!release.dropping());
        // A browser takes the RAM: 3 GiB + 512 MiB + 2 GiB no longer fit.
        assert_eq!(release.due(512, 5 * GIB), 0..512);
        assert!(release.dropping());
        // RAM coming back does not resume keeping.
        assert_eq!(release.due(768, 28 * GIB), 512..768);
        assert_eq!(release.due(1024, 28 * GIB), 768..1024);
        assert!(release.due(1024, 28 * GIB).is_empty());
    }

    #[test]
    fn a_short_start_drops_every_layer_even_as_the_remainder_shrinks() {
        let mut release = CacheRelease::new(RESERVE, MIB, 1024);
        assert!(release.due(0, 6 * GIB - 1).is_empty());
        assert!(release.dropping());
        // On its own, this sample would allow keeping.
        assert!(!should_drop_page_cache(6 * GIB - 1, RESERVE, 0));
        assert_eq!(release.due(1024, 6 * GIB - 1), 0..1024);
    }

    #[test]
    fn four_readers_admit_in_exact_layer_expert_order() {
        for total in [0, 1, 3, 4, 5, 103, 128] {
            let buffers = Mutex::new(HashSet::new());
            let mut admitted = Vec::new();
            with_ordered_reads(total, IMAGE, |index, image| {
                buffers.lock().expect("buffer set").insert(image.as_ptr() as usize);
                jitter(index);
                stamp(index, image);
                Ok(())
            }, |images| {
                for index in 0..total {
                    images.next_image(|image| {
                        assert_eq!(image, stamped(index));
                        admitted.push(key(index));
                    })?;
                }
                Ok(())
            }).expect("ordered reads");
            assert_eq!(admitted, (0..total).map(key).collect::<Vec<_>>());
            // One buffer per reader beyond the read-ahead window: the image
            // being admitted.
            assert!(buffers.into_inner().expect("buffer set").len() <= READ_AHEAD + READERS);
        }
    }

    #[test]
    fn low_ram_stops_at_the_serial_index_and_readers_exit() {
        const TOTAL: usize = 64;
        for room in [0, 1, 6, 37, TOTAL] {
            let mut serial = cache_with_room_for(room, TOTAL);
            let mut serial_stop = TOTAL;
            for index in 0..TOTAL {
                if !serial.can_preload() {
                    serial_stop = index;
                    break;
                }
                assert!(serial.admit(key(index), &stamped(index)));
            }

            let mut parallel = cache_with_room_for(room, TOTAL);
            let read_end = AtomicUsize::new(0);
            let running = AtomicUsize::new(0);
            let stop = with_ordered_reads(TOTAL, IMAGE, |index, image| {
                running.fetch_add(1, Ordering::SeqCst);
                read_end.fetch_max(index + 1, Ordering::SeqCst);
                jitter(index);
                stamp(index, image);
                running.fetch_sub(1, Ordering::SeqCst);
                Ok(())
            }, |images| {
                for index in 0..TOTAL {
                    if !parallel.can_preload() {
                        return Ok(index);
                    }
                    let admitted = images.next_image(|image| parallel.admit(key(index), image))?;
                    assert!(admitted, "image {index} was not admitted");
                }
                Ok(TOTAL)
            }).expect("ordered reads");

            assert_eq!(stop, room);
            assert_eq!(stop, serial_stop);
            assert_eq!(parallel.keys, serial.keys);
            assert_eq!(parallel.slots, serial.slots);
            assert_eq!(parallel.free, serial.free);
            let mut bytes = vec![0; IMAGE];
            for index in 0..stop {
                assert!(parallel.copy_hit(key(index), &mut bytes));
                assert_eq!(bytes, stamped(index));
            }
            assert_eq!(running.load(Ordering::SeqCst), 0);
            assert!(read_end.load(Ordering::SeqCst) <= stop + READ_AHEAD);
        }
    }

    #[test]
    fn a_failing_reader_stops_the_load_at_its_own_index() {
        for broken in [0, 1, 21, 63] {
            let mut admitted = 0;
            let error = with_ordered_reads(64, IMAGE, |index, image| {
                if index == broken {
                    return Err(Error::Format(format!("expert {index} leaves its shard")));
                }
                stamp(index, image);
                Ok(())
            }, |images| {
                for _ in 0..64 {
                    images.next_image(|_| admitted += 1)?;
                }
                Ok(())
            }).expect_err("a reader failed");
            assert!(error.to_string().contains(&format!("expert {broken} leaves its shard")));
            assert_eq!(admitted, broken);
        }
    }

    #[test]
    fn a_failure_past_the_stop_is_as_invisible_as_in_a_serial_load() {
        let stop = with_ordered_reads(64, IMAGE, |index, _| {
            if index < 8 { Ok(()) } else { Err(Error::Format("never admitted".into())) }
        }, |images| {
            for _ in 0..8 {
                images.next_image(|_| ())?;
            }
            Ok(8)
        }).expect("the load stopped before the broken image");
        assert_eq!(stop, 8);
    }
}
