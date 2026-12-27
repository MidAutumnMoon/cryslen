//! Shared archive unpacking plumbing: buffered seeking reader, cooperative
//! cancellation, progressive per-page slots, listing validation, and memory budgets.

use std::fmt;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::fs;
use std::io;
use std::io::BufReader;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use anyhow::Error;

use crate::book::order;
use crate::book::order::PageNames;

pub const ARCHIVE_READ_BUFFER_BYTES: usize = 64 * 1024;
const MAX_PREALLOCATED_BYTES: usize = 16 * 1024 * 1024;
const READ_TO_END_PROBE_BYTES: usize = 32;
/// Kept free in `MemAvailable` for in-flight decodes, GPU textures, the
/// preview store, and the rest of the system.
const MEMORY_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;

/// Preserves `BufReader`'s buffer across adjacent `SeekFrom::Start` seeks
/// from `zip` and `sevenz-rust2`.
pub struct SeekBufReader<Reader> {
    inner: BufReader<Reader>,
    position: u64,
}

impl<Reader: Read> SeekBufReader<Reader> {
    pub fn new(inner: Reader, capacity: usize) -> Self {
        Self {
            inner: BufReader::with_capacity(capacity, inner),
            position: 0,
        }
    }
}

impl<Reader: Read> Read for SeekBufReader<Reader> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let bytes_read = self.inner.read(buf)?;
        self.position = self
            .position
            .saturating_add(u64::try_from(bytes_read).unwrap_or(u64::MAX));
        Ok(bytes_read)
    }
}

fn relative_offset(from: u64, to: u64) -> Option<i64> {
    if to >= from {
        i64::try_from(to - from).ok()
    } else {
        i64::try_from(from - to).ok().and_then(i64::checked_neg)
    }
}

impl<Reader: Read + Seek> Seek for SeekBufReader<Reader> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let relative = match pos {
            SeekFrom::Start(target) => {
                relative_offset(self.position, target)
                    .map(|delta| (delta, target))
            }
            SeekFrom::Current(offset) => self
                .position
                .checked_add_signed(offset)
                .map(|target| (offset, target)),
            SeekFrom::End(_) => None,
        };
        if let Some((delta, target)) = relative {
            self.inner.seek_relative(delta)?;
            self.position = target;
            return Ok(target);
        }
        self.position = self.inner.seek(pos)?;
        Ok(self.position)
    }

    fn stream_position(&mut self) -> io::Result<u64> {
        Ok(self.position)
    }
}

pub(super) struct CancellableRead<'cancel, Reader: ?Sized> {
    inner: &'cancel mut Reader,
    cancel: &'cancel AtomicBool,
}

impl<'cancel, Reader: ?Sized> CancellableRead<'cancel, Reader> {
    pub(super) const fn new(
        inner: &'cancel mut Reader,
        cancel: &'cancel AtomicBool,
    ) -> Self {
        Self { inner, cancel }
    }

    fn check_canceled(&self) -> io::Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                ErrorKind::Interrupted,
                "canceled",
            ));
        }
        Ok(())
    }
}

impl<Reader: Read + ?Sized> Read for CancellableRead<'_, Reader> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.check_canceled()?;
        self.inner.read(buf)
    }
}

impl<Reader: Seek + ?Sized> Seek for CancellableRead<'_, Reader> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.check_canceled()?;
        self.inner.seek(pos)
    }
}

type SlotValue = Result<Box<[u8]>, Arc<str>>;

pub struct ArchiveSlots {
    slots: Box<[OnceLock<SlotValue>]>,
    on_ready: Option<Box<dyn Fn() + Send + Sync>>,
    cancel: Arc<AtomicBool>,
    resident_bytes: AtomicU64,
}

impl Debug for ArchiveSlots {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArchiveSlots")
            .field("count", &self.slots.len())
            .finish_non_exhaustive()
    }
}

impl ArchiveSlots {
    pub fn new(
        page_count: usize,
        on_ready: Option<Box<dyn Fn() + Send + Sync>>,
    ) -> Self {
        use std::iter;

        let slots =
            iter::repeat_with(OnceLock::new).take(page_count).collect();
        Self {
            slots,
            on_ready,
            cancel: Arc::new(AtomicBool::new(false)),
            resident_bytes: AtomicU64::new(0),
        }
    }

    pub const fn cancel_flag(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    pub fn is_canceled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn is_ready(&self, index: usize) -> bool {
        self.slots
            .get(index)
            .is_none_or(|slot| slot.get().is_some())
    }

    fn notify_ready(&self) {
        if let Some(hook) = &self.on_ready {
            hook();
        }
    }

    pub fn get(&self, index: usize) -> anyhow::Result<&[u8]> {
        let Some(slot) = self.slots.get(index) else {
            anyhow::bail!("no such page");
        };
        match slot.wait() {
            Ok(bytes) => Ok(bytes.as_ref()),
            Err(fault) => Err(Error::msg(Arc::clone(fault))),
        }
    }

    pub fn fill(&self, index: usize, bytes: Box<[u8]>) {
        let added_bytes = bytes.len() as u64;
        if let Some(slot) = self.slots.get(index)
            && slot.set(Ok(bytes)).is_ok()
        {
            if added_bytes > 0 {
                self.resident_bytes
                    .fetch_add(added_bytes, Ordering::Relaxed);
            }
            self.notify_ready();
        }
    }

    pub fn fail(&self, index: usize, fault: &dyn Display) {
        if let Some(slot) = self.slots.get(index)
            && slot.set(Err(Arc::from(fault.to_string()))).is_ok()
        {
            self.notify_ready();
        }
    }

    pub fn fill_member(
        &self,
        index: usize,
        member: &mut (impl Read + ?Sized),
        expected_bytes: u64,
    ) {
        use std::time::Duration;
        use std::time::Instant;

        const SLOW_MEMBER_READ_THRESHOLD: Duration =
            Duration::from_millis(200);

        let started = Instant::now();
        let capacity = preallocated_capacity(expected_bytes)
            .saturating_add(READ_TO_END_PROBE_BYTES);
        let mut bytes = Vec::with_capacity(capacity);
        let mut reader = CancellableRead {
            inner: member,
            cancel: &self.cancel,
        };
        if let Err(error) = reader.read_to_end(&mut bytes) {
            self.fail(index, &error);
            return;
        }
        let elapsed = started.elapsed();
        if elapsed >= SLOW_MEMBER_READ_THRESHOLD {
            tracing::debug!(
                bytes = bytes.len(),
                elapsed = ?elapsed,
                "slow member read"
            );
        }
        self.fill(index, bytes.into_boxed_slice());
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes.load(Ordering::Relaxed)
    }

    fn finish(&self, fault: Option<&dyn Display>) {
        let unfilled_fault: Arc<str> = fault.map_or_else(
            || Arc::from("missing archive entry"),
            |fault| Arc::from(fault.to_string()),
        );
        let mut filled_any = false;
        for slot in &self.slots {
            if slot.get().is_none()
                && slot.set(Err(Arc::clone(&unfilled_fault))).is_ok()
            {
                filled_any = true;
            }
        }
        if filled_any {
            self.notify_ready();
        }
    }
}

type MaterializeBody =
    Box<dyn FnOnce(&Arc<ArchiveSlots>) -> anyhow::Result<()> + Send>;

pub struct Materializer(MaterializeBody);

impl Materializer {
    pub fn new(
        body: impl FnOnce(&Arc<ArchiveSlots>) -> anyhow::Result<()>
        + Send
        + 'static,
    ) -> Self {
        Self(Box::new(body))
    }

    pub fn start(
        self,
        page_count: usize,
        on_ready: Option<Box<dyn Fn() + Send + Sync>>,
    ) -> Arc<ArchiveSlots> {
        let slots = Arc::new(ArchiveSlots::new(page_count, on_ready));
        spawn_materialize(&slots, self.0);
        slots
    }
}

/// `(MemAvailable, budget)` in bytes, or `None` if memory is unavailable.
pub fn memory_budget(reclaimable_bytes: u64) -> Option<(u64, u64)> {
    available_memory_bytes().map(|available_bytes| {
        let budget_bytes = available_bytes
            .saturating_add(reclaimable_bytes)
            .saturating_sub(MEMORY_RESERVE_BYTES);
        (available_bytes, budget_bytes)
    })
}

pub fn check_memory_budget(
    needed_bytes: u64,
    reclaimable_bytes: u64,
) -> anyhow::Result<()> {
    if let Some((available_bytes, budget_bytes)) =
        memory_budget(reclaimable_bytes)
        && needed_bytes > budget_bytes
    {
        anyhow::bail!(
            "archive too big: {needed_bytes} bytes needed, {available_bytes} bytes available"
        );
    }
    Ok(())
}

/// `MemAvailable` from `/proc/meminfo` in bytes, or `None` if unavailable.
fn available_memory_bytes() -> Option<u64> {
    const BYTES_PER_KIB: u64 = 1024;

    fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(BYTES_PER_KIB)
}

/// The first name a sorted listing carries twice, if any. Two pages
/// would then share one entry's bytes, or one page would find no
/// entry, so the listing refuses them.
fn duplicate_name(sorted: &[String]) -> Option<String> {
    sorted
        .iter()
        .zip(sorted.iter().skip(1))
        .find(|(left, right)| left == right)
        .map(|(name, _)| name.clone())
}

pub struct ListedEntry<Key> {
    pub name: String,
    pub unpacked_bytes: u64,
    /// Format-specific member handle preserved through the name sort.
    pub key: Key,
}

#[derive(Debug)]
pub struct ArchiveListing<Key> {
    pub names: PageNames,
    pub keys: Vec<Key>,
    pub unpacked_bytes: u64,
}

pub fn validated_listing<Key>(
    mut entries: Vec<ListedEntry<Key>>,
) -> anyhow::Result<ArchiveListing<Key>> {
    entries.retain(|entry| {
        !entry
            .name
            .split(['/', '\\'])
            .any(|segment| segment.starts_with('.') && segment != ".")
    });
    // Header sizes are claims; saturating addition keeps the sum within
    // the guard even for a liar archive.
    let unpacked_bytes: u64 = entries
        .iter()
        .map(|entry| entry.unpacked_bytes)
        .fold(0, u64::saturating_add);
    entries.sort_by(|left, right| {
        order::compare_archive_entry(&left.name, &right.name)
    });
    let (names, keys): (Vec<_>, Vec<_>) = entries
        .into_iter()
        .map(|entry| (entry.name, entry.key))
        .unzip();
    if let Some(name) = duplicate_name(&names) {
        anyhow::bail!("duplicate entry name: {name}");
    }
    Ok(ArchiveListing {
        names: PageNames::new(names)?,
        keys,
        unpacked_bytes,
    })
}

/// Preallocation for a member whose header claims `expected_bytes`; capped
/// so a lying header cannot commit memory up front.
pub fn preallocated_capacity(expected_bytes: u64) -> usize {
    usize::try_from(expected_bytes)
        .unwrap_or(MAX_PREALLOCATED_BYTES)
        .min(MAX_PREALLOCATED_BYTES)
}

/// The thread detaches when its handle drops, so quitting proceeds
/// immediately; a failed spawn answers every page with the spawn error.
fn spawn_materialize(
    slots: &Arc<ArchiveSlots>,
    body: impl FnOnce(&Arc<ArchiveSlots>) -> anyhow::Result<()>
    + Send
    + 'static,
) {
    use std::thread::Builder;
    use std::time::Instant;

    use rustfs_mimalloc::MiMalloc;

    use crate::book::unwind;

    let thread_slots = Arc::clone(slots);
    let spawned =
        Builder::new().name("cy-unpack".into()).spawn(move || {
            let started = Instant::now();
            let outcome =
                unwind::catch_panic("unpack", || body(&thread_slots));
            if let Err(reason) = &outcome {
                tracing::warn!(%reason, "unpack pass ended early");
            }
            tracing::debug!(
                elapsed = ?started.elapsed(),
                ok = outcome.is_ok(),
                "unpack pass ended"
            );
            match &outcome {
                Ok(()) => thread_slots.finish(None),
                Err(reason) => thread_slots.finish(Some(reason)),
            }
            MiMalloc::collect(true);
            MiMalloc::arenas_purge();
        });
    if let Err(error) = spawned {
        tracing::warn!(?error, "could not start the unpack thread");
        slots.finish(Some(&error));
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use proptest::collection;
    use proptest::prelude::Strategy;

    use super::*;

    #[test]
    fn a_failed_pass_answers_only_unfilled_pages() {
        let good: Box<[u8]> = b"a".as_slice().into();
        let good_ptr = good.as_ptr();
        let slots = ArchiveSlots::new(4, None);
        slots.fill(0, good);
        slots.fail(1, &"bad page");
        slots.finish(Some(&"stream broke"));
        assert!(
            matches!(slots.get(0), Ok(bytes) if bytes.as_ptr() == good_ptr && bytes.len() == 1)
        );
        let page_error = slots.get(1).expect_err("slot 1 failed");
        assert_eq!(page_error.to_string(), "bad page");
        let first_fatal = slots.get(2).expect_err("slot 2 failed");
        let second_fatal = slots.get(3).expect_err("slot 3 failed");
        assert_eq!(first_fatal.to_string(), "stream broke");
        assert!(
            first_fatal
                .downcast_ref::<Arc<str>>()
                .zip(second_fatal.downcast_ref::<Arc<str>>())
                .is_some_and(|(left, right)| Arc::ptr_eq(left, right))
        );

        let completed_pass = ArchiveSlots::new(2, None);
        completed_pass.fill(0, b"a".as_slice().into());
        completed_pass.finish(None);
        let missed =
            completed_pass.get(1).expect_err("missed slot must fail");
        assert!(missed.to_string().contains("missing archive entry"));
    }

    #[test]
    fn a_panicking_materializer_answers_unfilled_pages() {
        let slots = Arc::new(ArchiveSlots::new(2, None));
        spawn_materialize(&slots, |slots| {
            slots.fill(0, b"a".as_slice().into());
            panic!("boom");
        });
        assert!(matches!(slots.get(0), Ok(bytes) if bytes == b"a"));
        let Err(error) = slots.get(1) else {
            panic!("the unfilled page takes the panic verdict");
        };
        assert!(error.to_string().contains("boom"));
    }

    #[test]
    fn archive_slots_serve_filled_pages_before_pass_ends() {
        use std::sync::mpsc;

        let slots = Arc::new(ArchiveSlots::new(2, None));
        let (release_sender, release_receiver) = mpsc::channel();
        spawn_materialize(&slots, move |slots| {
            slots.fill(0, b"first".as_slice().into());
            release_receiver.recv().expect("gate releases slot 1");
            slots.fill(1, b"second".as_slice().into());
            Ok(())
        });

        assert_eq!(slots.get(0).expect("slot 0 ready"), b"first");
        release_sender.send(()).expect("release slot 1");
        assert_eq!(slots.get(1).expect("slot 1 ready"), b"second");
    }

    #[test]
    fn duplicate_names_refuse() {
        let entries = vec![
            ListedEntry {
                name: "b.png".to_owned(),
                unpacked_bytes: 8,
                key: 0,
            },
            ListedEntry {
                name: "a.png".to_owned(),
                unpacked_bytes: 8,
                key: 1,
            },
            ListedEntry {
                name: "a.png".to_owned(),
                unpacked_bytes: 8,
                key: 2,
            },
        ];
        let error = validated_listing(entries)
            .expect_err("duplicates must refuse");
        assert!(error.to_string().contains("a.png"));
    }

    #[test]
    fn validated_listing_ignores_hidden_entries() {
        let entry =
            |name: &str, unpacked_bytes: u64, key: usize| ListedEntry {
                name: name.to_owned(),
                unpacked_bytes,
                key,
            };
        let listing = validated_listing(vec![
            entry("./01.png", 10, 0),
            entry(".hidden/01.png", 100, 1),
            entry("ch1\\.01.png", 100, 2),
        ])
        .expect("hidden entries are filtered before validation");
        assert_eq!(listing.names, ["./01.png"]);
        assert_eq!(listing.keys, [0]);
        assert_eq!(listing.unpacked_bytes, 10);
    }

    #[test]
    fn seek_buf_reader_preserves_buffer_for_in_window_seeks() {
        use std::io::Cursor;

        const BUFFER_BYTES: usize = 64;

        struct CountingReader {
            inner: Cursor<Vec<u8>>,
            reads: usize,
            seeks: usize,
        }

        impl Read for CountingReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.reads += 1;
                self.inner.read(buf)
            }
        }

        impl Seek for CountingReader {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                self.seeks += 1;
                self.inner.seek(pos)
            }
        }

        let data: Vec<u8> = (0..=u8::MAX).collect();
        let mut reader = SeekBufReader::new(
            CountingReader {
                inner: Cursor::new(data.clone()),
                reads: 0,
                seeks: 0,
            },
            BUFFER_BYTES,
        );

        let mut head = [0_u8; 8];
        reader.read_exact(&mut head).expect("read initial slice");
        assert_eq!(Some(head.as_slice()), data.get(0..8));
        assert_eq!(reader.stream_position().expect("current position"), 8);

        let mut slice = [0_u8; 4];
        for (seek_to, expected_position) in [
            (SeekFrom::Start(32), 32),
            (SeekFrom::Start(16), 16),
            (SeekFrom::Current(-8), 12),
        ] {
            assert_eq!(
                reader.seek(seek_to).expect("in-window seek"),
                expected_position
            );
            reader.read_exact(&mut slice).expect("read in-window slice");
            let offset =
                usize::try_from(expected_position).expect("offset fits");
            assert_eq!(
                Some(slice.as_slice()),
                data.get(offset..offset + slice.len())
            );
        }
        let underlying = reader.inner.get_ref();
        assert_eq!((underlying.reads, underlying.seeks), (1, 0));

        for (seek_to, expected_position) in [
            (SeekFrom::Start(200), 200),
            (SeekFrom::End(-4), 252),
            (SeekFrom::Current(-4), 252),
        ] {
            assert_eq!(
                reader.seek(seek_to).expect("out-of-window seek"),
                expected_position
            );
            reader.read_exact(&mut slice).expect("read after seek");
            let offset =
                usize::try_from(expected_position).expect("offset fits");
            assert_eq!(
                Some(slice.as_slice()),
                data.get(offset..offset + slice.len())
            );
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum ReaderOp {
        Read(usize),
        Seek(SeekFrom),
    }

    fn reader_op_strategy() -> impl Strategy<Value = ReaderOp> {
        use proptest::prop_oneof;

        prop_oneof![
            (0_usize..=160).prop_map(ReaderOp::Read),
            prop_oneof![0_u64..=640, u64::MAX - 4..=u64::MAX]
                .prop_map(|pos| ReaderOp::Seek(SeekFrom::Start(pos))),
            prop_oneof![-640_i64..=640, i64::MIN..=i64::MIN + 2].prop_map(
                |offset| ReaderOp::Seek(SeekFrom::Current(offset))
            ),
            prop_oneof![-640_i64..=128, i64::MIN..=i64::MIN + 2]
                .prop_map(|offset| ReaderOp::Seek(SeekFrom::End(offset))),
        ]
    }

    proptest::proptest! {
        #[test]
        fn seek_buf_reader_matches_cursor(
            data in collection::vec(0_u8..=u8::MAX, 0..=512),
            capacity in 1_usize..=128,
            ops in collection::vec(reader_op_strategy(), 1..=60),
        ) {
            use std::io::Cursor;

            use proptest::prop_assert_eq;

            let mut model = Cursor::new(data.clone());
            let mut reader = SeekBufReader::new(Cursor::new(data), capacity);
            for op in ops {
                match op {
                    ReaderOp::Read(count) => {
                        let mut reader_buf = vec![0_u8; count];
                        match reader.read(&mut reader_buf) {
                            Ok(reader_len) => {
                                let mut model_buf =
                                    vec![0_u8; reader_len];
                                let model_res =
                                    model.read_exact(&mut model_buf);
                                prop_assert_eq!(model_res.ok(), Some(()));
                                prop_assert_eq!(
                                    reader_buf.get(..reader_len),
                                    Some(model_buf.as_slice())
                                );
                                if count > 0 && reader_len == 0 {
                                    let mut probe = [0_u8; 1];
                                    prop_assert_eq!(
                                        model.read(&mut probe).ok(),
                                        Some(0)
                                    );
                                }
                            }
                            Err(reader_err) => {
                                let mut model_buf = vec![0_u8; count];
                                let model_err =
                                    model.read(&mut model_buf);
                                prop_assert_eq!(
                                    Some(reader_err.kind()),
                                    model_err.err().map(|err| err.kind())
                                );
                            }
                        }
                    }
                    ReaderOp::Seek(pos) => {
                        prop_assert_eq!(
                            reader.seek(pos).map_err(|err| err.kind()),
                            model.seek(pos).map_err(|err| err.kind())
                        );
                    }
                }
                prop_assert_eq!(
                    reader.stream_position().map_err(|err| err.kind()),
                    model.stream_position().map_err(|err| err.kind())
                );
            }
        }
    }
}
