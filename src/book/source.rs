//! Page source: a directory or archive as a natural-sorted page list.
//! Archives unpack progressively into per-page slots on a background
//! thread; [`Source::bytes`] waits on the requested page's slot.

use std::any::Any;
use std::borrow::Cow;
use std::fmt;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::fs;
use std::fs::File;
use std::io;
use std::io::BufReader;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::mem;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use eros::ErrorUnion;
use parking_lot::Mutex;
use sevenz_rust2::Archive;
use zip::ZipArchive;

use crate::book::catalog;
use crate::book::catalog::PageNames;
use crate::book::order;
use crate::book::sevenz::SevenZipPlan;
use crate::image::decode::codec;

const ARCHIVE_READ_BUFFER_BYTES: usize = 64 * 1024;
const MAX_PREALLOCATED_BYTES: usize = 16 * 1024 * 1024;
const READ_TO_END_PROBE_BYTES: usize = 32;
/// Kept free in `MemAvailable` for in-flight decodes, GPU textures, the
/// preview store, and the rest of the system.
const MEMORY_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;

/// Preserves `BufReader`'s buffer across adjacent `SeekFrom::Start` seeks
/// from `zip` and `sevenz-rust2`.
struct SeekBufReader<Reader> {
    inner: BufReader<Reader>,
    position: u64,
}

impl<Reader: Read> SeekBufReader<Reader> {
    fn new(inner: Reader, capacity: usize) -> Self {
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

struct CancellableRead<'cancel, Reader: ?Sized> {
    inner: &'cancel mut Reader,
    cancel: &'cancel AtomicBool,
}

impl<Reader: Read + ?Sized> Read for CancellableRead<'_, Reader> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                ErrorKind::Interrupted,
                "canceled",
            ));
        }
        self.inner.read(buf)
    }
}

/// Buffers one page and commits it to its slot when `rars` flushes the
/// writer after the member's checksum passes.
struct SlotWriter {
    slots: Arc<ArchiveSlots>,
    page_index: usize,
    bytes: Vec<u8>,
}

impl io::Write for SlotWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let bytes = mem::take(&mut self.bytes);
        self.slots
            .fill(self.page_index, Ok(bytes.into_boxed_slice()));
        Ok(())
    }
}

pub fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

pub fn catch_panic<Output>(
    operation: &str,
    body: impl FnOnce() -> eros::Result<Output>,
) -> eros::Result<Output> {
    use std::panic;
    use std::panic::AssertUnwindSafe;

    match panic::catch_unwind(AssertUnwindSafe(body)) {
        Ok(result) => result,
        Err(payload) => eros::bail!(
            "{operation} panicked: {}",
            panic_message(payload.as_ref())
        ),
    }
}

type SlotValue = Result<Box<[u8]>, Arc<ErrorUnion>>;
pub type PageRead<'source> = Result<Cow<'source, [u8]>, Arc<ErrorUnion>>;
pub type ReadyHook = Arc<dyn Fn() + Send + Sync>;

struct ArchiveSlots {
    slots: Box<[OnceLock<SlotValue>]>,
    on_ready: Mutex<Option<ReadyHook>>,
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
    fn new(count: usize) -> Self {
        use std::iter;

        let slots = iter::repeat_with(OnceLock::new).take(count).collect();
        Self {
            slots,
            on_ready: Mutex::new(None),
            cancel: Arc::new(AtomicBool::new(false)),
            resident_bytes: AtomicU64::new(0),
        }
    }

    fn is_canceled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn is_ready(&self, index: usize) -> bool {
        self.slots
            .get(index)
            .is_none_or(|slot| slot.get().is_some())
    }

    fn set_on_ready(&self, hook: Option<ReadyHook>) {
        *self.on_ready.lock() = hook;
    }

    fn notify_ready(&self) {
        let hook = self.on_ready.lock().clone();
        if let Some(hook) = hook {
            hook();
        }
    }

    fn get(&self, index: usize) -> Result<&[u8], Arc<ErrorUnion>> {
        self.slots.get(index).map_or_else(
            || Err(Arc::new(eros::error!("no such page"))),
            |slot| match slot.wait() {
                Ok(bytes) => Ok(bytes.as_ref()),
                Err(error) => Err(Arc::clone(error)),
            },
        )
    }

    fn fill(&self, index: usize, page: SlotValue) {
        let added = page.as_ref().map_or(0, |bytes| bytes.len() as u64);
        if let Some(slot) = self.slots.get(index)
            && slot.set(page).is_ok()
        {
            if added > 0 {
                self.resident_bytes.fetch_add(added, Ordering::Relaxed);
            }
            self.notify_ready();
        }
    }

    fn finish(&self, verdict: Result<(), Arc<ErrorUnion>>) {
        let fallback = verdict.err().unwrap_or_else(|| {
            Arc::new(eros::error!("missing archive entry"))
        });
        let mut filled_any = false;
        for slot in &self.slots {
            if slot.get().is_none()
                && slot.set(Err(Arc::clone(&fallback))).is_ok()
            {
                filled_any = true;
            }
        }
        if filled_any {
            self.notify_ready();
        }
    }
}

#[cfg(test)]
pub struct TestArchiveSlots(Arc<ArchiveSlots>);

#[cfg(test)]
impl TestArchiveSlots {
    pub fn fill(&self, index: usize, bytes: impl Into<Box<[u8]>>) {
        self.0.fill(index, Ok(bytes.into()));
    }
}

/// Prepared book whose headers passed validation; `start` spawns any
/// background archive unpack once the previous book has been dropped.
pub struct PreparedBook {
    names: PageNames,
    is_archive: bool,
    start: Box<dyn FnOnce() -> Backend + Send>,
}

impl PreparedBook {
    pub fn names(&self) -> &PageNames {
        &self.names
    }

    pub const fn is_archive(&self) -> bool {
        self.is_archive
    }

    #[must_use = "starts any background archive unpack and returns the only source handle"]
    pub fn start(self) -> Source {
        Source {
            names: self.names,
            backend: (self.start)(),
        }
    }
}

#[derive(Debug)]
enum Backend {
    Directory(PathBuf),
    Archive(Arc<ArchiveSlots>),
}

#[derive(Debug)]
pub struct Source {
    names: PageNames,
    backend: Backend,
}

impl Source {
    #[cfg(test)]
    pub fn open(path: &Path) -> eros::Result<Self> {
        Ok(Self::prepare(path, 0)?.start())
    }

    pub fn prepare(
        path: &Path,
        reclaimable_bytes: u64,
    ) -> eros::Result<PreparedBook> {
        use crate::book::catalog::ArchiveKind;

        let metadata = match fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                eros::bail!("not found: {}", path.display());
            }
            Err(error) => return Err(error.into()),
        };
        if metadata.is_dir() {
            return Self::prepare_dir(path);
        }
        match catalog::archive_kind(path) {
            Some(ArchiveKind::Zip) => {
                Self::prepare_zip(path, reclaimable_bytes)
            }
            Some(ArchiveKind::SevenZip) => {
                Self::prepare_sevenzip(path, reclaimable_bytes)
            }
            Some(ArchiveKind::Rar) => {
                Self::prepare_rar(path, reclaimable_bytes)
            }
            None => eros::bail!("unsupported source: {}", path.display()),
        }
    }

    fn prepare_dir(dir: &Path) -> eros::Result<PreparedBook> {
        let mut names: Vec<String> = fs::read_dir(dir)?
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().into_string().ok()?;
                codec::format_from_name(&name)?;
                catalog::entry_is_file(&entry).then_some(name)
            })
            .collect();
        names.sort_by(|left, right| order::compare_file_name(left, right));
        let dir = dir.to_path_buf();
        Ok(PreparedBook {
            names: non_empty_names(names)?,
            is_archive: false,
            start: Box::new(move || Backend::Directory(dir)),
        })
    }

    /// Listing reads the central directory, so a damaged local header fails
    /// only that member when materialization reaches it.
    fn prepare_zip(
        path: &Path,
        reclaimable_bytes: u64,
    ) -> eros::Result<PreparedBook> {
        let reader = SeekBufReader::new(
            File::open(path)?,
            ARCHIVE_READ_BUFFER_BYTES,
        );
        let mut zip = ZipArchive::new(reader)?;
        let mut entries = Vec::new();
        for entry_index in 0..zip.len() {
            let entry = zip.by_index_data(entry_index)?;
            if entry.is_dir() {
                continue;
            }
            let name = entry.name()?.into_owned();
            if codec::format_from_name(&name).is_some() {
                entries.push(ListedEntry {
                    name,
                    unpacked_bytes: entry.size(),
                    key: entry_index,
                });
            }
        }
        let ArchiveListing {
            names,
            keys: indices,
            unpacked_bytes,
        } = validated_listing(entries)?;
        check_memory_budget(unpacked_bytes, reclaimable_bytes)?;
        let slots = Arc::new(ArchiveSlots::new(names.len()));
        let start_slots = Arc::clone(&slots);
        Ok(PreparedBook {
            names,
            is_archive: true,
            start: Box::new(move || {
                spawn_materialize(&start_slots, move |archive_slots| {
                    for (page_index, entry_index) in
                        indices.into_iter().enumerate()
                    {
                        if archive_slots.is_canceled() {
                            break;
                        }
                        let page = match zip.by_index(entry_index) {
                            Ok(mut entry) => {
                                let expected_bytes = entry.size();
                                read_member(
                                    &mut entry,
                                    expected_bytes,
                                    &archive_slots.cancel,
                                )
                                .map_err(Arc::new)
                            }
                            Err(error) => Err(Arc::new(error.into())),
                        };
                        archive_slots.fill(page_index, page);
                    }
                    Ok(())
                });
                Backend::Archive(slots)
            }),
        })
    }

    /// No password: a 7z with encrypted headers fails to open, and the
    /// first encrypted block ends the pass.
    fn prepare_sevenzip(
        path: &Path,
        reclaimable_bytes: u64,
    ) -> eros::Result<PreparedBook> {
        use std::collections::HashMap;

        use sevenz_rust2::BlockDecoder;
        use sevenz_rust2::Password;

        const BLOCK_DECODER_THREADS: u32 = 1;

        let mut reader = SeekBufReader::new(
            File::open(path)?,
            ARCHIVE_READ_BUFFER_BYTES,
        );
        let password = Password::empty();
        let archive = Archive::read(&mut reader, &password)?;
        let entries: Vec<ListedEntry<usize>> = archive
            .files
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                !entry.is_directory()
                    && codec::format_from_name(&entry.name).is_some()
            })
            .map(|(file_index, entry)| ListedEntry {
                name: entry.name.clone(),
                unpacked_bytes: entry.size(),
                key: file_index,
            })
            .collect();
        let ArchiveListing {
            names,
            keys: file_indices,
            unpacked_bytes,
        } = validated_listing(entries)?;
        let plan = SevenZipPlan::build(&archive, &file_indices);
        let needed_bytes =
            unpacked_bytes.saturating_add(plan.decoder_peak_bytes);
        check_memory_budget(needed_bytes, reclaimable_bytes)?;
        let page_by_name: HashMap<String, usize> = names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.clone(), index))
            .collect();
        let slots = Arc::new(ArchiveSlots::new(names.len()));
        let start_slots = Arc::clone(&slots);
        Ok(PreparedBook {
            names,
            is_archive: true,
            start: Box::new(move || {
                spawn_materialize(&start_slots, move |archive_slots| {
                    for page_index in plan.empty_pages {
                        archive_slots.fill(page_index, Ok(Box::new([])));
                    }
                    let unpack_password = Password::empty();
                    for planned in plan.blocks {
                        if archive_slots.is_canceled() {
                            break;
                        }
                        let mut remaining_pages = planned.page_count.get();
                        let decoder = BlockDecoder::new(
                            BLOCK_DECODER_THREADS,
                            planned.index,
                            &archive,
                            &unpack_password,
                            &mut reader,
                        );
                        decoder.for_each_entries(&mut |entry, data| {
                            if archive_slots.is_canceled() {
                                return Ok(false);
                            }
                            let page_index = (!entry.is_directory())
                                .then(|| {
                                    page_by_name.get(&entry.name).copied()
                                })
                                .flatten();
                            if let Some(index) = page_index {
                                archive_slots.fill(
                                    index,
                                    read_member(
                                        data,
                                        entry.size(),
                                        &archive_slots.cancel,
                                    )
                                    .map_err(Arc::new),
                                );
                                remaining_pages =
                                    remaining_pages.saturating_sub(1);
                            }
                            Ok(remaining_pages > 0
                                && !archive_slots.is_canceled())
                        })?;
                    }
                    Ok(())
                });
                Backend::Archive(slots)
            }),
        })
    }

    /// Listing reads only headers; the decoder runs on the unpack thread in
    /// archive order so solid chains decode once. No password: encrypted
    /// headers fail to open and encrypted members fail when decoded.
    fn prepare_rar(
        path: &Path,
        reclaimable_bytes: u64,
    ) -> eros::Result<PreparedBook> {
        use std::collections::HashMap;

        /// Packed read-ahead, filter scratch and block staging held beside a
        /// RAR5/7 history window during a sequential read.
        const RAR5_STAGING_PEAK_BYTES: u64 = 40 * 1024 * 1024;
        /// RAR 1.5-4.x window (up to four megabytes in 2.9-4.x) plus
        /// streaming slack.
        const RAR15_TO_40_WINDOW_PEAK_BYTES: u64 = 8 * 1024 * 1024;
        /// RAR 1.3/1.4 rolling window.
        const RAR13_WINDOW_PEAK_BYTES: u64 = 64 * 1024;

        let archive = rars::ArchiveReader::read_path(path)?;
        let mut entries = Vec::new();
        let mut max_page_bytes = 0_u64;
        // Solid chains still decode non-page members to carry history;
        // their declared sizes bound that work.
        let mut skipped_member_bytes = 0_u64;
        for member in archive.members() {
            if !member.meta.has_payload() {
                continue;
            }
            let name =
                String::from_utf8_lossy(&member.meta.name).into_owned();
            if codec::format_from_name(&name).is_none() {
                skipped_member_bytes = skipped_member_bytes
                    .saturating_add(member.meta.unpacked_size);
                continue;
            }
            max_page_bytes = max_page_bytes.max(member.meta.unpacked_size);
            entries.push(ListedEntry {
                name,
                unpacked_bytes: member.meta.unpacked_size,
                key: member.meta.name,
            });
        }
        let ArchiveListing {
            names,
            keys: raw_names,
            unpacked_bytes,
        } = validated_listing(entries)?;
        let page_by_raw_name: HashMap<Vec<u8>, usize> = raw_names
            .into_iter()
            .enumerate()
            .map(|(page_index, raw_name)| (raw_name, page_index))
            .collect();

        let mut max_dictionary_bytes = 0_u64;
        let mut decoder_peak_bytes = 0_u64;
        for member in archive.member_refs() {
            if let rars::ArchiveMemberRef::Rar50Plus(file) = member
                && !file.is_directory()
                && !file.is_stored()
            {
                let compression_info = file.decoded_compression_info()?;
                max_dictionary_bytes = max_dictionary_bytes
                    .max(compression_info.dictionary_size);
                // A growing window holds its old and new allocation at
                // once, up to twice the declared dictionary.
                let window_peak =
                    compression_info.dictionary_size.saturating_mul(2);
                decoder_peak_bytes = decoder_peak_bytes.max(
                    window_peak.saturating_add(RAR5_STAGING_PEAK_BYTES),
                );
                continue;
            }
            if let rars::ArchiveMemberRef::Rar15To40(file) = member
                && !file.is_directory()
                && !file.is_stored()
            {
                decoder_peak_bytes =
                    decoder_peak_bytes.max(RAR15_TO_40_WINDOW_PEAK_BYTES);
                continue;
            }
            if matches!(member, rars::ArchiveMemberRef::Rar13(_)) {
                decoder_peak_bytes =
                    decoder_peak_bytes.max(RAR13_WINDOW_PEAK_BYTES);
            }
        }
        let needed_bytes =
            unpacked_bytes.saturating_add(decoder_peak_bytes);
        check_memory_budget(needed_bytes, reclaimable_bytes)?;
        // Resident pages consume budget outside the decoder workspace.
        let workspace_limit_bytes =
            memory_budget(reclaimable_bytes).map(|(_, budget_bytes)| {
                budget_bytes.saturating_sub(unpacked_bytes)
            });

        let page_count = names.len();
        let slots = Arc::new(ArchiveSlots::new(page_count));
        let start_slots = Arc::clone(&slots);
        Ok(PreparedBook {
            names,
            is_archive: true,
            start: Box::new(move || {
                let cancel = Arc::clone(&start_slots.cancel);
                spawn_materialize(&start_slots, move |archive_slots| {
                    let cancellation =
                        rars::ReadCancellation::from(cancel);
                    let mut options = rars::ArchiveReadOptions::new()
                        .with_cancellation(&cancellation)
                        .with_max_rar50_dictionary_bytes(
                            max_dictionary_bytes,
                        )
                        .with_max_member_output_bytes(max_page_bytes)
                        .with_max_total_output_bytes(unpacked_bytes)
                        .with_solid_skip_budget(skipped_member_bytes);
                    if let Some(limit) = workspace_limit_bytes {
                        options =
                            options.with_max_reader_workspace_bytes(limit);
                    }
                    let mut remaining_pages = page_count;
                    let result = archive.extract_with_control_and_errors(
                        options,
                        |member| {
                            if remaining_pages == 0 {
                                return Ok(rars::ExtractionDecision::Stop);
                            }
                            let Some(&page_index) = page_by_raw_name
                                .get(member.meta.name_bytes())
                            else {
                                return Ok(rars::ExtractionDecision::Skip);
                            };
                            remaining_pages -= 1;
                            let capacity = preallocated_capacity(
                                member.meta.unpacked_size,
                            );
                            Ok(rars::ExtractionDecision::Extract(
                                Box::new(SlotWriter {
                                    slots: Arc::clone(archive_slots),
                                    page_index,
                                    bytes: Vec::with_capacity(capacity),
                                }),
                            ))
                        },
                        |member, error| {
                            if let Some(&page_index) = page_by_raw_name
                                .get(member.meta.name_bytes())
                            {
                                let error: ErrorUnion =
                                    error.clone().into();
                                archive_slots.fill(
                                    page_index,
                                    Err(Arc::new(error)),
                                );
                            }
                            Ok(rars::ExtractionErrorAction::Continue)
                        },
                    );
                    match result {
                        Ok(_) => Ok(()),
                        Err(error)
                            if archive_slots.is_canceled()
                                && error.kind()
                                    == rars::ErrorKind::Cancelled =>
                        {
                            Ok(())
                        }
                        Err(error) => Err(error.into()),
                    }
                });
                Backend::Archive(slots)
            }),
        })
    }

    #[cfg(test)]
    pub fn from_test_slots(
        names: Vec<String>,
    ) -> eros::Result<(Self, TestArchiveSlots)> {
        let slots = Arc::new(ArchiveSlots::new(names.len()));
        let source = Self {
            names: non_empty_names(names)?,
            backend: Backend::Archive(Arc::clone(&slots)),
        };
        Ok((source, TestArchiveSlots(slots)))
    }

    /// Every page's entry name, in reading order.
    pub fn names(&self) -> &PageNames {
        &self.names
    }

    /// Entry name of one page. For archives this includes the inner
    /// path; for directories it is the bare filename.
    pub fn name(&self, index: usize) -> Option<&str> {
        self.names.get(index).map(String::as_str)
    }

    /// The encoded bytes of one page. For an archive, waits until that
    /// page's slot is filled and borrows directly from the slot.
    pub fn bytes(&self, index: usize) -> PageRead<'_> {
        let Some(name) = self.names.get(index) else {
            return Err(Arc::new(eros::error!("no such page")));
        };
        match &self.backend {
            Backend::Directory(dir) => match fs::read(dir.join(name)) {
                Ok(bytes) => Ok(Cow::Owned(bytes)),
                Err(error) => Err(Arc::new(error.into())),
            },
            Backend::Archive(slots) => slots.get(index).map(Cow::Borrowed),
        }
    }

    #[cfg(test)]
    pub fn is_archive(&self) -> bool {
        matches!(&self.backend, Backend::Archive(_))
    }

    pub fn is_ready(&self, index: usize) -> bool {
        match &self.backend {
            Backend::Directory(_) => true,
            Backend::Archive(slots) => slots.is_ready(index),
        }
    }

    pub fn set_on_ready(&self, hook: Option<ReadyHook>) {
        if let Backend::Archive(slots) = &self.backend {
            slots.set_on_ready(hook);
        }
    }

    pub fn cancel(&self) {
        if let Backend::Archive(slots) = &self.backend {
            slots.cancel();
        }
    }

    pub fn archive_resident_bytes(&self) -> u64 {
        match &self.backend {
            Backend::Directory(_) => 0,
            Backend::Archive(slots) => {
                slots.resident_bytes.load(Ordering::Relaxed)
            }
        }
    }
}

/// `(MemAvailable, budget)` in bytes, or `None` if memory is unavailable.
fn memory_budget(reclaimable_bytes: u64) -> Option<(u64, u64)> {
    available_memory_bytes().map(|available_bytes| {
        let budget_bytes = available_bytes
            .saturating_add(reclaimable_bytes)
            .saturating_sub(MEMORY_RESERVE_BYTES);
        (available_bytes, budget_bytes)
    })
}

fn check_memory_budget(
    needed_bytes: u64,
    reclaimable_bytes: u64,
) -> eros::Result<()> {
    if let Some((available_bytes, budget_bytes)) =
        memory_budget(reclaimable_bytes)
        && needed_bytes > budget_bytes
    {
        eros::bail!(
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

fn non_empty_names(names: Vec<String>) -> eros::Result<PageNames> {
    let Some(names) = PageNames::new(names) else {
        eros::bail!("no image pages found");
    };
    Ok(names)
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

struct ListedEntry<Key> {
    name: String,
    unpacked_bytes: u64,
    /// Format-specific member handle preserved through the name sort.
    key: Key,
}

#[derive(Debug)]
struct ArchiveListing<Key> {
    names: PageNames,
    keys: Vec<Key>,
    unpacked_bytes: u64,
}

fn validated_listing<Key>(
    mut entries: Vec<ListedEntry<Key>>,
) -> eros::Result<ArchiveListing<Key>> {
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
        eros::bail!("duplicate entry name: {name}");
    }
    Ok(ArchiveListing {
        names: non_empty_names(names)?,
        keys,
        unpacked_bytes,
    })
}

/// Preallocation for a member whose header claims `expected_bytes`; capped
/// so a lying header cannot commit memory up front.
fn preallocated_capacity(expected_bytes: u64) -> usize {
    usize::try_from(expected_bytes)
        .unwrap_or(MAX_PREALLOCATED_BYTES)
        .min(MAX_PREALLOCATED_BYTES)
}

fn read_member(
    member: &mut (impl Read + ?Sized),
    expected_bytes: u64,
    cancel: &AtomicBool,
) -> eros::Result<Box<[u8]>> {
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
        cancel,
    };
    reader.read_to_end(&mut bytes)?;
    let elapsed = started.elapsed();
    if elapsed >= SLOW_MEMBER_READ_THRESHOLD {
        tracing::debug!(
            bytes = bytes.len(),
            elapsed = ?elapsed,
            "slow member read"
        );
    }
    Ok(bytes.into_boxed_slice())
}

/// The thread detaches when its handle drops, so quitting proceeds
/// immediately; a failed spawn answers every page with the spawn error.
fn spawn_materialize(
    slots: &Arc<ArchiveSlots>,
    body: impl FnOnce(&Arc<ArchiveSlots>) -> eros::Result<()> + Send + 'static,
) {
    use std::thread::Builder;
    use std::time::Instant;

    use rustfs_mimalloc::MiMalloc;

    let thread_slots = Arc::clone(slots);
    let spawned =
        Builder::new().name("cy-unpack".into()).spawn(move || {
            let started = Instant::now();
            let verdict =
                match catch_panic("unpack", || body(&thread_slots)) {
                    Ok(()) => Ok(()),
                    Err(reason) => {
                        tracing::warn!(%reason, "unpack pass ended early");
                        Err(Arc::new(reason))
                    }
                };
            tracing::debug!(
                elapsed = ?started.elapsed(),
                ok = verdict.is_ok(),
                "unpack pass ended"
            );
            thread_slots.finish(verdict);
            MiMalloc::collect(true);
            MiMalloc::arenas_purge();
        });
    if let Err(error) = spawned {
        tracing::warn!(?error, "could not start the unpack thread");
        let error: Arc<ErrorUnion> = Arc::new(error.into());
        slots.finish(Err(error));
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use proptest::collection;
    use proptest::prelude::Strategy;
    use tempfile::TempDir;

    use super::*;

    const MIXED_SEVENZ_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mixed_pages.7z"
    );
    const TWO_SEVENZ_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/two_pages.7z"
    );
    const MIXED_RAR_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mixed_pages.rar"
    );
    const TWO_PAGES_CBR_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/two_pages.cbr"
    );
    const STORED_RAR_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/stored_pages.rar"
    );

    fn readable_page(source: &Source, index: usize) -> Vec<u8> {
        match source.bytes(index) {
            Ok(bytes) => bytes.into_owned(),
            Err(error) => panic!("page {index} failed: {error}"),
        }
    }

    fn unreadable_page(source: &Source, index: usize) -> Arc<ErrorUnion> {
        match source.bytes(index) {
            Err(error) => error,
            Ok(_) => panic!("page {index} succeeded"),
        }
    }

    fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
        use std::io::Write as _;

        use zip::CompressionMethod;
        use zip::ZipWriter;
        use zip::write::SimpleFileOptions;

        let file = File::create(path).expect("zip creates");
        let mut zip = ZipWriter::new(file);
        let options = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Stored);
        for (name, bytes) in entries {
            zip.start_file(*name, options).expect("entry starts");
            zip.write_all(bytes).expect("entry writes");
        }
        zip.finish().expect("zip finishes");
    }

    fn failed_page(message: &'static str) -> Arc<ErrorUnion> {
        use eros::MsgError;

        Arc::new(ErrorUnion::new(MsgError::from_static(message)))
    }

    #[test]
    fn a_failed_pass_answers_only_unfilled_pages() {
        let good: Box<[u8]> = b"a".as_slice().into();
        let good_ptr = good.as_ptr();
        let bad = failed_page("bad page");
        let fatal = failed_page("stream broke");
        let slots = ArchiveSlots::new(3);
        slots.fill(0, Ok(good));
        slots.fill(1, Err(Arc::clone(&bad)));
        slots.finish(Err(Arc::clone(&fatal)));
        assert!(
            matches!(slots.get(0), Ok(bytes) if bytes.as_ptr() == good_ptr && bytes.len() == 1)
        );
        assert!(
            matches!(slots.get(1), Err(error) if Arc::ptr_eq(&error, &bad))
        );
        assert!(
            matches!(slots.get(2), Err(error) if Arc::ptr_eq(&error, &fatal))
        );

        let whole = ArchiveSlots::new(2);
        whole.fill(0, Ok(b"a".as_slice().into()));
        whole.finish(Ok(()));
        let missed = whole.get(1).expect_err("missed slot must fail");
        assert!(missed.to_string().contains("missing archive entry"));
    }

    #[test]
    fn a_panicking_materializer_answers_unfilled_pages() {
        let slots = Arc::new(ArchiveSlots::new(2));
        spawn_materialize(&slots, |slots| {
            slots.fill(0, Ok(b"a".as_slice().into()));
            panic!("boom");
        });
        assert_eq!(slots.get(0).unwrap(), b"a");
        let Err(error) = slots.get(1) else {
            panic!("the unfilled page takes the panic verdict");
        };
        assert!(error.to_string().contains("boom"));
    }

    #[test]
    fn archive_slots_serve_filled_pages_before_pass_ends() {
        use std::sync::mpsc;

        let slots = Arc::new(ArchiveSlots::new(2));
        let (release_sender, release_receiver) = mpsc::channel();
        spawn_materialize(&slots, move |slots| {
            slots.fill(0, Ok(b"first".as_slice().into()));
            release_receiver.recv().expect("gate releases slot 1");
            slots.fill(1, Ok(b"second".as_slice().into()));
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

    #[test]
    fn sevenz_materializes_once_and_drains_non_page_members() {
        use crate::image::pixels::Format;

        let source = Source::open(Path::new(MIXED_SEVENZ_FIXTURE))
            .expect("7z opens");
        let page_count = source.names().count().get();
        assert_eq!(page_count, 2);
        let mut pages = Vec::new();
        for index in 0..page_count {
            let name = source.name(index).expect("page listed");
            let bytes = source.bytes(index).expect("page materialized");
            let page =
                codec::decode(&bytes, name).expect("fixture page decodes");
            assert_eq!(page.format(), Format::Png);
            pages.push(bytes.into_owned());
        }
        let [first, second] = pages.as_slice() else {
            panic!("two pages listed");
        };
        assert_ne!(first, second);
    }

    #[test]
    fn dir_listing_and_read() {
        let dir = TempDir::new().expect("create temp dir");
        for (name, body) in [
            ("c10.png", b"page-c10".as_slice()),
            ("c2.png", b"page-c2".as_slice()),
            ("c1.png", b"page-c1".as_slice()),
            ("cover.PNG", b"page-cover".as_slice()),
            ("CG01.png", b"page-cg01".as_slice()),
            ("notes.txt", b"not a page".as_slice()),
        ] {
            fs::write(dir.path().join(name), body).expect("write entry");
        }
        let source = Source::open(dir.path()).expect("dir opens");
        assert_eq!(
            source.names,
            ["c1.png", "c2.png", "c10.png", "CG01.png", "cover.PNG"]
        );
        assert_eq!(source.names().count().get(), 5);
        assert_eq!(source.name(2), Some("c10.png"));
        assert!(!source.is_archive());
        assert!(
            matches!(source.bytes(1), Ok(read) if read.as_ref() == b"page-c2")
        );
    }

    #[cfg(unix)]
    #[test]
    fn dir_listing_follows_symlinks_and_skips_broken_entries() {
        use std::os::unix::fs as unix_fs;

        let target_dir = TempDir::new().expect("create temp dir");
        let target_bytes = b"symlink-target-payload";
        fs::write(target_dir.path().join("real.png"), target_bytes)
            .expect("write real.png");
        let nested_dir = target_dir.path().join("subdir");
        fs::create_dir_all(&nested_dir).expect("nested dir creates");

        let book = TempDir::new().expect("create temp dir");
        unix_fs::symlink(
            target_dir.path().join("real.png"),
            book.path().join("page.png"),
        )
        .expect("file symlink creates");
        unix_fs::symlink(
            target_dir.path().join("missing.png"),
            book.path().join("broken.png"),
        )
        .expect("broken symlink creates");
        unix_fs::symlink(&nested_dir, book.path().join("subdir.png"))
            .expect("dir symlink creates");

        let source = Source::open(book.path()).expect("dir opens");
        assert_eq!(source.names, ["page.png"]);
        assert_eq!(
            source.bytes(0).expect("symlinked page reads").as_ref(),
            target_bytes.as_slice()
        );
    }

    #[test]
    fn zip_listing_and_read() {
        let dir = TempDir::new().expect("create temp dir");
        let zip_path = dir.path().join("book.cbz");
        write_zip(
            &zip_path,
            &[
                ("b/010.png", b"zip-page-010"),
                ("b/002.png", b"zip-page-002"),
                ("b/020.png", b"zip-page-020"),
                ("b/deep/005.png", b"zip-page-005"),
                ("b/z.png", b"zip-page-z"),
                ("b/info.txt", b"skip me"),
            ],
        );
        let source = Source::open(&zip_path).expect("zip opens");
        assert_eq!(
            source.names,
            [
                "b/002.png",
                "b/010.png",
                "b/020.png",
                "b/z.png",
                "b/deep/005.png",
            ]
        );
        let page = readable_page(&source, 1);
        assert_eq!(page, b"zip-page-010");
    }

    #[test]
    fn zip_corruption_stays_page_local() {
        use std::io::Error as IoError;

        let dir = TempDir::new().expect("create temp dir");
        let zip_path = dir.path().join("book.cbz");
        let pages: [&[u8]; 3] = [
            b"cryslen-stored-page-0",
            b"cryslen-stored-page-1",
            b"cryslen-stored-page-2",
        ];
        write_zip(
            &zip_path,
            &[
                ("000.png", pages[0]),
                ("001.png", pages[1]),
                ("002.png", pages[2]),
            ],
        );
        {
            let mut book = fs::read(&zip_path).unwrap();
            let needle = pages[1];
            let payload = book
                .windows(needle.len())
                .position(|window| window == needle)
                .expect("stored payload lies verbatim in the file");
            *book
                .get_mut(payload)
                .expect("offset points into the file") ^= 0xff;
            let mut headers = book
                .windows(4)
                .enumerate()
                .filter(|(_, bytes)| *bytes == b"PK\x03\x04")
                .map(|(offset, _)| offset);
            headers.next().expect("first local header");
            headers.next().expect("second local header");
            let third = headers.next().expect("third local header");
            *book.get_mut(third).expect("offset points into the file") ^=
                0xff;
            fs::write(&zip_path, &book).unwrap();
        }

        let source = Source::open(&zip_path)
            .expect("the central directory still opens the book");
        let failure = unreadable_page(&source, 1);
        let read_error = failure
            .downcast_inner_ref::<IoError>()
            .expect("a corrupt member settles as an io error");
        assert_eq!(read_error.kind(), ErrorKind::InvalidData);
        unreadable_page(&source, 2);
        assert_eq!(readable_page(&source, 0), pages[0]);
    }

    #[test]
    fn rar_versions_materialize_solid_pages() {
        let expected =
            Source::open(Path::new(TWO_SEVENZ_FIXTURE)).expect("7z opens");
        for (fixture, expected_names) in [
            (MIXED_RAR_FIXTURE, ["p1.png", "p2.png"]),
            (TWO_PAGES_CBR_FIXTURE, ["p1.png", "p2.png"]),
        ] {
            let source =
                Source::open(Path::new(fixture)).unwrap_or_else(|error| {
                    panic!("{fixture} opens: {error}")
                });
            assert_eq!(source.names, expected_names, "{fixture}");
            for index in 0..expected_names.len() {
                assert_eq!(
                    readable_page(&source, index),
                    readable_page(&expected, index),
                    "{fixture} page {index}"
                );
            }
        }
    }

    #[test]
    fn rar_corruption_stays_page_local() {
        let dir = TempDir::new().expect("create temp dir");
        let rar_path = dir.path().join("book.rar");
        let mut book =
            fs::read(STORED_RAR_FIXTURE).expect("fixture reads");
        let needle = b"cryslen-stored-page-1";
        let payload = book
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("stored payload lies verbatim in the file");
        *book.get_mut(payload).expect("offset points into the file") ^=
            0xff;
        fs::write(&rar_path, &book).expect("corrupt rar writes");

        let source =
            Source::open(&rar_path).expect("headers still open the book");
        assert_eq!(readable_page(&source, 0), b"cryslen-stored-page-0");
        unreadable_page(&source, 1);
        assert_eq!(readable_page(&source, 2), b"cryslen-stored-page-2");
    }

    #[test]
    fn open_errors() {
        use std::io::Error as IoError;

        let missing = Source::open(Path::new("/nonexistent-cryslen-dir"))
            .expect_err("a missing path must refuse");
        assert!(missing.to_string().contains("not found"));
        let empty_dir = TempDir::new().expect("create temp dir");
        let empty = Source::open(empty_dir.path())
            .expect_err("an empty directory must refuse");
        assert!(empty.to_string().contains("no image pages found"));
        let dir = TempDir::new().expect("create temp dir");
        fs::write(dir.path().join("book.tar"), b"not really a tar")
            .expect("write book.tar");
        let unsupported = Source::open(&dir.path().join("book.tar"))
            .expect_err("an unsupported extension must refuse");
        assert!(unsupported.to_string().contains("unsupported source"));
        fs::write(dir.path().join("plain.txt"), b"not a directory")
            .expect("write plain.txt");
        let under_file =
            Source::open(&dir.path().join("plain.txt").join("page.png"))
                .expect_err("a path under a regular file must fail as io");
        assert!(under_file.downcast_inner_ref::<IoError>().is_some());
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
