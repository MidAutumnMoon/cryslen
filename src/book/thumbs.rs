//! Shared thumbnail store (`$XDG_CACHE_HOME/cryslen/thumbs-v1.redb`).
//! Opened once per app as `ThumbStore`; each open book creates a
//! lightweight `ThumbHandle` handle shared between UI reads and worker writes.

use std::collections::BTreeMap;
use std::collections::HashSet;
use std::fs;
use std::fs::File;
use std::io::ErrorKind;
use std::ops::RangeInclusive;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;
use std::time::SystemTime;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use parking_lot::Mutex;
use redb::Database;
use redb::Error as RedbError;
use redb::ReadOnlyTable;
use redb::ReadTransaction;
use redb::ReadableDatabase as _;
use redb::ReadableTable as _;
use redb::Table;
use redb::TableDefinition;

use crate::image::pixels::EncodedThumb;
use crate::image::pixels::Format;
use crate::image::pixels::ThumbImage;
use crate::image::resample;

const THUMB_PACK_CAP_BYTES: u64 = 512 * 1024 * 1024;
const THUMB_PACK_PRUNE_NUMERATOR: u64 = 4;
const THUMB_PACK_PRUNE_DENOMINATOR: u64 = 5;
const FLUSH_ENTRY_THRESHOLD: usize = 32;
const FLUSH_IDLE_DELAY: Duration = Duration::from_millis(250);

const THUMB_DATABASE_FILENAME: &str = "thumbs-v1.redb";
const THUMB_DATABASE_CACHE_BYTES: usize = 8 * 1024 * 1024;
const THUMB_DATABASE_FILE_MODE: u32 = 0o600;

type StoredThumb<'bytes> = (u32, u32, u8, &'bytes [u8]);

const BOOKS_TABLE: TableDefinition<'_, [u8; 16], (u64, u64)> =
    TableDefinition::new("books");
const THUMBS_TABLE: TableDefinition<'_, ([u8; 16], u32), StoredThumb<'_>> =
    TableDefinition::new("thumbs");

type BookKey = [u8; 16];
type PendingKey = (BookKey, usize);
type PendingMap = BTreeMap<PendingKey, Arc<EncodedThumb>>;
type PendingItem = (PendingKey, Arc<EncodedThumb>);

struct ThumbStorage {
    database: Database,
    pending: Mutex<PendingMap>,
}

enum ThumbEvent {
    Touch {
        book_key: BookKey,
        now_secs: u64,
    },
    Write,
    #[cfg(test)]
    Flush {
        now_secs: u64,
        cap_bytes: u64,
        done: Sender<()>,
    },
}

struct ThumbWriter {
    storage: Arc<ThumbStorage>,
    events: Option<Sender<ThumbEvent>>,
    worker: Option<JoinHandle<()>>,
}

impl ThumbWriter {
    fn send(&self, event: ThumbEvent) {
        if let Some(events) = &self.events {
            let _sent = events.send(event);
        }
    }
}

impl Drop for ThumbWriter {
    fn drop(&mut self) {
        drop(self.events.take());
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            tracing::warn!("thumb writer thread panicked");
        }
    }
}

/// Shared `redb` handle kept open for the lifetime of the app.
pub struct ThumbStore {
    writer: Arc<ThumbWriter>,
}

impl ThumbStore {
    pub fn open() -> Option<Self> {
        let root = default_cache_dir()?;
        Self::open_dir(&root)
    }

    #[cfg(test)]
    pub fn open_at(root: &Path) -> Option<Self> {
        Self::open_dir(root)
    }

    fn open_dir(root: &Path) -> Option<Self> {
        use std::thread::Builder;

        if make_dir(root).is_none() {
            tracing::warn!(root = %root.display(), "thumb pack disabled");
            return None;
        }
        let database_path = root.join(THUMB_DATABASE_FILENAME);
        let database = open_or_recreate(&database_path)?;
        let storage = Arc::new(ThumbStorage {
            database,
            pending: Mutex::new(BTreeMap::new()),
        });
        let (event_sender, event_receiver) =
            crossbeam_channel::unbounded();
        let worker_storage = Arc::clone(&storage);
        let worker = match Builder::new()
            .name(String::from("cy-thumbs"))
            .spawn(move || {
                writer_loop(&worker_storage, &event_receiver);
            }) {
            Ok(worker) => worker,
            Err(error) => {
                tracing::warn!(%error, "thumb writer spawn failed");
                return None;
            }
        };
        Some(Self {
            writer: Arc::new(ThumbWriter {
                storage,
                events: Some(event_sender),
                worker: Some(worker),
            }),
        })
    }

    pub fn open_book(
        &self,
        path: &Path,
        archive: bool,
        names: &[String],
    ) -> Option<ThumbHandle> {
        let key = book_key(path, archive, names)?;
        self.open_book_key(key, names.len())
    }

    #[cfg(test)]
    pub fn open_book_with_key(
        &self,
        book_key: BookKey,
        page_count: usize,
    ) -> Option<ThumbHandle> {
        self.open_book_key(book_key, page_count)
    }

    fn open_book_key(
        &self,
        book_key: BookKey,
        page_count: usize,
    ) -> Option<ThumbHandle> {
        let (mut available, existing_last_used) =
            scan_book(&self.writer.storage.database, book_key, page_count)
                .inspect_err(|error| {
                    tracing::warn!(%error, "thumb pack scan failed");
                })
                .ok()?;
        {
            let pending = self.writer.storage.pending.lock();
            for (&(_, page), _) in
                pending.range((book_key, 0)..=(book_key, usize::MAX))
            {
                if let Some(slot) = available.get_mut(page) {
                    *slot = true;
                }
            }
        }
        let warm = available.iter().filter(|&&hit| hit).count();
        tracing::debug!(warm, total = page_count, "thumb pack opened");
        let now_secs = now_unix_secs();
        if existing_last_used
            .is_some_and(|last_used| last_used != now_secs)
        {
            self.writer.send(ThumbEvent::Touch { book_key, now_secs });
        }
        let available =
            available.into_iter().map(AtomicBool::new).collect();
        Some(ThumbHandle {
            writer: Arc::clone(&self.writer),
            book_key,
            available,
        })
    }
}

/// Per-book view into [`ThumbStore`]; writes serialize through `cy-thumbs`.
pub struct ThumbHandle {
    writer: Arc<ThumbWriter>,
    book_key: BookKey,
    available: Box<[AtomicBool]>,
}

impl ThumbHandle {
    pub fn has(&self, page: usize) -> bool {
        self.available
            .get(page)
            .is_some_and(|slot| slot.load(Ordering::Acquire))
    }

    #[must_use = "decodes a fresh thumbnail without caching it"]
    pub fn load(&self, page: usize) -> Option<ThumbImage> {
        if !self.has(page) {
            return None;
        }
        let pending = self
            .writer
            .storage
            .pending
            .lock()
            .get(&(self.book_key, page))
            .cloned();
        if let Some(pending) = pending {
            return resample::decode_thumb(
                pending.page_dims,
                pending.format,
                &pending.webp,
            )
            .inspect_err(|error| {
                tracing::debug!(%error, "thumb webp decode failed");
            })
            .ok();
        }
        let page_u32 = u32::try_from(page).ok()?;
        let read_transaction =
            self.writer.storage.database.begin_read().ok()?;
        let table = read_transaction.open_table(THUMBS_TABLE).ok()?;
        let entry = table.get((self.book_key, page_u32)).ok()??;
        let (page_width, page_height, format_tag, webp) = entry.value();
        let format = Format::from_repr(format_tag)?;
        resample::decode_thumb((page_width, page_height), format, webp)
            .inspect_err(|error| {
                tracing::debug!(%error, "thumb webp decode failed");
            })
            .ok()
    }

    pub fn record(&self, page: usize, thumb: EncodedThumb) {
        let Some(slot) = self.available.get(page) else {
            return;
        };
        if slot.load(Ordering::Acquire) {
            return;
        }
        let mut pending = self.writer.storage.pending.lock();
        if slot.load(Ordering::Relaxed) {
            return;
        }
        pending.insert((self.book_key, page), Arc::new(thumb));
        // Publish after insert so `has(page)` guarantees presence in RAM or redb.
        slot.store(true, Ordering::Release);
        drop(pending);
        self.writer.send(ThumbEvent::Write);
    }

    #[cfg(test)]
    pub fn flush(&self) {
        self.flush_with(now_unix_secs(), THUMB_PACK_CAP_BYTES);
    }

    #[cfg(test)]
    fn flush_with(&self, now_secs: u64, cap_bytes: u64) {
        let (done_sender, done_receiver) = crossbeam_channel::bounded(0);
        self.writer.send(ThumbEvent::Flush {
            now_secs,
            cap_bytes,
            done: done_sender,
        });
        let _flushed = done_receiver.recv();
    }
}

fn writer_loop(storage: &ThumbStorage, events: &Receiver<ThumbEvent>) {
    use crossbeam_channel::RecvTimeoutError;

    let mut touches: BTreeMap<BookKey, u64> = BTreeMap::new();
    let mut pruned_books: HashSet<BookKey> = HashSet::new();
    let mut writes_since_flush = 0_usize;
    let mut deadline: Option<Instant> = None;

    loop {
        let event = if touches.is_empty() && writes_since_flush == 0 {
            if let Ok(event) = events.recv() {
                event
            } else {
                flush_pending(
                    storage,
                    &mut touches,
                    &mut pruned_books,
                    now_unix_secs(),
                    THUMB_PACK_CAP_BYTES,
                );
                return;
            }
        } else {
            let flush_deadline = *deadline
                .get_or_insert_with(|| Instant::now() + FLUSH_IDLE_DELAY);
            match events.recv_deadline(flush_deadline) {
                Ok(event) => event,
                Err(RecvTimeoutError::Timeout) => {
                    flush_pending(
                        storage,
                        &mut touches,
                        &mut pruned_books,
                        now_unix_secs(),
                        THUMB_PACK_CAP_BYTES,
                    );
                    writes_since_flush = 0;
                    deadline = None;
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    flush_pending(
                        storage,
                        &mut touches,
                        &mut pruned_books,
                        now_unix_secs(),
                        THUMB_PACK_CAP_BYTES,
                    );
                    return;
                }
            }
        };

        match event {
            ThumbEvent::Touch { book_key, now_secs } => {
                touches.insert(book_key, now_secs);
            }
            ThumbEvent::Write => {
                writes_since_flush = writes_since_flush.saturating_add(1);
                if writes_since_flush >= FLUSH_ENTRY_THRESHOLD {
                    flush_pending(
                        storage,
                        &mut touches,
                        &mut pruned_books,
                        now_unix_secs(),
                        THUMB_PACK_CAP_BYTES,
                    );
                    writes_since_flush = 0;
                    deadline = None;
                }
            }
            #[cfg(test)]
            ThumbEvent::Flush {
                now_secs,
                cap_bytes,
                done,
            } => {
                flush_pending(
                    storage,
                    &mut touches,
                    &mut pruned_books,
                    now_secs,
                    cap_bytes,
                );
                writes_since_flush = 0;
                deadline = None;
                drop(done);
            }
        }
    }
}

fn flush_pending(
    storage: &ThumbStorage,
    touches: &mut BTreeMap<BookKey, u64>,
    pruned_books: &mut HashSet<BookKey>,
    now_secs: u64,
    cap_bytes: u64,
) {
    use std::collections::btree_map::Entry;
    use std::mem;

    let items: Vec<PendingItem> = storage
        .pending
        .lock()
        .iter()
        .map(|(&key, thumb)| (key, Arc::clone(thumb)))
        .collect();
    let pending_touches = mem::take(touches);
    if items.is_empty() && pending_touches.is_empty() {
        return;
    }
    if let Err(error) = commit_pending(
        &storage.database,
        &pending_touches,
        &items,
        pruned_books,
        now_secs,
        cap_bytes,
    ) {
        tracing::warn!(%error, "thumb pack flush failed");
        return;
    }
    let mut pending = storage.pending.lock();
    for (key, thumb) in items {
        if let Entry::Occupied(entry) = pending.entry(key)
            && Arc::ptr_eq(entry.get(), &thumb)
        {
            entry.remove();
        }
    }
}

fn commit_pending(
    database: &Database,
    touches: &BTreeMap<BookKey, u64>,
    items: &[PendingItem],
    pruned_books: &mut HashSet<BookKey>,
    now_secs: u64,
    cap_bytes: u64,
) -> Result<(), RedbError> {
    let mut newly_pruned = Vec::new();
    let write_transaction = database.begin_write()?;
    {
        let mut books_table = write_transaction.open_table(BOOKS_TABLE)?;
        let mut thumbs_table =
            write_transaction.open_table(THUMBS_TABLE)?;

        for (&book_key, &touch_secs) in touches {
            let existing =
                books_table.get(book_key)?.map(|guard| guard.value());
            if let Some((last_used, total_bytes)) = existing
                && last_used != touch_secs
            {
                books_table.insert(book_key, (touch_secs, total_bytes))?;
            }
        }

        let force_prune = cap_bytes != THUMB_PACK_CAP_BYTES;
        for book_items in
            items.chunk_by(|((left_book, _), _), ((right_book, _), _)| {
                left_book == right_book
            })
        {
            let Some(&((book_key, _), _)) = book_items.first() else {
                continue;
            };
            let mut book_bytes =
                books_table.get(book_key)?.map_or(0, |existing| {
                    let (_last_used_secs, existing_bytes) =
                        existing.value();
                    existing_bytes
                });

            for ((_, page), thumb) in book_items {
                let Ok(page_u32) = u32::try_from(*page) else {
                    continue;
                };
                let new_bytes = thumb.webp.len() as u64;
                let previous_bytes = thumbs_table
                    .insert(
                        (book_key, page_u32),
                        (
                            thumb.page_dims.0,
                            thumb.page_dims.1,
                            thumb.format as u8,
                            thumb.webp.as_slice(),
                        ),
                    )?
                    .map_or(0, |previous| {
                        let (_, _, _, previous_webp) = previous.value();
                        previous_webp.len() as u64
                    });
                book_bytes = book_bytes
                    .saturating_add(new_bytes)
                    .saturating_sub(previous_bytes);
            }

            books_table.insert(book_key, (now_secs, book_bytes))?;

            if force_prune || !pruned_books.contains(&book_key) {
                prune_old_books(
                    &mut books_table,
                    &mut thumbs_table,
                    book_key,
                    cap_bytes,
                )?;
                newly_pruned.push(book_key);
            }
        }
    }
    write_transaction.commit()?;
    pruned_books.extend(newly_pruned);
    Ok(())
}

fn open_or_recreate(path: &Path) -> Option<Database> {
    let file = open_regular_file(path)?;
    let error = match open_and_verify(file) {
        Ok(db) => return Some(db),
        Err(error) => error,
    };
    tracing::warn!(
        path = %path.display(),
        %error,
        "recreating corrupt or outdated thumb pack"
    );
    if let Err(remove_error) = fs::remove_file(path)
        && remove_error.kind() != ErrorKind::NotFound
    {
        tracing::warn!(
            path = %path.display(),
            error = %remove_error,
            "cannot remove thumb pack"
        );
        return None;
    }
    let fresh_file = open_regular_file(path)?;
    open_and_verify(fresh_file)
        .inspect_err(|retry_error| {
            tracing::warn!(
                path = %path.display(),
                error = %retry_error,
                "thumb pack disabled after recreate"
            );
        })
        .ok()
}

fn open_regular_file(path: &Path) -> Option<File> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt as _;

    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() || !metadata.is_file() {
                tracing::warn!(
                    path = %path.display(),
                    "thumb pack path is not a regular file"
                );
                return None;
            }
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "thumb pack disabled");
            return None;
        }
    }

    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(THUMB_DATABASE_FILE_MODE)
        .open(path)
        .inspect_err(|error| {
            tracing::warn!(path = %path.display(), %error, "thumb pack disabled");
        })
        .ok()
}

fn open_and_verify(file: File) -> Result<Database, RedbError> {
    use redb::Builder;
    use redb::ConcurrencyMode;
    use redb::backends::FileBackend;

    let database = Builder::new()
        .set_cache_size(THUMB_DATABASE_CACHE_BYTES)
        .set_concurrency_mode(ConcurrencyMode::MultiWriter)
        .create_with_backend(FileBackend::new(file))?;
    {
        let read_transaction = database.begin_read()?;
        let _books = open_if_exists(&read_transaction, BOOKS_TABLE)?;
        let _thumbs = open_if_exists(&read_transaction, THUMBS_TABLE)?;
    }
    Ok(database)
}

fn scan_book(
    database: &Database,
    book_key: [u8; 16],
    page_count: usize,
) -> Result<(Vec<bool>, Option<u64>), RedbError> {
    let mut persisted = vec![false; page_count];
    let read_transaction = database.begin_read()?;
    let books = open_if_exists(&read_transaction, BOOKS_TABLE)?;
    let thumbs = open_if_exists(&read_transaction, THUMBS_TABLE)?;
    let last_used = if let (Some(books), Some(thumbs)) = (books, thumbs)
        && let Some(row) = books.get(book_key)?
    {
        for entry in thumbs.range(book_thumb_range(book_key))? {
            let (key, _) = entry?;
            let (_, page_index) = key.value();
            if let Some(slot) = persisted.get_mut(page_index as usize) {
                *slot = true;
            }
        }
        let (last_used_secs, _) = row.value();
        Some(last_used_secs)
    } else {
        None
    };
    Ok((persisted, last_used))
}

fn open_if_exists<Key, Value>(
    read_transaction: &ReadTransaction,
    definition: TableDefinition<'_, Key, Value>,
) -> Result<Option<ReadOnlyTable<Key, Value>>, RedbError>
where
    Key: redb::Key + 'static,
    Value: redb::Value + 'static,
{
    use redb::TableError;

    match read_transaction.open_table(definition) {
        Ok(table) => Ok(Some(table)),
        Err(TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

const fn book_thumb_range(
    book_key: [u8; 16],
) -> RangeInclusive<([u8; 16], u32)> {
    (book_key, 0)..=(book_key, u32::MAX)
}

fn prune_old_books(
    books_table: &mut Table<'_, [u8; 16], (u64, u64)>,
    thumbs_table: &mut Table<'_, ([u8; 16], u32), StoredThumb<'_>>,
    keep_key: [u8; 16],
    cap_bytes: u64,
) -> Result<(), RedbError> {
    let mut entries = Vec::new();
    let mut total_bytes = 0_u64;
    for entry in books_table.iter()? {
        let (key_guard, value_guard) = entry?;
        let key = key_guard.value();
        let (last_used_secs, book_bytes) = value_guard.value();
        total_bytes = total_bytes.saturating_add(book_bytes);
        entries.push((last_used_secs, key, book_bytes));
    }
    if total_bytes <= cap_bytes {
        return Ok(());
    }
    entries.sort_unstable();
    let target_bytes = cap_bytes
        .checked_div(THUMB_PACK_PRUNE_DENOMINATOR)
        .map_or(cap_bytes, |fifth| {
            fifth.saturating_mul(THUMB_PACK_PRUNE_NUMERATOR)
        });
    let mut removed_count = 0_u64;
    for (_, victim_key, victim_bytes) in entries {
        if total_bytes <= target_bytes {
            break;
        }
        if victim_key == keep_key {
            continue;
        }
        thumbs_table
            .retain_in(book_thumb_range(victim_key), |_, _| false)?;
        books_table.remove(victim_key)?;
        total_bytes = total_bytes.saturating_sub(victim_bytes);
        removed_count += 1;
    }
    tracing::debug!(
        removed = removed_count,
        total_bytes,
        cap_bytes,
        "thumb pack prune"
    );
    Ok(())
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn default_cache_dir() -> Option<PathBuf> {
    use std::env;

    if let Some(xdg_cache_home) = env::var_os("XDG_CACHE_HOME")
        && !xdg_cache_home.is_empty()
    {
        let path = PathBuf::from(xdg_cache_home);
        if path.is_absolute() {
            return Some(path.join("cryslen"));
        }
    }
    let home = env::var_os("HOME")?;
    if home.is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join(".cache").join("cryslen"))
}

#[expect(
    clippy::little_endian_bytes,
    reason = "book_key hashes metadata fields in fixed little-endian order"
)]
fn book_key(
    path: &Path,
    archive: bool,
    names: &[String],
) -> Option<[u8; 16]> {
    use crate::book::catalog;
    use xxhash_rust::xxh3::Xxh3;

    const KEY_FIELD_SEPARATOR: &[u8] = b"\0";
    const ENTRY_METADATA_PRESENT_TAG: &[u8] = &[1];
    const ENTRY_METADATA_MISSING_TAG: &[u8] = &[0];

    let normalized = catalog::normalize_path(path);
    let metadata = fs::metadata(&normalized).ok()?;
    let modified = metadata
        .modified()
        .ok()?
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();

    let mut hasher = Xxh3::new();
    hasher.update(if archive {
        b"archive".as_slice()
    } else {
        b"dir".as_slice()
    });
    hasher.update(KEY_FIELD_SEPARATOR);
    hasher.update(normalized.as_os_str().as_encoded_bytes());
    hasher.update(KEY_FIELD_SEPARATOR);
    if archive {
        hasher.update(&metadata.len().to_le_bytes());
    }
    hasher.update(&modified.as_secs().to_le_bytes());
    hasher.update(&modified.subsec_nanos().to_le_bytes());
    hasher.update(&(names.len() as u64).to_le_bytes());
    for name in names {
        hasher.update(name.as_bytes());
        hasher.update(KEY_FIELD_SEPARATOR);
        if !archive {
            match fs::metadata(normalized.join(name)) {
                Ok(entry_metadata) => {
                    let entry_modified = entry_metadata
                        .modified()
                        .ok()
                        .and_then(|time| {
                            time.duration_since(SystemTime::UNIX_EPOCH)
                                .ok()
                        })
                        .unwrap_or_default();
                    hasher.update(ENTRY_METADATA_PRESENT_TAG);
                    hasher.update(&entry_metadata.len().to_le_bytes());
                    hasher.update(&entry_modified.as_secs().to_le_bytes());
                    hasher.update(
                        &entry_modified.subsec_nanos().to_le_bytes(),
                    );
                }
                Err(_) => {
                    hasher.update(ENTRY_METADATA_MISSING_TAG);
                }
            }
        }
    }
    Some(hasher.digest128().to_le_bytes())
}

fn make_dir(path: &Path) -> Option<()> {
    use std::fs::DirBuilder;
    use std::os::unix::fs::DirBuilderExt as _;

    const CACHE_DIR_MODE: u32 = 0o700;

    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            let usable =
                metadata.is_dir() && !metadata.file_type().is_symlink();
            return usable.then_some(());
        }
        Err(error) => {
            if error.kind() != ErrorKind::NotFound {
                return None;
            }
        }
    }
    DirBuilder::new()
        .recursive(true)
        .mode(CACHE_DIR_MODE)
        .create(path)
        .ok()?;
    let metadata = fs::symlink_metadata(path).ok()?;
    (metadata.is_dir() && !metadata.file_type().is_symlink()).then_some(())
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::image::pixels::EncodedThumb;
    use crate::testkit;

    fn open_temp_store() -> (TempDir, PathBuf, ThumbStore) {
        let dir = TempDir::new().expect("temp dir");
        let root = dir.path().join("cache");
        let store = ThumbStore::open_at(&root).expect("store");
        (dir, root, store)
    }

    fn sample_thumb(
        width: u32,
        height: u32,
    ) -> (EncodedThumb, ThumbImage) {
        let encoded =
            resample::derive_thumb(&testkit::rgba_page(width, height))
                .expect("thumb");
        let decoded = resample::decode_thumb(
            encoded.page_dims,
            encoded.format,
            &encoded.webp,
        )
        .expect("decoded thumb");
        (encoded, decoded)
    }

    #[test]
    fn thumb_pack_records_dedups_flushes_and_rejects_file_root() {
        let (_dir, root, store) = open_temp_store();
        let (thumb_a, expected_a) = sample_thumb(16, 12);
        let (thumb_b, _) = sample_thumb(24, 10);

        let pack =
            store.open_book_with_key([0x33; 16], 4).expect("book pack");
        pack.record(0, thumb_a);
        pack.record(2, thumb_b.clone());
        pack.record(0, thumb_b);
        assert!(pack.has(0));
        assert_eq!(pack.load(0), Some(expected_a.clone()));
        pack.flush_with(2, THUMB_PACK_CAP_BYTES);
        assert_eq!(pack.load(0), Some(expected_a));
        assert!(pack.load(1).is_none());

        let database_path = root.join(THUMB_DATABASE_FILENAME);
        assert!(ThumbStore::open_at(&database_path).is_none());
    }

    #[test]
    fn thumb_pack_shares_writes_across_store_handles() {
        let (_dir, root, store) = open_temp_store();
        let (thumb_b, expected_b) = sample_thumb(24, 10);
        let middle_key = [0x22; 16];

        let peer_store = ThumbStore::open_at(&root).expect("peer store");
        let middle_pack = peer_store
            .open_book_with_key(middle_key, 4)
            .expect("middle pack");
        middle_pack.record(1, thumb_b);
        middle_pack.flush_with(1, THUMB_PACK_CAP_BYTES);
        drop(middle_pack);

        let reopened = store
            .open_book_with_key(middle_key, 4)
            .expect("reopened pack");
        assert!(reopened.has(1));
        assert!(!reopened.has(0));
        assert_eq!(reopened.load(1), Some(expected_b));
    }

    fn flush_book(
        store: &ThumbStore,
        key: [u8; 16],
        pages: &[usize],
        thumb: &EncodedThumb,
        now_secs: u64,
        cap_bytes: u64,
    ) {
        let pack = store.open_book_with_key(key, 4).expect("book pack");
        for &page in pages {
            pack.record(page, thumb.clone());
        }
        pack.flush_with(now_secs, cap_bytes);
    }

    #[test]
    fn thumb_pack_prunes_oldest_book_under_byte_cap() {
        let (_dir, root, store) = open_temp_store();
        let (thumb_b, _) = sample_thumb(24, 10);
        let thumb_b_bytes = thumb_b.webp.len() as u64;
        let oldest_key = [0x33; 16];
        let middle_key = [0x22; 16];
        let newest_key = [0x11; 16];

        flush_book(
            &store,
            oldest_key,
            &[0, 2],
            &thumb_b,
            1,
            THUMB_PACK_CAP_BYTES,
        );
        flush_book(
            &store,
            middle_key,
            &[1],
            &thumb_b,
            2,
            THUMB_PACK_CAP_BYTES,
        );
        flush_book(
            &store,
            newest_key,
            &[0],
            &thumb_b,
            now_unix_secs(),
            3 * thumb_b_bytes,
        );
        drop(store);

        let check_store = ThumbStore::open_at(&root).expect("check store");
        assert!(
            !check_store
                .open_book_with_key(oldest_key, 4)
                .expect("check oldest")
                .has(0),
            "oldest book should be pruned"
        );
        assert!(
            check_store
                .open_book_with_key(middle_key, 4)
                .expect("check middle")
                .has(1),
            "newer middle book should survive"
        );
    }

    #[test]
    fn thumb_pack_recreates_corrupt_database() {
        let (_dir, root, store) = open_temp_store();
        let (thumb_b, _) = sample_thumb(24, 10);
        let key = [0x33; 16];

        let initial = store.open_book_with_key(key, 4).expect("pack");
        initial.record(0, thumb_b.clone());
        initial.flush();
        drop(initial);
        drop(store);

        let database_path = root.join(THUMB_DATABASE_FILENAME);
        fs::write(&database_path, b"corrupt-db-header")
            .expect("corrupt db");
        let recovered_store =
            ThumbStore::open_at(&root).expect("recovered store");
        let recovered = recovered_store
            .open_book_with_key(key, 4)
            .expect("recovered pack");
        assert!(!recovered.has(0));
        recovered.record(0, thumb_b);
        recovered.flush();
        assert!(recovered.load(0).is_some());
    }

    #[test]
    fn thumb_pack_migrates_legacy_tables() {
        const LEGACY_BOOKS_TABLE: TableDefinition<'_, [u8; 16], &[u8]> =
            TableDefinition::new("books");
        const LEGACY_THUMBS_TABLE: TableDefinition<
            '_,
            ([u8; 16], u32),
            &[u8],
        > = TableDefinition::new("thumbs");

        let dir = TempDir::new().expect("temp dir");
        let root = dir.path().join("cache");
        fs::create_dir_all(&root).expect("create cache dir");
        let database_path = root.join(THUMB_DATABASE_FILENAME);
        {
            let legacy =
                Database::create(&database_path).expect("legacy db");
            let write_transaction =
                legacy.begin_write().expect("legacy write");
            {
                write_transaction
                    .open_table(LEGACY_BOOKS_TABLE)
                    .expect("legacy books");
                write_transaction
                    .open_table(LEGACY_THUMBS_TABLE)
                    .expect("legacy thumbs");
            }
            write_transaction.commit().expect("legacy commit");
        }
        let (thumb_b, _) = sample_thumb(24, 10);
        let migrated_store =
            ThumbStore::open_at(&root).expect("migrated store");
        let migrated = migrated_store
            .open_book_with_key([0x33; 16], 4)
            .expect("migrated pack");
        migrated.record(0, thumb_b);
        migrated.flush();
        assert!(migrated.load(0).is_some());
    }

    #[test]
    fn dir_book_key_changes_when_member_file_changes() {
        let (_dir, _root, store) = open_temp_store();
        let book_dir = TempDir::new().expect("book dir");
        let page_path = book_dir.path().join("000.png");
        let names = vec![String::from("000.png")];
        let (thumb, _) = sample_thumb(24, 10);

        fs::write(&page_path, b"first-version").expect("write v1");
        let first_handle = store
            .open_book(book_dir.path(), false, &names)
            .expect("first handle");
        first_handle.record(0, thumb);
        first_handle.flush();
        assert!(first_handle.has(0));

        fs::write(&page_path, b"second-version-longer").expect("write v2");
        let second_handle = store
            .open_book(book_dir.path(), false, &names)
            .expect("second handle");
        assert!(!second_handle.has(0));
    }

    #[test]
    fn dropping_handle_and_store_persists_recorded_thumbs() {
        let (_dir, root, store) = open_temp_store();
        let (thumb, expected) = sample_thumb(16, 12);
        let key = [0x44; 16];

        let handle = store.open_book_with_key(key, 4).expect("book pack");
        handle.record(1, thumb);
        let warm_reopen =
            store.open_book_with_key(key, 4).expect("warm reopen");
        assert!(warm_reopen.has(1));
        assert_eq!(warm_reopen.load(1), Some(expected.clone()));
        drop(warm_reopen);
        drop(handle);
        drop(store);

        let reopened_store =
            ThumbStore::open_at(&root).expect("reopened store");
        let reopened = reopened_store
            .open_book_with_key(key, 4)
            .expect("reopened pack");
        assert!(reopened.has(1));
        assert_eq!(reopened.load(1), Some(expected));
    }
}
