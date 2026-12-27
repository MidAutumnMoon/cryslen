//! Book discovery, opening, mixed-shelf sibling switching, thumb keys,
//! and page reads. Archives unpack progressively on a background thread;
//! [`Source::bytes`] waits on the requested page's slot.

use std::borrow::Cow;
use std::ffi::OsStr;
use std::fs;
use std::fs::DirEntry;
use std::io::ErrorKind;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use eros::ErrorUnion;

use crate::book::archive::unpack::ArchiveSlots;
use crate::book::archive::unpack::Materializer;
use crate::book::order;
use crate::book::order::Direction;
use crate::book::order::PageNames;
use crate::book::thumbs::BookKey;
use crate::image::pixels::Format;

pub type PageRead<'source> = Result<Cow<'source, [u8]>, Arc<ErrorUnion>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArchiveKind {
    Zip,
    SevenZip,
    Rar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    File,
    Directory,
}

fn archive_kind(path: &Path) -> Option<ArchiveKind> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "zip" | "cbz" => Some(ArchiveKind::Zip),
        "7z" | "cb7" => Some(ArchiveKind::SevenZip),
        "rar" | "cbr" => Some(ArchiveKind::Rar),
        _ => None,
    }
}

fn entry_kind(entry: &DirEntry) -> Option<EntryKind> {
    let file_type = entry.file_type().ok()?;
    #[expect(
        clippy::filetype_is_file,
        reason = "fast path for regular files; symlinks and unknown types fall through to fs::metadata"
    )]
    if file_type.is_file() {
        return Some(EntryKind::File);
    }
    if file_type.is_dir() {
        return Some(EntryKind::Directory);
    }
    let metadata = fs::metadata(entry.path()).ok()?;
    if metadata.is_dir() {
        Some(EntryKind::Directory)
    } else if metadata.is_file() {
        Some(EntryKind::File)
    } else {
        None
    }
}

fn is_hidden(name: &OsStr) -> bool {
    name.as_encoded_bytes().starts_with(b".")
}

fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Resolve relative paths against the working directory and strip `.` components, preserving symlinks.
pub fn normalize_path(path: &Path) -> PathBuf {
    use std::path;

    let absolute =
        path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    absolute.components().collect()
}

enum PreparedBackend {
    Directory,
    Archive(Materializer),
}

/// Validated book; archive extraction does not begin until [`Self::start`].
pub struct PreparedBook {
    path: PathBuf,
    land_on: Option<String>,
    names: PageNames,
    backend: PreparedBackend,
}

impl PreparedBook {
    pub fn open(path: &Path) -> eros::Result<Self> {
        const NO_RECLAIMABLE_BYTES: u64 = 0;

        let normalized = normalize_path(path);
        let metadata = match fs::metadata(&normalized) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                eros::bail!("not found: {}", normalized.display());
            }
            Err(error) => return Err(error.into()),
        };
        if metadata.is_dir() {
            return Self::prepare_directory(&normalized, None);
        }
        if !metadata.is_file() {
            eros::bail!("unsupported source: {}", normalized.display());
        }
        if let Some(kind) = archive_kind(&normalized) {
            return Self::prepare_archive(
                &normalized,
                kind,
                NO_RECLAIMABLE_BYTES,
            );
        }
        if let Some(name) = normalized.file_name()
            && !is_hidden(name)
        {
            let name = name.to_string_lossy();
            if Format::from_name(&name).is_some() {
                return Self::prepare_directory(
                    parent_directory(&normalized),
                    Some(name.into_owned()),
                );
            }
        }
        eros::bail!("unsupported source: {}", normalized.display());
    }

    pub fn open_sibling(
        current: &Path,
        direction: Direction,
        reclaimable_bytes: u64,
    ) -> Option<Self> {
        use std::ffi::OsString;

        struct SiblingEntry {
            file_name: OsString,
            sort_name: String,
            archive_kind: Option<ArchiveKind>,
        }

        impl SiblingEntry {
            fn sort_key(&self) -> (&str, &str) {
                if self.archive_kind.is_some() {
                    order::split_file_extension(&self.sort_name)
                } else {
                    (&self.sort_name, "")
                }
            }
        }

        let parent = parent_directory(current);
        let current_name = current.file_name()?;
        let mut entries: Vec<SiblingEntry> = fs::read_dir(parent)
            .ok()?
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let file_name = entry.file_name();
                if is_hidden(&file_name) {
                    return None;
                }
                let archive_kind = match entry_kind(&entry)? {
                    EntryKind::Directory => None,
                    EntryKind::File => {
                        Some(archive_kind(Path::new(&file_name))?)
                    }
                };
                let sort_name = file_name.to_string_lossy().into_owned();
                Some(SiblingEntry {
                    file_name,
                    sort_name,
                    archive_kind,
                })
            })
            .collect();
        entries.sort_by(|left, right| {
            let (left_stem, left_extension) = left.sort_key();
            let (right_stem, right_extension) = right.sort_key();
            order::compare_segment(left_stem, right_stem)
                .then_with(|| {
                    order::compare_segment(left_extension, right_extension)
                })
                .then_with(|| left.file_name.cmp(&right.file_name))
        });
        let position = entries
            .iter()
            .position(|entry| entry.file_name.as_os_str() == current_name)?;
        let open_candidate = |entry: &SiblingEntry| {
            let path = parent.join(&entry.file_name);
            let result = entry.archive_kind.map_or_else(
                || Self::prepare_directory(&path, None),
                |kind| {
                    Self::prepare_archive(&path, kind, reclaimable_bytes)
                },
            );
            match result {
                Ok(prepared) => Some(prepared),
                Err(fault) => {
                    tracing::debug!(
                        %fault,
                        path = %path.display(),
                        "skipping sibling book"
                    );
                    None
                }
            }
        };
        match direction {
            Direction::Forward => entries
                .get(position.saturating_add(1)..)
                .unwrap_or_default()
                .iter()
                .find_map(open_candidate),
            Direction::Backward => entries
                .get(..position)
                .unwrap_or_default()
                .iter()
                .rev()
                .find_map(open_candidate),
        }
    }

    fn prepare_directory(
        dir: &Path,
        land_on: Option<String>,
    ) -> eros::Result<Self> {
        let mut names: Vec<String> = fs::read_dir(dir)?
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let file_name = entry.file_name();
                if is_hidden(&file_name) {
                    return None;
                }
                let name = file_name.into_string().ok()?;
                Format::from_name(&name)?;
                (entry_kind(&entry) == Some(EntryKind::File))
                    .then_some(name)
            })
            .collect();
        names.sort_by(|left, right| order::compare_file_name(left, right));
        Ok(Self {
            path: dir.to_path_buf(),
            land_on,
            names: PageNames::new(names)?,
            backend: PreparedBackend::Directory,
        })
    }

    fn prepare_archive(
        path: &Path,
        kind: ArchiveKind,
        reclaimable_bytes: u64,
    ) -> eros::Result<Self> {
        use crate::book::archive::rar;
        use crate::book::archive::sevenz;
        use crate::book::archive::zip;

        let (names, materializer) = match kind {
            ArchiveKind::Zip => zip::prepare(path, reclaimable_bytes)?,
            ArchiveKind::SevenZip => {
                sevenz::prepare(path, reclaimable_bytes)?
            }
            ArchiveKind::Rar => rar::prepare(path, reclaimable_bytes)?,
        };
        Ok(Self {
            path: path.to_path_buf(),
            land_on: None,
            names,
            backend: PreparedBackend::Archive(materializer),
        })
    }

    #[cfg(test)]
    pub fn from_materializer(
        names: Vec<String>,
        body: impl FnOnce(&Arc<ArchiveSlots>) -> eros::Result<()>
        + Send
        + 'static,
    ) -> eros::Result<Self> {
        Ok(Self {
            path: PathBuf::new(),
            land_on: None,
            names: PageNames::new(names)?,
            backend: PreparedBackend::Archive(Materializer::new(body)),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn land_on(&self) -> Option<&str> {
        self.land_on.as_deref()
    }

    pub fn names(&self) -> &PageNames {
        &self.names
    }

    pub const fn is_archive(&self) -> bool {
        matches!(self.backend, PreparedBackend::Archive(_))
    }

    #[expect(
        clippy::little_endian_bytes,
        reason = "book key hashes metadata fields in fixed little-endian order"
    )]
    pub fn thumb_key(&self) -> Option<BookKey> {
        use std::time::Duration;
        use std::time::SystemTime;

        use xxhash_rust::xxh3::Xxh3;

        const DIRECTORY_KEY_TAG: &[u8] = b"dir";
        const ARCHIVE_KEY_TAG: &[u8] = b"archive";
        const KEY_FIELD_SEPARATOR: &[u8] = b"\0";
        const ENTRY_METADATA_PRESENT_TAG: &[u8] = &[1];
        const ENTRY_METADATA_MISSING_TAG: &[u8] = &[0];

        fn hash_timestamp(hasher: &mut Xxh3, since_epoch: Duration) {
            hasher.update(&since_epoch.as_secs().to_le_bytes());
            hasher.update(&since_epoch.subsec_nanos().to_le_bytes());
        }

        let normalized = normalize_path(&self.path);
        let metadata = fs::metadata(&normalized).ok()?;
        let modified = metadata
            .modified()
            .ok()?
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default();

        let mut hasher = Xxh3::new();
        match self.backend {
            PreparedBackend::Directory => {
                hasher.update(DIRECTORY_KEY_TAG);
                hasher.update(KEY_FIELD_SEPARATOR);
                hasher.update(normalized.as_os_str().as_encoded_bytes());
                hasher.update(KEY_FIELD_SEPARATOR);
                hash_timestamp(&mut hasher, modified);
                hasher.update(&(self.names.len() as u64).to_le_bytes());
                for name in &*self.names {
                    hasher.update(name.as_bytes());
                    hasher.update(KEY_FIELD_SEPARATOR);
                    match fs::metadata(normalized.join(name)) {
                        Ok(entry_metadata) => {
                            let entry_modified = entry_metadata
                                .modified()
                                .ok()
                                .and_then(|time| {
                                    time.duration_since(
                                        SystemTime::UNIX_EPOCH,
                                    )
                                    .ok()
                                })
                                .unwrap_or_default();
                            hasher.update(ENTRY_METADATA_PRESENT_TAG);
                            hasher.update(
                                &entry_metadata.len().to_le_bytes(),
                            );
                            hash_timestamp(&mut hasher, entry_modified);
                        }
                        Err(_) => {
                            hasher.update(ENTRY_METADATA_MISSING_TAG);
                        }
                    }
                }
            }
            PreparedBackend::Archive(_) => {
                hasher.update(ARCHIVE_KEY_TAG);
                hasher.update(KEY_FIELD_SEPARATOR);
                hasher.update(normalized.as_os_str().as_encoded_bytes());
                hasher.update(KEY_FIELD_SEPARATOR);
                hasher.update(&metadata.len().to_le_bytes());
                hash_timestamp(&mut hasher, modified);
                hasher.update(&(self.names.len() as u64).to_le_bytes());
                for name in &*self.names {
                    hasher.update(name.as_bytes());
                    hasher.update(KEY_FIELD_SEPARATOR);
                }
            }
        }
        Some(hasher.digest128().to_le_bytes())
    }

    #[must_use = "starts any background archive unpack and returns the only source handle"]
    pub fn start(
        self,
        on_ready: Option<Box<dyn Fn() + Send + Sync>>,
    ) -> Source {
        let backend = match self.backend {
            PreparedBackend::Directory => Backend::Directory,
            PreparedBackend::Archive(materializer) => Backend::Archive(
                materializer.start(self.names.len(), on_ready),
            ),
        };
        Source {
            path: self.path,
            names: self.names,
            backend,
        }
    }
}

#[derive(Debug)]
enum Backend {
    Directory,
    Archive(Arc<ArchiveSlots>),
}

#[derive(Debug)]
pub struct Source {
    path: PathBuf,
    names: PageNames,
    backend: Backend,
}

impl Source {
    #[cfg(test)]
    pub fn open(path: &Path) -> eros::Result<Self> {
        Ok(PreparedBook::open(path)?.start(None))
    }

    pub fn path(&self) -> &Path {
        &self.path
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
            Backend::Directory => match fs::read(self.path.join(name)) {
                Ok(bytes) => Ok(Cow::Owned(bytes)),
                Err(error) => Err(Arc::new(error.into())),
            },
            Backend::Archive(slots) => slots.get(index).map(Cow::Borrowed),
        }
    }

    pub fn is_ready(&self, index: usize) -> bool {
        match &self.backend {
            Backend::Directory => true,
            Backend::Archive(slots) => slots.is_ready(index),
        }
    }

    pub fn cancel(&self) {
        if let Backend::Archive(slots) = &self.backend {
            slots.cancel();
        }
    }

    pub fn archive_resident_bytes(&self) -> u64 {
        match &self.backend {
            Backend::Directory => 0,
            Backend::Archive(slots) => slots.resident_bytes(),
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a panic in test code is inconsequential"
)]
pub(super) mod tests {
    use tempfile::TempDir;

    use super::*;

    pub fn readable_page(source: &Source, index: usize) -> Vec<u8> {
        match source.bytes(index) {
            Ok(bytes) => bytes.into_owned(),
            Err(error) => panic!("page {index} failed: {error}"),
        }
    }

    pub fn unreadable_page(
        source: &Source,
        index: usize,
    ) -> Arc<ErrorUnion> {
        match source.bytes(index) {
            Err(error) => error,
            Ok(_) => panic!("page {index} succeeded"),
        }
    }

    fn write_stored_zip(path: &Path, entry_name: &str, payload: &[u8]) {
        use std::fs::File;
        use std::io::Write as _;

        use zip::CompressionMethod;
        use zip::ZipWriter;
        use zip::write::SimpleFileOptions;

        let file = File::create(path).expect("create zip");
        let mut zip = ZipWriter::new(file);
        let options = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Stored);
        zip.start_file(entry_name, options).expect("start entry");
        zip.write_all(payload).expect("write entry");
        zip.finish().expect("finish zip");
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
            (".hidden.png", b"hidden".as_slice()),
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

    #[cfg(unix)]
    #[test]
    fn open_sibling_walks_mixed_shelf_and_skips_unopenable() {
        use std::os::unix::fs as unix_fs;

        let root = TempDir::new().expect("create temp dir");
        let shelf = root.path().join("books");
        let targets = root.path().join("targets");
        fs::create_dir_all(&shelf).expect("mkdir books");
        fs::create_dir_all(&targets).expect("mkdir targets");

        let write_book_dir = |path: &Path| {
            fs::create_dir_all(path).expect("mkdir book");
            fs::write(path.join("01.png"), b"img").expect("write 01.png");
        };
        let vol1 = shelf.join("vol1");
        let vol1_cbz = shelf.join("vol1.cbz");
        let vol1_2_1 = shelf.join("vol1.2.1");
        let vol1_10 = shelf.join("Vol1.10");
        let vol2_cbz = shelf.join("vol2.cbz");
        let vol2_extra_cbz = shelf.join("Vol2-extra.cbz");
        let vol3_link = shelf.join("vol3-link");

        write_book_dir(&vol1);
        write_book_dir(&shelf.join(".hidden-vol"));
        write_stored_zip(&shelf.join(".hidden.cbz"), "01.png", b"img");
        write_stored_zip(&vol1_cbz, "01.png", b"img");
        write_book_dir(&vol1_2_1);
        write_book_dir(&vol1_10);
        fs::create_dir_all(shelf.join("vol2-empty"))
            .expect("mkdir empty");
        unix_fs::symlink(
            targets.join("missing.cbz"),
            shelf.join("vol2-broken.cbz"),
        )
        .expect("broken symlink");
        fs::write(shelf.join("vol2-corrupt.cbz"), b"not a zip")
            .expect("corrupt zip");
        fs::write(shelf.join("vol2-notes.txt"), b"not a book")
            .expect("notes.txt");
        let target_cbz = targets.join("real.cbz");
        write_stored_zip(&target_cbz, "01.png", b"img");
        unix_fs::symlink(&target_cbz, &vol2_cbz).expect("archive symlink");
        write_stored_zip(&vol2_extra_cbz, "01.png", b"img");
        let target_dir = targets.join("real-dir");
        write_book_dir(&target_dir);
        unix_fs::symlink(&target_dir, &vol3_link).expect("dir symlink");

        let walk = |start: &Path, direction: Direction| {
            let mut current = start.to_path_buf();
            let mut visited = Vec::new();
            while let Some(next) =
                PreparedBook::open_sibling(&current, direction, 0)
            {
                current = next.path().to_path_buf();
                visited.push(current.clone());
            }
            visited
        };

        assert_eq!(
            walk(&vol1, Direction::Forward),
            vec![
                vol1_cbz.clone(),
                vol1_2_1.clone(),
                vol1_10.clone(),
                vol2_cbz.clone(),
                vol2_extra_cbz.clone(),
                vol3_link.clone(),
            ]
        );
        assert_eq!(
            walk(&vol3_link, Direction::Backward),
            vec![
                vol2_extra_cbz,
                vol2_cbz,
                vol1_10,
                vol1_2_1,
                vol1_cbz,
                vol1,
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_classifies_targets_and_reports_errors() {
        use std::env;
        use std::io::Error as IoError;
        use std::os::unix::fs as unix_fs;

        let dir = TempDir::new().expect("create temp dir");
        fs::write(dir.path().join("page.png"), b"x")
            .expect("write page.png");
        fs::write(dir.path().join(".secret.png"), b"x")
            .expect("write .secret.png");
        write_stored_zip(&dir.path().join("book.cbz"), "01.png", b"zip");
        fs::write(dir.path().join("notes.txt"), b"not a page")
            .expect("write notes.txt");
        let empty_dir = dir.path().join("empty");
        fs::create_dir_all(&empty_dir).expect("mkdir empty");
        for subdir_name in ["sub", "dir.cbz"] {
            let path = dir.path().join(subdir_name);
            fs::create_dir_all(&path).expect("mkdir sub");
            fs::write(path.join("01.png"), b"img").expect("write 01.png");
        }
        unix_fs::symlink(
            dir.path().join("page.png"),
            dir.path().join("link.png"),
        )
        .expect("symlink page");
        unix_fs::symlink(
            dir.path().join("sub"),
            dir.path().join("link_dir"),
        )
        .expect("symlink dir");
        unix_fs::symlink(
            dir.path().join("missing.png"),
            dir.path().join("broken.png"),
        )
        .expect("broken symlink");

        let cases = [
            (
                dir.path().join("page.png"),
                dir.path().to_path_buf(),
                Some("page.png"),
                false,
            ),
            (
                dir.path().join("link.png"),
                dir.path().to_path_buf(),
                Some("link.png"),
                false,
            ),
            (
                dir.path().join("book.cbz"),
                dir.path().join("book.cbz"),
                None,
                true,
            ),
            (
                dir.path().join("dir.cbz"),
                dir.path().join("dir.cbz"),
                None,
                false,
            ),
            (
                dir.path().join("link_dir/."),
                dir.path().join("link_dir"),
                None,
                false,
            ),
        ];
        for (input, expected_path, expected_land_on, expected_archive) in
            cases
        {
            let prepared =
                PreparedBook::open(&input).expect("target opens");
            assert_eq!(
                (
                    prepared.path(),
                    prepared.land_on(),
                    prepared.is_archive(),
                ),
                (
                    expected_path.as_path(),
                    expected_land_on,
                    expected_archive,
                ),
                "{}",
                input.display()
            );
        }

        assert_eq!(
            normalize_path(Path::new(".")),
            env::current_dir().expect("current dir")
        );

        for (input, expected_error) in [
            (PathBuf::from("/nonexistent-cryslen-dir"), "not found"),
            (dir.path().join("broken.png"), "not found"),
            (empty_dir, "no image pages found"),
            (dir.path().join("notes.txt"), "unsupported source"),
            (dir.path().join(".secret.png"), "unsupported source"),
        ] {
            let Err(error) = PreparedBook::open(&input) else {
                panic!("{}: invalid input must refuse", input.display());
            };
            assert!(
                error.to_string().contains(expected_error),
                "{}: expected {expected_error:?} in {error}",
                input.display()
            );
        }

        let Err(under_file) = PreparedBook::open(
            &dir.path().join("notes.txt").join("page.png"),
        ) else {
            panic!("path under a regular file must fail as io");
        };
        assert!(under_file.downcast_inner_ref::<IoError>().is_some());
    }

    #[test]
    fn dir_and_archive_book_keys_invalidate_on_change() {
        let book_dir = TempDir::new().expect("book dir");
        let page_path = book_dir.path().join("000.png");
        fs::write(&page_path, b"first-version").expect("write initial");
        let initial_dir_key = PreparedBook::open(book_dir.path())
            .expect("first dir book")
            .thumb_key()
            .expect("initial dir key");
        assert_eq!(
            initial_dir_key,
            PreparedBook::open(book_dir.path())
                .expect("unchanged dir book")
                .thumb_key()
                .expect("unchanged dir key")
        );

        fs::write(&page_path, b"second-version-longer")
            .expect("write updated");
        let updated_dir_key = PreparedBook::open(book_dir.path())
            .expect("second dir book")
            .thumb_key()
            .expect("updated dir key");
        assert_ne!(initial_dir_key, updated_dir_key);

        let archive_path = book_dir.path().join("vol.cbz");
        write_stored_zip(&archive_path, "000.png", b"archive-v1");
        let initial_archive_key = PreparedBook::open(&archive_path)
            .expect("first archive book")
            .thumb_key()
            .expect("initial archive key");

        write_stored_zip(&archive_path, "000.png", b"archive-v2-longer");
        let updated_archive_key = PreparedBook::open(&archive_path)
            .expect("second archive book")
            .thumb_key()
            .expect("updated archive key");
        assert_ne!(initial_archive_key, updated_archive_key);
    }
}
