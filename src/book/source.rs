//! Page source: a directory or archive as a natural-sorted page list.
//! Archives unpack progressively into per-page slots on a background
//! thread; [`Source::bytes`] waits on the requested page's slot.

use std::borrow::Cow;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use eros::ErrorUnion;

use crate::book::archive::rar;
use crate::book::archive::sevenz;
use crate::book::archive::unpack;
use crate::book::archive::unpack::ArchiveSlots;
use crate::book::archive::unpack::PreparedArchive;
use crate::book::archive::unpack::ReadyHook;
use crate::book::archive::zip;
use crate::book::catalog;
use crate::book::catalog::PageNames;
use crate::book::order;
use crate::image::pixels::Format;

pub type PageRead<'source> = Result<Cow<'source, [u8]>, Arc<ErrorUnion>>;

#[cfg(test)]
pub struct TestArchiveSlots(Arc<ArchiveSlots>);

#[cfg(test)]
impl TestArchiveSlots {
    pub fn fill(&self, index: usize, bytes: impl Into<Box<[u8]>>) {
        self.0.fill(index, Ok(bytes.into()));
    }
}

enum PreparedBackend {
    Directory { names: PageNames, dir: PathBuf },
    Archive(PreparedArchive),
}

/// Prepared book whose headers passed validation; `start` spawns any
/// background archive unpack once the previous book has been dropped.
pub struct PreparedBook(PreparedBackend);

impl PreparedBook {
    fn directory(names: PageNames, dir: PathBuf) -> Self {
        Self(PreparedBackend::Directory { names, dir })
    }

    fn archive(prepared: PreparedArchive) -> Self {
        Self(PreparedBackend::Archive(prepared))
    }

    pub fn names(&self) -> &PageNames {
        match &self.0 {
            PreparedBackend::Directory { names, .. } => names,
            PreparedBackend::Archive(prepared) => prepared.names(),
        }
    }

    pub const fn is_archive(&self) -> bool {
        matches!(self.0, PreparedBackend::Archive(_))
    }

    #[must_use = "starts any background archive unpack and returns the only source handle"]
    pub fn start(self, on_ready: Option<ReadyHook>) -> Source {
        let (names, backend) = match self.0 {
            PreparedBackend::Directory { names, dir } => {
                (names, Backend::Directory(dir))
            }
            PreparedBackend::Archive(prepared) => {
                let (names, slots) = prepared.start(on_ready);
                (names, Backend::Archive(slots))
            }
        };
        Source { names, backend }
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
        Ok(Self::prepare(path, 0)?.start(None))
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
                zip::prepare(path, reclaimable_bytes)
                    .map(PreparedBook::archive)
            }
            Some(ArchiveKind::SevenZip) => {
                sevenz::prepare(path, reclaimable_bytes)
                    .map(PreparedBook::archive)
            }
            Some(ArchiveKind::Rar) => {
                rar::prepare(path, reclaimable_bytes)
                    .map(PreparedBook::archive)
            }
            None => eros::bail!("unsupported source: {}", path.display()),
        }
    }

    fn prepare_dir(dir: &Path) -> eros::Result<PreparedBook> {
        let mut names: Vec<String> = fs::read_dir(dir)?
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().into_string().ok()?;
                Format::from_name(&name)?;
                catalog::entry_is_file(&entry).then_some(name)
            })
            .collect();
        names.sort_by(|left, right| order::compare_file_name(left, right));
        Ok(PreparedBook::directory(
            unpack::non_empty_names(names)?,
            dir.to_path_buf(),
        ))
    }

    #[cfg(test)]
    pub fn from_test_slots(
        names: Vec<String>,
        on_ready: Option<ReadyHook>,
    ) -> eros::Result<(Self, TestArchiveSlots)> {
        let slots = Arc::new(ArchiveSlots::new(names.len(), on_ready));
        let source = Self {
            names: unpack::non_empty_names(names)?,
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

    pub fn is_archive(&self) -> bool {
        matches!(&self.backend, Backend::Archive(_))
    }

    pub fn is_ready(&self, index: usize) -> bool {
        match &self.backend {
            Backend::Directory(_) => true,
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
            Backend::Directory(_) => 0,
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
}
