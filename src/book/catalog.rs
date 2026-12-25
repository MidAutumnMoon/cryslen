use std::fs;
use std::fs::DirEntry;
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::path::Path;
use std::path::PathBuf;

use strum::VariantArray;

#[derive(Debug, Clone, Copy, PartialEq, Eq, VariantArray)]
pub enum Direction {
    Forward,
    Backward,
}

impl Direction {
    #[must_use = "returns the flipped direction; the original is unchanged"]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Forward => Self::Backward,
            Self::Backward => Self::Forward,
        }
    }
}

/// Non-empty page names in reading order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageNames {
    names: Vec<String>,
    count: NonZeroUsize,
}

impl PageNames {
    pub fn new(names: Vec<String>) -> Option<Self> {
        let count = NonZeroUsize::new(names.len())?;
        Some(Self { names, count })
    }

    pub fn count(&self) -> NonZeroUsize {
        self.count
    }

    pub fn entry(&self, page: usize) -> &str {
        self.names
            .get(page)
            .or_else(|| self.names.first())
            .map_or("", String::as_str)
    }

    /// Index of `name` (exact match, then ASCII case-insensitive, else `0`).
    pub fn landing(&self, name: &str) -> usize {
        self.names
            .iter()
            .position(|entry| entry == name)
            .or_else(|| {
                self.names
                    .iter()
                    .position(|entry| entry.eq_ignore_ascii_case(name))
            })
            .unwrap_or(0)
    }

    pub fn dir_sections(&self) -> impl Iterator<Item = &[String]> {
        use crate::book::order;

        self.names.chunk_by(|left, right| {
            order::entry_dir(left) == order::entry_dir(right)
        })
    }
}

impl Deref for PageNames {
    type Target = [String];

    fn deref(&self) -> &Self::Target {
        &self.names
    }
}

impl<const N: usize> PartialEq<[&str; N]> for PageNames {
    fn eq(&self, other: &[&str; N]) -> bool {
        self.names == other
    }
}

pub(super) enum ArchiveKind {
    Zip,
    SevenZip,
    Rar,
}

pub(super) fn archive_kind(path: &Path) -> Option<ArchiveKind> {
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

fn is_archive(path: &Path) -> bool {
    archive_kind(path).is_some()
}

fn entry_is(entry: &DirEntry, want_dir: bool) -> bool {
    let Ok(file_type) = entry.file_type() else {
        return false;
    };
    #[expect(
        clippy::filetype_is_file,
        reason = "fast path for regular files; symlinks and unknown types fall through to fs::metadata"
    )]
    if file_type.is_file() {
        return !want_dir;
    }
    if file_type.is_dir() {
        return want_dir;
    }
    fs::metadata(entry.path()).is_ok_and(|metadata| {
        if want_dir {
            metadata.is_dir()
        } else {
            metadata.is_file()
        }
    })
}

/// Whether `entry` resolves to a regular file, following symlinks.
pub(super) fn entry_is_file(entry: &DirEntry) -> bool {
    entry_is(entry, false)
}

fn entry_is_dir(entry: &DirEntry) -> bool {
    entry_is(entry, true)
}

/// Split an entry path into `(inner_dir, stem, extension)` for display.
pub fn split_entry_display(entry: &str) -> (Option<&str>, &str, &str) {
    use crate::book::order;

    order::split_entry_display(entry)
}

/// Resolve relative paths against the working directory and strip `.` components, preserving symlinks.
pub fn normalize_path(path: &Path) -> PathBuf {
    use std::path;

    let absolute =
        path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    absolute.components().collect()
}

/// Classify a CLI path into `(book_path, optional_landing_entry)`.
pub fn resolve_source_target(path: &Path) -> (PathBuf, Option<String>) {
    use crate::image::pixels::Format;

    let normalized = normalize_path(path);
    if let Some(name) = normalized.file_name() {
        let name = name.to_string_lossy();
        if Format::from_name(&name).is_some() && normalized.is_file() {
            let parent = normalized
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            return (parent.to_path_buf(), Some(name.into_owned()));
        }
    }
    (normalized, None)
}

/// The next or previous sibling book of the same kind, in natural order;
/// none at either end.
pub fn sibling(
    path: &Path,
    is_archive: bool,
    direction: Direction,
) -> Option<PathBuf> {
    use std::ffi::OsString;

    use crate::book::order;

    struct SiblingEntry {
        sort_key: String,
        file_name: OsString,
    }

    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let current_name = path.file_name()?;
    let mut siblings: Vec<SiblingEntry> = fs::read_dir(parent)
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let file_name = entry.file_name();
            let same_kind = if is_archive {
                self::is_archive(Path::new(&file_name))
                    && entry_is_file(&entry)
            } else {
                entry_is_dir(&entry)
            };
            same_kind.then(|| SiblingEntry {
                sort_key: file_name.to_string_lossy().into_owned(),
                file_name,
            })
        })
        .collect();
    let compare = if is_archive {
        order::compare_file_name
    } else {
        order::compare_segment
    };
    siblings.sort_by(|left, right| {
        compare(&left.sort_key, &right.sort_key)
            .then_with(|| left.file_name.cmp(&right.file_name))
    });
    let position = siblings
        .iter()
        .position(|entry| entry.file_name.as_os_str() == current_name)?;
    let neighbor_index = match direction {
        Direction::Forward => position.checked_add(1)?,
        Direction::Backward => position.checked_sub(1)?,
    };
    siblings
        .get(neighbor_index)
        .map(|entry| parent.join(&entry.file_name))
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn page_names_clamps_out_of_bounds_lookup() {
        let names = PageNames::new(vec![
            "p1.png".to_owned(),
            "b/010.png".to_owned(),
        ])
        .expect("non-empty list");
        assert_eq!(names.entry(0), "p1.png");
        assert_eq!(names.entry(1), "b/010.png");
        assert_eq!(names.entry(99), "p1.png");
    }

    #[test]
    fn landing_resolves_the_image_argument() {
        let entries = PageNames::new(
            ["cover.png", "Page2.png", "page2.png", "p3.png"]
                .into_iter()
                .map(String::from)
                .collect(),
        )
        .expect("non-empty list");
        assert_eq!(entries.landing("Page2.png"), 1);
        assert_eq!(entries.landing("page2.png"), 2);
        assert_eq!(entries.landing("page2.PNG"), 1);
        assert_eq!(entries.landing("missing.png"), 0);
    }

    #[cfg(unix)]
    #[test]
    fn sibling_follows_symlinks_and_skips_invalid_entries() {
        use std::os::unix::fs as unix_fs;

        let root = TempDir::new().expect("create temp dir");
        let books = root.path().join("books");
        let targets = root.path().join("targets");
        fs::create_dir_all(&books).expect("mkdir books");
        fs::create_dir_all(&targets).expect("mkdir targets");

        fs::create_dir_all(books.join("1-dir")).expect("1-dir");
        unix_fs::symlink(targets.join("missing"), books.join("2-broken"))
            .expect("broken dir symlink");
        fs::create_dir_all(targets.join("real-dir")).expect("real dir");
        unix_fs::symlink(targets.join("real-dir"), books.join("3-link"))
            .expect("symlink dir");
        assert_eq!(
            sibling(&books.join("1-dir"), false, Direction::Forward),
            Some(books.join("3-link"))
        );

        fs::write(books.join("1-book.cbz"), b"z").expect("1-book.cbz");
        unix_fs::symlink(
            targets.join("missing.cbz"),
            books.join("2-broken.cbz"),
        )
        .expect("broken archive symlink");
        unix_fs::symlink(
            targets.join("real-dir"),
            books.join("3-dir.cbz"),
        )
        .expect("archive symlink pointing at dir");
        fs::write(targets.join("real-book.cbz"), b"z")
            .expect("real-book.cbz");
        unix_fs::symlink(
            targets.join("real-book.cbz"),
            books.join("4-link.cbz"),
        )
        .expect("symlink archive");
        assert_eq!(
            sibling(&books.join("1-book.cbz"), true, Direction::Forward),
            Some(books.join("4-link.cbz"))
        );
    }

    #[test]
    fn sibling_books_step_between_their_own_kind() {
        let parent = TempDir::new().expect("create temp dir");
        let volume = |name: &str| {
            let dir = parent.path().join(name);
            fs::create_dir_all(&dir).expect("volume dir creates");
            dir
        };
        let first = volume("v1");
        let middle = volume("v1.2.1");
        let last = volume("V1.10");
        fs::write(parent.path().join("notes.txt"), b"not a book")
            .expect("plain file writes");

        assert_eq!(
            sibling(&middle, false, Direction::Forward),
            Some(last),
        );
        assert_eq!(
            sibling(&middle, false, Direction::Backward),
            Some(first.clone()),
            "backward follows natural order"
        );
        assert_eq!(
            sibling(&first, false, Direction::Backward),
            None,
            "the shelf's start has no earlier book"
        );

        let shelf = TempDir::new().expect("create temp dir");
        let write_cbz = |name: &str| {
            let path = shelf.path().join(name);
            fs::write(&path, b"").expect("cbz creates");
            path
        };
        let before = write_cbz("book.cbz");
        let after = write_cbz("Book-extra.cbz");
        fs::write(shelf.path().join("notes.txt"), b"not a book")
            .expect("plain file writes");
        assert_eq!(
            sibling(&before, true, Direction::Forward),
            Some(after),
        );
        assert_eq!(
            sibling(&before, true, Direction::Backward),
            None,
            "the first archive has no earlier book"
        );
    }

    #[test]
    fn classify_argument_kinds() {
        use std::env;
        use std::os::unix::fs as unix_fs;

        let dir = TempDir::new().expect("create temp dir");
        fs::write(dir.path().join("page.png"), b"x")
            .expect("write page.png");
        fs::write(dir.path().join("book.cbz"), b"not really a zip")
            .expect("write book.cbz");
        fs::write(dir.path().join("notes.txt"), b"not a page")
            .expect("write notes.txt");
        fs::create_dir_all(dir.path().join("sub")).expect("mkdir sub");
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
                (dir.path().to_path_buf(), Some(String::from("page.png"))),
            ),
            (
                dir.path().join("link.png"),
                (dir.path().to_path_buf(), Some(String::from("link.png"))),
            ),
            (
                dir.path().join("book.cbz"),
                (dir.path().join("book.cbz"), None),
            ),
            (dir.path().to_path_buf(), (dir.path().to_path_buf(), None)),
            (
                dir.path().join("link_dir/."),
                (dir.path().join("link_dir"), None),
            ),
            (
                dir.path().join("broken.png"),
                (dir.path().join("broken.png"), None),
            ),
            (
                dir.path().join("notes.txt"),
                (dir.path().join("notes.txt"), None),
            ),
            (
                PathBuf::from("."),
                (env::current_dir().expect("current dir"), None),
            ),
        ];
        for (path, expected) in cases {
            assert_eq!(
                resolve_source_target(&path),
                expected,
                "{}",
                path.display()
            );
        }
    }
}
