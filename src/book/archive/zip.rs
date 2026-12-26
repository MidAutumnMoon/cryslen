//! ZIP archive listing and background member extraction.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use zip::ZipArchive;

use super::unpack;
use super::unpack::ARCHIVE_READ_BUFFER_BYTES;
use super::unpack::ArchiveListing;
use super::unpack::ListedEntry;
use super::unpack::Materializer;
use super::unpack::SeekBufReader;
use crate::book::catalog::PageNames;
use crate::image::pixels::Format;

/// Listing reads the central directory, so a damaged local header fails
/// only that member when materialization reaches it.
pub fn prepare(
    path: &Path,
    reclaimable_bytes: u64,
) -> eros::Result<(PageNames, Materializer)> {
    let reader =
        SeekBufReader::new(File::open(path)?, ARCHIVE_READ_BUFFER_BYTES);
    let mut zip = ZipArchive::new(reader)?;
    let mut entries = Vec::new();
    for entry_index in 0..zip.len() {
        let entry = zip.by_index_data(entry_index)?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name()?.into_owned();
        if Format::from_name(&name).is_some() {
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
    } = unpack::validated_listing(entries)?;
    unpack::check_memory_budget(unpacked_bytes, reclaimable_bytes)?;
    Ok((
        names,
        Materializer::new(move |archive_slots| {
            for (page_index, entry_index) in
                indices.into_iter().enumerate()
            {
                if archive_slots.is_canceled() {
                    break;
                }
                let page = match zip.by_index(entry_index) {
                    Ok(mut entry) => {
                        let expected_bytes = entry.size();
                        unpack::read_member(
                            &mut entry,
                            expected_bytes,
                            archive_slots.cancel_flag(),
                        )
                        .map_err(Arc::new)
                    }
                    Err(error) => Err(Arc::new(error.into())),
                };
                archive_slots.fill(page_index, page);
            }
            Ok(())
        }),
    ))
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use std::fs;
    use std::io::ErrorKind;

    use tempfile::TempDir;

    use super::*;
    use crate::book::source::Source;
    use crate::book::source::tests::readable_page;
    use crate::book::source::tests::unreadable_page;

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
            *source.names(),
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
            let mut book = fs::read(&zip_path).expect("zip reads");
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
            fs::write(&zip_path, &book).expect("corrupt zip writes");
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
}
