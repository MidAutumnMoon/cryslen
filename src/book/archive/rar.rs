//! RAR archive listing and sequential solid-chain extraction.

use std::collections::HashMap;
use std::io;
use std::mem;
use std::path::Path;
use std::sync::Arc;

use eros::ErrorUnion;

use super::unpack;
use super::unpack::ArchiveListing;
use super::unpack::ArchiveSlots;
use super::unpack::ListedEntry;
use super::unpack::Materializer;
use crate::book::order::PageNames;
use crate::image::pixels::Format;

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

/// Listing reads only headers; the decoder runs on the unpack thread in
/// archive order so solid chains decode once. No password: encrypted
/// headers fail to open and encrypted members fail when decoded.
pub fn prepare(
    path: &Path,
    reclaimable_bytes: u64,
) -> eros::Result<(PageNames, Materializer)> {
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
    let mut total_payload_bytes = 0_u64;
    for member in archive.members() {
        if !member.meta.has_payload() {
            continue;
        }
        total_payload_bytes =
            total_payload_bytes.saturating_add(member.meta.unpacked_size);
        let name = String::from_utf8_lossy(&member.meta.name).into_owned();
        if Format::from_name(&name).is_none() {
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
    } = unpack::validated_listing(entries)?;
    // Solid chains still decode non-page and hidden members to carry
    // history; their declared sizes bound that work.
    let skipped_member_bytes =
        total_payload_bytes.saturating_sub(unpacked_bytes);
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
            max_dictionary_bytes =
                max_dictionary_bytes.max(compression_info.dictionary_size);
            // A growing window holds its old and new allocation at
            // once, up to twice the declared dictionary.
            let window_peak =
                compression_info.dictionary_size.saturating_mul(2);
            decoder_peak_bytes = decoder_peak_bytes
                .max(window_peak.saturating_add(RAR5_STAGING_PEAK_BYTES));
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
    let needed_bytes = unpacked_bytes.saturating_add(decoder_peak_bytes);
    unpack::check_memory_budget(needed_bytes, reclaimable_bytes)?;
    // Resident pages consume budget outside the decoder workspace.
    let workspace_limit_bytes = unpack::memory_budget(reclaimable_bytes)
        .map(|(_, budget_bytes)| {
            budget_bytes.saturating_sub(unpacked_bytes)
        });

    let page_count = names.len();
    Ok((
        names,
        Materializer::new(move |archive_slots| {
            let cancellation = rars::ReadCancellation::from(Arc::clone(
                archive_slots.cancel_flag(),
            ));
            let mut options = rars::ArchiveReadOptions::new()
                .with_cancellation(&cancellation)
                .with_max_rar50_dictionary_bytes(max_dictionary_bytes)
                .with_max_member_output_bytes(max_page_bytes)
                .with_max_total_output_bytes(unpacked_bytes)
                .with_solid_skip_budget(skipped_member_bytes);
            if let Some(limit) = workspace_limit_bytes {
                options = options.with_max_reader_workspace_bytes(limit);
            }
            let mut remaining_pages = page_count;
            let result = archive.extract_with_control_and_errors(
                options,
                |member| {
                    if remaining_pages == 0 {
                        return Ok(rars::ExtractionDecision::Stop);
                    }
                    let Some(&page_index) =
                        page_by_raw_name.get(member.meta.name_bytes())
                    else {
                        return Ok(rars::ExtractionDecision::Skip);
                    };
                    remaining_pages -= 1;
                    let capacity = unpack::preallocated_capacity(
                        member.meta.unpacked_size,
                    );
                    Ok(rars::ExtractionDecision::Extract(Box::new(
                        SlotWriter {
                            slots: Arc::clone(archive_slots),
                            page_index,
                            bytes: Vec::with_capacity(capacity),
                        },
                    )))
                },
                |member, error| {
                    if let Some(&page_index) =
                        page_by_raw_name.get(member.meta.name_bytes())
                    {
                        let error: ErrorUnion = error.clone().into();
                        archive_slots
                            .fill(page_index, Err(Arc::new(error)));
                    }
                    Ok(rars::ExtractionErrorAction::Continue)
                },
            );
            match result {
                Ok(_) => Ok(()),
                Err(error)
                    if archive_slots.is_canceled()
                        && error.kind() == rars::ErrorKind::Cancelled =>
                {
                    Ok(())
                }
                Err(error) => Err(error.into()),
            }
        }),
    ))
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;
    use crate::book::source::Source;
    use crate::book::source::tests::readable_page;
    use crate::book::source::tests::unreadable_page;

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
            assert_eq!(*source.names(), expected_names, "{fixture}");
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
}
