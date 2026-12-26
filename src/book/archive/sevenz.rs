//! 7z archive listing, block scheduling, LZMA peak estimation, and extraction.

use std::collections::HashMap;
use std::fs::File;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use sevenz_rust2::Archive;
use sevenz_rust2::BlockDecoder;
use sevenz_rust2::Password;

use super::unpack;
use super::unpack::ARCHIVE_READ_BUFFER_BYTES;
use super::unpack::ArchiveListing;
use super::unpack::ListedEntry;
use super::unpack::Materializer;
use super::unpack::SeekBufReader;
use crate::book::catalog::PageNames;
use crate::image::pixels::Format;

/// No password: a 7z with encrypted headers fails to open, and the
/// first encrypted block ends the pass.
pub fn prepare(
    path: &Path,
    reclaimable_bytes: u64,
) -> eros::Result<(PageNames, Materializer)> {
    const BLOCK_DECODER_THREADS: u32 = 1;

    let mut reader =
        SeekBufReader::new(File::open(path)?, ARCHIVE_READ_BUFFER_BYTES);
    let password = Password::empty();
    let archive = Archive::read(&mut reader, &password)?;
    let entries: Vec<ListedEntry<usize>> = archive
        .files
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            !entry.is_directory()
                && Format::from_name(&entry.name).is_some()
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
    } = unpack::validated_listing(entries)?;
    let plan = SevenZipPlan::build(&archive, &file_indices);
    let needed_bytes =
        unpacked_bytes.saturating_add(plan.decoder_peak_bytes);
    unpack::check_memory_budget(needed_bytes, reclaimable_bytes)?;
    let page_by_name: HashMap<String, usize> = names
        .iter()
        .enumerate()
        .map(|(index, name)| (name.clone(), index))
        .collect();
    Ok((
        names,
        Materializer::new(move |archive_slots| {
            for page_index in plan.empty_pages {
                archive_slots.fill(page_index, Ok(Box::new([])));
            }
            let unpack_password = Password::empty();
            for planned in plan.blocks {
                if archive_slots.is_canceled() {
                    break;
                }
                let mut remaining_pages = planned.page_count.get();
                let mut cancellable_reader = unpack::CancellableRead::new(
                    &mut reader,
                    archive_slots.cancel_flag(),
                );
                let decoder = BlockDecoder::new(
                    BLOCK_DECODER_THREADS,
                    planned.index,
                    &archive,
                    &unpack_password,
                    &mut cancellable_reader,
                );
                match decoder.for_each_entries(&mut |entry, data| {
                    if archive_slots.is_canceled() {
                        return Ok(false);
                    }
                    let page_index = (!entry.is_directory())
                        .then(|| page_by_name.get(&entry.name).copied())
                        .flatten();
                    if let Some(index) = page_index {
                        archive_slots.fill(
                            index,
                            unpack::read_member(
                                data,
                                entry.size(),
                                archive_slots.cancel_flag(),
                            )
                            .map_err(Arc::new),
                        );
                        remaining_pages =
                            remaining_pages.saturating_sub(1);
                    }
                    Ok(remaining_pages > 0 && !archive_slots.is_canceled())
                }) {
                    Ok(_) => {}
                    Err(_) if archive_slots.is_canceled() => break,
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(())
        }),
    ))
}

struct PlannedBlock {
    index: usize,
    page_count: NonZeroUsize,
}

struct SevenZipPlan {
    blocks: Vec<PlannedBlock>,
    empty_pages: Vec<usize>,
    decoder_peak_bytes: u64,
}

impl SevenZipPlan {
    fn build(archive: &Archive, page_file_indices: &[usize]) -> Self {
        let (blocks, empty_pages) = schedule_blocks(
            &archive.stream_map.file_block_index,
            archive.blocks.len(),
            page_file_indices,
        );
        let decoder_peak_bytes =
            estimate_decoder_peak_bytes(archive, &blocks);
        Self {
            blocks,
            empty_pages,
            decoder_peak_bytes,
        }
    }
}

fn schedule_blocks(
    file_block_index: &[Option<usize>],
    block_count: usize,
    page_file_indices: &[usize],
) -> (Vec<PlannedBlock>, Vec<usize>) {
    let mut planned_index_by_block = vec![None::<usize>; block_count];
    let mut blocks: Vec<PlannedBlock> = Vec::new();
    let mut empty_pages = Vec::new();
    for (page_index, &file_index) in page_file_indices.iter().enumerate() {
        let Some((block_index, planned_slot)) = file_block_index
            .get(file_index)
            .copied()
            .flatten()
            .and_then(|block_index| {
                planned_index_by_block
                    .get_mut(block_index)
                    .map(|planned_slot| (block_index, planned_slot))
            })
        else {
            empty_pages.push(page_index);
            continue;
        };
        if let Some(planned) = planned_slot
            .and_then(|planned_index| blocks.get_mut(planned_index))
        {
            planned.page_count = planned.page_count.saturating_add(1);
        } else {
            *planned_slot = Some(blocks.len());
            blocks.push(PlannedBlock {
                index: block_index,
                page_count: NonZeroUsize::MIN,
            });
        }
    }
    (blocks, empty_pages)
}

fn estimate_decoder_peak_bytes(
    archive: &Archive,
    blocks: &[PlannedBlock],
) -> u64 {
    let mut peak_bytes = 0_u64;
    for planned in blocks {
        let Some(block) = archive.blocks.get(planned.index) else {
            continue;
        };
        let block_unpacked_bytes = block.get_unpack_size();
        let mut block_peak_bytes = 0_u64;
        for (coder_index, coder) in block.coders.iter().enumerate() {
            let Some(dictionary_bytes) = coder_dictionary_bytes(
                coder.encoder_method_id(),
                coder.properties(),
            ) else {
                continue;
            };
            let coder_unpacked_bytes =
                block.get_unpack_size_at_index(coder_index);
            let unpacked_bytes = if coder_unpacked_bytes > 0 {
                coder_unpacked_bytes
            } else {
                block_unpacked_bytes
            };
            block_peak_bytes = block_peak_bytes.saturating_add(
                lzma_growth_peak_bytes(dictionary_bytes, unpacked_bytes),
            );
        }
        peak_bytes = peak_bytes.max(block_peak_bytes);
    }
    peak_bytes
}

#[expect(
    clippy::little_endian_bytes,
    reason = "LZMA properties store the dictionary size little-endian by format specification"
)]
fn coder_dictionary_bytes(
    method_id: &[u8],
    properties: &[u8],
) -> Option<u64> {
    use sevenz_rust2::EncoderMethod;

    const LZMA2_MAX_DICTIONARY_CODE: u8 = 40;
    const LZMA2_MANTISSA_BASE: u64 = 2;
    const LZMA2_BASE_EXPONENT: u32 = 11;
    const LZMA_DICTIONARY_OFFSET: usize = 1;
    const LZMA_DICTIONARY_BYTES: usize = size_of::<u32>();

    match method_id {
        EncoderMethod::ID_LZMA2 => match properties.first().copied()? {
            LZMA2_MAX_DICTIONARY_CODE => Some(u64::from(u32::MAX)),
            code @ 0..LZMA2_MAX_DICTIONARY_CODE => {
                let mantissa = LZMA2_MANTISSA_BASE | u64::from(code & 1);
                let exponent = u32::from(code >> 1) + LZMA2_BASE_EXPONENT;
                Some(mantissa << exponent)
            }
            _ => None,
        },
        EncoderMethod::ID_LZMA => {
            let raw = properties
                .get(LZMA_DICTIONARY_OFFSET..)?
                .first_chunk::<LZMA_DICTIONARY_BYTES>()?;
            Some(u64::from(u32::from_le_bytes(*raw)))
        }
        _ => None,
    }
}

/// Models `lzma-rust2`'s `LzDecoder::grow_slow` doubling reallocation
/// where old and new dictionary buffers coexist.
fn lzma_growth_peak_bytes(
    dictionary_bytes: u64,
    unpacked_bytes: u64,
) -> u64 {
    const MIN_GROWTH_BYTES: u64 = 64 * 1024;
    const GROWTH_FACTOR: u64 = 2;

    let target_bytes = unpacked_bytes.min(dictionary_bytes);
    if target_bytes == 0 {
        return 0;
    }
    let previous_bytes = if target_bytes <= MIN_GROWTH_BYTES {
        0
    } else {
        let highest_bit_index =
            u64::BITS - 1 - (target_bytes - 1).leading_zeros();
        1_u64 << highest_bit_index
    };
    let capacity_bytes = previous_bytes
        .saturating_mul(GROWTH_FACTOR)
        .max(MIN_GROWTH_BYTES)
        .min(dictionary_bytes);
    previous_bytes.saturating_add(capacity_bytes)
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use super::*;
    use crate::book::source::Source;

    const MIXED_SEVENZ_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mixed_pages.7z"
    );

    #[test]
    fn sevenz_materializes_once_and_drains_non_page_members() {
        use crate::image::decode::codec;

        let source = Source::open(Path::new(MIXED_SEVENZ_FIXTURE))
            .expect("7z opens");
        let page_count = source.names().count().get();
        assert_eq!(page_count, 2);
        let mut pages = Vec::new();
        for index in 0..page_count {
            let name = source.name(index).expect("page listed");
            let bytes = source.bytes(index).expect("page materialized");
            let page =
                codec::still(&bytes, name).expect("fixture page decodes");
            assert_eq!(page.format(), Format::Png);
            pages.push(bytes.into_owned());
        }
        let [first, second] = pages.as_slice() else {
            panic!("two pages listed");
        };
        assert_ne!(first, second);
    }

    #[test]
    fn sevenzip_plan_orders_blocks_and_skips_unused() {
        let file_block_index =
            [Some(2), Some(0), None, Some(1), Some(2), None];
        let page_file_indices = [3, 2, 0, 4];
        let (planned_blocks, empty_pages) =
            schedule_blocks(&file_block_index, 3, &page_file_indices);
        let blocks: Vec<(usize, usize)> = planned_blocks
            .iter()
            .map(|planned| (planned.index, planned.page_count.get()))
            .collect();
        assert_eq!(blocks, [(1, 1), (2, 2)]);
        assert_eq!(empty_pages, [1]);
    }

    #[test]
    fn lzma_growth_peak_bytes_estimates_realloc_spike() {
        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;

        assert_eq!(
            lzma_growth_peak_bytes(1536 * MIB, 1_119_464_490),
            2560 * MIB
        );
        assert_eq!(
            lzma_growth_peak_bytes(1024 * MIB, MIB),
            512 * KIB + MIB
        );
        assert_eq!(lzma_growth_peak_bytes(16 * MIB, 147 * MIB), 24 * MIB);
        assert_eq!(lzma_growth_peak_bytes(0, MIB), 0);
        assert_eq!(lzma_growth_peak_bytes(MIB, 0), 0);
        assert_eq!(lzma_growth_peak_bytes(u64::MAX, u64::MAX), u64::MAX);
        assert!(
            lzma_growth_peak_bytes(MIB, 2 * MIB)
                <= lzma_growth_peak_bytes(4 * MIB, 2 * MIB)
        );
    }

    #[test]
    fn coder_dictionary_bytes_decodes_lzma_and_lzma2() {
        use sevenz_rust2::EncoderMethod;

        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;

        assert_eq!(
            coder_dictionary_bytes(EncoderMethod::ID_LZMA2, &[0]),
            Some(4 * KIB)
        );
        assert_eq!(
            coder_dictionary_bytes(EncoderMethod::ID_LZMA2, &[37]),
            Some(1536 * MIB)
        );
        assert_eq!(
            coder_dictionary_bytes(EncoderMethod::ID_LZMA2, &[40]),
            Some(u64::from(u32::MAX))
        );
        assert_eq!(
            coder_dictionary_bytes(EncoderMethod::ID_LZMA2, &[]),
            None
        );
        assert_eq!(
            coder_dictionary_bytes(
                EncoderMethod::ID_LZMA,
                &[0x5d, 0, 0, 0x01, 0]
            ),
            Some(64 * KIB)
        );
        assert_eq!(
            coder_dictionary_bytes(EncoderMethod::ID_LZMA, &[0x5d, 0, 0]),
            None
        );
        let mut previous = 0_u64;
        for code in 0..=40_u8 {
            let size =
                coder_dictionary_bytes(EncoderMethod::ID_LZMA2, &[code]);
            assert!(
                size.is_some(),
                "valid LZMA2 code {code} returned None"
            );
            if let Some(bytes) = size {
                assert!(
                    bytes > previous,
                    "code {code}: {bytes} not > {previous}"
                );
                previous = bytes;
            }
        }
        for code in 41..=u8::MAX {
            assert_eq!(
                coder_dictionary_bytes(EncoderMethod::ID_LZMA2, &[code]),
                None,
                "invalid LZMA2 code {code}"
            );
        }
    }
}
