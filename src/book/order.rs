use std::cmp::Ordering;
use std::iter;

const ARCHIVE_PATH_SEPARATORS: [char; 2] = ['/', '\\'];

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Token<'text> {
    BeforeDigits(u8),
    Digits {
        digit_count: usize,
        digits: &'text [u8],
    },
    AfterDigits(u8),
}

#[derive(PartialEq, Eq)]
struct Segment<'text>(&'text str);

impl Ord for Segment<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_segment(self.0, other.0)
    }
}

impl PartialOrd for Segment<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) fn entry_dir(entry: &str) -> &str {
    split_entry_path(entry).0
}

pub(super) fn compare_segment(left: &str, right: &str) -> Ordering {
    tokens(left.as_bytes())
        .cmp(tokens(right.as_bytes()))
        .then_with(|| left.cmp(right))
}

pub(super) fn compare_file_name(left: &str, right: &str) -> Ordering {
    let (left_stem, left_extension) = split_file_extension(left);
    let (right_stem, right_extension) = split_file_extension(right);
    (Segment(left_stem), Segment(left_extension))
        .cmp(&(Segment(right_stem), Segment(right_extension)))
}

/// Keeps each `entry_dir` contiguous for `PageNames::dir_sections`, and
/// returns `Equal` only for identical strings for `source::duplicate_name`.
pub(super) fn compare_archive_entry(left: &str, right: &str) -> Ordering {
    let (left_dir, left_file_name) = split_entry_path(left);
    let (right_dir, right_file_name) = split_entry_path(right);
    let dir_order = if left_dir == right_dir {
        Ordering::Equal
    } else {
        dir_components(left_dir)
            .cmp(dir_components(right_dir))
            .then_with(|| left_dir.cmp(right_dir))
    };
    dir_order
        .then_with(|| compare_file_name(left_file_name, right_file_name))
        .then_with(|| left.cmp(right))
}

fn split_entry_path(entry: &str) -> (&str, &str) {
    entry
        .rsplit_once(ARCHIVE_PATH_SEPARATORS)
        .unwrap_or(("", entry))
}

fn tokens(mut bytes: &[u8]) -> impl Iterator<Item = Token<'_>> {
    iter::from_fn(move || {
        let (&byte, rest) = bytes.split_first()?;
        if byte.is_ascii_digit() {
            let (digits, remaining) = split_digit_value(bytes);
            bytes = remaining;
            Some(Token::Digits {
                digit_count: digits.len(),
                digits,
            })
        } else {
            bytes = rest;
            let lowercase = byte.to_ascii_lowercase();
            Some(if lowercase < b'0' {
                Token::BeforeDigits(lowercase)
            } else {
                Token::AfterDigits(lowercase)
            })
        }
    })
}

fn dir_components(dir: &str) -> impl Iterator<Item = Segment<'_>> {
    (!dir.is_empty())
        .then(|| dir.split(ARCHIVE_PATH_SEPARATORS).map(Segment))
        .into_iter()
        .flatten()
}

fn split_file_extension(file_name: &str) -> (&str, &str) {
    let Some((stem, extension)) = file_name.rsplit_once('.') else {
        return (file_name, "");
    };
    if stem.is_empty() || extension.is_empty() {
        return (file_name, "");
    }
    (stem, extension)
}

fn split_digit_value(bytes: &[u8]) -> (&[u8], &[u8]) {
    let run_end = bytes
        .iter()
        .position(|byte| !byte.is_ascii_digit())
        .unwrap_or(bytes.len());
    let (digit_run, rest) = bytes.split_at(run_end);
    let significant_start = digit_run
        .iter()
        .position(|&byte| byte != b'0')
        .unwrap_or(digit_run.len());
    let (_, significant) = digit_run.split_at(significant_start);
    (significant, rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_strict_order(
        items: &[&str],
        compare: impl Fn(&str, &str) -> Ordering,
    ) {
        for (before, after) in items.iter().zip(items.iter().skip(1)) {
            assert_eq!(
                compare(before, after),
                Ordering::Less,
                "expected {before:?} < {after:?}"
            );
        }
    }

    #[test]
    fn segment_and_file_name_order() {
        assert_strict_order(&["v1.2", "v1.2.1", "v1.10"], compare_segment);
        assert_strict_order(
            &[
                "actor1-1.png",
                "actor2-9.png",
                "actor2-10.png",
                "CG01_1.png",
                "CG12_9.png",
                "CG12_10.png",
                "CG_1.png",
                "CGA.png",
                "CGa.png",
                "choubun.png",
                "ME-actor2.png",
                "SB-actor1.png",
            ],
            compare_file_name,
        );
        assert_strict_order(&["010.png", "10.png"], compare_file_name);
        assert_strict_order(
            &["1-1.png", "01-2.png", "1-3.png"],
            compare_file_name,
        );
        assert_strict_order(
            &["Page1.png", "page1.png", "page2.png", "Page10.png"],
            compare_file_name,
        );
        assert_strict_order(
            &[
                "page.png",
                "page (1).png",
                "page-1.png",
                "page.a.png",
                "page2.png",
            ],
            compare_file_name,
        );
        assert_strict_order(
            &["01.jpg", "01.png", "01.5.png"],
            compare_file_name,
        );
        assert_strict_order(
            &[".png", "a.jpg", "a.png", "a."],
            compare_file_name,
        );
        assert_strict_order(
            &["第1話.cbz", "第10話.cbz"],
            compare_file_name,
        );
    }

    #[test]
    fn archive_entry_order() {
        assert_strict_order(
            &["ch1/01.png", "ch1/sub/01.png", "ch1 (bonus)/01.png"],
            compare_archive_entry,
        );
        assert_strict_order(
            &["b/001.png", "b/z.png", "b/deep/001.png"],
            compare_archive_entry,
        );
        assert_strict_order(
            &["Ch1/01.png", "Ch1/03.png", "ch1/02.png"],
            compare_archive_entry,
        );
        assert_strict_order(
            &["a/1.png", "a\\1.png", "a/b/1.png", "a\\b\\2.png"],
            compare_archive_entry,
        );
    }
}
