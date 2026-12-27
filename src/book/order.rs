use std::cmp::Ordering;
use std::iter;
use std::num::NonZeroUsize;
use std::ops::Deref;

use strum::VariantArray;

const ARCHIVE_PATH_SEPARATORS: [char; 2] = ['/', '\\'];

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
    pub fn new(names: Vec<String>) -> anyhow::Result<Self> {
        let Some(count) = NonZeroUsize::new(names.len()) else {
            anyhow::bail!("no image pages found");
        };
        Ok(Self { names, count })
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
        self.names
            .chunk_by(|left, right| entry_dir(left) == entry_dir(right))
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

fn entry_dir(entry: &str) -> &str {
    split_entry_path(entry).0
}

pub fn split_entry_display(entry: &str) -> (Option<&str>, &str, &str) {
    let Some((parent_path, file_name)) = entry
        .rsplit_once(ARCHIVE_PATH_SEPARATORS)
        .filter(|&(_, file_name)| !file_name.is_empty())
    else {
        let (stem, extension) = split_file_extension(entry);
        return (None, stem, extension);
    };
    let inner_dir = parent_path
        .rsplit(ARCHIVE_PATH_SEPARATORS)
        .next()
        .filter(|segment| !segment.is_empty());
    let (stem, extension) = split_file_extension(file_name);
    (inner_dir, stem, extension)
}

pub fn compare_segment(left: &str, right: &str) -> Ordering {
    tokens(left.as_bytes())
        .cmp(tokens(right.as_bytes()))
        .then_with(|| left.cmp(right))
}

pub fn compare_file_name(left: &str, right: &str) -> Ordering {
    let (left_stem, left_extension) = split_file_extension(left);
    let (right_stem, right_extension) = split_file_extension(right);
    (Segment(left_stem), Segment(left_extension))
        .cmp(&(Segment(right_stem), Segment(right_extension)))
}

/// Keeps each `entry_dir` contiguous for `PageNames::dir_sections`, and
/// returns `Equal` only for identical strings for `archive::unpack::duplicate_name`.
pub fn compare_archive_entry(left: &str, right: &str) -> Ordering {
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

pub fn split_file_extension(file_name: &str) -> (&str, &str) {
    let Some((stem, extension)) = file_name.rsplit_once('.') else {
        return (file_name, "");
    };
    if stem.is_empty() || extension.is_empty() {
        return (file_name, "");
    }
    file_name
        .split_at_checked(stem.len())
        .unwrap_or((file_name, ""))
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
#[expect(
    clippy::expect_used,
    reason = "a panic in test code is inconsequential"
)]
mod tests {
    use proptest::collection;
    use proptest::prelude::Strategy;
    use proptest::test_runner::TestCaseError;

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

    fn assert_strict_order(
        items: &[&str],
        compare: impl Fn(&str, &str) -> Ordering,
    ) {
        for (left_index, &left) in items.iter().enumerate() {
            assert_eq!(
                compare(left, left),
                Ordering::Equal,
                "expected {left:?} == {left:?}"
            );
            for &right in items.iter().skip(left_index + 1) {
                assert_eq!(
                    compare(left, right),
                    Ordering::Less,
                    "expected {left:?} < {right:?}"
                );
                assert_eq!(
                    compare(right, left),
                    Ordering::Greater,
                    "expected {right:?} > {left:?}"
                );
            }
        }
    }

    #[test]
    fn split_entry_display_handles_paths_and_separators() {
        assert_eq!(split_entry_display("p1.png"), (None, "p1", ".png"));
        assert_eq!(
            split_entry_display("b/010.png"),
            (Some("b"), "010", ".png")
        );
        assert_eq!(
            split_entry_display("b/deep/005.png"),
            (Some("deep"), "005", ".png")
        );
        assert_eq!(
            split_entry_display("b\\010.png"),
            (Some("b"), "010", ".png")
        );
        assert_eq!(split_entry_display("/"), (None, "/", ""));
    }

    #[test]
    fn split_file_extension_handles_dots_and_unicode() {
        assert_eq!(split_file_extension("p_019.jpg"), ("p_019", ".jpg"));
        assert_eq!(
            split_file_extension("archive.tar.gz"),
            ("archive.tar", ".gz")
        );
        assert_eq!(split_file_extension(".hidden"), (".hidden", ""));
        assert_eq!(split_file_extension("README"), ("README", ""));
        assert_eq!(split_file_extension("file."), ("file.", ""));
        assert_eq!(split_file_extension("第1話.avif"), ("第1話", ".avif"));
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

    fn file_name_strategy() -> impl Strategy<Value = String> {
        use proptest::sample;

        const FRAGMENTS: &[&str] = &[
            "a", "A", "b", "Z", "0", "00", "01", "1", "2", "10", ".", "/",
            "\\", "-", "_", " ", "png", "第", "話",
        ];
        collection::vec(sample::select(FRAGMENTS), 0..=10)
            .prop_map(|parts| parts.concat())
    }

    fn assert_total_order(
        left: &str,
        middle: &str,
        right: &str,
        compare: impl Fn(&str, &str) -> Ordering,
    ) -> Result<(), TestCaseError> {
        use proptest::prop_assert_eq;

        prop_assert_eq!(compare(left, left), Ordering::Equal);
        prop_assert_eq!(
            compare(left, middle).reverse(),
            compare(middle, left)
        );
        prop_assert_eq!(
            compare(middle, right).reverse(),
            compare(right, middle)
        );
        prop_assert_eq!(
            compare(left, right).reverse(),
            compare(right, left)
        );
        if compare(left, middle) == Ordering::Less
            && compare(middle, right) == Ordering::Less
        {
            prop_assert_eq!(compare(left, right), Ordering::Less);
        }
        if compare(left, middle) == Ordering::Equal
            && compare(middle, right) == Ordering::Equal
        {
            prop_assert_eq!(compare(left, right), Ordering::Equal);
        }
        Ok(())
    }

    proptest::proptest! {
        #[test]
        fn comparators_are_total_orders(
            left in file_name_strategy(),
            middle in file_name_strategy(),
            right in file_name_strategy(),
        ) {
            use proptest::prop_assert_eq;

            assert_total_order(&left, &middle, &right, compare_segment)?;
            assert_total_order(&left, &middle, &right, compare_file_name)?;
            assert_total_order(
                &left,
                &middle,
                &right,
                compare_archive_entry,
            )?;
            prop_assert_eq!(
                compare_archive_entry(&left, &middle) == Ordering::Equal,
                left == middle
            );
        }

        #[test]
        fn archive_entry_order_groups_entry_dirs_contiguously(
            mut entries in collection::vec(file_name_strategy(), 0..=40),
        ) {
            use std::collections::HashSet;

            use proptest::prop_assert;

            entries.sort_by(|left, right| {
                compare_archive_entry(left, right)
            });
            let mut seen_dirs = HashSet::new();
            let mut previous_dir: Option<&str> = None;
            for entry in &entries {
                let current_dir = entry_dir(entry);
                if previous_dir != Some(current_dir) {
                    prop_assert!(
                        seen_dirs.insert(current_dir),
                        "entry_dir {current_dir:?} appeared in multiple runs"
                    );
                    previous_dir = Some(current_dir);
                }
            }
        }
    }
}
