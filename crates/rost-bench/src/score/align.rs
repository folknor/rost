use std::ops::AddAssign;

use anyhow::{Context, Result, ensure};

use crate::corpus::Clip;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counts {
    pub(super) wrong: usize,
    pub(super) missing: usize,
    pub(super) invented: usize,
}

/// What an alignment is chosen by: the fewest errors, and among those the fewest gaps.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Cost {
    errors: usize,
    /// Words with no counterpart on the other side.
    gaps: usize,
}

impl Counts {
    fn cost(self) -> Cost {
        let gaps = self.missing + self.invented;
        Cost {
            errors: self.wrong + gaps,
            gaps,
        }
    }
}

impl AddAssign for Counts {
    fn add_assign(&mut self, other: Self) {
        self.wrong += other.wrong;
        self.missing += other.missing;
        self.invented += other.invented;
    }
}

/// Lowercase letters and digits, which is all that is compared.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Word(String);

fn words(text: &str) -> Vec<Word> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(|word| Word(word.to_lowercase()))
        .collect()
}

/// A part of the answer, as written and in the other forms that are as right. Any of them can be
/// empty.
struct Group {
    written: Vec<Word>,
    accepted: Vec<Vec<Word>>,
}

/// The right answer for a clip.
pub(super) struct Reference {
    /// In order, and together all of the text.
    groups: Vec<Group>,
    /// Words that do not count when they are heard.
    ignored: Vec<Word>,
}

impl Reference {
    /// Locates the accepted spans in the original text, before punctuation can change their
    /// boundaries.
    pub(super) fn new(clip: &Clip) -> Result<Self> {
        let mut spans = Vec::new();
        for accept in &clip.accept {
            let mut starts = occurrences(&clip.text, &accept.span);
            let start = starts.next().context("accept span is absent")?;
            ensure!(starts.next().is_none(), "accept span occurs more than once");
            spans.push((start..start + accept.span.len(), accept));
        }
        spans.sort_unstable_by_key(|(range, _)| range.start);
        let plain = |text| Group {
            written: words(text),
            accepted: Vec::new(),
        };
        let mut groups = Vec::new();
        let mut previous = 0;
        for (range, accept) in spans {
            ensure!(range.start >= previous, "accept spans overlap");
            groups.push(plain(&clip.text[previous..range.start]));
            groups.push(Group {
                written: words(&accept.span),
                accepted: accept.forms.iter().map(|form| words(form)).collect(),
            });
            previous = range.end;
        }
        groups.push(plain(&clip.text[previous..]));
        Ok(Self {
            groups,
            ignored: clip.ignore.iter().flat_map(|word| words(word)).collect(),
        })
    }

    /// The answer for clips played one after another. Only ignore words absent from every form.
    pub(super) fn joined<'a>(clips: impl IntoIterator<Item = &'a Clip>) -> Result<Self> {
        let mut all = Self {
            groups: Vec::new(),
            ignored: Vec::new(),
        };
        for clip in clips {
            let one = Self::new(clip)?;
            all.groups.extend(one.groups);
            all.ignored.extend(one.ignored);
        }
        // A joined transcript has no clip boundaries. Preserve every possible answer.
        all.ignored.retain(|word| {
            !all.groups.iter().any(|group| {
                group.written.contains(word)
                    || group.accepted.iter().any(|form| form.contains(word))
            })
        });
        Ok(all)
    }

    pub(super) fn score(&self, transcript: &str) -> Counts {
        let mut heard = words(transcript);
        heard.retain(|word| !self.ignored.contains(word));
        let mut row: Vec<_> = (0..=heard.len())
            .map(|invented| Counts {
                invented,
                ..Counts::default()
            })
            .collect();

        // Run word-level edit distance along each form from the same prefix row.
        // The cheapest alignment for each transcript prefix can continue at the join.
        // Of equally cheap ones the earlier form stands, and the written one is first.
        for group in &self.groups {
            let mut best = align(row.clone(), &group.written, &heard);
            for form in &group.accepted {
                for (best, candidate) in best.iter_mut().zip(align(row.clone(), form, &heard)) {
                    if candidate.cost() < best.cost() {
                        *best = candidate;
                    }
                }
            }
            row = best;
        }
        row[heard.len()]
    }
}

/// Where `span` is in `text` as whole words, also where one occurrence overlaps another. An empty
/// span is nowhere.
fn occurrences(text: &str, span: &str) -> impl Iterator<Item = usize> {
    text.char_indices().map(|(at, _)| at).filter(move |&at| {
        !span.is_empty()
            && !text[..at].ends_with(char::is_alphanumeric)
            && text[at..]
                .strip_prefix(span)
                .is_some_and(|rest| !rest.starts_with(char::is_alphanumeric))
    })
}

fn align(mut row: Vec<Counts>, form: &[Word], heard: &[Word]) -> Vec<Counts> {
    for word in form {
        let mut diagonal = row[0];
        row[0].missing += 1;
        for (index, heard) in heard.iter().enumerate() {
            let left = row[index];
            let above = &mut row[index + 1];
            let replace = Counts {
                wrong: diagonal.wrong + usize::from(word != heard),
                ..diagonal
            };
            let delete = Counts {
                missing: above.missing + 1,
                ..*above
            };
            let insert = Counts {
                invented: left.invented + 1,
                ..left
            };
            diagonal = *above;
            // Of equally cheap edits the first stands.
            *above = [replace, delete, insert]
                .into_iter()
                .min_by_key(|counts| counts.cost())
                .expect("three edit options");
        }
    }
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(answer: &str) -> Clip {
        let json = format!(r#"{{"file":"synthetic.wav","digest":"0000000000000000",{answer}}}"#);
        serde_json::from_str(&json).expect("valid synthetic clip")
    }

    fn score(answer: &str, transcript: &str) -> Counts {
        Reference::new(&clip(answer))
            .expect("valid spans")
            .score(transcript)
    }

    #[test]
    fn joined_answers_keep_words_ignored_elsewhere() {
        let first = clip(r#""text":"a","accept":[],"ignore":["B","c","eh"]"#);
        let second = clip(r#""text":"b","accept":[{"span":"b","forms":["c"]}],"ignore":[]"#);
        let reference = Reference::joined([&first, &second]).expect("valid join");
        let answer = format!("{} {}", first.text, second.text);
        assert_eq!(reference.score(&answer), Counts::default());
        assert_eq!(reference.score("a eh c"), Counts::default());
    }

    #[test]
    fn accepted_spans_combine_and_keep_the_original() {
        let answer = r#"
            "text": "Brygga åpner klokka ni. Prisen er tre komma sju.",
            "accept": [
                {"span": "tre komma sju", "forms": ["3,7"]},
                {"span": "klokka ni", "forms": ["9.00", "ni"]}
            ],
            "ignore": ["eh"]
        "#;
        for transcript in [
            "Eh, brygga åpner 9.00\nprisen er 3,7",
            "BRYGGA ÅPNER\u{a0}ni prisen er tre komma sju.",
            "brygga åpner klokka ni prisen er 3,7",
        ] {
            assert_eq!(score(answer, transcript), Counts::default());
        }
    }

    #[test]
    fn separates_the_three_edits() {
        assert_eq!(
            score(
                r#""text":"a b c d e f","accept":[],"ignore":[]"#,
                "a x c e f z"
            ),
            Counts {
                wrong: 1,
                missing: 1,
                invented: 1
            }
        );
    }

    #[test]
    fn silence_counts_all_words_after_ignores_as_inventions() {
        assert_eq!(
            score(r#""text":"","accept":[],"ignore":["eh"]"#, "EH! noe nytt"),
            Counts {
                invented: 2,
                ..Counts::default()
            }
        );
    }

    #[test]
    fn the_written_form_stands_when_another_costs_the_same() {
        let answer = r#""text":"a b","accept":[{"span":"a b","forms":["a b c d"]}],"ignore":[]"#;
        assert_eq!(
            score(answer, "a b c"),
            Counts {
                invented: 1,
                ..Counts::default()
            }
        );
    }

    #[test]
    fn a_span_must_be_in_the_text_once_as_whole_words() {
        let fails = |text: &str, span: &str| {
            let answer =
                format!(r#""text":"{text}","accept":[{{"span":"{span}","forms":[]}}],"ignore":[]"#);
            Reference::new(&clip(&answer))
                .err()
                .map(|why| why.to_string())
        };
        assert_eq!(fails("ja vi", "ja"), None);
        assert_eq!(fails("jada ja", "ja"), None);
        let absent = Some("accept span is absent".to_owned());
        assert_eq!(fails("jada", "ja"), absent);
        assert_eq!(fails("ja", ""), absent);
        let twice = Some("accept span occurs more than once".to_owned());
        assert_eq!(fails("ja nei ja", "ja"), twice);
        assert_eq!(fails("ja ja ja", "ja ja"), twice);
    }
}
