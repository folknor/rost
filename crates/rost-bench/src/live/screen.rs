use roest::live::Snapshot;

use super::clock::ClockTime;
use crate::out::say;

/// Shown where words are missing, and never counted as one.
const GAP_MARK: &str = "[...]";

/// What one change left on screen, at a time on the clock.
pub(super) struct Change {
    pub(super) at: ClockTime,
    /// The end of the audio its text is from.
    pub(super) shown_to: Option<ClockTime>,
    /// Byte count decreased, including punctuation.
    pub(super) withdrawn: bool,
    /// Old whitespace-delimited words absent from the new text in order.
    pub(super) erased: usize,
}

pub(super) fn observe(
    changes: &mut Vec<Change>,
    before: &Snapshot,
    after: &Snapshot,
    at: ClockTime,
    show: bool,
) -> anyhow::Result<()> {
    if after.committed == before.committed && after.tentative == before.tentative {
        return Ok(());
    }
    // A withdrawal to a blank screen still counts as a change, but
    // no audio is visible then. A cut alone has published no words.
    let shown_to = after
        .tentative_range
        .as_ref()
        .filter(|_| !after.tentative.is_empty())
        .map(|range| range.end)
        .or(after.committed_range.as_ref().map(|range| range.end))
        .map(ClockTime::of_audio);
    changes.push(Change {
        at,
        shown_to,
        erased: erased(before, after),
        withdrawn: after.committed.len() + after.tentative.len()
            < before.committed.len() + before.tentative.len(),
    });
    if show {
        say!(
            "  {:6.2} s, audio to {:6.2} s: [{}] {}",
            at.seconds(),
            shown_to.map_or(f64::NAN, ClockTime::seconds),
            after.committed_with(GAP_MARK),
            after.tentative_with(GAP_MARK)
        )?;
    }
    Ok(())
}

// Count deletions and substitutions even when the text grew. Match the
// longest common subsequence so that an edit near the start need not cost
// the entire suffix. Include punctuation and case as the reader sees them.
fn erased(before: &Snapshot, after: &Snapshot) -> usize {
    fn words(snapshot: &Snapshot) -> impl Iterator<Item = &str> {
        snapshot
            .committed
            .split_whitespace()
            .chain(snapshot.tentative.split_whitespace())
    }
    let skip = words(before)
        .zip(words(after))
        .take_while(|(a, b)| a == b)
        .count();
    let new: Vec<_> = words(after).skip(skip).collect();
    let mut matched = vec![0; new.len() + 1];
    let mut old = 0;
    for word in words(before).skip(skip) {
        old += 1;
        let mut previous = 0;
        for (i, &other) in new.iter().enumerate() {
            let len = if word == other {
                previous + 1
            } else {
                matched[i].max(matched[i + 1])
            };
            previous = std::mem::replace(&mut matched[i + 1], len);
        }
    }
    old - matched[new.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revisions_count_words_even_when_text_grows_or_changes_status() {
        let screen = |committed: &str, tentative: &str| Snapshot {
            committed: committed.into(),
            tentative: tentative.into(),
            ..Snapshot::default()
        };
        let first = screen("", "Så går jeg jeg hjem");
        assert_eq!(erased(&first, &screen("Så går", "jeg jeg hjem")), 0);
        assert_eq!(erased(&first, &screen("Så", "gikk jeg hjem igjen nå")), 2);
        assert_eq!(erased(&first, &screen("", "")), 5);
    }

    #[test]
    fn observes_preview_and_withdrawal_without_aging_a_blank_screen() {
        let blank = Snapshot::default();
        let preview = Snapshot {
            tentative: "hei".into(),
            tentative_range: Some(0..roest::audio::SAMPLE_RATE),
            ..Snapshot::default()
        };
        let mut changes = Vec::new();
        let at = |second| ClockTime::of_audio(second * roest::audio::SAMPLE_RATE);
        observe(&mut changes, &blank, &preview, at(2), false).expect("nothing printed");
        observe(&mut changes, &preview, &preview, at(3), false).expect("nothing printed");
        observe(&mut changes, &preview, &blank, at(4), false).expect("nothing printed");
        assert_eq!(changes.len(), 2);
        assert_eq!(changes[0].shown_to, Some(at(1)));
        assert_eq!(changes[1].shown_to, None);
        assert!(changes[1].withdrawn);
    }

    #[test]
    fn ages_committed_words_from_their_piece() {
        let piece = 0..30 * roest::audio::SAMPLE_RATE;
        let screen = Snapshot {
            committed: "hei".into(),
            committed_range: Some(piece.clone()),
            ..Snapshot::default()
        };
        let mut changes = Vec::new();
        observe(
            &mut changes,
            &Snapshot::default(),
            &screen,
            ClockTime::of_audio(piece.end),
            false,
        )
        .expect("nothing printed");
        assert_eq!(changes[0].shown_to, Some(ClockTime::of_audio(piece.end)));
    }
}
