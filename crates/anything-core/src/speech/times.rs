//! Where in a recording a line of its text is said.
//!
//! What is heard goes into the index a line for every sentence or so, and
//! in front of every line goes the second of the recording at which it
//! begins. It is written in characters that Unicode keeps free for a
//! program's own use (U+FDD0 and the ones after it), which are no part of
//! any word: the index passes over them, a search for what was said never
//! meets them, and nobody who looks at the text is shown them
//! ([`split`] takes them out and says what they said). Like the page
//! breaks of a PDF they travel with the text, so that a match can be
//! shown with its place for as long as the text is there.

/// Begins a time.
const MARK: char = '\u{FDEF}';
/// The digit 0 of a time; the other nine follow it.
const ZERO: u32 = 0xFDD0;
/// How [`MARK`] is written in UTF-8.
const MARK_BYTES: &[u8] = "\u{FDEF}".as_bytes();

/// Where the pieces of a recording begin in its text, and the second of
/// the recording at which each is said; in the order of the text.
pub type Times = Vec<(usize, u32)>;

/// Write the time `time` to `text`, in front of what is said then.
pub(crate) fn mark(time: u32, text: &mut String) {
    text.push(MARK);
    for digit in time.to_string().bytes() {
        text.extend(char::from_u32(ZERO + u32::from(digit - b'0')));
    }
}

/// What was heard in one piece of a recording, as one line of text: the
/// `lines` of it, each with the millisecond of the piece at which it
/// begins. Every line has its time in front of it but a first one that
/// begins with the piece, so that a piece that is heard as a whole is its
/// words and nothing else. [`lines`] takes it apart again.
pub(crate) fn join(lines: &[(u32, String)]) -> String {
    let mut text = String::new();
    for (i, (ms, line)) in lines.iter().enumerate() {
        if i > 0 || *ms > 0 {
            mark(*ms, &mut text);
        }
        text.push_str(line);
    }
    text
}

/// The lines of what was heard in one piece, as [`join`] wrote it, each
/// with the millisecond of the piece at which it begins.
pub fn lines(piece: &str) -> Vec<(u32, &str)> {
    let mut lines = Vec::new();
    let mut ms = 0;
    let mut rest = piece;
    loop {
        let (line, after) = match rest.find(MARK) {
            Some(at) => (&rest[..at], Some(&rest[at + MARK.len_utf8()..])),
            None => (rest, None),
        };
        let line = line.trim();
        if !line.is_empty() {
            lines.push((ms, line));
        }
        let Some(after) = after else {
            return lines;
        };
        let digits = after
            .char_indices()
            .find(|(_, c)| !(ZERO..=ZERO + 9).contains(&(*c as u32)))
            .map_or(after.len(), |(at, _)| at);
        // A mark without a time says nothing: the time before it stands.
        if digits > 0 {
            ms = after[..digits].chars().fold(0u32, |ms, c| {
                ms.saturating_mul(10).saturating_add(c as u32 - ZERO)
            });
        }
        rest = &after[digits..];
    }
}

/// Write what was heard in the piece that begins at `start_ms` of its
/// recording to `text`, as it goes into the index: a line for each of its
/// lines, with the second of the recording at which it is said in front.
pub(crate) fn place(start_ms: u32, piece: &str, text: &mut String) {
    for (ms, line) in lines(piece) {
        mark(start_ms.saturating_add(ms) / 1000, text);
        text.push_str(line);
        text.push('\n');
    }
}

/// Are there times in `text`?
pub fn has_times(text: &str) -> bool {
    memchr::memmem::find(text.as_bytes(), MARK_BYTES).is_some()
}

/// `text` without its times, and the times: for each, where in the text
/// that is returned the piece begins, and the second of the recording at
/// which it is said. Ascending. A text without times comes back as it is.
pub fn split(text: String) -> (String, Times) {
    if !has_times(&text) {
        return (text, Vec::new());
    }
    let mut plain = String::with_capacity(text.len());
    let mut times = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != MARK {
            plain.push(c);
            continue;
        }
        let mut seconds: Option<u32> = None;
        while let Some(digit) = chars
            .peek()
            .and_then(|&c| (c as u32).checked_sub(ZERO))
            .filter(|digit| *digit <= 9)
        {
            chars.next();
            seconds = Some(
                seconds
                    .unwrap_or(0)
                    .saturating_mul(10)
                    .saturating_add(digit),
            );
        }
        // A mark without a time says nothing.
        if let Some(seconds) = seconds {
            times.push((plain.len(), seconds));
        }
    }
    (plain, times)
}

/// `text` without its times.
pub fn strip(text: String) -> String {
    split(text).0
}

/// The second of the recording at which what stands at `offset` of the
/// text is said, by the `times` that [`split`] found in it. `None` for a
/// text without times, and for what stands before the first of them.
pub fn time_at(times: &[(usize, u32)], offset: usize) -> Option<u32> {
    let after = times.partition_point(|&(start, _)| start <= offset);
    after.checked_sub(1).map(|at| times[at].1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::TokenCursor;

    fn timed(pieces: &[(u32, &str)]) -> String {
        let mut text = String::new();
        for (seconds, words) in pieces {
            mark(*seconds, &mut text);
            text.push_str(words);
            text.push('\n');
        }
        text
    }

    #[test]
    fn times_come_out_as_they_went_in() {
        let text = timed(&[
            (0, "Okay, Houston."),
            (7, "We've had a problem here."),
            (151, "Say again, please."),
            (86_400, "Still there?"),
        ]);
        assert!(has_times(&text));
        let (plain, times) = split(text);
        assert_eq!(
            plain,
            "Okay, Houston.\nWe've had a problem here.\nSay again, please.\nStill there?\n"
        );
        assert_eq!(times, [(0, 0), (15, 7), (41, 151), (60, 86_400)]);
        for (start, _) in &times {
            assert!(plain.is_char_boundary(*start));
        }
        assert_eq!(time_at(&times, 0), Some(0));
        assert_eq!(time_at(&times, 14), Some(0));
        assert_eq!(time_at(&times, 15), Some(7));
        assert_eq!(time_at(&times, 59), Some(151));
        assert_eq!(time_at(&times, plain.len()), Some(86_400));
    }

    #[test]
    fn a_text_without_times_is_left_alone() {
        let text = "Dear all,\nthe 7 samurai at 15:30.\n".to_string();
        assert!(!has_times(&text));
        assert_eq!(split(text.clone()), (text.clone(), Vec::new()));
        assert_eq!(strip(text.clone()), text);
        assert_eq!(time_at(&[], 3), None);
        // What is said before the first time has none.
        assert_eq!(time_at(&[(10, 4)], 9), None);
    }

    #[test]
    fn what_is_not_a_time_is_no_time() {
        // A mark that nothing follows, and one in the middle of a text
        // that some other program wrote.
        let text = format!("a{MARK}b{MARK}");
        assert_eq!(split(text), ("ab".to_string(), Vec::new()));
        // A time too long to be one does not wrap around.
        let mut text = String::new();
        mark(u32::MAX, &mut text);
        text.push('\u{FDD9}');
        text.push('x');
        assert_eq!(split(text), ("x".to_string(), vec![(0, u32::MAX)]));
    }

    #[test]
    fn a_piece_keeps_the_times_of_its_lines() {
        let heard = [
            (0, "Okay, Houston.".to_string()),
            (2_400, "We've had a problem here.".to_string()),
            (26_950, "Say again, please.".to_string()),
        ];
        let piece = join(&heard);
        // One line, as what is remembered of a piece has to be.
        assert!(!piece.chars().any(|c| c.is_control() || c == '\n'));
        assert!(piece.starts_with("Okay, Houston."));
        assert_eq!(
            lines(&piece),
            [
                (0, "Okay, Houston."),
                (2_400, "We've had a problem here."),
                (26_950, "Say again, please.")
            ]
        );
        // In the index it is a line for each, with the second of the
        // recording: the piece begins 1:59.5 into it.
        let mut text = String::new();
        place(119_500, &piece, &mut text);
        let (plain, times) = split(text);
        assert_eq!(
            plain,
            "Okay, Houston.\nWe've had a problem here.\nSay again, please.\n"
        );
        assert_eq!(times, [(0, 119), (15, 121), (41, 146)]);

        // A piece that does not begin with its first words says so.
        let late = join(&[(160, "At another time".to_string())]);
        assert_eq!(lines(&late), [(160, "At another time")]);
        // One that was heard as a whole is its words and nothing else,
        // as it was before there were times in pieces.
        assert_eq!(join(&[(0, "walrus harbour".to_string())]), "walrus harbour");
        assert_eq!(lines("walrus harbour"), [(0, "walrus harbour")]);
        let mut text = String::new();
        place(9_999, "walrus harbour", &mut text);
        assert_eq!(split(text), ("walrus harbour\n".to_string(), vec![(0, 9)]));
        // Nothing is nothing, and a mark without a time changes none.
        assert!(lines("").is_empty());
        assert!(lines(&join(&[])).is_empty());
        assert_eq!(lines(&format!("a{MARK}b{MARK}")), [(0, "a"), (0, "b")]);
    }

    #[test]
    fn the_index_does_not_see_times() {
        let text = timed(&[(12, "main bus"), (3_599, "undervolt 42")]);
        let mut cursor = TokenCursor::new(&text);
        let mut words = Vec::new();
        let mut word = String::new();
        while cursor.next_into(&mut word).is_some() {
            words.push(word.clone());
        }
        assert_eq!(words, ["main", "bus", "undervolt", "42"]);
    }
}
