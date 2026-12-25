//! Find the place in a long text that shows an answer, by zooming in: ask which section shows it,
//! cut that section up, and ask again.
use crate::chunker::split_chunks;
use crate::provider::{DecisionProvider, DecisionQuestion, DecisionRequest, ProviderError};
use crate::spec::CascadeConfig;
use crate::telemetry::Telemetry;
use serde::Serialize;
use std::collections::BTreeMap;

const PIECE_CHARS: usize = 200;
const SECTIONS: usize = 32;
/// If the model cannot tell which piece it is, a section up to this long is a good enough place.
const NEAR_BYTES: usize = 1500;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Place {
    /// Counted from 1.
    pub line: usize,
    pub passage: String,
}

/// `None` if nothing shows it, as when the answer is that something is missing.
pub fn locate(
    text: &str,
    question: &str,
    answer: &str,
    cfg: &CascadeConfig,
    provider: &dyn DecisionProvider,
    spent: &mut Telemetry,
) -> Result<Option<Place>, ProviderError> {
    let lines = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
    let pieces: Vec<Place> = lines
        .flat_map(|(n, l)| split_chunks(l, PIECE_CHARS).into_iter().map(move |passage| Place { line: n + 1, passage }))
        .collect();
    let len = |p: &Place| p.passage.len() + 1;
    let bytes = |p: &[Place]| p.iter().map(len).sum::<usize>();
    let mut here = &pieces[..];
    while here.len() > 1 {
        // Even sections, in as many calls as the model needs to read them.
        let size = (bytes(here) / SECTIONS).min(cfg.read_bytes / SECTIONS);
        let mut room = 0;
        let sections: Vec<&[Place]> = here
            .chunk_by(|a, b| {
                room = room.max(len(a)) + len(b);
                let same = room <= size;
                if !same {
                    room = 0;
                }
                same
            })
            .collect();
        let mut best = (0.0, here);
        for some in sections.chunks(SECTIONS) {
            let (mut input, mut questions) = (String::new(), BTreeMap::new());
            for (n, section) in some.iter().enumerate() {
                let text: Vec<&str> = section.iter().map(|p| p.passage.as_str()).collect();
                input += &format!("[SEC {n}]\n{}\n\n", text.join("\n"));
                let instructions = format!("The question is: {question}\nThe answer is: {answer}\nDoes [SEC {n}] contain the words that show this answer?");
                questions.insert(format!("s{n}"), DecisionQuestion::Noul { instructions });
            }
            let reply = provider.decide(&DecisionRequest { model: cfg.decision_model.clone(), input: input.into(), questions })?;
            spent.record_decision(&cfg.decision_model, &reply.usage);
            for (n, section) in some.iter().enumerate() {
                let p = reply.answers.get(&format!("s{n}")).map_or(0.0, |a| a.as_noul());
                if p > best.0 {
                    best = (p, *section);
                }
            }
        }
        if best.0 < 0.5 {
            if here.len() == pieces.len() || bytes(here) > NEAR_BYTES {
                return Ok(None);
            }
            break;
        }
        here = best.1;
    }
    let passage: Vec<&str> = here.iter().map(|p| p.passage.as_str()).collect();
    Ok(here.first().map(|p| Place { line: p.line, passage: passage.join("\n") }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{DecisionAnswer, DecisionResponse};
    use std::cell::Cell;

    /// Says yes for a section that holds the word, and refuses more than it can read.
    struct Finds(&'static str, usize, Cell<usize>);
    impl DecisionProvider for Finds {
        fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
            self.2.set(self.2.get() + 1);
            let text = req.input.text();
            assert!(text.len() < self.1, "{}", text.len());
            let has = |k: &str| text.split(&format!("[SEC {}]\n", &k[1..])).nth(1).unwrap().split("[SEC ").next().unwrap().contains(self.0);
            let answers = req.questions.keys().map(|k| (k.clone(), DecisionAnswer::Noul { noul: if has(k) { 0.9 } else { 0.1 }, confidence: 0.9 })).collect();
            Ok(DecisionResponse { answers, usage: Default::default() })
        }
    }

    #[test]
    fn zooms_in_on_the_line_without_reading_too_much_at_once() {
        let mut lines = vec!["Nothing of note is said here, and at some length.".to_string(); 60_000];
        lines[41_234] = format!("{} It renews by itself.", "Long. ".repeat(200));
        let cfg = CascadeConfig::default();
        let look = |word, text: &str| {
            let model = Finds(word, cfg.read_bytes + 10_000, Cell::new(0));
            (locate(text, "Does it renew?", "yes", &cfg, &model, &mut Telemetry::default()).unwrap(), model.2.get())
        };
        let (place, calls) = look("renews", &lines.join("\n"));
        let place = place.unwrap();
        assert!(place.line == 41_235 && place.passage.contains("renews") && calls < 14 && place.passage.len() <= 200, "{place:?} {calls}");
        assert_eq!(look("absent", &lines.join("\n")).0, None);
        assert_eq!(look("absent", "").0, None);
    }
}
