use crate::ledger::EvidenceItem;
use regex::Regex;
use std::collections::BTreeSet;
use std::sync::OnceLock;

/// Non-truncating recursive paragraph / line / sentence chunker.
///
/// Guarantees no text is silently truncated even when a document has few blank lines
/// or very long single-line paragraphs.
pub fn split_chunks(text: &str, max_chunk_chars: usize) -> Vec<String> {
    static PARA_SPLIT: OnceLock<Regex> = OnceLock::new();
    let rx = PARA_SPLIT.get_or_init(|| Regex::new(r"\n\s*\n+").expect("valid regex"));
    let max_c = max_chunk_chars.max(64);

    let mut units = Vec::new();
    for para in rx.split(text) {
        let p = para.trim();
        if p.is_empty() {
            continue;
        }
        if p.chars().count() <= max_c {
            units.push(p.to_string());
            continue;
        }
        for line in p.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if line.chars().count() <= max_c {
                units.push(line.to_string());
            } else {
                // Hard-wrap long single lines on sentence/word boundaries without dropping text.
                let chars: Vec<char> = line.chars().collect();
                let mut start = 0;
                while start < chars.len() {
                    let mut end = (start + max_c).min(chars.len());
                    if end < chars.len() {
                        let slice: String = chars[start..end].iter().collect();
                        let half = max_c / 2;
                        let cut = slice
                            .rfind(". ")
                            .filter(|idx| slice[..*idx].chars().count() > half)
                            .map(|idx| slice[..idx].chars().count() + 1)
                            .or_else(|| {
                                slice
                                    .rfind(' ')
                                    .filter(|idx| *idx > 0)
                                    .map(|idx| slice[..idx].chars().count() + 1)
                            });
                        if let Some(rel) = cut {
                            end = start + rel;
                        }
                    }
                    let piece: String = chars[start..end].iter().collect();
                    let trimmed = piece.trim();
                    if !trimmed.is_empty() {
                        units.push(trimmed.to_string());
                    }
                    start = end;
                }
            }
        }
    }

    let mut chunks = Vec::new();
    let mut cur = String::new();
    for u in units {
        let add_len = if cur.is_empty() {
            u.chars().count()
        } else {
            cur.chars().count() + 1 + u.chars().count()
        };
        if add_len <= max_c {
            if !cur.is_empty() {
                cur.push('\n');
            }
            cur.push_str(&u);
        } else {
            if !cur.is_empty() {
                chunks.push(cur);
            }
            cur = u;
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    if chunks.is_empty() && !text.trim().is_empty() {
        chunks.push(text.trim().to_string());
    }
    chunks
}

/// Tag each chunk with its Lane 1 source (skipping synthetic header lines).
pub fn chunk_evidence_items(items: &[EvidenceItem], max_chunk_chars: usize) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for item in items {
        let tag = if item.timestamp.is_empty() {
            item.source.clone()
        } else {
            format!("{} ({})", item.source, item.timestamp)
        };
        for part in split_chunks(&item.text, max_chunk_chars) {
            if !part.trim().is_empty() {
                out.push((tag.clone(), part));
            }
        }
    }
    out
}

/// Select seed chunks clearing `threshold` (capped at `max_seeds`, or top 2 if none clear),
/// then expand each seed by `±window` adjacent chunks to preserve definitions and carve-outs.
pub fn select_neighbor_window(
    scored: &[(f64, usize)],
    n_chunks: usize,
    threshold: f64,
    max_seeds: usize,
    window: usize,
) -> Vec<usize> {
    if n_chunks == 0 || scored.is_empty() {
        return Vec::new();
    }
    let mut seeds: Vec<usize> = scored
        .iter()
        .filter(|(p, _)| *p >= threshold)
        .map(|(_, i)| *i)
        .collect();

    if seeds.is_empty() {
        let mut by_score = scored.to_vec();
        by_score.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        seeds = by_score.into_iter().take(2).map(|(_, i)| i).collect();
    } else if seeds.len() > max_seeds {
        let mut seed_scores: Vec<(f64, usize)> = scored
            .iter()
            .copied()
            .filter(|(_, i)| seeds.contains(i))
            .collect();
        seed_scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        seeds = seed_scores.into_iter().take(max_seeds).map(|(_, i)| i).collect();
    }

    let mut keep = BTreeSet::new();
    for s in seeds {
        let lo = s.saturating_sub(window);
        let hi = (s + window + 1).min(n_chunks);
        for idx in lo..hi {
            keep.insert(idx);
        }
    }
    keep.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_long_single_block_without_truncating() {
        let text = "word ".repeat(600); // 3000 chars, no newlines
        let chunks = split_chunks(&text, 500);
        assert!(chunks.len() >= 6);
        let joined_words: usize = chunks.iter().map(|c| c.split_whitespace().count()).sum();
        assert_eq!(joined_words, 600);
    }

    #[test]
    fn neighbor_window_expands_hits_without_duplicates() {
        let scored = vec![(0.05, 0), (0.05, 1), (0.85, 2), (0.05, 3), (0.05, 4)];
        let keep = select_neighbor_window(&scored, 5, 0.25, 4, 1);
        assert_eq!(keep, vec![1, 2, 3]);
    }
}
