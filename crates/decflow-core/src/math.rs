use std::collections::BTreeMap;

pub fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

/// Cardinality-invariant normalized Shannon entropy in `[0.0, 1.0]`.
/// Allows uniform uncertainty thresholds across 2-, 3-, 5-, or 20-way choice tasks.
pub fn normalized_entropy(probs: &BTreeMap<String, f64>) -> f64 {
    let k = probs.len();
    if k <= 1 {
        return 0.0;
    }
    let total: f64 = probs.values().copied().filter(|v| *v > 0.0).sum();
    if total <= 0.0 {
        return 1.0;
    }
    let mut h = 0.0;
    for &raw in probs.values() {
        let p = raw / total;
        if p > 0.0 {
            h -= p * p.ln();
        }
    }
    (h / (k as f64).ln()).clamp(0.0, 1.0)
}

pub fn binary_normalized_entropy(p: f64) -> f64 {
    let p = p.clamp(0.0, 1.0);
    let mut map = BTreeMap::new();
    map.insert("y".to_string(), p);
    map.insert("n".to_string(), 1.0 - p);
    normalized_entropy(&map)
}

#[derive(Debug, Clone, PartialEq)]
pub struct BipolarOutcome {
    pub choice: String,
    pub p_pos: f64,
    pub p_neg: f64,
    /// Cross-clause / carve-out conflict signal: `min(p_pos, p_neg)`.
    pub tension: f64,
    /// Signal vs. silence: `max(p_pos, p_neg)`.
    pub coverage: f64,
    pub norm_entropy: f64,
    pub uncertainty: f64,
}

/// Evaluate split affirmative/negative binary checks (`BipolarAsk`).
pub fn resolve_bipolar(
    p_pos: f64,
    p_neg: f64,
    th_pos: f64,
    th_neg: f64,
    pos_label: &str,
    neg_label: &str,
    default_label: &str,
) -> BipolarOutcome {
    let tension = p_pos.min(p_neg);
    let coverage = p_pos.max(p_neg);
    let ne = binary_normalized_entropy(p_pos).max(binary_normalized_entropy(p_neg));
    let choice = if p_neg >= th_neg && p_neg >= p_pos {
        neg_label
    } else if p_pos >= th_pos && p_pos > p_neg {
        pos_label
    } else {
        default_label
    };
    BipolarOutcome {
        choice: choice.to_string(),
        p_pos,
        p_neg,
        tension,
        coverage,
        norm_entropy: ne,
        uncertainty: ne.max(tension),
    }
}

/// Deterministic option orders for `PermutedChoice`: the pack's own order first, then up to
/// `n_orders - 1` different shuffles. Orders never repeat, because asking the same question
/// twice says nothing about order bias. Two options therefore give at most two orders.
/// Uses a small generator with no rng dependency, reproducible across native and WASM.
pub fn permute_criteria(
    criteria: &BTreeMap<String, String>,
    n_orders: usize,
    seed: u64,
) -> Vec<Vec<(String, String)>> {
    let base: Vec<(String, String)> = criteria.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let possible = (1..=base.len()).try_fold(1usize, |n, k| n.checked_mul(k)).unwrap_or(usize::MAX);
    let target = n_orders.clamp(1, possible.max(1));
    let mut orders = vec![base.clone()];
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    while orders.len() < target {
        let mut perm = base.clone();
        // Fisher-Yates shuffle with deterministic xorshift64*
        for i in (1..perm.len()).rev() {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            // The high bits of xorshift64* are the well-mixed ones.
            let j = ((r >> 33) as usize) % (i + 1);
            perm.swap(i, j);
        }
        if !orders.contains(&perm) {
            orders.push(perm);
        }
    }
    orders
}

/// Top-2 probability margin from a probability distribution.
pub fn top_margin(probs: &BTreeMap<String, f64>) -> (String, f64) {
    let mut ranked: Vec<(&String, &f64)> = probs.iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
    if ranked.is_empty() {
        return (String::new(), 0.0);
    }
    let second = ranked.get(1).map(|(_, v)| **v).unwrap_or(0.0);
    (ranked[0].0.clone(), (ranked[0].1 - second).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_entropy_is_cardinality_invariant() {
        let mut p2 = BTreeMap::new();
        p2.insert("a".into(), 0.5);
        p2.insert("b".into(), 0.5);
        assert!((normalized_entropy(&p2) - 1.0).abs() < 1e-6);

        let mut p5 = BTreeMap::new();
        for k in ["a", "b", "c", "d", "e"] {
            p5.insert(k.into(), 0.2);
        }
        assert!((normalized_entropy(&p5) - 1.0).abs() < 1e-6);

        let mut sharp = BTreeMap::new();
        sharp.insert("a".into(), 1.0);
        sharp.insert("b".into(), 0.0);
        assert!(normalized_entropy(&sharp) < 1e-6);
    }

    #[test]
    fn option_orders_are_distinct_complete_and_reproducible() {
        let options = |n: usize| (0..n).map(|i| (format!("k{i}"), "v".to_string())).collect::<BTreeMap<_, _>>();
        for (n, asked, got) in [(1, 3, 1), (2, 3, 2), (3, 6, 6), (3, 9, 6), (9, 5, 5), (0, 3, 1)] {
            let c = options(n);
            for seed in 0..50 {
                let orders = permute_criteria(&c, asked, seed);
                assert_eq!(orders.len(), got, "{n} options, {asked} orders");
                let distinct: std::collections::BTreeSet<_> = orders.iter().collect();
                assert_eq!(distinct.len(), got);
                assert!(orders.iter().all(|o| o.iter().cloned().collect::<BTreeMap<_, _>>() == c));
                assert_eq!(orders, permute_criteria(&c, asked, seed));
            }
        }
    }

    #[test]
    fn bipolar_exposes_cross_clause_tension() {
        let out = resolve_bipolar(0.62, 0.58, 0.40, 0.70, "entailment", "contradiction", "not_mentioned");
        assert_eq!(out.choice, "entailment");
        assert!((out.tension - 0.58).abs() < 1e-9);
        assert!((out.coverage - 0.62).abs() < 1e-9);
        assert!(out.norm_entropy > 0.95);
    }
}
