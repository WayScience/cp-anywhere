//! Label-comparison metrics shared by Python and WASM.
//!
//! Implements the one-to-one instance F1 (IoU >= threshold via maximum
//! bipartite matching) and foreground Dice from the AutoSegment planning
//! proposal's numpy reference, so reference-fit scores come from one
//! implementation on every platform.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Foreground Dice: twice the shared foreground pixels over each side's
/// foreground sum, ignoring label identities. Empty-vs-empty is 1.0.
pub fn foreground_dice(predicted: &[u64], reference: &[u64]) -> f64 {
    assert_eq!(predicted.len(), reference.len(), "label arrays must match");
    let mut left = 0u64;
    let mut right = 0u64;
    let mut shared = 0u64;
    for (mine, theirs) in predicted.iter().zip(reference.iter()) {
        if *mine != 0 {
            left += 1;
            if *theirs != 0 {
                shared += 1;
            }
        }
        if *theirs != 0 {
            right += 1;
        }
    }
    if left + right == 0 {
        return 1.0;
    }
    2.0 * shared as f64 / (left + right) as f64
}

/// Instance F1: two times the maximum number of one-to-one matches between
/// distinct nonzero labels at IoU >= `iou_threshold` (inclusive), over the
/// total instance count of both arrays. Empty-vs-empty is 1.0;
/// empty-vs-nonempty is 0.0. Arrays must have equal length; 0 is
/// background.
pub fn instance_f1(predicted: &[u64], reference: &[u64], iou_threshold: f64) -> f64 {
    assert_eq!(predicted.len(), reference.len(), "label arrays must match");
    assert!(
        (0.0..=1.0).contains(&iou_threshold),
        "iou_threshold must be between 0 and 1 inclusive"
    );
    let mut left_areas: BTreeMap<u64, u64> = BTreeMap::new();
    let mut right_areas: BTreeMap<u64, u64> = BTreeMap::new();
    let mut overlaps: HashMap<(u64, u64), u64> = HashMap::new();
    for (mine, theirs) in predicted.iter().zip(reference.iter()) {
        if *mine != 0 {
            *left_areas.entry(*mine).or_insert(0) += 1;
        }
        if *theirs != 0 {
            *right_areas.entry(*theirs).or_insert(0) += 1;
        }
        if *mine != 0 && *theirs != 0 {
            *overlaps.entry((*mine, *theirs)).or_insert(0) += 1;
        }
    }
    if left_areas.is_empty() && right_areas.is_empty() {
        return 1.0;
    }
    let total = left_areas.len() + right_areas.len();
    if iou_threshold == 0.0 {
        return 2.0 * left_areas.len().min(right_areas.len()) as f64 / total as f64;
    }
    // Compact indices keep the adjacency list small.
    let mut left_of: BTreeMap<u64, usize> = BTreeMap::new();
    let mut right_of: BTreeMap<u64, usize> = BTreeMap::new();
    let mut left_sizes: Vec<u64> = Vec::with_capacity(left_areas.len());
    let mut right_sizes: Vec<u64> = Vec::with_capacity(right_areas.len());
    let mut adjacency: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (&(left, right), &shared) in &overlaps {
        let left_index = match left_of.get(&left) {
            Some(index) => *index,
            None => {
                let index = left_of.len();
                left_of.insert(left, index);
                left_sizes.push(left_areas[&left]);
                index
            }
        };
        let right_index = match right_of.get(&right) {
            Some(index) => *index,
            None => {
                let index = right_of.len();
                right_of.insert(right, index);
                right_sizes.push(right_areas[&right]);
                index
            }
        };
        let union = left_sizes[left_index] + right_sizes[right_index] - shared;
        if shared as f64 / union as f64 >= iou_threshold {
            adjacency.entry(left_index).or_default().insert(right_index);
        }
    }
    let matched = maximum_matching(&adjacency);
    2.0 * matched as f64 / total as f64
}

/// One candidate step in an augmenting-path search.
#[derive(Clone, Copy)]
struct Step {
    owner: usize,
    right: usize,
    previous: Option<usize>,
}

/// Maximum bipartite matching by BFS augmentation (Kuhn's algorithm);
/// one augmenting attempt per left vertex in sorted order, so the
/// cardinality never depends on traversal order.
fn maximum_matching(adjacency: &BTreeMap<usize, BTreeSet<usize>>) -> usize {
    let mut matched: BTreeMap<usize, usize> = BTreeMap::new();
    let mut count = 0usize;
    for (&left, neighbors) in adjacency {
        let mut predecessor: BTreeMap<usize, Step> = BTreeMap::new();
        let mut frontier: VecDeque<Step> = VecDeque::new();
        for &right in neighbors {
            if predecessor.contains_key(&right) {
                continue;
            }
            let step = Step {
                owner: left,
                right,
                previous: None,
            };
            predecessor.insert(right, step);
            frontier.push_back(step);
        }
        let mut found: Option<usize> = None;
        while let Some(step) = frontier.pop_front() {
            if let Some(&owner) = matched.get(&step.right) {
                for &next in &adjacency[&owner] {
                    if predecessor.contains_key(&next) {
                        continue;
                    }
                    let expanded = Step {
                        owner,
                        right: next,
                        previous: Some(step.right),
                    };
                    predecessor.insert(next, expanded);
                    frontier.push_back(expanded);
                }
            } else {
                found = Some(step.right);
                break;
            }
        }
        let Some(free) = found else {
            continue;
        };
        let mut current = free;
        loop {
            let step = predecessor[&current];
            matched.insert(current, step.owner);
            match step.previous {
                Some(previous) => current = previous,
                None => break,
            }
        }
        count += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dice_matches_the_numpy_reference_on_simple_cases() {
        assert_eq!(foreground_dice(&[0, 0], &[0, 0]), 1.0);
        assert_eq!(foreground_dice(&[1, 0], &[0, 0]), 0.0);
        assert_eq!(foreground_dice(&[1, 1], &[1, 0]), 2.0 / 3.0);
        assert_eq!(foreground_dice(&[1, 1], &[1, 1]), 1.0);
        // Labels are ignored: [1,2] vs [1,1] is the same foreground.
        assert_eq!(foreground_dice(&[1, 2], &[1, 1]), 1.0);
        assert_eq!(foreground_dice(&[0, 1, 0], &[1, 1, 1]), 0.5);
    }

    #[test]
    fn f1_matches_the_numpy_reference_on_simple_cases() {
        assert_eq!(instance_f1(&[], &[], 0.5), 1.0);
        // Equal lengths are required; here one side has only background.
        assert_eq!(instance_f1(&[1, 0], &[0, 0], 0.5), 0.0);
        assert_eq!(instance_f1(&[1, 1], &[1, 1], 0.5), 1.0);
        // One-to-one matching: left 1 pairs with right 2 (IoU 1) and
        // left 2 with right 1 (shared 2 of 2), so both sides match fully.
        assert_eq!(instance_f1(&[1, 2, 2], &[2, 1, 1], 0.5), 1.0);
        assert_eq!(instance_f1(&[1, 2, 2], &[2, 1, 1], 0.0), 1.0);
    }

    #[test]
    fn f1_includes_pairs_exactly_at_the_threshold() {
        // Each left label shares 1 pixel with a 2-pixel-union reference
        // label, so IoU = 0.5 exactly, which must count inclusively.
        let predicted = [1, 1, 0, 0, 2, 2, 0, 0];
        let reference = [1, 0, 0, 0, 2, 0, 0, 0];
        assert_eq!(instance_f1(&predicted, &reference, 0.5), 1.0);
        assert_eq!(instance_f1(&predicted, &reference, 0.5001), 0.0);
    }

    #[test]
    fn matching_augments_when_the_first_choice_is_contested() {
        let adjacency = BTreeMap::from([
            (0usize, BTreeSet::from([0usize, 1])),
            (1usize, BTreeSet::from([0usize])),
        ]);
        assert_eq!(maximum_matching(&adjacency), 2);
    }

    fn max_by_brute_force(
        adjacency: &[(usize, Vec<usize>)],
        used: &mut BTreeSet<usize>,
        index: usize,
        count: usize,
        best: &mut usize,
    ) {
        if index == adjacency.len() {
            *best = (*best).max(count);
            return;
        }
        for &right in &adjacency[index].1 {
            if used.insert(right) {
                max_by_brute_force(adjacency, used, index + 1, count + 1, best);
                used.remove(&right);
            }
        }
        max_by_brute_force(adjacency, used, index + 1, count, best);
    }

    #[test]
    fn matching_is_maximum_against_a_brute_force_search() {
        let mut left_seed = 0x2545f4914f6cdd1du64;
        let mut random = move |bound: usize| {
            left_seed = left_seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (left_seed >> 33) as usize % bound
        };
        for _ in 0..200 {
            let left_len = 1 + random(6);
            let right_len = 1 + random(6);
            let mut adjacency: Vec<(usize, Vec<usize>)> = Vec::new();
            for left in 0..left_len {
                let mut neighbors = Vec::new();
                for right in 0..right_len {
                    if random(2) == 0 {
                        neighbors.push(right);
                    }
                }
                adjacency.push((left, neighbors));
            }
            let as_map: BTreeMap<usize, BTreeSet<usize>> = adjacency
                .iter()
                .map(|(left, neighbors)| (*left, BTreeSet::from_iter(neighbors.iter().copied())))
                .collect();
            let mut used = BTreeSet::new();
            let mut best = 0usize;
            max_by_brute_force(&adjacency, &mut used, 0, 0, &mut best);
            assert_eq!(maximum_matching(&as_map), best, "graph {adjacency:?}");
        }
    }
}
