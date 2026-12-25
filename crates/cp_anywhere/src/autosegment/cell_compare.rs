//! Compare whole-cell candidates on fixed nuclei, with the search's current
//! score and the boundary checks. Shared by Rust, Python and WASM.
//!
//! `assemble_json` pools per-field checks, judges every candidate against the
//! baseline, and recommends. Python segments itself and calls it with the
//! checks; `compare_json` segments in Rust for Rust and WASM callers. Both
//! produce the same JSON, so the numbers agree on every runtime. The Markdown
//! report is rendered by the Python wrapper.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::search::{field_cells_config, run_cells, run_nuclei, CellCandidate, Field};
use super::size_aware_score;
use crate::cell_boundary::{field_checks, reference_matches};
use crate::metrics::{foreground_dice, instance_f1};
use crate::segmentation::{build_config, ConfigParams, SegmentationResult};

/// Fewest cells a class needs before a difference is judged.
pub const MIN_CELLS: usize = 20;
/// Smallest change in a class score that counts as a real difference.
pub const MARGIN: f64 = 0.02;
const DEFAULT_REACH_PX: usize = 10;
const MIN_REACH_PX: f64 = 3.0;
const REACH_PER_DIAMETER: f64 = 0.5;
const INNER_CAP: f64 = 2.0;
const CLASSES: [&str; 2] = ["isolated", "touching"];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceIn {
    dice: f64,
    f1: f64,
    touching: Vec<bool>,
    matched: Vec<bool>,
    split: Vec<bool>,
    merged: Vec<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldIn {
    crowded: Vec<bool>,
    missed: Vec<f64>,
    spill: Vec<f64>,
    inner: Vec<Option<f64>>,
    edge_hi: Vec<Option<f64>>,
    reference: Option<ReferenceIn>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CandidateIn {
    label: String,
    #[serde(default)]
    parameters: Value,
    is_baseline: bool,
    current_score: f64,
    fields: Vec<FieldIn>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AssembleRequest {
    cells_discard_edge: bool,
    crowded_spacing: f64,
    candidates: Vec<CandidateIn>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ClassReference {
    pub reference_cells: usize,
    pub matched: usize,
    pub split_cells: usize,
    pub merged_cells: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ClassStats {
    pub cells: usize,
    pub missed: Option<f64>,
    pub spill: Option<f64>,
    pub inner: Option<f64>,
    pub edge_hi: Option<f64>,
    pub score: Option<f64>,
    pub reference: Option<ClassReference>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReferenceStats {
    pub dice: f64,
    pub f1: f64,
    pub classes: Classes<ClassReference>,
}

/// Per-class values for isolated and touching cells.
#[derive(Clone, Debug, Serialize)]
pub struct Classes<T> {
    pub isolated: T,
    pub touching: T,
}

#[derive(Clone, Debug, Serialize)]
pub struct CandidateResult {
    pub label: String,
    pub parameters: Value,
    pub is_baseline: bool,
    pub current_score: f64,
    pub proposed_score: Option<f64>,
    pub classes: Classes<ClassStats>,
    pub reference: Option<ReferenceStats>,
    pub verdict: String,
    pub notes: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct RankAgreement {
    pub current: Option<f64>,
    pub proposed: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct CellComparison {
    pub candidates: Vec<CandidateResult>,
    pub fields: usize,
    pub cells_discard_edge: bool,
    pub crowded_spacing: f64,
    pub rank_agreement: Option<RankAgreement>,
    pub recommendation: String,
}

fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values
        .filter(|v| v.is_finite())
        .fold((0.0, 0_usize), |(s, n), v| (s + v, n + 1));
    if count == 0 {
        return None;
    }
    Some(sum / count as f64)
}

/// The mean of three parts, each between 0 and 1: one minus spill, the share
/// of the outer edge on a steep gradient, and the in-cell gradient capped at
/// twice the image mean. `missed` is reported but not scored: across four
/// datasets, candidates with the best instance F1 often left more haze outside
/// the mask, so it ranked them lower.
fn class_score(stats: &ClassStats) -> Option<f64> {
    let parts: Vec<f64> = [
        Some(1.0 - stats.spill?),
        stats.edge_hi,
        stats.inner.map(|v| v.clamp(0.0, INNER_CAP) / INNER_CAP),
    ]
    .into_iter()
    .flatten()
    .collect();
    mean(parts.into_iter())
}

fn pool(fields: &[FieldIn]) -> Result<Classes<ClassStats>, String> {
    let mut gathered: [Vec<[f64; 4]>; 2] = [Vec::new(), Vec::new()];
    for field in fields {
        let n = field.crowded.len();
        if [
            field.missed.len(),
            field.spill.len(),
            field.inner.len(),
            field.edge_hi.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err("per-cell check arrays must have the same length".into());
        }
        for i in 0..n {
            gathered[usize::from(field.crowded[i])].push([
                field.missed[i],
                field.spill[i],
                field.inner[i].unwrap_or(f64::NAN),
                field.edge_hi[i].unwrap_or(f64::NAN),
            ]);
        }
    }
    let stats = |cells: &[[f64; 4]]| {
        let column = |k: usize| mean(cells.iter().map(|row| row[k]));
        let mut stats = ClassStats {
            cells: cells.len(),
            missed: column(0),
            spill: column(1),
            inner: column(2),
            edge_hi: column(3),
            score: None,
            reference: None,
        };
        stats.score = class_score(&stats);
        stats
    };
    Ok(Classes {
        isolated: stats(&gathered[0]),
        touching: stats(&gathered[1]),
    })
}

fn pool_reference(fields: &[FieldIn]) -> Option<ReferenceStats> {
    let mut classes = Classes {
        isolated: ClassReference::default(),
        touching: ClassReference::default(),
    };
    let (mut dice, mut f1) = (Vec::new(), Vec::new());
    for field in fields {
        let found = field.reference.as_ref()?;
        dice.push(found.dice);
        f1.push(found.f1);
        for i in 0..found.touching.len() {
            let class = if found.touching[i] {
                &mut classes.touching
            } else {
                &mut classes.isolated
            };
            class.reference_cells += 1;
            class.matched += usize::from(found.matched[i]);
            class.split_cells += usize::from(found.split[i]);
            class.merged_cells += usize::from(found.merged[i]);
        }
    }
    Some(ReferenceStats {
        dice: mean(dice.into_iter())?,
        f1: mean(f1.into_iter())?,
        classes,
    })
}

fn class_of<'a, T>(classes: &'a Classes<T>, name: &str) -> &'a T {
    if name == "touching" {
        &classes.touching
    } else {
        &classes.isolated
    }
}

fn regressions(name: &str, before: &ClassReference, after: &ClassReference) -> Vec<String> {
    let mut found = Vec::new();
    if before.reference_cells < MIN_CELLS {
        return found;
    }
    if after.split_cells > before.split_cells {
        found.push(format!(
            "{name}: split reference cells {} -> {}",
            before.split_cells, after.split_cells
        ));
    }
    if after.merged_cells > before.merged_cells {
        found.push(format!(
            "{name}: merged reference cells {} -> {}",
            before.merged_cells, after.merged_cells
        ));
    }
    if after.reference_cells > 0 {
        let was = before.matched as f64 / before.reference_cells as f64;
        let now = after.matched as f64 / after.reference_cells as f64;
        if was - now >= MARGIN {
            found.push(format!(
                "{name}: matched reference cells {} -> {}",
                percent(was),
                percent(now)
            ));
        }
    }
    found
}

/// Format like Python's `f"{value:.0%}"`: round half to even.
fn percent(value: f64) -> String {
    format!("{:.0}%", (value * 100.0).round_ties_even())
}

/// Judge a candidate against the baseline, class by class. `better` means some
/// class gained and none lost or added splits or merges. A gain in one class
/// with a loss in another goes to `review`.
pub fn judge(base: &CandidateResult, other: &CandidateResult) -> (String, Vec<String>) {
    let (mut gains, mut losses, mut problems, mut notes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for name in CLASSES {
        let (first, second) = (
            class_of(&base.classes, name),
            class_of(&other.classes, name),
        );
        let (Some(a), Some(b)) = (first.score, second.score) else {
            notes.push(format!(
                "{name}: fewer than {MIN_CELLS} cells, so not judged ({} baseline, {} here)",
                first.cells, second.cells
            ));
            continue;
        };
        if first.cells < MIN_CELLS || second.cells < MIN_CELLS {
            notes.push(format!(
                "{name}: fewer than {MIN_CELLS} cells, so not judged ({} baseline, {} here)",
                first.cells, second.cells
            ));
            continue;
        }
        let change = b - a;
        if change >= MARGIN {
            gains.push(name);
        } else if change <= -MARGIN {
            losses.push(name);
        }
        if let (Some(before), Some(after)) = (&first.reference, &second.reference) {
            problems.extend(regressions(name, before, after));
        }
    }
    if notes.len() == CLASSES.len() {
        return ("weak evidence".into(), notes);
    }
    if !gains.is_empty() {
        notes.push(format!("helps {}", gains.join(" and ")));
    }
    if !losses.is_empty() {
        notes.push(format!("hurts {}", losses.join(" and ")));
    }
    let has_problems = !problems.is_empty();
    notes.extend(problems);
    let verdict = if !gains.is_empty() && (!losses.is_empty() || has_problems) {
        "review"
    } else if !gains.is_empty() {
        "better"
    } else if !losses.is_empty() {
        "worse"
    } else if has_problems {
        "review"
    } else {
        "no clear difference"
    };
    (verdict.into(), notes)
}

fn recommendation(candidates: &[CandidateResult]) -> String {
    let named = |verdict: &str| {
        candidates
            .iter()
            .filter(|c| c.verdict == verdict)
            .map(|c| c.label.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let (better, review) = (named("better"), named("review"));
    if !better.is_empty() {
        format!(
            "Review {better}. Each helped without hurting a class, but the score cannot \
             order candidates this close. Keep the baseline until you confirm one on the \
             overlay pictures."
        )
    } else if !review.is_empty() {
        format!(
            "Keep the baseline. {review} helped some cells and hurt others, so check them \
             on the overlay pictures first."
        )
    } else if candidates
        .iter()
        .filter(|c| !c.is_baseline)
        .all(|c| c.verdict == "weak evidence")
    {
        "Keep the baseline. There are too few cells in each class to tell the methods apart.".into()
    } else {
        "Keep the baseline. No candidate was clearly better.".into()
    }
}

/// Average ranks, 1-based, with ties sharing the mean rank.
fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start;
        while end + 1 < order.len() && values[order[end + 1]] == values[order[start]] {
            end += 1;
        }
        let rank = ((start + 1) + (end + 1)) as f64 / 2.0;
        for &index in &order[start..=end] {
            ranks[index] = rank;
        }
        start = end + 1;
    }
    ranks
}

/// Spearman rank correlation. `None` if either list is constant or has fewer
/// than two entries.
pub fn rank_agreement(first: &[f64], second: &[f64]) -> Option<f64> {
    if first.len() != second.len() || first.len() < 2 {
        return None;
    }
    let (a, b) = (average_ranks(first), average_ranks(second));
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(&b) {
        cov += (x - ma) * (y - mb);
        va += (x - ma) * (x - ma);
        vb += (y - mb) * (y - mb);
    }
    (va > 0.0 && vb > 0.0).then(|| cov / (va * vb).sqrt())
}

fn assemble(request: AssembleRequest) -> Result<CellComparison, String> {
    let baselines = request.candidates.iter().filter(|c| c.is_baseline).count();
    if request.candidates.is_empty() || baselines != 1 {
        return Err("provide candidates with exactly one baseline".into());
    }
    let field_count = request.candidates[0].fields.len();
    if request
        .candidates
        .iter()
        .any(|c| c.fields.len() != field_count)
    {
        return Err("every candidate needs checks for the same fields".into());
    }
    let mut results = Vec::new();
    for candidate in &request.candidates {
        let mut classes = pool(&candidate.fields)?;
        let reference = pool_reference(&candidate.fields);
        if let Some(found) = &reference {
            classes.isolated.reference = Some(found.classes.isolated.clone());
            classes.touching.reference = Some(found.classes.touching.clone());
        }
        let proposed = mean(
            [classes.isolated.score, classes.touching.score]
                .into_iter()
                .flatten(),
        );
        results.push(CandidateResult {
            label: candidate.label.clone(),
            parameters: candidate.parameters.clone(),
            is_baseline: candidate.is_baseline,
            current_score: candidate.current_score,
            proposed_score: proposed,
            classes,
            reference,
            verdict: String::new(),
            notes: Vec::new(),
        });
    }
    let base = results
        .iter()
        .find(|c| c.is_baseline)
        .cloned()
        .ok_or("no baseline candidate")?;
    for other in &mut results {
        if other.is_baseline {
            other.verdict = "baseline".into();
        } else {
            let (verdict, notes) = judge(&base, other);
            other.verdict = verdict;
            other.notes = notes;
        }
    }
    let agreement = results
        .iter()
        .map(|c| c.reference.as_ref().map(|r| r.f1))
        .collect::<Option<Vec<f64>>>()
        .map(|truth| {
            let rank = |scores: Vec<f64>| rank_agreement(&scores, &truth);
            RankAgreement {
                current: rank(results.iter().map(|c| c.current_score).collect()),
                proposed: rank(
                    results
                        .iter()
                        .map(|c| c.proposed_score.unwrap_or(f64::NAN))
                        .collect(),
                ),
            }
        });
    Ok(CellComparison {
        recommendation: recommendation(&results),
        candidates: results,
        fields: field_count,
        cells_discard_edge: request.cells_discard_edge,
        crowded_spacing: request.crowded_spacing,
        rank_agreement: agreement,
    })
}

/// Pool per-field checks, judge each candidate, and recommend. JSON in, JSON out.
pub fn assemble_json(request: &str) -> Result<String, String> {
    let request: AssembleRequest = serde_json::from_str(request).map_err(|e| e.to_string())?;
    serde_json::to_string(&assemble(request)?).map_err(|e| e.to_string())
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedCell {
    label: String,
    #[serde(default)]
    parameters: Value,
    cell: CellCandidate,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompareRequest {
    fields: Vec<Field>,
    nuclei: ConfigParams,
    /// Known nuclei, one label plane per field in the order of `fields`. When
    /// present they are held fixed instead of segmenting the nuclei image.
    #[serde(default)]
    fixed_nuclei: Option<Vec<Vec<u32>>>,
    candidates: Vec<NamedCell>,
    #[serde(default)]
    baseline: usize,
    #[serde(default = "default_spacing")]
    crowded_spacing: f64,
}

fn default_spacing() -> f64 {
    3.0
}

fn reach_px(diameter: Option<f64>) -> usize {
    diameter.map_or(DEFAULT_REACH_PX, |d| {
        (REACH_PER_DIAMETER * d).round_ties_even().max(MIN_REACH_PX) as usize
    })
}

fn labels_u64(labels: &[u32]) -> Vec<u64> {
    labels.iter().copied().map(u64::from).collect()
}

/// Known nuclei as a primary result. The labels are used as given, so border
/// and size rules do not edit them.
fn fixed_primary(field: &Field, labels: &[u32]) -> Result<SegmentationResult, String> {
    if labels.len() != field.rows * field.cols {
        return Err(format!(
            "fixed nuclei for field {} do not match its {}x{} size",
            field.id, field.rows, field.cols
        ));
    }
    let mut ids = labels
        .iter()
        .copied()
        .filter(|&id| id != 0)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    ids.dedup();
    Ok(SegmentationResult {
        labels: labels.to_vec(),
        small_removed_labels: labels.to_vec(),
        unedited_labels: labels.to_vec(),
        object_count: ids.len() as u32,
        threshold: 0.0,
        threshold_map: None,
        guide_threshold: None,
        pre_declump_foreground_fraction: 0.0,
        warnings: Vec::new(),
        size: None,
    })
}

fn compare(request: CompareRequest) -> Result<CellComparison, String> {
    if request.fields.is_empty() || request.candidates.is_empty() {
        return Err("provide at least one field and one candidate".into());
    }
    if request.baseline >= request.candidates.len() {
        return Err("baseline must index a candidate".into());
    }
    if request.fields.iter().any(|f| f.reference.is_some())
        && request.fields.iter().any(|f| f.reference.is_none())
    {
        return Err("reference labels must be present on all fields or none".into());
    }
    let config = build_config(&request.nuclei)?;
    let nuclei = match &request.fixed_nuclei {
        Some(planes) => {
            if planes.len() != request.fields.len() {
                return Err("fixed_nuclei needs one label plane per field".into());
            }
            request
                .fields
                .iter()
                .zip(planes)
                .map(|(field, labels)| fixed_primary(field, labels))
                .collect::<Result<Vec<_>, _>>()?
        }
        None => request
            .fields
            .iter()
            .map(|field| run_nuclei(field, &config))
            .collect::<Result<Vec<_>, _>>()?,
    };
    let mut candidates = Vec::new();
    let mut discard_edge = false;
    for (index, named) in request.candidates.iter().enumerate() {
        discard_edge = named.cell.discard_edge;
        let mut fields = Vec::new();
        let (mut count_score, mut coverage) = (0.0, 0.0);
        for (field, primary) in request.fields.iter().zip(&nuclei) {
            let cell_config = field_cells_config(field, &named.cell)?;
            let (cells, _) = run_cells(field, primary, &cell_config)?;
            let image = field.cells_encoding.normalized(&field.cells);
            let checks = field_checks(
                &cells,
                &primary.labels,
                &image,
                field.rows,
                field.cols,
                reach_px(field.typical_diameter_px),
                request.crowded_spacing,
            )?;
            let reference = field
                .reference
                .as_ref()
                .map(|truth| -> Result<ReferenceIn, String> {
                    let found = reference_matches(
                        &cells,
                        &truth.cells.iter().map(|&l| l as u32).collect::<Vec<_>>(),
                        field.rows,
                        field.cols,
                    )?;
                    Ok(ReferenceIn {
                        dice: foreground_dice(&labels_u64(&cells), &truth.cells),
                        f1: instance_f1(&labels_u64(&cells), &truth.cells, 0.5),
                        touching: found.touching,
                        matched: found.matched,
                        split: found.split,
                        merged: found.merged,
                    })
                })
                .transpose()?;
            count_score += field
                .typical_diameter_px
                .map_or(f64::from(primary.object_count), |d| {
                    size_aware_score(&primary.labels, d)
                });
            coverage += cells.iter().filter(|&&id| id != 0).count() as f64 / cells.len() as f64;
            fields.push(FieldIn {
                crowded: checks.crowded,
                missed: checks.missed,
                spill: checks.spill,
                inner: checks.inner.into_iter().map(finite).collect(),
                edge_hi: checks.edge_hi.into_iter().map(finite).collect(),
                reference,
            });
        }
        let n = request.fields.len() as f64;
        candidates.push(CandidateIn {
            label: named.label.clone(),
            parameters: named.parameters.clone(),
            is_baseline: index == request.baseline,
            current_score: count_score / n * (1.0 - (0.5 - coverage / n).abs()),
            fields,
        });
    }
    assemble(AssembleRequest {
        cells_discard_edge: discard_edge,
        crowded_spacing: request.crowded_spacing,
        candidates,
    })
}

fn nullable(values: Vec<f64>) -> Vec<Option<f64>> {
    values.into_iter().map(finite).collect()
}

/// Per-cell checks for one field as JSON: `ids`, `crowded`, `missed`, `spill`,
/// `inner` and `edge_hi`, with `null` for a check that has no value. The same
/// keys feed [`assemble_json`]. `cells` and `nuclei` are label planes and
/// `image` is the finite cell-stain image, all row-major.
pub fn field_checks_json(
    cells: &[u32],
    nuclei: &[u32],
    image: &[f64],
    rows: usize,
    cols: usize,
    reach_px: usize,
    spacing: f64,
) -> Result<String, String> {
    let c = field_checks(cells, nuclei, image, rows, cols, reach_px, spacing)?;
    serde_json::to_string(&serde_json::json!({
        "ids": c.ids,
        "crowded": c.crowded,
        "missed": c.missed,
        "spill": c.spill,
        "inner": nullable(c.inner),
        "edge_hi": nullable(c.edge_hi),
    }))
    .map_err(|e| e.to_string())
}

/// Reference-cell matches as JSON: `ids`, `touching`, `matched`, `split`, `merged`.
pub fn reference_matches_json(
    predicted: &[u32],
    reference: &[u32],
    rows: usize,
    cols: usize,
) -> Result<String, String> {
    let m = reference_matches(predicted, reference, rows, cols)?;
    serde_json::to_string(&serde_json::json!({
        "ids": m.ids,
        "touching": m.touching,
        "matched": m.matched,
        "split": m.split,
        "merged": m.merged,
    }))
    .map_err(|e| e.to_string())
}

/// Segment nuclei once per field, run each whole-cell candidate on them, and
/// compare. JSON in, JSON out; the shape matches [`assemble_json`]'s output.
pub fn compare_json(request: &str) -> Result<String, String> {
    let request: CompareRequest = serde_json::from_str(request).map_err(|e| e.to_string())?;
    serde_json::to_string(&compare(request)?).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(cells: usize, score: f64, splits: usize, merges: usize) -> ClassStats {
        ClassStats {
            cells,
            missed: Some(0.0),
            spill: Some(1.0 - score),
            inner: None,
            edge_hi: None,
            score: Some(score),
            reference: Some(ClassReference {
                reference_cells: cells,
                matched: cells,
                split_cells: splits,
                merged_cells: merges,
            }),
        }
    }

    fn row(isolated: ClassStats, touching: ClassStats) -> CandidateResult {
        CandidateResult {
            label: "x".into(),
            parameters: Value::Null,
            is_baseline: false,
            current_score: 0.0,
            proposed_score: None,
            classes: Classes { isolated, touching },
            reference: None,
            verdict: String::new(),
            notes: Vec::new(),
        }
    }

    #[test]
    fn helping_one_class_and_hurting_the_other_needs_review() {
        let base = row(stats(MIN_CELLS, 0.7, 0, 0), stats(MIN_CELLS, 0.7, 0, 0));
        let mixed = row(stats(MIN_CELLS, 0.8, 0, 0), stats(MIN_CELLS, 0.6, 0, 0));
        let (verdict, notes) = judge(&base, &mixed);
        assert_eq!(verdict, "review");
        assert!(notes.iter().any(|n| n.contains("touching")));
    }

    #[test]
    fn gains_without_losses_are_better_and_small_changes_are_not() {
        let base = row(stats(MIN_CELLS, 0.7, 0, 0), stats(MIN_CELLS, 0.7, 0, 0));
        let better = row(stats(MIN_CELLS, 0.8, 0, 0), stats(MIN_CELLS, 0.75, 0, 0));
        assert_eq!(judge(&base, &better).0, "better");
        let flat = row(stats(MIN_CELLS, 0.71, 0, 0), stats(MIN_CELLS, 0.69, 0, 0));
        assert_eq!(judge(&base, &flat).0, "no clear difference");
        let worse = row(stats(MIN_CELLS, 0.5, 0, 0), stats(MIN_CELLS, 0.5, 0, 0));
        assert_eq!(judge(&base, &worse).0, "worse");
    }

    #[test]
    fn a_better_score_that_adds_splits_needs_review_and_names_the_counts() {
        let base = row(stats(MIN_CELLS, 0.7, 0, 0), stats(MIN_CELLS, 0.7, 0, 0));
        let split = row(stats(MIN_CELLS, 0.85, 2, 0), stats(MIN_CELLS, 0.85, 0, 0));
        let (verdict, notes) = judge(&base, &split);
        assert_eq!(verdict, "review");
        assert!(notes.iter().any(|n| n.contains("0 -> 2")));
    }

    #[test]
    fn too_few_cells_is_weak_evidence() {
        let base = row(stats(3, 0.7, 0, 0), stats(3, 0.7, 0, 0));
        let better = row(stats(3, 0.9, 0, 0), stats(3, 0.9, 0, 0));
        let (verdict, notes) = judge(&base, &better);
        assert_eq!(verdict, "weak evidence");
        assert!(notes.iter().any(|n| n.contains("20")));
    }

    #[test]
    fn rank_agreement_handles_order_ties_and_constants() {
        assert_eq!(
            rank_agreement(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]),
            Some(1.0)
        );
        assert_eq!(
            rank_agreement(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]),
            Some(-1.0)
        );
        assert_eq!(rank_agreement(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]), None);
    }

    #[test]
    fn percent_rounds_half_to_even_like_python() {
        assert_eq!(percent(0.125), "12%");
        assert_eq!(percent(0.135), "14%");
        assert_eq!(percent(0.5), "50%");
    }
}
