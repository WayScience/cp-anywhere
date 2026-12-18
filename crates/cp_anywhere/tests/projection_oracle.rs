//! The projection kernel against umap-learn, scikit-learn and NumPy.
//!
//! `tests/fixtures/projection/umap_oracle.json` is written by
//! `generate_oracle.py` from the real packages. Nothing here recomputes an
//! expected value with the code under test.

use cp_anywhere::projection::{fit_curve, fuzzy_graph, project, Method, UmapParams};
use serde_json::Value;

fn oracle() -> Value {
    serde_json::from_str(include_str!("fixtures/projection/umap_oracle.json")).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn size(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

/// Trustworthiness (Venna and Kaski) as scikit-learn defines it: how few
/// points that are not near in the data are near in the embedding.
fn trustworthiness(data: &[f64], cols: usize, embedding: &[f64], k: usize) -> f64 {
    let n = data.len() / cols;
    let distance = |values: &[f64], width: usize, i: usize, j: usize| -> f64 {
        (0..width)
            .map(|c| {
                let d = values[i * width + c] - values[j * width + c];
                d * d
            })
            .sum()
    };
    let mut penalty = 0.0;
    for i in 0..n {
        let mut original: Vec<(f64, usize)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (distance(data, cols, i, j), j))
            .collect();
        original.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut rank = vec![0usize; n];
        for (position, &(_, j)) in original.iter().enumerate() {
            rank[j] = position + 1;
        }
        let mut projected: Vec<(f64, usize)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (distance(embedding, 2, i, j), j))
            .collect();
        projected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, j) in &projected[..k] {
            if rank[j] > k {
                penalty += (rank[j] - k) as f64;
            }
        }
    }
    let n = n as f64;
    let k = k as f64;
    1.0 - penalty * 2.0 / (n * k * (2.0 * n - 3.0 * k - 1.0))
}

#[test]
fn the_curve_fit_matches_umap_learn_for_every_min_dist() {
    for entry in oracle()["curve"].as_array().unwrap() {
        let min_dist = entry["min_dist"].as_f64().unwrap();
        let (a, b) = fit_curve(min_dist).unwrap();
        let (want_a, want_b) = (entry["a"].as_f64().unwrap(), entry["b"].as_f64().unwrap());
        assert!(
            (a - want_a).abs() / want_a < 2e-4 && (b - want_b).abs() / want_b < 2e-4,
            "min_dist {min_dist}: got ({a}, {b}), umap-learn ({want_a}, {want_b})"
        );
    }
}

#[test]
fn the_fuzzy_graph_matches_umap_learn_entry_by_entry() {
    let oracle = oracle();
    let graph = &oracle["graph"];
    let data = numbers(&graph["data"]);
    let (rows, cols) = (size(&graph["rows"]), size(&graph["cols"]));
    let mine = fuzzy_graph(&data, rows, cols, size(&graph["n_neighbors"])).unwrap();
    let want = graph["entries"].as_array().unwrap();
    assert_eq!(mine.len(), want.len(), "number of graph edges");
    let mut worst = 0.0_f64;
    for (entry, theirs) in mine.iter().zip(want) {
        let theirs = theirs.as_array().unwrap();
        assert_eq!(
            (entry.0, entry.1),
            (size(&theirs[0]), size(&theirs[1])),
            "edge order"
        );
        worst = worst.max((entry.2 - theirs[2].as_f64().unwrap()).abs());
    }
    // umap-learn computes distances and weights in float32.
    assert!(worst < 1e-4, "largest weight difference {worst}");
}

#[test]
fn the_trustworthiness_helper_reproduces_scikit_learn() {
    let oracle = oracle();
    let k = size(&oracle["trust_k"]);
    for case in oracle["quality"].as_array().unwrap() {
        let data = numbers(&case["data"]);
        let cols = size(&case["cols"]);
        let theirs = numbers(&case["umap_learn_embedding"]);
        let got = trustworthiness(&data, cols, &theirs, k);
        // The stored embedding is rounded to 5 places.
        let want = case["umap_learn_trustworthiness"].as_f64().unwrap();
        assert!(
            (got - want).abs() < 1e-4,
            "{}: helper {got}, scikit-learn {want}",
            case["name"]
        );
    }
}

#[test]
fn umap_preserves_neighbourhoods_as_well_as_umap_learn() {
    let oracle = oracle();
    let k = size(&oracle["trust_k"]);
    let params = UmapParams {
        n_neighbors: size(&oracle["n_neighbors"]),
        min_dist: oracle["min_dist"].as_f64().unwrap(),
        n_epochs: None,
        seed: 0,
    };
    for case in oracle["quality"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let data = numbers(&case["data"]);
        let (rows, cols) = (size(&case["rows"]), size(&case["cols"]));
        let projection = project(&data, rows, cols, &Method::Umap(params.clone())).unwrap();
        let mine = trustworthiness(&data, cols, &projection.coords, k);
        let reference = case["umap_learn_trustworthiness"].as_f64().unwrap();
        let pca = case["pca_trustworthiness"].as_f64().unwrap();
        println!("{name}: mine {mine:.4}, umap-learn {reference:.4}, pca {pca:.4}");
        assert!(
            mine > reference - 0.02,
            "{name}: trustworthiness {mine} is below umap-learn's {reference}"
        );
    }
    // Where no plane separates the groups, UMAP must clearly beat PCA.
    let many = oracle["quality"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "many_groups")
        .unwrap();
    let data = numbers(&many["data"]);
    let projection = project(
        &data,
        size(&many["rows"]),
        size(&many["cols"]),
        &Method::Umap(params),
    )
    .unwrap();
    let mine = trustworthiness(&data, size(&many["cols"]), &projection.coords, k);
    let pca = many["pca_trustworthiness"].as_f64().unwrap();
    assert!(mine > pca + 0.08, "umap {mine} against pca {pca}");
}

#[test]
fn pca_matches_numpy_svd() {
    let oracle = oracle();
    let pca = &oracle["pca"];
    let data = numbers(&pca["data"]);
    let (rows, cols) = (size(&pca["rows"]), size(&pca["cols"]));
    let projection = project(&data, rows, cols, &Method::Pca).unwrap();
    let explained = projection.explained.unwrap();
    let want = numbers(&pca["explained"]);
    for axis in 0..2 {
        assert!(
            (explained[axis] - want[axis]).abs() < 1e-9,
            "axis {axis}: {} against {}",
            explained[axis],
            want[axis]
        );
    }
    // A component's sign is arbitrary, so compare magnitudes.
    let magnitudes = numbers(&pca["coordinate_magnitudes"]);
    for (mine, theirs) in projection.coords.iter().zip(&magnitudes) {
        assert!(
            (mine.abs() - theirs).abs() < 1e-6,
            "{mine} against {theirs}"
        );
    }
}
