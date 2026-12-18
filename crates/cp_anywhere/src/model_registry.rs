//! Model registry and bring-your-own-model (BYOM) support for Cellpose CPnet
//! segmentation networks.
//!
//! A model is data: a strict, versioned JSON manifest plus the ONNX network it
//! names. The registry checks both before anything runs, gives each model one
//! immutable identity (`id` plus the SHA-256 of its network), and runs it with
//! the same Cellpose decode the bundled `nuclei` model uses. Python, Rust and
//! WebAssembly all call this one implementation, so a model registered in any
//! of them behaves the same way.
//!
//! # What is checked, and what is not
//!
//! Registration proves the manifest is well formed, the artifact matches its
//! declared size and digest, the graph uses only standard ONNX operators with
//! embedded weights and dynamic batch and spatial axes, the tensor shapes match
//! the declared contract, and the network runs on a small probe tile. That is
//! structural and runtime validation. It says nothing about segmentation
//! quality: a registered model can still segment badly on your images. A hash is
//! identity evidence, not proof an artifact is safe or scientifically valid.
//!
//! # Not supported yet (rejected, never guessed)
//!
//! - Anything but the `cellpose-cpnet` adapter at version 1: Cellpose 2.x and
//!   3.x two-channel CPnet networks. Cellpose 4 transformer models, other model
//!   families, and direct instance-label networks need their own adapters.
//! - Custom ONNX operator domains, external weight files, and static spatial or
//!   batch input axes.
//! - Normalization other than the upstream default (1st and 99th percentile).
//! - Cancellation. Work is bounded by [`ModelLimits`] instead.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Cursor;
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize};
use tract_onnx::pb;
use tract_onnx::prelude::*;

use crate::autosegment::pretrained::{sha256_hex, CELLPOSE_ONNX_SHA256};
use crate::segmentation::cellpose::{segment_planes, CellposeConfig, CellposeOnnxModel};

/// The manifest layout this build reads.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;
/// The only adapter so far: Cellpose 2.x and 3.x CPnet networks.
pub const ADAPTER_CELLPOSE_CPNET: &str = "cellpose-cpnet";
/// Version of that adapter's preprocessing, tensor contract and decode.
pub const ADAPTER_VERSION: u32 = 1;
/// The bundled model's identifier.
pub const BUILTIN_NUCLEI_ID: &str = "nuclei";

/// Identifiers owned by cp-anywhere. A custom model's id must be
/// `namespace/name`, so none of these can be registered, and the namespaces
/// below cannot be claimed either.
pub const RESERVED_IDS: &[&str] = &[
    "nuclei",
    "cyto3",
    "cyto2",
    "cyto",
    "livecell_cp3",
    "tissuenet_cp3",
    "cyto2_cp3",
    "yeast_PhC_cp3",
    "yeast_BF_cp3",
    "bact_phase_cp3",
    "bact_fluor_cp3",
    "deepbacs_cp3",
    "cpdino-vitb",
    "cpdino",
    "cpsam_v2",
    "cpsam",
    "general",
    "livecell",
    "tissuenet",
    "CP",
    "CPx",
    "TN1",
    "TN2",
    "TN3",
    "LC1",
    "LC2",
    "LC3",
    "LC4",
    "transformer_cp3",
    "neurips_cellpose_default",
    "neurips_cellpose_transformer",
    "neurips_grayscale_cyto2",
];

/// Namespaces a custom model may not use.
pub const RESERVED_NAMESPACES: &[&str] = &["cellpose", "cp-anywhere", "cpa", "builtin", "official"];

/// The bundled model's manifest. Built in code so every runtime reads the same
/// text. `diameter` 17 and `diam_mean` 17 are Cellpose's `nuclei` convention.
const BUILTIN_NUCLEI_MANIFEST: &str = r#"{
  "schema_version": 1,
  "id": "nuclei",
  "display_name": "Cellpose nuclei (nucleitorch_0)",
  "adapter": {"name": "cellpose-cpnet", "version": 1},
  "upstream": {"framework": "cellpose", "version": "3.1.1.1", "checkpoint": "nucleitorch_0"},
  "provenance": {
    "origin": "official",
    "source": "https://www.cellpose.org/models/nucleitorch_0",
    "license": "BSD-3-Clause",
    "citations": ["Stringer et al. 2021, doi:10.1038/s41592-020-01018-x"],
    "training_data": "See src/cp_anywhere/data/cellpose/NOTICE.md for the training-data caveat."
  },
  "target": "nuclei",
  "channels": {"count": 2, "secondary": "unused"},
  "network": {
    "artifact": "network",
    "input": {"layout": "NCHW", "dtype": "float32", "channels": 2},
    "outputs": {
      "flows": "flows",
      "style": "style",
      "flow_components": ["flow_y", "flow_x", "cell_probability"]
    }
  },
  "preprocessing": {"normalize": "percentile_1_99"},
  "tile": {"size": 224, "overlap": 0.1},
  "defaults": {
    "diam_mean": 17.0,
    "diameter": 17.0,
    "cellprob_threshold": 0.0,
    "flow_threshold": 0.4,
    "min_size": 15,
    "max_size_fraction": 0.4,
    "niter": null
  },
  "artifacts": {
    "network": {
      "file": "nucleitorch_0.onnx",
      "sha256": "a4b93f89f74f2c2898132214ccfe9037fed8d5cfb37efa3b4040f86fbd61fae0",
      "size": 26486794
    }
  }
}"#;

// ------------------------------------------------------------------ errors

/// Why a registry call failed. Bindings expose [`ErrorKind::code`] so callers
/// can branch on it without parsing messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    InvalidManifest,
    ReservedId,
    UnknownModel,
    AmbiguousModel,
    Conflict,
    MissingArtifact,
    DigestMismatch,
    UnsupportedArchitecture,
    UnsupportedOption,
    InvalidChannels,
    InvalidParameter,
    InvalidInput,
    ResourceLimit,
    Runtime,
}

impl ErrorKind {
    /// Stable machine-readable name.
    pub const fn code(self) -> &'static str {
        match self {
            Self::InvalidManifest => "invalid_manifest",
            Self::ReservedId => "reserved_id",
            Self::UnknownModel => "unknown_model",
            Self::AmbiguousModel => "ambiguous_model",
            Self::Conflict => "conflict",
            Self::MissingArtifact => "missing_artifact",
            Self::DigestMismatch => "digest_mismatch",
            Self::UnsupportedArchitecture => "unsupported_architecture",
            Self::UnsupportedOption => "unsupported_option",
            Self::InvalidChannels => "invalid_channels",
            Self::InvalidParameter => "invalid_parameter",
            Self::InvalidInput => "invalid_input",
            Self::ResourceLimit => "resource_limit",
            Self::Runtime => "runtime",
        }
    }
}

/// A registry error. `Display` is `[code] message`, which the bindings pass
/// through so a caller in any language can read the code from the front.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelError {
    pub kind: ErrorKind,
    pub message: String,
}

impl fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}] {}", self.kind.code(), self.message)
    }
}

impl std::error::Error for ModelError {}

fn fail<T>(kind: ErrorKind, message: impl Into<String>) -> Result<T, ModelError> {
    Err(ModelError {
        kind,
        message: message.into(),
    })
}

// ------------------------------------------------------------------ limits

/// Resource bounds. Every limit is checked before the work it guards.
#[derive(Clone, Copy, Debug)]
pub struct ModelLimits {
    /// Largest manifest text.
    pub max_manifest_bytes: usize,
    /// Largest network artifact.
    pub max_artifact_bytes: usize,
    /// Most nodes in an ONNX graph.
    pub max_graph_nodes: usize,
    /// Most models held by one registry.
    pub max_models: usize,
    /// Most pixels in one segmented image plane.
    pub max_pixels: usize,
}

impl Default for ModelLimits {
    fn default() -> Self {
        Self {
            max_manifest_bytes: 1 << 20,
            max_artifact_bytes: 512 << 20,
            max_graph_nodes: 20_000,
            max_models: 32,
            max_pixels: 1 << 24,
        }
    }
}

// ---------------------------------------------------------------- manifest

/// Who made the weights. This is provenance, not capability: an `official`
/// label does not make a model work in a given runtime, and `user_supplied`
/// does not make it unsafe to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Official,
    /// Someone else's weights, shared with you.
    #[serde(rename = "third_party")]
    Shared,
    UserSupplied,
}

/// What the network's second input plane is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecondaryChannel {
    /// Always zero (a single-channel model such as `nuclei`).
    Unused,
    /// An optional nuclear anchor; zero-filled when not given.
    Optional,
    /// Must be given.
    Required,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterRef {
    pub name: String,
    pub version: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Upstream {
    pub framework: String,
    pub version: String,
    #[serde(default)]
    pub checkpoint: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub origin: Origin,
    /// A public URL, or an internal identifier when none exists.
    pub source: String,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub terms: Option<String>,
    #[serde(default)]
    pub citations: Vec<String>,
    #[serde(default)]
    pub training_data: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Channels {
    pub count: u32,
    pub secondary: SecondaryChannel,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputContract {
    pub layout: String,
    pub dtype: String,
    pub channels: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputContract {
    pub flows: String,
    #[serde(default)]
    pub style: Option<String>,
    pub flow_components: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkContract {
    pub artifact: String,
    pub input: InputContract,
    pub outputs: OutputContract,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preprocessing {
    pub normalize: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tile {
    pub size: u32,
    pub overlap: f64,
}

/// Decode settings recorded for this model. Every key but `diameter` and
/// `niter` must be present (`flow_threshold` may be `null` to switch the flow
/// check off). A missing `diameter` means the caller must supply one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Defaults {
    pub diam_mean: f32,
    #[serde(default)]
    pub diameter: Option<f32>,
    pub cellprob_threshold: f32,
    #[serde(default)]
    pub flow_threshold: Option<f32>,
    pub min_size: usize,
    pub max_size_fraction: f32,
    #[serde(default)]
    pub niter: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactRef {
    /// File name inside the model folder. Informational: bytes are matched by
    /// artifact key and digest, never by reading a path from the manifest.
    pub file: String,
    pub sha256: String,
    pub size: u64,
}

/// How the ONNX file was made from the original checkpoint. Optional, but worth
/// giving: it records where the network came from. When `onnx_opset` is given it
/// must match the graph's, which registration checks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conversion {
    pub tool: String,
    #[serde(default)]
    pub tool_version: Option<String>,
    pub onnx_opset: i64,
    /// SHA-256 of the original checkpoint the network was converted from.
    #[serde(default)]
    pub source_sha256: Option<String>,
    /// Versions of the tools used, such as `{"cellpose": "3.1.1.1", "torch": "2.8.0"}`.
    #[serde(default)]
    pub environment: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    #[serde(default)]
    pub notes: Vec<String>,
    #[serde(default)]
    pub known_deviations: Vec<String>,
}

/// A parsed, checked model manifest (schema version 1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema_version: u32,
    pub id: String,
    pub display_name: String,
    pub adapter: AdapterRef,
    pub upstream: Upstream,
    pub provenance: Provenance,
    pub target: String,
    pub channels: Channels,
    pub network: NetworkContract,
    pub preprocessing: Preprocessing,
    pub tile: Tile,
    pub defaults: Defaults,
    pub artifacts: BTreeMap<String, ArtifactRef>,
    #[serde(default)]
    pub conversion: Option<Conversion>,
    #[serde(default)]
    pub validation: Option<Evidence>,
}

const DEFAULTS_REQUIRED: &[&str] = &[
    "diam_mean",
    "cellprob_threshold",
    "flow_threshold",
    "min_size",
    "max_size_fraction",
];
const FLOW_COMPONENTS: [&str; 3] = ["flow_y", "flow_x", "cell_probability"];
const TILE_SIZE: u32 = 224;
const TILE_OVERLAP: f64 = 0.1;
const NETWORK_CHANNELS: u32 = 2;
const NORMALIZE_DEFAULT: &str = "percentile_1_99";
const MAX_TEXT: usize = 2000;
const MAX_ID_PART: usize = 63;
const MAX_DIAMETER: f32 = 10_000.0;
const MAX_NITER: u32 = 100_000;
const MAX_OPSET: i64 = 100;
const MAX_ENVIRONMENT: usize = 20;

fn parse_manifest(text: &str, limits: &ModelLimits) -> Result<Manifest, ModelError> {
    if text.len() > limits.max_manifest_bytes {
        return fail(
            ErrorKind::ResourceLimit,
            format!(
                "manifest is {} bytes; the limit is {}",
                text.len(),
                limits.max_manifest_bytes
            ),
        );
    }
    let value: serde_json::Value = serde_json::from_str(text).map_err(|error| ModelError {
        kind: ErrorKind::InvalidManifest,
        message: format!("manifest is not valid JSON: {error}"),
    })?;
    // A missing setting is an error, not a default: `flow_threshold` may be
    // `null`, but it must be said.
    if let Some(defaults) = value.get("defaults").and_then(|d| d.as_object()) {
        for key in DEFAULTS_REQUIRED {
            if !defaults.contains_key(*key) {
                return fail(
                    ErrorKind::InvalidManifest,
                    format!("defaults is missing `{key}`; the adapter cannot guess it"),
                );
            }
        }
    }
    serde_json::from_value(value).map_err(|error| ModelError {
        kind: ErrorKind::InvalidManifest,
        message: format!("manifest does not match schema version 1: {error}"),
    })
}

fn plain_text(label: &str, text: &str) -> Result<(), ModelError> {
    if text.trim().is_empty() || text.len() > MAX_TEXT || text.chars().any(char::is_control) {
        return fail(
            ErrorKind::InvalidManifest,
            format!("{label} must be 1 to {MAX_TEXT} characters of plain text"),
        );
    }
    Ok(())
}

fn id_part(part: &str) -> bool {
    let mut chars = part.chars();
    let first_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit());
    first_ok
        && part.len() <= MAX_ID_PART
        && part
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
}

fn check_custom_id(id: &str) -> Result<(), ModelError> {
    if RESERVED_IDS
        .iter()
        .any(|reserved| reserved.eq_ignore_ascii_case(id))
    {
        return fail(
            ErrorKind::ReservedId,
            format!("`{id}` is a built-in model identifier and cannot be registered"),
        );
    }
    let Some((namespace, name)) = id.split_once('/') else {
        return fail(
            ErrorKind::InvalidManifest,
            format!("model id `{id}` must be `namespace/name`, for example `mylab/ao-nuclei`"),
        );
    };
    if !id_part(namespace) || !id_part(name) || name.contains('/') {
        return fail(
            ErrorKind::InvalidManifest,
            format!(
                "model id `{id}` must be `namespace/name` with lowercase letters, digits, `.`, `_` or `-` \
                 (up to {MAX_ID_PART} characters each)"
            ),
        );
    }
    if RESERVED_NAMESPACES.contains(&namespace) {
        return fail(
            ErrorKind::ReservedId,
            format!("the namespace `{namespace}` belongs to cp-anywhere"),
        );
    }
    Ok(())
}

fn check_target(target: &str) -> Result<(), ModelError> {
    let mut chars = target.chars();
    let ok = chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && target.len() <= 32
        && target
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    if ok {
        Ok(())
    } else {
        fail(
            ErrorKind::InvalidManifest,
            "target must be lowercase letters, digits and `_`, such as `nuclei` or `cells`",
        )
    }
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn check_file_name(name: &str) -> Result<(), ModelError> {
    let bad = name.is_empty()
        || name.len() > 128
        || name == "."
        || name.contains("..")
        || name.contains(['/', '\\', ':', '\0'])
        || name.chars().any(char::is_control);
    if bad {
        return fail(
            ErrorKind::InvalidManifest,
            format!(
                "artifact file `{name}` must be a plain file name: no folders, `..`, drive letters or URLs"
            ),
        );
    }
    Ok(())
}

fn check_range(label: &str, value: f32, low: f32, high: f32) -> Result<(), ModelError> {
    if value.is_finite() && value >= low && value <= high {
        Ok(())
    } else {
        fail(
            ErrorKind::InvalidManifest,
            format!("{label} must be a number from {low} to {high}"),
        )
    }
}

impl Manifest {
    /// Check every rule that needs no artifact. `builtin` is true only for the
    /// bundled model's own manifest, which may use a reserved id.
    fn check(&self, builtin: bool) -> Result<(), ModelError> {
        if self.schema_version != MANIFEST_SCHEMA_VERSION {
            return fail(
                ErrorKind::InvalidManifest,
                format!(
                    "schema_version {} is not readable; this build reads version {}",
                    self.schema_version, MANIFEST_SCHEMA_VERSION
                ),
            );
        }
        if builtin {
            if self.id != BUILTIN_NUCLEI_ID {
                return fail(ErrorKind::ReservedId, "only `nuclei` is built in");
            }
        } else {
            check_custom_id(&self.id)?;
            if self.provenance.origin == Origin::Official {
                return fail(
                    ErrorKind::InvalidManifest,
                    "origin `official` is reserved for models cp-anywhere ships; \
                     use `third_party` or `user_supplied`",
                );
            }
        }
        plain_text("display_name", &self.display_name)?;
        plain_text("provenance.source", &self.provenance.source)?;
        check_target(&self.target)?;

        if self.adapter.name != ADAPTER_CELLPOSE_CPNET {
            return fail(
                ErrorKind::UnsupportedArchitecture,
                format!(
                    "no adapter named `{}`; this build has `{ADAPTER_CELLPOSE_CPNET}`. \
                     Other model families need their own adapter",
                    self.adapter.name
                ),
            );
        }
        if self.adapter.version != ADAPTER_VERSION {
            return fail(
                ErrorKind::UnsupportedOption,
                format!(
                    "adapter version {} is not available; this build has version {ADAPTER_VERSION}",
                    self.adapter.version
                ),
            );
        }
        self.check_upstream()?;
        self.check_contract()?;
        self.check_defaults()?;
        self.check_artifacts()?;
        self.check_conversion()
    }

    fn check_conversion(&self) -> Result<(), ModelError> {
        let Some(conversion) = &self.conversion else {
            return Ok(());
        };
        plain_text("conversion.tool", &conversion.tool)?;
        if let Some(version) = &conversion.tool_version {
            plain_text("conversion.tool_version", version)?;
        }
        if !(1..=MAX_OPSET).contains(&conversion.onnx_opset) {
            return fail(
                ErrorKind::InvalidManifest,
                format!("conversion.onnx_opset must be 1 to {MAX_OPSET}"),
            );
        }
        if let Some(digest) = &conversion.source_sha256 {
            if !is_sha256_hex(digest) {
                return fail(
                    ErrorKind::InvalidManifest,
                    "conversion.source_sha256 must be 64 lowercase hex digits",
                );
            }
        }
        if conversion.environment.len() > MAX_ENVIRONMENT {
            return fail(
                ErrorKind::InvalidManifest,
                format!("conversion.environment may list at most {MAX_ENVIRONMENT} tools"),
            );
        }
        for (name, version) in &conversion.environment {
            plain_text("conversion.environment name", name)?;
            plain_text("conversion.environment version", version)?;
        }
        Ok(())
    }

    fn check_upstream(&self) -> Result<(), ModelError> {
        plain_text("upstream.framework", &self.upstream.framework)?;
        plain_text("upstream.version", &self.upstream.version)?;
        if self.upstream.framework != "cellpose" {
            return fail(
                ErrorKind::UnsupportedArchitecture,
                format!(
                    "upstream framework `{}` is not Cellpose CPnet",
                    self.upstream.framework
                ),
            );
        }
        let major = self.upstream.version.split('.').next().unwrap_or("");
        match major {
            "2" | "3" => Ok(()),
            "4" => fail(
                ErrorKind::UnsupportedArchitecture,
                "Cellpose 4 models (CellposeSAM, CellposeDINO) are transformers, not CPnet; \
                 they need a separate adapter",
            ),
            _ => fail(
                ErrorKind::UnsupportedArchitecture,
                format!(
                    "Cellpose version `{}` is not a 2.x or 3.x CPnet release",
                    self.upstream.version
                ),
            ),
        }
    }

    fn check_contract(&self) -> Result<(), ModelError> {
        if self.channels.count != NETWORK_CHANNELS {
            return fail(
                ErrorKind::UnsupportedArchitecture,
                format!(
                    "CPnet networks take {NETWORK_CHANNELS} input channels; the manifest says {}",
                    self.channels.count
                ),
            );
        }
        let network = &self.network;
        if network.artifact != "network" {
            return fail(
                ErrorKind::InvalidManifest,
                "network.artifact must be `network`",
            );
        }
        if network.input.layout != "NCHW" || network.input.dtype != "float32" {
            return fail(
                ErrorKind::UnsupportedArchitecture,
                "the network input must be float32 in NCHW layout",
            );
        }
        if network.input.channels != self.channels.count {
            return fail(
                ErrorKind::InvalidManifest,
                "network.input.channels must equal channels.count",
            );
        }
        plain_text("network.outputs.flows", &network.outputs.flows)?;
        if let Some(style) = &network.outputs.style {
            plain_text("network.outputs.style", style)?;
        }
        if network.outputs.flow_components != FLOW_COMPONENTS {
            return fail(
                ErrorKind::UnsupportedArchitecture,
                format!(
                    "flow_components must be exactly {FLOW_COMPONENTS:?}: \
                     the decode reads them in that order"
                ),
            );
        }
        if self.preprocessing.normalize != NORMALIZE_DEFAULT {
            return fail(
                ErrorKind::UnsupportedOption,
                format!(
                    "preprocessing.normalize `{}` is not supported; adapter version 1 \
                     reads `{NORMALIZE_DEFAULT}`",
                    self.preprocessing.normalize
                ),
            );
        }
        if self.tile.size != TILE_SIZE || (self.tile.overlap - TILE_OVERLAP).abs() > 1e-12 {
            return fail(
                ErrorKind::UnsupportedOption,
                format!(
                    "tile size {} with overlap {} is not supported; adapter version 1 \
                     tiles at {TILE_SIZE} with overlap {TILE_OVERLAP}",
                    self.tile.size, self.tile.overlap
                ),
            );
        }
        Ok(())
    }

    fn check_defaults(&self) -> Result<(), ModelError> {
        let defaults = &self.defaults;
        check_range("defaults.diam_mean", defaults.diam_mean, 1e-3, MAX_DIAMETER)?;
        if let Some(diameter) = defaults.diameter {
            check_range("defaults.diameter", diameter, 1e-3, MAX_DIAMETER)?;
        }
        check_range(
            "defaults.cellprob_threshold",
            defaults.cellprob_threshold,
            -100.0,
            100.0,
        )?;
        if let Some(flow) = defaults.flow_threshold {
            check_range("defaults.flow_threshold", flow, 0.0, 100.0)?;
        }
        check_range(
            "defaults.max_size_fraction",
            defaults.max_size_fraction,
            1e-6,
            1.0,
        )?;
        if defaults.niter == Some(0) || defaults.niter.is_some_and(|n| n > MAX_NITER) {
            return fail(
                ErrorKind::InvalidManifest,
                format!("defaults.niter must be 1 to {MAX_NITER}"),
            );
        }
        Ok(())
    }

    fn check_artifacts(&self) -> Result<(), ModelError> {
        if self.artifacts.len() != 1 || !self.artifacts.contains_key("network") {
            return fail(
                ErrorKind::InvalidManifest,
                "artifacts must hold exactly one entry, `network`; this adapter takes no other files",
            );
        }
        for (key, artifact) in &self.artifacts {
            check_file_name(&artifact.file)?;
            let hex_ok = is_sha256_hex(&artifact.sha256);
            if !hex_ok {
                return fail(
                    ErrorKind::InvalidManifest,
                    format!("artifacts.{key}.sha256 must be 64 lowercase hex digits"),
                );
            }
            if artifact.size == 0 {
                return fail(
                    ErrorKind::InvalidManifest,
                    format!("artifacts.{key}.size must be positive"),
                );
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------- the network

/// What registration learned about a network.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NetworkReport {
    pub opset: i64,
    pub nodes: usize,
    pub flows_output_index: usize,
    pub probe_input_shape: [usize; 4],
    pub probe_flows_shape: [usize; 4],
}

/// Shape of the probe tile: batch 2 and a non-square, multiple-of-16 size, so
/// dynamic batch and spatial axes are exercised.
const PROBE_SHAPE: [usize; 4] = [2, 2, 32, 48];

fn dim_of(dim: &pb::tensor_shape_proto::Dimension) -> Option<i64> {
    match dim.value {
        Some(pb::tensor_shape_proto::dimension::Value::DimValue(value)) => Some(value),
        _ => None,
    }
}

fn tensor_shape(info: &pb::ValueInfoProto) -> Result<(i32, Vec<Option<i64>>), ModelError> {
    let Some(pb::type_proto::Value::TensorType(tensor)) =
        info.r#type.as_ref().and_then(|t| t.value.as_ref())
    else {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            format!("`{}` is not a tensor", info.name),
        );
    };
    let Some(shape) = tensor.shape.as_ref() else {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            format!("`{}` has no declared shape", info.name),
        );
    };
    Ok((tensor.elem_type, shape.dim.iter().map(dim_of).collect()))
}

fn tensor_is_external(tensor: &pb::TensorProto) -> bool {
    tensor.data_location == Some(pb::tensor_proto::DataLocation::External as i32)
        || !tensor.external_data.is_empty()
}

/// Walk a graph and its subgraphs, counting nodes and rejecting what the
/// portable core will not run.
fn inspect_graph(
    graph: &pb::GraphProto,
    limits: &ModelLimits,
    nodes: &mut usize,
) -> Result<(), ModelError> {
    if graph.initializer.iter().any(tensor_is_external) {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            "the graph keeps weights in external files; export with the weights embedded",
        );
    }
    if !graph.sparse_initializer.is_empty() {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            "sparse initializers are not supported",
        );
    }
    for node in &graph.node {
        *nodes += 1;
        if *nodes > limits.max_graph_nodes {
            return fail(
                ErrorKind::ResourceLimit,
                format!("the graph has more than {} nodes", limits.max_graph_nodes),
            );
        }
        if !node.domain.is_empty() && node.domain != "ai.onnx" {
            return fail(
                ErrorKind::UnsupportedArchitecture,
                format!(
                    "operator `{}` is in the custom domain `{}`; only standard ONNX operators run",
                    node.op_type, node.domain
                ),
            );
        }
        for attribute in &node.attribute {
            if attribute.t.as_ref().is_some_and(tensor_is_external)
                || attribute.tensors.iter().any(tensor_is_external)
            {
                return fail(
                    ErrorKind::UnsupportedArchitecture,
                    "the graph keeps weights in external files; export with the weights embedded",
                );
            }
            if let Some(inner) = &attribute.g {
                inspect_graph(inner, limits, nodes)?;
            }
            for inner in &attribute.graphs {
                inspect_graph(inner, limits, nodes)?;
            }
        }
    }
    Ok(())
}

fn flows_position(outputs: &[pb::ValueInfoProto], name: &str) -> Result<usize, ModelError> {
    outputs
        .iter()
        .position(|output| output.name == name)
        .map_or_else(
            || {
                let names: Vec<&str> = outputs.iter().map(|o| o.name.as_str()).collect();
                fail(
                    ErrorKind::UnsupportedArchitecture,
                    format!("the graph has no output named `{name}`; it has {names:?}"),
                )
            },
            Ok,
        )
}

/// Check the ONNX graph against the manifest and run a probe tile through it.
/// Returns the network ready to run, and what was learned.
fn load_network(
    bytes: &[u8],
    manifest: &Manifest,
    limits: &ModelLimits,
) -> Result<(CellposeOnnxModel, NetworkReport), ModelError> {
    let proto = tract_onnx::onnx()
        .proto_model_for_read(&mut Cursor::new(bytes))
        .map_err(|error| ModelError {
            kind: ErrorKind::UnsupportedArchitecture,
            message: format!("the artifact is not a readable ONNX model: {error}"),
        })?;
    let mut opset = 0;
    for import in &proto.opset_import {
        if !import.domain.is_empty() && import.domain != "ai.onnx" {
            return fail(
                ErrorKind::UnsupportedArchitecture,
                format!(
                    "the model imports the custom operator set `{}`; only standard ONNX runs",
                    import.domain
                ),
            );
        }
        opset = opset.max(import.version);
    }
    if let Some(conversion) = &manifest.conversion {
        if conversion.onnx_opset != opset {
            return fail(
                ErrorKind::InvalidManifest,
                format!(
                    "conversion.onnx_opset is {} but the graph uses opset {opset}",
                    conversion.onnx_opset
                ),
            );
        }
    }
    let Some(graph) = proto.graph.as_ref() else {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            "the ONNX model has no graph",
        );
    };
    let mut nodes = 0usize;
    inspect_graph(graph, limits, &mut nodes)?;

    // Inputs that are not initializers are the real inputs (older exports list both).
    let initializers: Vec<&str> = graph.initializer.iter().map(|t| t.name.as_str()).collect();
    let inputs: Vec<&pb::ValueInfoProto> = graph
        .input
        .iter()
        .filter(|input| !initializers.contains(&input.name.as_str()))
        .collect();
    let [input] = inputs.as_slice() else {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            format!("expected one network input, found {}", inputs.len()),
        );
    };
    let (elem_type, shape) = tensor_shape(input)?;
    if elem_type != pb::tensor_proto::DataType::Float as i32 {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            "the network input must be float32",
        );
    }
    let [batch, channels, rows, cols] = shape.as_slice() else {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            format!(
                "the network input must be 4-D (N, C, H, W); it has {} dimensions",
                shape.len()
            ),
        );
    };
    if *channels != Some(i64::from(manifest.channels.count)) {
        return fail(
            ErrorKind::InvalidChannels,
            format!(
                "the network takes {channels:?} input channels; the manifest declares {}",
                manifest.channels.count
            ),
        );
    }
    for (label, dim) in [("batch", batch), ("height", rows), ("width", cols)] {
        if let Some(fixed) = dim {
            return fail(
                ErrorKind::UnsupportedArchitecture,
                format!(
                    "the {label} axis is fixed at {fixed}; the tiler needs dynamic batch, height and \
                     width. Export with dynamic axes"
                ),
            );
        }
    }

    let flows_index = flows_position(&graph.output, &manifest.network.outputs.flows)?;
    let (flow_type, flow_shape) = tensor_shape(&graph.output[flows_index])?;
    if flow_type != pb::tensor_proto::DataType::Float as i32 || flow_shape.len() != 4 {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            "the flows output must be a 4-D float32 tensor",
        );
    }
    if flow_shape[1].is_some_and(|c| c != 3) {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            format!(
                "the flows output must have 3 channels (flow y, flow x, cell probability); it has {}",
                flow_shape[1].unwrap_or_default()
            ),
        );
    }
    if let Some(style) = &manifest.network.outputs.style {
        flows_position(&graph.output, style)?;
    }

    // Dry run on a probe tile: proves the operators execute here.
    let model = CellposeOnnxModel::from_bytes(bytes.to_vec()).with_flows_index(flows_index);
    let [tiles, _, tile_rows, tile_cols] = PROBE_SHAPE;
    let probe: Vec<f32> = (0..PROBE_SHAPE.iter().product::<usize>())
        .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let flows = model
        .run_flows(&probe, tiles, tile_rows, tile_cols)
        .map_err(|message| ModelError {
            kind: ErrorKind::UnsupportedArchitecture,
            message: format!("the probe run failed: {message}"),
        })?;
    if !flows.iter().all(|value| value.is_finite()) {
        return fail(
            ErrorKind::UnsupportedArchitecture,
            "the probe run produced non-finite flows",
        );
    }
    let report = NetworkReport {
        opset,
        nodes,
        flows_output_index: flows_index,
        probe_input_shape: PROBE_SHAPE,
        probe_flows_shape: [tiles, 3, tile_rows, tile_cols],
    };
    Ok((model, report))
}

// ---------------------------------------------------------------- registry

/// What the registry knows about a model.
#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    /// SHA-256 of the network artifact, the model's immutable identity.
    pub digest: String,
    /// `id@sha256:digest`, what saved configurations should record.
    pub identity: String,
    pub manifest_sha256: String,
    pub display_name: String,
    pub family: String,
    pub adapter: AdapterRef,
    pub upstream: Upstream,
    pub provenance: Provenance,
    pub target: String,
    pub channels: Channels,
    pub defaults: Defaults,
    pub artifacts: BTreeMap<String, ArtifactRef>,
    pub validation: Option<Evidence>,
    pub capability: Capability,
}

/// What was checked and where, kept apart from who made the model.
#[derive(Clone, Debug, Serialize)]
pub struct Capability {
    /// `native` or `wasm32`: where this registry ran the checks.
    pub runtime: &'static str,
    pub status: &'static str,
    pub checked: Vec<&'static str>,
    pub scientific_quality: &'static str,
    pub network: NetworkReport,
}

impl ModelInfo {
    /// The info as JSON text, for bindings.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

struct Entry {
    info: ModelInfo,
    model: Arc<CellposeOnnxModel>,
}

/// Models held for this process, keyed by id and digest.
///
/// ```
/// use cp_anywhere::model_registry::{ErrorKind, ModelRegistry, SegmentSettings};
///
/// let onnx = include_bytes!("../../../src/cp_anywhere/data/cellpose/nucleitorch_0.onnx");
/// let mut registry = ModelRegistry::new();
/// let nuclei = registry.register_builtin_nuclei(onnx).unwrap();
/// assert_eq!(nuclei.identity.split('@').next(), Some("nuclei"));
///
/// // A flat 32 x 32 image has no objects. That is a valid, empty result.
/// let settings = SegmentSettings::from_json(r#"{"model": "nuclei", "diameter": 17}"#).unwrap();
/// let image = vec![0.25_f32; 32 * 32];
/// let result = registry.segment(&settings, &image, None, 32, 32).unwrap();
/// assert_eq!((result.object_count, result.labels.len()), (0, 32 * 32));
///
/// // A bad request is an error with a code, never an empty result.
/// let nan = vec![f32::NAN; 32 * 32];
/// let error = registry.segment(&settings, &nan, None, 32, 32).unwrap_err();
/// assert_eq!(error.kind, ErrorKind::InvalidInput);
/// ```
pub struct ModelRegistry {
    entries: Vec<Entry>,
    limits: ModelLimits,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn digest_text(digest: &str) -> &str {
    digest.strip_prefix("sha256:").unwrap_or(digest)
}

const CHECKED: [&str; 6] = [
    "manifest",
    "artifact_size",
    "artifact_digest",
    "operators",
    "tensor_contract",
    "probe_run",
];

impl ModelRegistry {
    pub fn new() -> Self {
        Self::with_limits(ModelLimits::default())
    }

    pub fn with_limits(limits: ModelLimits) -> Self {
        Self {
            entries: Vec::new(),
            limits,
        }
    }

    /// The limits in force.
    pub fn limits(&self) -> ModelLimits {
        self.limits
    }

    /// Register a model from its manifest text and artifact bytes. `artifacts`
    /// are `(key, bytes)` pairs; the keys must be the ones the manifest
    /// declares. Registering the same model twice returns the first entry.
    pub fn register(
        &mut self,
        manifest_json: &str,
        artifacts: &[(&str, &[u8])],
    ) -> Result<ModelInfo, ModelError> {
        let manifest = parse_manifest(manifest_json, &self.limits)?;
        manifest.check(false)?;
        self.add(manifest, manifest_json, artifacts)
    }

    /// Register the bundled `nuclei` model from its ONNX bytes, which must be
    /// the pinned file.
    pub fn register_builtin_nuclei(&mut self, onnx: &[u8]) -> Result<ModelInfo, ModelError> {
        let manifest = parse_manifest(BUILTIN_NUCLEI_MANIFEST, &self.limits)?;
        manifest.check(true)?;
        debug_assert_eq!(manifest.artifacts["network"].sha256, CELLPOSE_ONNX_SHA256);
        self.add(manifest, BUILTIN_NUCLEI_MANIFEST, &[("network", onnx)])
    }

    fn add(
        &mut self,
        manifest: Manifest,
        manifest_text: &str,
        artifacts: &[(&str, &[u8])],
    ) -> Result<ModelInfo, ModelError> {
        for (key, _) in artifacts {
            if !manifest.artifacts.contains_key(*key) {
                return fail(
                    ErrorKind::InvalidManifest,
                    format!("artifact `{key}` is not declared in the manifest"),
                );
            }
        }
        let declared = &manifest.artifacts["network"];
        let Some((_, bytes)) = artifacts.iter().find(|(key, _)| *key == "network") else {
            return fail(
                ErrorKind::MissingArtifact,
                format!(
                    "the `network` artifact (`{}`) was not supplied",
                    declared.file
                ),
            );
        };
        if bytes.len() > self.limits.max_artifact_bytes {
            return fail(
                ErrorKind::ResourceLimit,
                format!(
                    "the network is {} bytes; the limit is {}",
                    bytes.len(),
                    self.limits.max_artifact_bytes
                ),
            );
        }
        if bytes.len() as u64 != declared.size {
            return fail(
                ErrorKind::DigestMismatch,
                format!(
                    "the network is {} bytes; the manifest declares {}",
                    bytes.len(),
                    declared.size
                ),
            );
        }
        let digest = sha256_hex(bytes);
        if digest != declared.sha256 {
            return fail(
                ErrorKind::DigestMismatch,
                format!(
                    "the network's SHA-256 is {digest}; the manifest declares {}. \
                     No other model is substituted",
                    declared.sha256
                ),
            );
        }
        let manifest_sha256 = sha256_hex(manifest_text.as_bytes());

        if let Some(existing) = self
            .entries
            .iter()
            .find(|entry| entry.info.id == manifest.id && entry.info.digest == digest)
        {
            if existing.info.manifest_sha256 == manifest_sha256 {
                return Ok(existing.info.clone());
            }
            return fail(
                ErrorKind::Conflict,
                format!(
                    "`{}` with this network is already registered with a different manifest",
                    manifest.id
                ),
            );
        }
        if self.entries.len() >= self.limits.max_models {
            return fail(
                ErrorKind::ResourceLimit,
                format!(
                    "the registry holds {} models, its limit",
                    self.limits.max_models
                ),
            );
        }

        let (model, network) = load_network(bytes, &manifest, &self.limits)?;
        let info = ModelInfo {
            identity: format!("{}@sha256:{digest}", manifest.id),
            id: manifest.id,
            digest,
            manifest_sha256,
            display_name: manifest.display_name,
            family: "cellpose-cpnet".into(),
            adapter: manifest.adapter,
            upstream: manifest.upstream,
            provenance: manifest.provenance,
            target: manifest.target,
            channels: manifest.channels,
            defaults: manifest.defaults,
            artifacts: manifest.artifacts,
            validation: manifest.validation,
            capability: Capability {
                runtime: if cfg!(target_arch = "wasm32") {
                    "wasm32"
                } else {
                    "native"
                },
                status: "supported",
                checked: CHECKED.to_vec(),
                scientific_quality: "not_assessed",
                network,
            },
        };
        self.entries.push(Entry {
            info: info.clone(),
            model: Arc::new(model),
        });
        Ok(info)
    }

    /// Every registered model, in registration order.
    pub fn list(&self) -> Vec<ModelInfo> {
        self.entries
            .iter()
            .map(|entry| entry.info.clone())
            .collect()
    }

    /// `list` as JSON text, for bindings.
    pub fn list_json(&self) -> String {
        serde_json::to_string(&self.list()).unwrap_or_default()
    }

    fn find(&self, id: &str, digest: Option<&str>) -> Result<&Entry, ModelError> {
        let wanted = digest.map(digest_text);
        let matches: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|entry| entry.info.id == id && wanted.is_none_or(|d| entry.info.digest == d))
            .collect();
        match matches.as_slice() {
            [] => fail(
                ErrorKind::UnknownModel,
                match wanted {
                    Some(d) => format!("no registered model `{id}` has the network digest {d}"),
                    None => format!("no model `{id}` is registered"),
                },
            ),
            [entry] => Ok(entry),
            many => {
                let digests: Vec<&str> = many.iter().map(|e| e.info.digest.as_str()).collect();
                fail(
                    ErrorKind::AmbiguousModel,
                    format!(
                        "`{id}` is registered with {} networks {digests:?}; give the digest",
                        many.len()
                    ),
                )
            }
        }
    }

    /// One model's info. `digest` is needed when an id has several networks.
    pub fn get(&self, id: &str, digest: Option<&str>) -> Result<ModelInfo, ModelError> {
        self.find(id, digest).map(|entry| entry.info.clone())
    }

    /// Segment one image with a registered model.
    pub fn segment(
        &self,
        settings: &SegmentSettings,
        primary: &[f32],
        secondary: Option<&[f32]>,
        rows: usize,
        cols: usize,
    ) -> Result<ModelSegmentation, ModelError> {
        let entry = self.find(&settings.model, settings.digest.as_deref())?;
        let info = &entry.info;
        if let Some(target) = &settings.target {
            if *target != info.target {
                return fail(
                    ErrorKind::UnsupportedOption,
                    format!("`{}` segments `{}`, not `{target}`", info.id, info.target),
                );
            }
        }
        match (info.channels.secondary, secondary.is_some()) {
            (SecondaryChannel::Unused, true) => {
                return fail(
                    ErrorKind::InvalidChannels,
                    format!("`{}` uses one channel; a second plane was given", info.id),
                );
            }
            (SecondaryChannel::Required, false) => {
                return fail(
                    ErrorKind::InvalidChannels,
                    format!("`{}` needs a second plane (the nuclear anchor)", info.id),
                );
            }
            _ => {}
        }
        let pixels = rows.saturating_mul(cols);
        if rows == 0 || cols == 0 {
            return fail(ErrorKind::InvalidInput, "the image must not be empty");
        }
        if pixels > self.limits.max_pixels {
            return fail(
                ErrorKind::ResourceLimit,
                format!(
                    "the image has {pixels} pixels; the limit is {}",
                    self.limits.max_pixels
                ),
            );
        }
        if primary.len() != pixels || secondary.is_some_and(|plane| plane.len() != pixels) {
            return fail(
                ErrorKind::InvalidInput,
                format!("each plane must hold rows * cols = {pixels} values"),
            );
        }
        if !primary.iter().all(|v| v.is_finite())
            || secondary.is_some_and(|plane| !plane.iter().all(|v| v.is_finite()))
        {
            return fail(ErrorKind::InvalidInput, "image values must be finite");
        }

        let (config, effective) = settings.resolve(info, rows, cols, secondary.is_some())?;
        let result = segment_planes(&entry.model, primary, secondary, rows, cols, &config)
            .map_err(|message| ModelError {
                kind: ErrorKind::Runtime,
                message,
            })?;
        Ok(ModelSegmentation {
            labels: result.labels,
            object_count: result.object_count,
            rows,
            cols,
            effective,
        })
    }

    /// Segment, then compare with labels the caller trusts. This is the
    /// "does my model still do what I expect" check for a registered model; it
    /// reports agreement, not whether either result is right.
    pub fn check_reference(
        &self,
        settings: &SegmentSettings,
        primary: &[f32],
        secondary: Option<&[f32]>,
        rows: usize,
        cols: usize,
        expected: &[u32],
    ) -> Result<ReferenceReport, ModelError> {
        if expected.len() != rows * cols {
            return fail(
                ErrorKind::InvalidInput,
                "expected labels must hold rows * cols values",
            );
        }
        let result = self.segment(settings, primary, secondary, rows, cols)?;
        Ok(compare_labels(&result.labels, expected))
    }
}

// ------------------------------------------------------------ segmentation

fn double_option<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// Which model to run and any settings that differ from its manifest. Missing
/// keys take the manifest's value. `flow_threshold: null` switches the flow
/// check off. Bindings pass this as JSON so all three runtimes validate the
/// same way.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentSettings {
    pub model: String,
    #[serde(default)]
    pub digest: Option<String>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub diameter: Option<f32>,
    #[serde(default)]
    pub cellprob_threshold: Option<f32>,
    #[serde(default, deserialize_with = "double_option")]
    pub flow_threshold: Option<Option<f32>>,
    #[serde(default)]
    pub min_size: Option<usize>,
    #[serde(default)]
    pub max_size_fraction: Option<f32>,
    #[serde(default)]
    pub niter: Option<u32>,
}

impl SegmentSettings {
    /// Parse settings JSON.
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        serde_json::from_str(text).map_err(|error| ModelError {
            kind: ErrorKind::InvalidParameter,
            message: format!("settings are not valid: {error}"),
        })
    }

    fn resolve(
        &self,
        info: &ModelInfo,
        rows: usize,
        cols: usize,
        second_plane: bool,
    ) -> Result<(CellposeConfig, EffectiveSettings), ModelError> {
        let defaults = &info.defaults;
        let diameter = match self.diameter.or(defaults.diameter) {
            Some(value) => value,
            None => {
                return fail(
                    ErrorKind::InvalidParameter,
                    format!(
                        "`{}` records no training diameter; pass `diameter` in pixels",
                        info.id
                    ),
                );
            }
        };
        if !(diameter.is_finite() && diameter > 0.0 && diameter <= MAX_DIAMETER) {
            return fail(
                ErrorKind::InvalidParameter,
                format!("diameter must be a positive number of pixels up to {MAX_DIAMETER}"),
            );
        }
        let cellprob = self
            .cellprob_threshold
            .unwrap_or(defaults.cellprob_threshold);
        if !cellprob.is_finite() || cellprob.abs() > 100.0 {
            return fail(
                ErrorKind::InvalidParameter,
                "cellprob_threshold must be a finite number from -100 to 100",
            );
        }
        let flow = match self.flow_threshold {
            Some(value) => value,
            None => defaults.flow_threshold,
        };
        if flow.is_some_and(|v| !v.is_finite() || !(0.0..=100.0).contains(&v)) {
            return fail(
                ErrorKind::InvalidParameter,
                "flow_threshold must be null or a number from 0 to 100",
            );
        }
        let min_size = self.min_size.unwrap_or(defaults.min_size);
        if min_size > rows * cols {
            return fail(
                ErrorKind::InvalidParameter,
                "min_size is larger than the image",
            );
        }
        let max_fraction = self.max_size_fraction.unwrap_or(defaults.max_size_fraction);
        if !(max_fraction.is_finite() && max_fraction > 0.0 && max_fraction <= 1.0) {
            return fail(
                ErrorKind::InvalidParameter,
                "max_size_fraction must be above 0 and at most 1",
            );
        }
        let niter_setting = self.niter.or(defaults.niter);
        if niter_setting.is_some_and(|n| n == 0 || n > MAX_NITER) {
            return fail(
                ErrorKind::InvalidParameter,
                format!("niter must be 1 to {MAX_NITER}"),
            );
        }
        let rescale = f64::from(defaults.diam_mean / diameter);
        let niter = niter_setting.unwrap_or_else(|| ((1.0 / rescale) * 200.0).floor() as u32);
        let config = CellposeConfig {
            diameter,
            diam_mean: defaults.diam_mean,
            cellprob_threshold: cellprob,
            flow_threshold: flow.filter(|&v| v > 0.0),
            min_size,
            max_size_fraction: max_fraction,
            niter: niter_setting,
        };
        let effective = EffectiveSettings {
            model_id: info.id.clone(),
            model_digest: info.digest.clone(),
            adapter: info.adapter.clone(),
            target: info.target.clone(),
            diameter,
            diam_mean: defaults.diam_mean,
            rescale,
            cellprob_threshold: cellprob,
            flow_threshold: config.flow_threshold,
            min_size,
            max_size_fraction: max_fraction,
            niter,
            channels: ChannelMapping {
                primary: "image",
                secondary: if second_plane { "image" } else { "zero_filled" },
            },
            normalization: NORMALIZE_DEFAULT,
            tile_size: TILE_SIZE,
            shape: [rows, cols],
            software: concat!("cp-anywhere ", env!("CARGO_PKG_VERSION")),
        };
        Ok((config, effective))
    }
}

/// How the two network channels were filled.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ChannelMapping {
    pub primary: &'static str,
    pub secondary: &'static str,
}

/// The settings a run actually used, for saved configurations and provenance.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EffectiveSettings {
    pub model_id: String,
    pub model_digest: String,
    pub adapter: AdapterRef,
    pub target: String,
    pub diameter: f32,
    pub diam_mean: f32,
    pub rescale: f64,
    pub cellprob_threshold: f32,
    pub flow_threshold: Option<f32>,
    pub min_size: usize,
    pub max_size_fraction: f32,
    pub niter: u32,
    pub channels: ChannelMapping,
    pub normalization: &'static str,
    pub tile_size: u32,
    pub shape: [usize; 2],
    pub software: &'static str,
}

impl EffectiveSettings {
    /// The settings as JSON text, for bindings.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// Labels for one image: row-major, 0 for background, consecutive from 1.
#[derive(Debug)]
pub struct ModelSegmentation {
    pub labels: Vec<u32>,
    pub object_count: u32,
    pub rows: usize,
    pub cols: usize,
    pub effective: EffectiveSettings,
}

/// How two label images agree.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReferenceReport {
    pub exact: bool,
    pub mismatched_pixels: usize,
    pub objects_result: u32,
    pub objects_expected: u32,
    /// Intersection over union of the foreground (label above 0) masks.
    pub foreground_iou: f64,
}

impl ReferenceReport {
    /// The report as JSON text, for bindings.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// Compare a result with expected labels of the same size.
pub fn compare_labels(result: &[u32], expected: &[u32]) -> ReferenceReport {
    let mismatched = result.iter().zip(expected).filter(|(a, b)| a != b).count();
    let (mut both, mut either) = (0usize, 0usize);
    for (a, b) in result.iter().zip(expected) {
        both += usize::from(*a > 0 && *b > 0);
        either += usize::from(*a > 0 || *b > 0);
    }
    ReferenceReport {
        exact: mismatched == 0,
        mismatched_pixels: mismatched,
        objects_result: result.iter().copied().max().unwrap_or(0),
        objects_expected: expected.iter().copied().max().unwrap_or(0),
        foreground_iou: if either == 0 {
            1.0
        } else {
            both as f64 / either as f64
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn custom(id: &str) -> String {
        BUILTIN_NUCLEI_MANIFEST
            .replace("\"id\": \"nuclei\"", &format!("\"id\": \"{id}\""))
            .replace("\"origin\": \"official\"", "\"origin\": \"user_supplied\"")
    }

    fn registry_error(manifest: &str) -> ModelError {
        ModelRegistry::new()
            .register(manifest, &[])
            .expect_err("registration must fail")
    }

    #[test]
    fn reserved_and_malformed_ids_are_refused_before_any_artifact_is_read() {
        for reserved in ["nuclei", "cyto3", "CPSAM", "cpdino-vitb", "TN1"] {
            let error = registry_error(&custom(reserved));
            assert_eq!(error.kind, ErrorKind::ReservedId, "{reserved}: {error}");
        }
        for squatting in ["cellpose/cyto3", "cp-anywhere/nuclei", "official/x"] {
            assert_eq!(
                registry_error(&custom(squatting)).kind,
                ErrorKind::ReservedId
            );
        }
        for malformed in [
            "mylab",
            "Mylab/ao",
            "mylab/",
            "/ao",
            "a/b/c",
            "my lab/ao",
            "../x/y",
        ] {
            assert_eq!(
                registry_error(&custom(malformed)).kind,
                ErrorKind::InvalidManifest,
                "{malformed}"
            );
        }
    }

    #[test]
    fn a_custom_manifest_cannot_claim_official_origin() {
        let manifest = custom("mylab/ao").replace("user_supplied", "official");
        let error = registry_error(&manifest);
        assert_eq!(error.kind, ErrorKind::InvalidManifest);
        assert!(error.message.contains("official"), "{error}");
    }

    #[test]
    fn unknown_fields_and_missing_settings_are_errors_not_defaults() {
        let extra = custom("mylab/ao").replace(
            "\"schema_version\": 1,",
            "\"schema_version\": 1, \"hook\": \"run.py\",",
        );
        let error = registry_error(&extra);
        assert_eq!(error.kind, ErrorKind::InvalidManifest);
        assert!(error.message.contains("hook"), "{error}");

        for key in DEFAULTS_REQUIRED {
            let mut value: serde_json::Value = serde_json::from_str(&custom("mylab/ao")).unwrap();
            value["defaults"].as_object_mut().unwrap().remove(*key);
            let error = registry_error(&value.to_string());
            assert_eq!(error.kind, ErrorKind::InvalidManifest, "{key}");
            assert!(error.message.contains(key), "{error}");
        }
        assert_eq!(registry_error("not json").kind, ErrorKind::InvalidManifest);
        assert_eq!(registry_error("[]").kind, ErrorKind::InvalidManifest);
    }

    #[test]
    fn unsupported_contracts_are_named_not_approximated() {
        let cases = [
            (
                "\"name\": \"cellpose-cpnet\"",
                "\"name\": \"stardist\"",
                ErrorKind::UnsupportedArchitecture,
            ),
            (
                "\"version\": 1}",
                "\"version\": 2}",
                ErrorKind::UnsupportedOption,
            ),
            (
                "\"version\": \"3.1.1.1\"",
                "\"version\": \"4.2.0\"",
                ErrorKind::UnsupportedArchitecture,
            ),
            (
                "\"version\": \"3.1.1.1\"",
                "\"version\": \"1.0\"",
                ErrorKind::UnsupportedArchitecture,
            ),
            (
                "\"count\": 2",
                "\"count\": 3",
                ErrorKind::UnsupportedArchitecture,
            ),
            (
                "\"layout\": \"NCHW\"",
                "\"layout\": \"NHWC\"",
                ErrorKind::UnsupportedArchitecture,
            ),
            (
                "\"percentile_1_99\"",
                "\"none\"",
                ErrorKind::UnsupportedOption,
            ),
            (
                "\"size\": 224",
                "\"size\": 256",
                ErrorKind::UnsupportedOption,
            ),
            (
                "\"flow_y\"",
                "\"flow_x\"",
                ErrorKind::UnsupportedArchitecture,
            ),
            (
                "\"schema_version\": 1",
                "\"schema_version\": 2",
                ErrorKind::InvalidManifest,
            ),
        ];
        for (from, to, kind) in cases {
            let manifest = custom("mylab/ao").replacen(from, to, 1);
            assert_ne!(manifest, custom("mylab/ao"), "{from} not found");
            assert_eq!(registry_error(&manifest).kind, kind, "{from} -> {to}");
        }
    }

    #[test]
    fn artifact_file_names_cannot_name_folders_or_urls() {
        for bad in [
            "../model.onnx",
            "sub/model.onnx",
            "C:model.onnx",
            "https://x/m.onnx",
            "a\\\\b.onnx",
            "..",
        ] {
            let manifest = custom("mylab/ao").replace("nucleitorch_0.onnx", bad);
            assert_eq!(
                registry_error(&manifest).kind,
                ErrorKind::InvalidManifest,
                "{bad}"
            );
        }
    }

    #[test]
    fn compare_labels_counts_pixels_and_foreground_overlap() {
        let same = compare_labels(&[0, 1, 1, 2], &[0, 1, 1, 2]);
        assert!(same.exact && same.foreground_iou == 1.0);
        let shifted = compare_labels(&[0, 1, 1, 0], &[0, 0, 1, 1]);
        assert!(!shifted.exact);
        assert_eq!(shifted.mismatched_pixels, 2);
        assert!((shifted.foreground_iou - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(compare_labels(&[0, 0], &[0, 0]).foreground_iou, 1.0);
    }

    #[test]
    fn settings_json_separates_missing_from_null() {
        let kept = SegmentSettings::from_json(r#"{"model": "nuclei"}"#).unwrap();
        assert_eq!(kept.flow_threshold, None);
        let off =
            SegmentSettings::from_json(r#"{"model": "nuclei", "flow_threshold": null}"#).unwrap();
        assert_eq!(off.flow_threshold, Some(None));
        let set =
            SegmentSettings::from_json(r#"{"model": "nuclei", "flow_threshold": 0.2}"#).unwrap();
        assert_eq!(set.flow_threshold, Some(Some(0.2)));
        assert_eq!(
            SegmentSettings::from_json(r#"{"model": "nuclei", "channels": [1, 2]}"#)
                .unwrap_err()
                .kind,
            ErrorKind::InvalidParameter
        );
    }
}
