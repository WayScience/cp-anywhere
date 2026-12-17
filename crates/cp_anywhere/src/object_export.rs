//! Per-object image crops and exact masks, encoded as bytes for table columns.
//!
//! This is the object-level companion to the measurement tables. Each row holds
//! one object's bounding box, its crop of the chosen channels encoded as JPEG,
//! PNG, TIFF or CPA-APR, and its exact mask. One Rust core serves Rust, Python and
//! WebAssembly, so a given input gives the same bytes in all three.
//!
//! Encoding rules:
//!
//! * The crop is the object's bounding box, rows `row_min..=row_max` and
//!   columns `col_min..=col_max`. Pixels of other objects inside the box stay.
//! * JPEG takes 1 channel (grayscale) or 3 channels (RGB, in list order, no
//!   chroma subsampling). Each channel is scaled to 8 bits by its own minimum
//!   and maximum inside the crop. A flat crop becomes black. Non-finite values
//!   are ignored for the range and become black. It is for viewing: the raw
//!   values belong in the measurement columns.
//! * PNG keeps `uint8` or `uint16` values exactly, with 1 to 4 channels.
//! * TIFF keeps the source type exactly (`uint8`, `uint16`, `float32`,
//!   `float64`), with any channel count, deflate-compressed.
//! * CPA-APR stores one `uint16` channel without rescaling, exactly at zero
//!   tolerance or within the specified absolute error.
//! * `mask_rle` is the exact mask over the box: pixels bit-packed row by row,
//!   lowest bit first, then zlib-compressed.

use std::fmt::Write as _;

use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use miniz_oxide::deflate::compress_to_vec_zlib;

use crate::MAX_LABEL;

/// zlib level for masks and TIFF strips.
const ZLIB_LEVEL: u8 = 6;
/// A crop whose range is not above this becomes black.
const SCALING_EPS: f64 = 1e-30;
/// PNG has four sample models: gray, gray and alpha, RGB, RGBA.
const PNG_MAX_CHANNELS: usize = 4;

/// How one channel's samples are stored. Bytes are little-endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelKind {
    U8,
    U16,
    F32,
    F64,
}

impl PixelKind {
    /// Parse a NumPy-style name: `uint8`, `uint16`, `float32` or `float64`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "uint8" => Ok(Self::U8),
            "uint16" => Ok(Self::U16),
            "float32" => Ok(Self::F32),
            "float64" => Ok(Self::F64),
            other => Err(format!(
                "unsupported pixel type {other:?}; use uint8, uint16, float32 or float64"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn is_integer(self) -> bool {
        matches!(self, Self::U8 | Self::U16)
    }
}

/// One named image plane: `rows * cols` little-endian samples.
#[derive(Clone, Copy, Debug)]
pub struct Channel<'a> {
    pub name: &'a str,
    pub kind: PixelKind,
    pub bytes: &'a [u8],
}

/// The crop encoding, and so the name of the image column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Jpeg { quality: u8 },
    Png,
    Tiff,
    Apr { tolerance: u16 },
}

impl ImageFormat {
    /// The binary image column for the selected format.
    pub fn column(self) -> &'static str {
        match self {
            Self::Jpeg { .. } => "image_jpeg",
            Self::Png => "image_png",
            Self::Tiff => "image_tiff",
            Self::Apr { .. } => "image_apr",
        }
    }
}

/// One label plane and the object ids to export from it.
#[derive(Clone, Copy, Debug)]
pub struct Scope<'a> {
    pub name: &'a str,
    pub labels: &'a [u32],
    pub ids: &'a [u32],
}

/// One table row. The box is inclusive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectRow {
    pub scope: String,
    pub object_id: u32,
    pub row_min: u32,
    pub row_max: u32,
    pub col_min: u32,
    pub col_max: u32,
    pub area_pixels: u32,
    pub image: Vec<u8>,
    pub mask_rle: Vec<u8>,
}

/// The rows for one image, with the columns they share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectTable {
    pub image_id: String,
    /// Channel names joined with `+`, in the order the crops use them.
    pub channels: String,
    pub image_column: &'static str,
    pub rows: Vec<ObjectRow>,
}

#[derive(Clone, Copy)]
struct Bounds {
    row_min: u32,
    row_max: u32,
    col_min: u32,
    col_max: u32,
    area: u32,
}

/// Build one row per requested object, scope by scope, in the order given.
pub fn export_objects(
    image_id: &str,
    rows: usize,
    cols: usize,
    channels: &[Channel<'_>],
    scopes: &[Scope<'_>],
    format: ImageFormat,
) -> Result<ObjectTable, String> {
    if channels.is_empty() {
        return Err("at least one channel is required".to_owned());
    }
    let pixels = rows
        .checked_mul(cols)
        .ok_or_else(|| "image is too large".to_owned())?;
    if pixels == 0 {
        return Err("the image must not be empty".to_owned());
    }
    for channel in channels {
        let expected = pixels
            .checked_mul(channel.kind.size())
            .ok_or_else(|| "image is too large".to_owned())?;
        if channel.bytes.len() != expected {
            return Err(format!(
                "channel {:?} holds {} bytes, expected {expected} for {rows}x{cols} {}",
                channel.name,
                channel.bytes.len(),
                channel.kind.name()
            ));
        }
    }
    check_format(channels, format)?;
    let mut table = ObjectTable {
        image_id: image_id.to_owned(),
        channels: channels
            .iter()
            .map(|channel| channel.name)
            .collect::<Vec<_>>()
            .join("+"),
        image_column: format.column(),
        rows: Vec::new(),
    };
    for scope in scopes {
        if scope.labels.len() != pixels {
            return Err(format!(
                "scope {:?} holds {} labels, expected {pixels} for {rows}x{cols}",
                scope.name,
                scope.labels.len()
            ));
        }
        let bounds = find_bounds(scope, rows, cols)?;
        for (&id, bound) in scope.ids.iter().zip(&bounds) {
            table
                .rows
                .push(object_row(scope, id, *bound, rows, cols, channels, format)?);
        }
    }
    Ok(table)
}

fn check_format(channels: &[Channel<'_>], format: ImageFormat) -> Result<(), String> {
    match format {
        ImageFormat::Jpeg { quality } => {
            if !(1..=100).contains(&quality) {
                return Err(format!("jpeg quality must be 1 to 100, got {quality}"));
            }
            if channels.len() != 1 && channels.len() != 3 {
                return Err(format!(
                    "JPEG encoding needs 1 or 3 channels, got {}",
                    channels.len()
                ));
            }
        }
        ImageFormat::Png => {
            if let Some(channel) = channels.iter().find(|c| !c.kind.is_integer()) {
                return Err(format!(
                    "PNG crops must have an integer type (uint8/uint16); got {} -- use \
                     image_format='tiff' for float crops",
                    channel.kind.name()
                ));
            }
            if channels.len() > PNG_MAX_CHANNELS {
                return Err(format!(
                    "PNG supports at most 4 channels (grayscale/gray+alpha/RGB/RGBA), got {} \
                     -- use image_format='tiff'",
                    channels.len()
                ));
            }
            if channels.iter().any(|c| c.kind != channels[0].kind) {
                return Err("PNG channels must all use one pixel type".to_owned());
            }
        }
        ImageFormat::Tiff => {
            if channels.iter().any(|c| c.kind != channels[0].kind) {
                return Err("TIFF channels must all use one pixel type".to_owned());
            }
        }
        ImageFormat::Apr { .. } => {
            if channels.len() != 1 {
                return Err("CPA-APR crops require exactly one channel".to_owned());
            }
            if channels[0].kind != PixelKind::U16 {
                return Err(format!(
                    "CPA-APR crops require uint16 pixels, got {}",
                    channels[0].kind.name()
                ));
            }
        }
    }
    Ok(())
}

/// Boxes for the requested ids, in request order, from one pass over the plane.
fn find_bounds(scope: &Scope<'_>, rows: usize, cols: usize) -> Result<Vec<Bounds>, String> {
    let top = scope.labels.iter().copied().max().unwrap_or(0);
    if top > MAX_LABEL {
        return Err(format!(
            "scope {:?} has label {top}, above the limit of {MAX_LABEL}",
            scope.name
        ));
    }
    let mut slot_of = vec![usize::MAX; top as usize + 1];
    for (slot, &id) in scope.ids.iter().enumerate() {
        if id == 0 {
            return Err(format!(
                "object id 0 is the background in scope {:?}",
                scope.name
            ));
        }
        if (id as usize) < slot_of.len() {
            slot_of[id as usize] = slot;
        }
    }
    let mut found: Vec<Option<Bounds>> = vec![None; scope.ids.len()];
    for row in 0..rows {
        for col in 0..cols {
            let label = scope.labels[row * cols + col] as usize;
            if label == 0 {
                continue;
            }
            let slot = slot_of[label];
            if slot == usize::MAX {
                continue;
            }
            let (row, col) = (row as u32, col as u32);
            match &mut found[slot] {
                Some(b) => {
                    b.row_max = row;
                    b.col_min = b.col_min.min(col);
                    b.col_max = b.col_max.max(col);
                    b.area += 1;
                }
                none => {
                    *none = Some(Bounds {
                        row_min: row,
                        row_max: row,
                        col_min: col,
                        col_max: col,
                        area: 1,
                    });
                }
            }
        }
    }
    let missing: Vec<u32> = scope
        .ids
        .iter()
        .zip(&found)
        .filter(|(_, bounds)| bounds.is_none())
        .map(|(&id, _)| id)
        .collect();
    if !missing.is_empty() {
        let mut list = String::new();
        for (n, id) in missing.iter().enumerate() {
            if n > 0 {
                list.push_str(", ");
            }
            let _ = write!(list, "{id}");
        }
        return Err(format!(
            "object id(s) [{list}] are not present in the labels of scope {:?}",
            scope.name
        ));
    }
    Ok(found.into_iter().flatten().collect())
}

fn object_row(
    scope: &Scope<'_>,
    id: u32,
    bounds: Bounds,
    rows: usize,
    cols: usize,
    channels: &[Channel<'_>],
    format: ImageFormat,
) -> Result<ObjectRow, String> {
    let _ = rows;
    let (r0, r1) = (bounds.row_min as usize, bounds.row_max as usize);
    let (c0, c1) = (bounds.col_min as usize, bounds.col_max as usize);
    let (height, width) = (r1 - r0 + 1, c1 - c0 + 1);
    let mut mask = Vec::with_capacity(height * width);
    for row in r0..=r1 {
        for col in c0..=c1 {
            mask.push(scope.labels[row * cols + col] == id);
        }
    }
    let crops: Vec<Crop> = channels
        .iter()
        .map(|channel| Crop::cut(channel, cols, (r0, r1), (c0, c1)))
        .collect();
    let image = match format {
        ImageFormat::Jpeg { quality } => encode_jpeg(&crops, width, height, quality)?,
        ImageFormat::Png => encode_png(&crops, width, height)?,
        ImageFormat::Tiff => encode_tiff(&crops, width, height)?,
        ImageFormat::Apr { tolerance } => {
            let height = u32::try_from(height).map_err(|_| "CPA-APR crop is too tall")?;
            let width = u32::try_from(width).map_err(|_| "CPA-APR crop is too wide")?;
            let samples: Vec<u16> = crops[0]
                .bytes
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            crate::apr::encode(&[height, width], &samples, tolerance)?
        }
    };
    Ok(ObjectRow {
        scope: scope.name.to_owned(),
        object_id: id,
        row_min: bounds.row_min,
        row_max: bounds.row_max,
        col_min: bounds.col_min,
        col_max: bounds.col_max,
        area_pixels: bounds.area,
        image,
        mask_rle: encode_mask_rle(&mask),
    })
}

/// One channel's samples inside the box, row-major, still little-endian bytes.
struct Crop {
    kind: PixelKind,
    bytes: Vec<u8>,
}

impl Crop {
    fn cut(channel: &Channel<'_>, cols: usize, rows: (usize, usize), span: (usize, usize)) -> Self {
        let size = channel.kind.size();
        let width = span.1 - span.0 + 1;
        let mut bytes = Vec::with_capacity((rows.1 - rows.0 + 1) * width * size);
        for row in rows.0..=rows.1 {
            let start = (row * cols + span.0) * size;
            bytes.extend_from_slice(&channel.bytes[start..start + width * size]);
        }
        Self {
            kind: channel.kind,
            bytes,
        }
    }

    fn value(&self, index: usize) -> f64 {
        let size = self.kind.size();
        let b = &self.bytes[index * size..(index + 1) * size];
        match self.kind {
            PixelKind::U8 => f64::from(b[0]),
            PixelKind::U16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
            PixelKind::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            PixelKind::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        }
    }

    fn len(&self) -> usize {
        self.bytes.len() / self.kind.size()
    }
}

/// Scale one crop to 8 bits by its own range: `rint((v - lo) / (hi - lo) * 255)`.
pub fn scale_to_u8(values: &[f64]) -> Vec<u8> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values.iter().filter(|v| v.is_finite()) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if hi - lo <= SCALING_EPS {
        return vec![0; values.len()];
    }
    values
        .iter()
        .map(|&v| {
            if v.is_finite() {
                ((v - lo) / (hi - lo) * 255.0)
                    .round_ties_even()
                    .clamp(0.0, 255.0) as u8
            } else {
                0
            }
        })
        .collect()
}

fn encode_jpeg(
    crops: &[Crop],
    width: usize,
    height: usize,
    quality: u8,
) -> Result<Vec<u8>, String> {
    let too_big =
        |what: &str| format!("{what} of {width}x{height} is too large for JPEG (65535 max)");
    let (w, h) = (
        u16::try_from(width).map_err(|_| too_big("crop"))?,
        u16::try_from(height).map_err(|_| too_big("crop"))?,
    );
    let planes: Vec<Vec<u8>> = crops
        .iter()
        .map(|crop| {
            let values: Vec<f64> = (0..crop.len()).map(|i| crop.value(i)).collect();
            scale_to_u8(&values)
        })
        .collect();
    let (data, color) = if planes.len() == 1 {
        (planes[0].clone(), ColorType::Luma)
    } else {
        let mut data = Vec::with_capacity(planes[0].len() * 3);
        for i in 0..planes[0].len() {
            data.extend(planes.iter().map(|plane| plane[i]));
        }
        (data, ColorType::Rgb)
    };
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, quality);
    encoder.set_sampling_factor(SamplingFactor::R_4_4_4);
    encoder
        .encode(&data, w, h, color)
        .map_err(|error| format!("JPEG encoding failed: {error}"))?;
    Ok(out)
}

fn encode_png(crops: &[Crop], width: usize, height: usize) -> Result<Vec<u8>, String> {
    let kind = crops[0].kind;
    let (color, depth) = (
        match crops.len() {
            1 => png::ColorType::Grayscale,
            2 => png::ColorType::GrayscaleAlpha,
            3 => png::ColorType::Rgb,
            _ => png::ColorType::Rgba,
        },
        if kind == PixelKind::U8 {
            png::BitDepth::Eight
        } else {
            png::BitDepth::Sixteen
        },
    );
    let size = kind.size();
    let mut data = Vec::with_capacity(width * height * crops.len() * size);
    for pixel in 0..width * height {
        for crop in crops {
            let b = &crop.bytes[pixel * size..(pixel + 1) * size];
            if kind == PixelKind::U8 {
                data.push(b[0]);
            } else {
                // PNG stores 16-bit samples big-endian.
                data.extend_from_slice(&[b[1], b[0]]);
            }
        }
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width as u32, height as u32);
    encoder.set_color(color);
    encoder.set_depth(depth);
    encoder.set_compression(png::Compression::Balanced);
    let mut writer = encoder
        .write_header()
        .map_err(|error| format!("PNG encoding failed: {error}"))?;
    writer
        .write_image_data(&data)
        .map_err(|error| format!("PNG encoding failed: {error}"))?;
    writer
        .finish()
        .map_err(|error| format!("PNG encoding failed: {error}"))?;
    Ok(out)
}

// TIFF tag numbers, field types and values used below.
const TAG_WIDTH: u16 = 256;
const TAG_HEIGHT: u16 = 257;
const TAG_BITS: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SAMPLES: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTES: u16 = 279;
const TAG_PLANAR: u16 = 284;
const TAG_EXTRA_SAMPLES: u16 = 338;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const DEFLATE: u16 = 8;
const MIN_IS_BLACK: u16 = 1;
const RGB: u16 = 2;

struct Entry {
    tag: u16,
    kind: u16,
    count: u32,
    value: Vec<u8>,
}

fn short(tag: u16, v: u16) -> Entry {
    shorts(tag, &[v])
}

fn shorts(tag: u16, v: &[u16]) -> Entry {
    Entry {
        tag,
        kind: TYPE_SHORT,
        count: v.len() as u32,
        value: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

fn long(tag: u16, v: u32) -> Entry {
    Entry {
        tag,
        kind: TYPE_LONG,
        count: 1,
        value: v.to_le_bytes().to_vec(),
    }
}

/// A little-endian TIFF with one deflate strip, samples interleaved.
fn encode_tiff(crops: &[Crop], width: usize, height: usize) -> Result<Vec<u8>, String> {
    let kind = crops[0].kind;
    let samples = crops.len();
    let size = kind.size();
    let mut raw = Vec::with_capacity(width * height * samples * size);
    for pixel in 0..width * height {
        for crop in crops {
            raw.extend_from_slice(&crop.bytes[pixel * size..(pixel + 1) * size]);
        }
    }
    let strip = compress_to_vec_zlib(&raw, ZLIB_LEVEL);
    let (bits, format) = match kind {
        PixelKind::U8 => (8_u16, 1_u16),
        PixelKind::U16 => (16, 1),
        PixelKind::F32 => (32, 3),
        PixelKind::F64 => (64, 3),
    };
    let rgb = samples == 3 && kind.is_integer();
    let mut entries = vec![
        long(TAG_WIDTH, width as u32),
        long(TAG_HEIGHT, height as u32),
        shorts(TAG_BITS, &vec![bits; samples]),
        short(TAG_COMPRESSION, DEFLATE),
        short(TAG_PHOTOMETRIC, if rgb { RGB } else { MIN_IS_BLACK }),
        long(TAG_STRIP_OFFSETS, 0),
        short(TAG_SAMPLES, samples as u16),
        long(TAG_ROWS_PER_STRIP, height as u32),
        long(TAG_STRIP_BYTES, strip.len() as u32),
        short(TAG_PLANAR, 1),
    ];
    if samples > 1 && !rgb {
        entries.push(shorts(TAG_EXTRA_SAMPLES, &vec![0; samples - 1]));
    }
    entries.push(shorts(TAG_SAMPLE_FORMAT, &vec![format; samples]));
    // Layout: header (8), strip, then the IFD and any values wider than 4 bytes.
    let strip_offset = 8_usize;
    let mut ifd_offset = strip_offset + strip.len();
    if ifd_offset % 2 == 1 {
        ifd_offset += 1;
    }
    let ifd_len = 2 + entries.len() * 12 + 4;
    let mut extra_offset = ifd_offset + ifd_len;
    let mut ifd = Vec::with_capacity(ifd_len);
    let mut extra = Vec::new();
    ifd.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for entry in &mut entries {
        if entry.tag == TAG_STRIP_OFFSETS {
            entry.value = (strip_offset as u32).to_le_bytes().to_vec();
        }
        ifd.extend_from_slice(&entry.tag.to_le_bytes());
        ifd.extend_from_slice(&entry.kind.to_le_bytes());
        ifd.extend_from_slice(&entry.count.to_le_bytes());
        if entry.value.len() <= 4 {
            let mut inline = entry.value.clone();
            inline.resize(4, 0);
            ifd.extend_from_slice(&inline);
        } else {
            ifd.extend_from_slice(&(extra_offset as u32).to_le_bytes());
            extra.extend_from_slice(&entry.value);
            extra_offset += entry.value.len();
        }
    }
    ifd.extend_from_slice(&0_u32.to_le_bytes());
    if extra_offset > u32::MAX as usize {
        return Err("crop is too large for a classic TIFF".to_owned());
    }
    let mut out = Vec::with_capacity(extra_offset);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42_u16.to_le_bytes());
    out.extend_from_slice(&(ifd_offset as u32).to_le_bytes());
    out.extend_from_slice(&strip);
    out.resize(ifd_offset, 0);
    out.extend_from_slice(&ifd);
    out.extend_from_slice(&extra);
    Ok(out)
}

/// What a binding passes in as JSON. Channels and scopes take their samples in
/// order from the two flat buffers: `pixels` holds each channel's little-endian
/// bytes back to back, and `labels` holds each scope's plane back to back.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    image_id: String,
    rows: usize,
    cols: usize,
    format: String,
    #[serde(default = "default_quality")]
    jpeg_quality: u8,
    #[serde(default)]
    apr_tolerance: u16,
    channels: Vec<RequestChannel>,
    scopes: Vec<RequestScope>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestChannel {
    name: String,
    dtype: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestScope {
    name: String,
    ids: Vec<u32>,
}

fn default_quality() -> u8 {
    85
}

/// Run an export from a JSON request and two flat buffers. Python and
/// WebAssembly both call this, so they cannot drift apart.
pub fn export_json(
    request_json: &str,
    pixels: &[u8],
    labels: &[u32],
) -> Result<ObjectTable, String> {
    let request: Request =
        serde_json::from_str(request_json).map_err(|error| format!("invalid request: {error}"))?;
    if request.apr_tolerance != 0 && request.format != "apr" {
        return Err("apr_tolerance can only be used with image_format='apr'".to_owned());
    }
    let format = match request.format.as_str() {
        "jpeg" => ImageFormat::Jpeg {
            quality: request.jpeg_quality,
        },
        "png" => ImageFormat::Png,
        "tiff" => ImageFormat::Tiff,
        "apr" => ImageFormat::Apr {
            tolerance: request.apr_tolerance,
        },
        other => {
            return Err(format!(
                "image_format must be one of ('jpeg', 'tiff', 'png', 'apr'), got {other:?}"
            ))
        }
    };
    let plane = request
        .rows
        .checked_mul(request.cols)
        .ok_or_else(|| "image is too large".to_owned())?;
    let mut channels = Vec::with_capacity(request.channels.len());
    let mut at = 0_usize;
    for channel in &request.channels {
        let kind = PixelKind::parse(&channel.dtype)?;
        let end = plane
            .checked_mul(kind.size())
            .and_then(|len| at.checked_add(len))
            .filter(|&end| end <= pixels.len())
            .ok_or_else(|| {
                format!(
                    "the pixel buffer is too short for channel {:?}",
                    channel.name
                )
            })?;
        channels.push(Channel {
            name: &channel.name,
            kind,
            bytes: &pixels[at..end],
        });
        at = end;
    }
    if at != pixels.len() {
        return Err(format!(
            "the pixel buffer holds {} bytes, expected {at}",
            pixels.len()
        ));
    }
    if labels.len() != plane * request.scopes.len() {
        return Err(format!(
            "the label buffer holds {} values, expected {} for {} scope(s)",
            labels.len(),
            plane * request.scopes.len(),
            request.scopes.len()
        ));
    }
    let scopes: Vec<Scope<'_>> = request
        .scopes
        .iter()
        .enumerate()
        .map(|(n, scope)| Scope {
            name: &scope.name,
            labels: &labels[n * plane..(n + 1) * plane],
            ids: &scope.ids,
        })
        .collect();
    export_objects(
        &request.image_id,
        request.rows,
        request.cols,
        &channels,
        &scopes,
        format,
    )
}

impl ObjectTable {
    /// Everything but the blobs, as JSON: `image_id`, `channels`,
    /// `image_column` and one object per row with its scope, id, box and area.
    /// The blobs stay as bytes in `rows[i].image` and `rows[i].mask_rle`.
    pub fn summary_json(&self) -> String {
        let rows: Vec<serde_json::Value> = self
            .rows
            .iter()
            .map(|row| {
                serde_json::json!({
                    "scope": row.scope,
                    "object_id": row.object_id,
                    "row_min": row.row_min,
                    "row_max": row.row_max,
                    "col_min": row.col_min,
                    "col_max": row.col_max,
                    "area_pixels": row.area_pixels,
                })
            })
            .collect();
        serde_json::json!({
            "image_id": self.image_id,
            "channels": self.channels,
            "image_column": self.image_column,
            "rows": rows,
        })
        .to_string()
    }
}

/// Pack a mask row by row, lowest bit first, and zlib-compress it.
pub fn encode_mask_rle(mask: &[bool]) -> Vec<u8> {
    let mut packed = vec![0_u8; mask.len().div_ceil(8)];
    for (index, _) in mask.iter().enumerate().filter(|(_, &on)| on) {
        packed[index >> 3] |= 1 << (index & 7);
    }
    compress_to_vec_zlib(&packed, ZLIB_LEVEL)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u8_channel<'a>(name: &'a str, bytes: &'a [u8]) -> Channel<'a> {
        Channel {
            name,
            kind: PixelKind::U8,
            bytes,
        }
    }

    #[test]
    fn scaling_uses_the_crop_range_and_rounds_half_to_even() {
        assert_eq!(scale_to_u8(&[0.0, 0.5, 1.0]), vec![0, 128, 255]);
        // 0.5 * 255 = 127.5 rounds to the even 128; 1.5 * 255 / 3 = 127.5 as well.
        assert_eq!(scale_to_u8(&[10.0, 11.5, 13.0]), vec![0, 128, 255]);
        assert_eq!(scale_to_u8(&[3.0, 3.0]), vec![0, 0]);
        assert_eq!(scale_to_u8(&[f64::NAN, 1.0, 3.0]), vec![0, 0, 255]);
        assert_eq!(scale_to_u8(&[f64::NAN]), vec![0]);
    }

    #[test]
    fn mask_bits_are_packed_lowest_first() {
        let mask = [true, false, false, false, false, false, false, false, true];
        let packed = miniz_oxide::inflate::decompress_to_vec_zlib(&encode_mask_rle(&mask)).unwrap();
        assert_eq!(packed, vec![0b0000_0001, 0b0000_0001]);
    }

    #[test]
    fn rows_carry_the_box_area_and_exact_mask() {
        // Two objects; object 2 is an L so its box holds a pixel of object 1.
        #[rustfmt::skip]
        let labels = [
            1, 1, 0, 0,
            1, 2, 0, 0,
            0, 2, 2, 0,
        ];
        let image: Vec<u8> = (0..12).collect();
        let table = export_objects(
            "img",
            3,
            4,
            &[u8_channel("DNA", &image)],
            &[Scope {
                name: "Nuclei",
                labels: &labels,
                ids: &[2, 1],
            }],
            ImageFormat::Png,
        )
        .unwrap();
        assert_eq!(table.channels, "DNA");
        assert_eq!(table.image_column, "image_png");
        let two = &table.rows[0];
        assert_eq!(two.object_id, 2);
        assert_eq!(
            (
                two.row_min,
                two.row_max,
                two.col_min,
                two.col_max,
                two.area_pixels
            ),
            (1, 2, 1, 2, 3)
        );
        let packed = miniz_oxide::inflate::decompress_to_vec_zlib(&two.mask_rle).unwrap();
        // Box rows 1..=2, cols 1..=2: [2 0 / 2 2] -> bits 1,0,1,1 read lowest first.
        assert_eq!(packed, vec![0b0000_1101]);
        let one = &table.rows[1];
        assert_eq!(
            (one.row_min, one.row_max, one.col_min, one.col_max),
            (0, 1, 0, 1)
        );
        assert_eq!(one.area_pixels, 3);
    }

    #[test]
    fn a_missing_id_is_named() {
        let labels = [1_u32; 4];
        let image = [0_u8; 4];
        let error = export_objects(
            "img",
            2,
            2,
            &[u8_channel("DNA", &image)],
            &[Scope {
                name: "Nuclei",
                labels: &labels,
                ids: &[1, 7, 9],
            }],
            ImageFormat::Tiff,
        )
        .unwrap_err();
        assert!(error.contains("[7, 9]"), "{error}");
    }

    #[test]
    fn bad_requests_are_refused_with_the_reason() {
        let labels = [1_u32; 4];
        let image = [0_u8; 4];
        let two = [u8_channel("A", &image), u8_channel("B", &image)];
        let scope = [Scope {
            name: "N",
            labels: &labels,
            ids: &[1],
        }];
        let run =
            |channels: &[Channel<'_>], format| export_objects("i", 2, 2, channels, &scope, format);
        assert!(run(&two, ImageFormat::Jpeg { quality: 85 })
            .unwrap_err()
            .contains("1 or 3 channels"));
        assert!(run(&two[..1], ImageFormat::Jpeg { quality: 0 })
            .unwrap_err()
            .contains("1 to 100"));
        let float = [0_u8; 16];
        let floats = [Channel {
            name: "F",
            kind: PixelKind::F32,
            bytes: &float,
        }];
        assert!(run(&floats, ImageFormat::Png).unwrap_err().contains("tiff"));
        assert!(run(&[], ImageFormat::Tiff).is_err());
        let short = [Channel {
            name: "S",
            kind: PixelKind::U8,
            bytes: &image[..3],
        }];
        assert!(run(&short, ImageFormat::Tiff)
            .unwrap_err()
            .contains("expected 4"));
    }

    #[test]
    fn png_keeps_every_sample() {
        let labels = [1_u32; 6];
        let a: Vec<u8> = [0_u16, 1, 258, 65535, 7, 40000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let table = export_objects(
            "i",
            2,
            3,
            &[Channel {
                name: "A",
                kind: PixelKind::U16,
                bytes: &a,
            }],
            &[Scope {
                name: "N",
                labels: &labels,
                ids: &[1],
            }],
            ImageFormat::Png,
        )
        .unwrap();
        let decoder = png::Decoder::new(std::io::Cursor::new(&table.rows[0].image));
        let mut reader = decoder.read_info().unwrap();
        let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buffer).unwrap();
        assert_eq!((info.width, info.height), (3, 2));
        assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
        let back: Vec<u16> = buffer
            .chunks(2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(back, vec![0, 1, 258, 65535, 7, 40000]);
    }

    #[test]
    fn jpeg_decodes_to_the_scaled_crop_within_quantisation() {
        let labels = [1_u32; 64];
        let image: Vec<u8> = (0..64).map(|i| (i * 4) as u8).collect();
        let table = export_objects(
            "i",
            8,
            8,
            &[u8_channel("A", &image)],
            &[Scope {
                name: "N",
                labels: &labels,
                ids: &[1],
            }],
            ImageFormat::Jpeg { quality: 95 },
        )
        .unwrap();
        let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(&table.rows[0].image));
        let pixels = decoder.decode().unwrap();
        let info = decoder.info().unwrap();
        assert_eq!((info.width, info.height), (8, 8));
        let expected = scale_to_u8(&image.iter().map(|&v| f64::from(v)).collect::<Vec<_>>());
        for (got, want) in pixels.iter().zip(&expected) {
            assert!(got.abs_diff(*want) <= 6, "{got} vs {want}");
        }
    }

    #[test]
    fn rgb_jpeg_keeps_channel_order() {
        let labels = [1_u32; 64];
        let red: Vec<u8> = (0..64).map(|i| if i % 8 < 4 { 255 } else { 0 }).collect();
        let zero = vec![0_u8; 64];
        let table = export_objects(
            "i",
            8,
            8,
            &[
                u8_channel("R", &red),
                u8_channel("G", &zero),
                u8_channel("B", &zero),
            ],
            &[Scope {
                name: "N",
                labels: &labels,
                ids: &[1],
            }],
            ImageFormat::Jpeg { quality: 100 },
        )
        .unwrap();
        assert_eq!(table.channels, "R+G+B");
        let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(&table.rows[0].image));
        let pixels = decoder.decode().unwrap();
        assert!(
            pixels[0] > 200 && pixels[1] < 40 && pixels[2] < 40,
            "{pixels:?}"
        );
    }

    #[test]
    fn tiff_is_a_well_formed_little_endian_file_with_the_source_type() {
        let labels = [1_u32; 6];
        let values = [1.5_f32, -2.0, 0.0, 3.25, 1e-3, 7.0];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let table = export_objects(
            "i",
            2,
            3,
            &[
                Channel {
                    name: "A",
                    kind: PixelKind::F32,
                    bytes: &bytes,
                },
                Channel {
                    name: "B",
                    kind: PixelKind::F32,
                    bytes: &bytes,
                },
            ],
            &[Scope {
                name: "N",
                labels: &labels,
                ids: &[1],
            }],
            ImageFormat::Tiff,
        )
        .unwrap();
        let tiff = &table.rows[0].image;
        assert_eq!(&tiff[..4], b"II\x2a\x00");
        let ifd = u32::from_le_bytes(tiff[4..8].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(tiff[ifd..ifd + 2].try_into().unwrap()) as usize;
        let mut tags = std::collections::BTreeMap::new();
        for n in 0..count {
            let at = ifd + 2 + n * 12;
            let tag = u16::from_le_bytes(tiff[at..at + 2].try_into().unwrap());
            let value = u32::from_le_bytes(tiff[at + 8..at + 12].try_into().unwrap());
            tags.insert(tag, value);
        }
        assert_eq!(tags[&TAG_WIDTH], 3);
        assert_eq!(tags[&TAG_HEIGHT], 2);
        assert_eq!(tags[&TAG_SAMPLES], 2);
        assert_eq!(tags[&TAG_COMPRESSION], u32::from(DEFLATE));
        let (offset, len) = (
            tags[&TAG_STRIP_OFFSETS] as usize,
            tags[&TAG_STRIP_BYTES] as usize,
        );
        let raw =
            miniz_oxide::inflate::decompress_to_vec_zlib(&tiff[offset..offset + len]).unwrap();
        let got: Vec<f32> = raw
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let want: Vec<f32> = values.iter().flat_map(|&v| [v, v]).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn a_json_request_matches_the_typed_call() {
        let labels = [1_u32, 1, 0, 2];
        let image = [9_u8, 8, 7, 6];
        let typed = export_objects(
            "i",
            2,
            2,
            &[u8_channel("A", &image)],
            &[Scope {
                name: "N",
                labels: &labels,
                ids: &[2, 1],
            }],
            ImageFormat::Tiff,
        )
        .unwrap();
        let request = r#"{"image_id":"i","rows":2,"cols":2,"format":"tiff",
            "channels":[{"name":"A","dtype":"uint8"}],
            "scopes":[{"name":"N","ids":[2,1]}]}"#;
        let from_json = export_json(request, &image, &labels).unwrap();
        assert_eq!(typed, from_json);
        let summary: serde_json::Value = serde_json::from_str(&from_json.summary_json()).unwrap();
        assert_eq!(summary["image_column"], "image_tiff");
        assert_eq!(summary["rows"][0]["object_id"], 2);
        assert_eq!(summary["rows"][1]["area_pixels"], 2);
        for (bad, why) in [
            (request.replace("tiff", "gif"), "image_format"),
            (request.replace("uint8", "int8"), "unsupported pixel type"),
            (request.replace("\"rows\":2", "\"rows\":3"), "too short"),
            (
                request.replace("\"i\"", "\"i\",\"extra\":1"),
                "invalid request",
            ),
        ] {
            let error = export_json(&bad, &image, &labels).unwrap_err();
            assert!(error.contains(why), "{error}");
        }
        assert!(export_json(request, &image, &labels[..3])
            .unwrap_err()
            .contains("label buffer"));
    }

    #[test]
    fn apr_crops_keep_the_exact_mask_and_use_the_standalone_codec() {
        let samples = [0_u16, 0, 4, 0, 0, 1001, 1002, 0, 0, 1000, 1001, 9000];
        let pixels: Vec<u8> = samples.into_iter().flat_map(u16::to_le_bytes).collect();
        let labels = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 2];
        let table = export_objects(
            "field",
            3,
            4,
            &[Channel {
                name: "DNA",
                kind: PixelKind::U16,
                bytes: &pixels,
            }],
            &[Scope {
                name: "Nuclei",
                labels: &labels,
                ids: &[1, 2],
            }],
            ImageFormat::Apr { tolerance: 1 },
        )
        .unwrap();
        assert_eq!(table.image_column, "image_apr");
        assert_eq!(table.rows.len(), 2);
        assert_eq!(
            table.rows[0].image,
            crate::apr::encode(&[2, 2], &[1001, 1002, 1000, 1001], 1).unwrap()
        );
        assert_eq!(
            table.rows[0].mask_rle,
            encode_mask_rle(&[true, true, true, false])
        );
        assert_eq!(
            table.rows[1].image,
            crate::apr::encode(&[1, 1], &[9000], 1).unwrap()
        );
    }

    #[test]
    fn the_same_input_gives_the_same_bytes() {
        let labels = [1_u32; 16];
        let image: Vec<u8> = (0..16).map(|i| (i * 13) as u8).collect();
        let run = |format| {
            export_objects(
                "i",
                4,
                4,
                &[u8_channel("A", &image)],
                &[Scope {
                    name: "N",
                    labels: &labels,
                    ids: &[1],
                }],
                format,
            )
            .unwrap()
        };
        for format in [
            ImageFormat::Jpeg { quality: 85 },
            ImageFormat::Png,
            ImageFormat::Tiff,
        ] {
            assert_eq!(run(format), run(format));
        }
    }
}
