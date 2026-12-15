use cp_anywhere::segmentation::advanced_watershed::{
    refine_distance, refine_markers, Declump, DeclumpPass, Reference,
};
use cp_anywhere::segmentation::distance_watershed::distance_watershed_with_options;
use cp_anywhere::segmentation::watershed::{marker_watershed, MarkerWatershedOptions};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type DeclumpArgs<'py> = (usize, String, Option<(PyReadonlyArray1<'py, f64>, bool)>);

fn read_declump(args: &DeclumpArgs<'_>) -> PyResult<Declump> {
    serde_json::from_str(&args.1).map_err(|error| PyValueError::new_err(error.to_string()))
}

fn declump_pass<'a>(settings: &'a Declump, args: &'a DeclumpArgs<'_>) -> PyResult<DeclumpPass<'a>> {
    let mut reference = None;
    if let Some((pixels, float32)) = &args.2 {
        reference = Some(Reference {
            pixels: pixels.as_slice()?,
            float32: *float32,
        });
    }
    Ok(DeclumpPass {
        settings,
        connectivity: args.0,
        reference,
    })
}

#[pyfunction]
pub(super) fn refine_watershed_markers<'py>(
    py: Python<'py>,
    surface: PyReadonlyArray1<'py, f64>,
    labels: PyReadonlyArray1<'py, u32>,
    shape: [usize; 3],
    declump: DeclumpArgs<'py>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let surface = surface.as_slice()?;
    let labels = labels.as_slice()?;
    let settings = read_declump(&declump)?;
    let pass = declump_pass(&settings, &declump)?;
    let result = py
        .detach(|| refine_markers(surface, labels, &shape, pass))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, result))
}

#[pyfunction]
#[pyo3(signature = (surface, shape, footprint, downsample, float32, declump=None))]
pub(super) fn distance_watershed_volume<'py>(
    py: Python<'py>,
    surface: PyReadonlyArray1<'py, f64>,
    shape: [usize; 3],
    footprint: usize,
    downsample: usize,
    float32: bool,
    declump: Option<DeclumpArgs<'py>>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let surface = surface.as_slice()?;
    let settings = declump.as_ref().map(read_declump).transpose()?;
    let pass = settings
        .as_ref()
        .zip(declump.as_ref())
        .map(|(settings, args)| declump_pass(settings, args))
        .transpose()?;
    let labels = py
        .detach(|| match pass {
            Some(pass) => refine_distance(surface, &shape, footprint, downsample, float32, pass),
            None => {
                distance_watershed_with_options(surface, &shape, footprint, downsample, float32)
            }
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, labels))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)] // Keep the native inputs aligned with the WASM binding.
#[pyo3(signature = (surface, markers, shape, mask, connectivity, compactness, watershed_line))]
pub(super) fn marker_watershed_volume<'py>(
    py: Python<'py>,
    surface: PyReadonlyArray1<'py, f64>,
    markers: PyReadonlyArray1<'py, u32>,
    shape: [usize; 3],
    mask: Option<PyReadonlyArray1<'py, bool>>,
    connectivity: usize,
    compactness: f64,
    watershed_line: bool,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let surface = surface.as_slice()?;
    let markers = markers.as_slice()?;
    let mask = mask.as_ref().map(|array| array.as_slice()).transpose()?;
    let options = MarkerWatershedOptions {
        connectivity,
        compactness,
        watershed_line,
    };
    let labels = py
        .detach(|| marker_watershed(surface, markers, mask, &shape, options))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, labels))
}
