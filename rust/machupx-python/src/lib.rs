//! Checked NumPy/PyO3 boundary. Numerical work lives in the dependency-free core.

#![forbid(unsafe_code)]

use machupx_core::{assemble_jacobian, assemble_trailing, Jacobian, Trailing};
use numpy::{
    ndarray::Array3, IntoPyArray, PyArray3, PyReadonlyArrayDyn, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};

const API_VERSION: u32 = 1;

fn arrays<'py>(
    input: &Bound<'py, PyTuple>,
    names: &[&str],
    shapes: &[Vec<usize>],
) -> PyResult<Vec<PyReadonlyArrayDyn<'py, f64>>> {
    if input.len() != names.len() + 2 {
        return Err(PyValueError::new_err("incorrect number of input fields"));
    }
    names
        .iter()
        .zip(shapes)
        .enumerate()
        .map(|(i, (name, shape))| {
            let array: PyReadonlyArrayDyn<'py, f64> = input.get_item(i + 2)?.extract()?;
            if array.shape() != shape.as_slice() {
                return Err(PyValueError::new_err(format!(
                    "{name} must have shape {shape:?}"
                )));
            }
            array
                .as_slice()
                .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))?;
            // as_slice also accepts Fortran-contiguous arrays; the core requires C order.
            if !array.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be C-contiguous"
                )));
            }
            Ok(array)
        })
        .collect()
}

fn size(input: &Bound<'_, PyTuple>) -> PyResult<usize> {
    if input.len() < 2 {
        return Err(PyValueError::new_err("missing size and kernel option"));
    }
    let n: usize = input.get_item(0)?.extract()?;
    n.checked_mul(n)
        .and_then(|n2| n2.checked_mul(3))
        .ok_or_else(|| PyValueError::new_err("size overflow"))?;
    Ok(n)
}

#[pyfunction]
fn jacobian(
    py: Python<'_>,
    input: &Bound<'_, PyTuple>,
    mut output: PyReadwriteArray2<'_, f64>,
) -> PyResult<()> {
    let n = size(input)?;
    let total: bool = input.get_item(1)?.extract()?;
    let names = [
        "influence",
        "local_velocity",
        "w",
        "dl",
        "u_a",
        "u_n",
        "gamma",
        "w_mag",
        "ds",
        "cl",
        "cla",
        "cl_re",
        "cl_m",
        "chord",
        "nu",
        "sos",
        "speed",
        "speed_sq",
        "freestream_speed",
        "v_a",
        "v_n",
    ];
    let mut shapes = vec![vec![n, n, 3]];
    shapes.extend((0..5).map(|_| vec![n, 3]));
    shapes.extend((0..15).map(|_| vec![n]));
    let guards = arrays(input, &names, &shapes)?;
    let slices: Vec<&[f64]> = guards.iter().map(|a| a.as_slice().unwrap()).collect();
    if output.shape() != [n, n] || !output.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "output must have shape (N, N) and be C-contiguous",
        ));
    }
    let output = output
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("output must be writable and C-contiguous"))?;
    let p = Jacobian {
        n,
        use_total_velocity: total,
        influence: slices[0],
        local_velocity: slices[1],
        w: slices[2],
        dl: slices[3],
        u_a: slices[4],
        u_n: slices[5],
        gamma: slices[6],
        w_mag: slices[7],
        ds: slices[8],
        cl: slices[9],
        cla: slices[10],
        cl_re: slices[11],
        cl_m: slices[12],
        chord: slices[13],
        nu: slices[14],
        sos: slices[15],
        speed: slices[16],
        speed_sq: slices[17],
        freestream_speed: slices[18],
        v_a: slices[19],
        v_n: slices[20],
    };
    // Guards keep NumPy owners alive. No Python API is used while detached.
    py.detach(|| assemble_jacobian(&p, output))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn trailing<'py>(
    py: Python<'py>,
    input: &Bound<'py, PyTuple>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, u32)> {
    let n = size(input)?;
    let warning_threshold: f64 = input.get_item(1)?.extract()?;
    let names = ["r0", "r1", "mag0", "mag1", "u0", "u1", "constant"];
    let shapes = [
        vec![n, n, 3],
        vec![n, n, 3],
        vec![n, n],
        vec![n, n],
        vec![n, 3],
        vec![n, 3],
        vec![n, n, 3],
    ];
    let guards = arrays(input, &names, &shapes)?;
    let slices: Vec<&[f64]> = guards.iter().map(|a| a.as_slice().unwrap()).collect();
    let p = Trailing {
        n,
        warning_threshold,
        r0: slices[0],
        r1: slices[1],
        mag0: slices[2],
        mag1: slices[3],
        u0: slices[4],
        u1: slices[5],
        constant: slices[6],
    };
    let mut values = vec![0.0; n * n * 3];
    let warnings = py
        .detach(|| assemble_trailing(&p, &mut values))
        .map_err(PyValueError::new_err)?;
    let array = Array3::from_shape_vec((n, n, 3), values)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((array.into_pyarray(py), warnings))
}

#[pymodule]
fn machupx_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("API_VERSION", API_VERSION)?;
    module.add_function(wrap_pyfunction!(jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(trailing, module)?)?;
    Ok(())
}
