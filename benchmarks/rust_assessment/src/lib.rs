//! Two fused float64 kernels, preserving the current MachUpX NumPy semantics.
//! No Python, NumPy, BLAS, or third-party crate is needed by this Rust core.

#![forbid(unsafe_op_in_unsafe_fn)]

use std::f64::consts::PI;
use std::slice;

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn cross(a: &[f64], b: &[f64]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// All arrays have exactly the indicated row-major float64 shape.
pub struct Jacobian<'a> {
    pub n: usize,
    pub use_total_velocity: bool,
    pub influence: &'a [f64], // N,N,3; projection is already applied by caller.
    pub local_velocity: &'a [f64], // N,3; in-plane when requested.
    pub w: &'a [f64],
    pub dl: &'a [f64],
    pub u_a: &'a [f64],
    pub u_n: &'a [f64],
    pub gamma: &'a [f64],
    pub w_mag: &'a [f64],
    pub ds: &'a [f64],
    pub cl: &'a [f64],
    pub cla: &'a [f64],
    pub cl_re: &'a [f64],
    pub cl_m: &'a [f64],
    pub chord: &'a [f64],
    pub nu: &'a [f64],
    pub sos: &'a [f64],
    pub speed: &'a [f64],
    pub speed_sq: &'a [f64],
    pub freestream_speed: &'a [f64],
    pub v_a: &'a [f64],
    pub v_n: &'a [f64],
}

pub fn assemble_jacobian(p: &Jacobian<'_>, output: &mut [f64]) -> Result<(), &'static str> {
    let n2 = p.n.checked_mul(p.n).ok_or("size overflow")?;
    let n3 = p.n.checked_mul(3).ok_or("size overflow")?;
    let n23 = n2.checked_mul(3).ok_or("size overflow")?;
    if output.len() != n2 || p.influence.len() != n23 {
        return Err("matrix shape mismatch");
    }
    if [p.local_velocity, p.w, p.dl, p.u_a, p.u_n]
        .iter()
        .any(|x| x.len() != n3)
        || [
            p.gamma,
            p.w_mag,
            p.ds,
            p.cl,
            p.cla,
            p.cl_re,
            p.cl_m,
            p.chord,
            p.nu,
            p.sos,
            p.speed,
            p.speed_sq,
            p.freestream_speed,
            p.v_a,
            p.v_n,
        ]
        .iter()
        .any(|x| x.len() != p.n)
    {
        return Err("vector shape mismatch");
    }
    for i in 0..p.n {
        let vi = &p.local_velocity[3 * i..3 * i + 3];
        let wi = &p.w[3 * i..3 * i + 3];
        let ua = &p.u_a[3 * i..3 * i + 3];
        let un = &p.u_n[3 * i..3 * i + 3];
        let lift_factor = 2.0 * p.gamma[i] / p.w_mag[i];
        let velocity_factor = 2.0 * p.ds[i] * p.cl[i];
        let re_denom = p.nu[i] * p.speed[i];
        let mach_denom = p.sos[i] * p.speed[i];
        let alpha_denom = p.v_n[i] * p.v_n[i] + p.v_a[i] * p.v_a[i];
        let redim = if p.use_total_velocity {
            p.speed_sq[i] * p.ds[i]
        } else {
            (p.freestream_speed[i] * p.freestream_speed[i]) * p.ds[i]
        };
        let row = &p.influence[i * n3..(i + 1) * n3];
        let out_row = &mut output[i * p.n..(i + 1) * p.n];
        for (j, vij) in row.chunks_exact(3).enumerate() {
            // Deliberately preserve existing NumPy broadcast axes:
            // cross(V_ji, dl) selects dl[j], and CLRe[:,None]*chord selects chord[j].
            // Do not change these axes while measuring a language-only rewrite.
            let dl = &p.dl[3 * j..3 * j + 3];
            let vdot = dot(vi, vij);
            let derivative_w = cross(vij, dl);
            let mut value = lift_factor * dot(wi, &derivative_w);
            if p.use_total_velocity {
                value -= velocity_factor * vdot;
            }
            let dcl_re = ((p.cl_re[i] * p.chord[j]) / re_denom) * vdot;
            let dcl_m = (p.cl_m[i] / mach_denom) * vdot;
            let dcl_alpha =
                p.cla[i] * (p.v_a[i] * dot(vij, un) - p.v_n[i] * dot(vij, ua)) / alpha_denom;
            value -= redim * ((dcl_alpha + dcl_re) + dcl_m);
            if i == j {
                value += 2.0 * p.w_mag[i];
            }
            out_row[j] = value;
        }
    }
    Ok(())
}

pub struct Trailing<'a> {
    pub n: usize,
    pub warning_threshold: f64,
    pub r0: &'a [f64], // N,N,3
    pub r1: &'a [f64],
    pub mag0: &'a [f64], // N,N
    pub mag1: &'a [f64],
    pub u0: &'a [f64], // N,3; vortex index, not control-point index.
    pub u1: &'a [f64],
    pub constant: &'a [f64], // N,N,3
}

#[inline]
fn nan_to_num(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x == f64::INFINITY {
        f64::MAX
    } else if x == f64::NEG_INFINITY {
        -f64::MAX
    } else {
        x
    }
}

/// Returns one bit per trailing side whose denominator crossed the warning threshold.
pub fn assemble_trailing(p: &Trailing<'_>, output: &mut [f64]) -> Result<u32, &'static str> {
    let n2 = p.n.checked_mul(p.n).ok_or("size overflow")?;
    let n3 = p.n.checked_mul(3).ok_or("size overflow")?;
    let n23 = n2.checked_mul(3).ok_or("size overflow")?;
    if [p.r0, p.r1, p.constant].iter().any(|x| x.len() != n23)
        || output.len() != n23
        || p.mag0.len() != n2
        || p.mag1.len() != n2
        || p.u0.len() != n3
        || p.u1.len() != n3
    {
        return Err("shape mismatch");
    }
    let scale = 1.0 / (4.0 * PI);
    let mut warnings = 0;
    for i in 0..p.n {
        for j in 0..p.n {
            let ij = i * p.n + j;
            let k = 3 * ij;
            let r0 = &p.r0[k..k + 3];
            let r1 = &p.r1[k..k + 3];
            let u0 = &p.u0[3 * j..3 * j + 3];
            let u1 = &p.u1[3 * j..3 * j + 3];
            let d0 = p.mag0[ij] * (p.mag0[ij] - dot(u0, r0));
            let d1 = p.mag1[ij] * (p.mag1[ij] - dot(u1, r1));
            if d0.abs() < p.warning_threshold {
                warnings |= 1;
            }
            if d1.abs() < p.warning_threshold {
                warnings |= 2;
            }
            let c0 = cross(u0, r0);
            let c1 = cross(u1, r1);
            for component in 0..3 {
                // The original cutoff uses a positive comparison, not abs(d).
                let v0 = if d0 > 1e-13 {
                    nan_to_num(-c0[component] / d0)
                } else {
                    0.0
                };
                let v1 = if d1 > 1e-13 {
                    nan_to_num(c1[component] / d1)
                } else {
                    0.0
                };
                output[k + component] = scale * ((v0 + p.constant[k + component]) + v1);
            }
        }
    }
    Ok(warnings)
}

#[repr(C)]
pub struct JacobianInput {
    pub n: usize,
    pub use_total_velocity: u32,
    pub influence: *const f64,
    pub local_velocity: *const f64,
    pub w: *const f64,
    pub dl: *const f64,
    pub u_a: *const f64,
    pub u_n: *const f64,
    pub gamma: *const f64,
    pub w_mag: *const f64,
    pub ds: *const f64,
    pub cl: *const f64,
    pub cla: *const f64,
    pub cl_re: *const f64,
    pub cl_m: *const f64,
    pub chord: *const f64,
    pub nu: *const f64,
    pub sos: *const f64,
    pub speed: *const f64,
    pub speed_sq: *const f64,
    pub freestream_speed: *const f64,
    pub v_a: *const f64,
    pub v_n: *const f64,
}

#[repr(C)]
pub struct TrailingInput {
    pub n: usize,
    pub warning_threshold: f64,
    pub r0: *const f64,
    pub r1: *const f64,
    pub mag0: *const f64,
    pub mag1: *const f64,
    pub u0: *const f64,
    pub u1: *const f64,
    pub constant: *const f64,
}

#[no_mangle]
pub extern "C" fn machupx_jacobian_input_size() -> usize {
    std::mem::size_of::<JacobianInput>()
}

#[no_mangle]
pub extern "C" fn machupx_trailing_input_size() -> usize {
    std::mem::size_of::<TrailingInput>()
}

/// # Safety
/// Input pointers address validated float64 buffers of the documented shapes.
/// Output does not overlap inputs. All buffers remain alive and are not mutated
/// by another thread during this synchronous call. The Python assessment wrapper
/// validates shape/dtype and retains every array reference for the call duration.
#[no_mangle]
pub unsafe extern "C" fn machupx_assemble_jacobian(
    input: *const JacobianInput,
    output: *mut f64,
) -> i32 {
    if input.is_null() || output.is_null() {
        return -1;
    }
    let p = unsafe { &*input };
    let Some(n2) = p.n.checked_mul(p.n) else {
        return -1;
    };
    let Some(n3) = p.n.checked_mul(3) else {
        return -1;
    };
    let Some(n23) = n2.checked_mul(3) else {
        return -1;
    };
    if [
        p.influence,
        p.local_velocity,
        p.w,
        p.dl,
        p.u_a,
        p.u_n,
        p.gamma,
        p.w_mag,
        p.ds,
        p.cl,
        p.cla,
        p.cl_re,
        p.cl_m,
        p.chord,
        p.nu,
        p.sos,
        p.speed,
        p.speed_sq,
        p.freestream_speed,
        p.v_a,
        p.v_n,
    ]
    .iter()
    .any(|x| x.is_null())
    {
        return -1;
    }
    let view = unsafe {
        Jacobian {
            n: p.n,
            use_total_velocity: p.use_total_velocity != 0,
            influence: slice::from_raw_parts(p.influence, n23),
            local_velocity: slice::from_raw_parts(p.local_velocity, n3),
            w: slice::from_raw_parts(p.w, n3),
            dl: slice::from_raw_parts(p.dl, n3),
            u_a: slice::from_raw_parts(p.u_a, n3),
            u_n: slice::from_raw_parts(p.u_n, n3),
            gamma: slice::from_raw_parts(p.gamma, p.n),
            w_mag: slice::from_raw_parts(p.w_mag, p.n),
            ds: slice::from_raw_parts(p.ds, p.n),
            cl: slice::from_raw_parts(p.cl, p.n),
            cla: slice::from_raw_parts(p.cla, p.n),
            cl_re: slice::from_raw_parts(p.cl_re, p.n),
            cl_m: slice::from_raw_parts(p.cl_m, p.n),
            chord: slice::from_raw_parts(p.chord, p.n),
            nu: slice::from_raw_parts(p.nu, p.n),
            sos: slice::from_raw_parts(p.sos, p.n),
            speed: slice::from_raw_parts(p.speed, p.n),
            speed_sq: slice::from_raw_parts(p.speed_sq, p.n),
            freestream_speed: slice::from_raw_parts(p.freestream_speed, p.n),
            v_a: slice::from_raw_parts(p.v_a, p.n),
            v_n: slice::from_raw_parts(p.v_n, p.n),
        }
    };
    let result = assemble_jacobian(&view, unsafe { slice::from_raw_parts_mut(output, n2) });
    if result.is_ok() {
        0
    } else {
        -1
    }
}

/// # Safety
/// Same buffer lifetime, shape, non-overlap, and mutation requirements as above.
#[no_mangle]
pub unsafe extern "C" fn machupx_assemble_trailing(
    input: *const TrailingInput,
    output: *mut f64,
) -> i32 {
    if input.is_null() || output.is_null() {
        return -1;
    }
    let p = unsafe { &*input };
    let Some(n2) = p.n.checked_mul(p.n) else {
        return -1;
    };
    let Some(n3) = p.n.checked_mul(3) else {
        return -1;
    };
    let Some(n23) = n2.checked_mul(3) else {
        return -1;
    };
    if [p.r0, p.r1, p.mag0, p.mag1, p.u0, p.u1, p.constant]
        .iter()
        .any(|x| x.is_null())
    {
        return -1;
    }
    let view = unsafe {
        Trailing {
            n: p.n,
            warning_threshold: p.warning_threshold,
            r0: slice::from_raw_parts(p.r0, n23),
            r1: slice::from_raw_parts(p.r1, n23),
            mag0: slice::from_raw_parts(p.mag0, n2),
            mag1: slice::from_raw_parts(p.mag1, n2),
            u0: slice::from_raw_parts(p.u0, n3),
            u1: slice::from_raw_parts(p.u1, n3),
            constant: slice::from_raw_parts(p.constant, n23),
        }
    };
    match assemble_trailing(&view, unsafe { slice::from_raw_parts_mut(output, n23) }) {
        Ok(flags) => flags as i32,
        Err(_) => -1,
    }
}

/// # Safety
/// Uses the same validated buffers as machupx_assemble_jacobian.
/// Timing is performed inside Rust; black_box prevents repeated work elimination.
#[no_mangle]
pub unsafe extern "C" fn machupx_time_jacobian_ns(
    input: *const JacobianInput,
    output: *mut f64,
    repeat: usize,
) -> f64 {
    if repeat == 0 {
        return f64::NAN;
    }
    let start = std::time::Instant::now();
    for _ in 0..repeat {
        let status = unsafe {
            machupx_assemble_jacobian(std::hint::black_box(input), std::hint::black_box(output))
        };
        if status != 0 {
            return f64::NAN;
        }
    }
    start.elapsed().as_nanos() as f64 / repeat as f64
}

/// # Safety
/// Uses the same validated buffers as machupx_assemble_trailing.
#[no_mangle]
pub unsafe extern "C" fn machupx_time_trailing_ns(
    input: *const TrailingInput,
    output: *mut f64,
    repeat: usize,
) -> f64 {
    if repeat == 0 {
        return f64::NAN;
    }
    let start = std::time::Instant::now();
    for _ in 0..repeat {
        let status = unsafe {
            machupx_assemble_trailing(std::hint::black_box(input), std::hint::black_box(output))
        };
        if status < 0 {
            return f64::NAN;
        }
    }
    start.elapsed().as_nanos() as f64 / repeat as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_jacobian<'a>(
        n: usize,
        matrix: &'a [f64],
        vector: &'a [f64],
        scalar: &'a [f64],
    ) -> Jacobian<'a> {
        Jacobian {
            n,
            use_total_velocity: true,
            influence: matrix,
            local_velocity: vector,
            w: vector,
            dl: vector,
            u_a: vector,
            u_n: vector,
            gamma: scalar,
            w_mag: scalar,
            ds: scalar,
            cl: scalar,
            cla: scalar,
            cl_re: scalar,
            cl_m: scalar,
            chord: scalar,
            nu: scalar,
            sos: scalar,
            speed: scalar,
            speed_sq: scalar,
            freestream_speed: scalar,
            v_a: scalar,
            v_n: scalar,
        }
    }

    #[test]
    fn jacobian_zero_influence_is_diagonal() {
        let matrix = [0.0; 12];
        let vectors = [1.0; 6];
        let scalars = [1.0; 2];
        let input = simple_jacobian(2, &matrix, &vectors, &scalars);
        let mut out = [99.0; 4];
        assemble_jacobian(&input, &mut out).unwrap();
        assert_eq!(out, [2.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn jacobian_preserves_chord_column_broadcast() {
        let matrix = [1.0; 12];
        let vectors = [1.0; 6];
        let scalars = [1.0; 2];
        let zeros = [0.0; 2];
        let chords = [2.0, 3.0];
        let mut input = simple_jacobian(2, &matrix, &vectors, &scalars);
        input.use_total_velocity = false;
        input.chord = &chords;
        input.cl_m = &zeros;
        let mut out = [0.0; 4];
        assemble_jacobian(&input, &mut out).unwrap();
        assert_eq!(out, [-4.0, -9.0, -6.0, -7.0]);
    }

    #[test]
    fn jacobian_rejects_wrong_output_shape() {
        let matrix = [0.0; 12];
        let vectors = [1.0; 6];
        let scalars = [1.0; 2];
        let input = simple_jacobian(2, &matrix, &vectors, &scalars);
        assert!(assemble_jacobian(&input, &mut [0.0; 3]).is_err());
    }

    #[test]
    fn trailing_known_cross_products() {
        let r0 = [0.0, 1.0, 0.0];
        let r1 = [0.0, -1.0, 0.0];
        let u = [1.0, 0.0, 0.0];
        let input = Trailing {
            n: 1,
            warning_threshold: 1e-10,
            r0: &r0,
            r1: &r1,
            mag0: &[1.0],
            mag1: &[1.0],
            u0: &u,
            u1: &u,
            constant: &[0.0; 3],
        };
        let mut out = [0.0; 3];
        assert_eq!(assemble_trailing(&input, &mut out).unwrap(), 0);
        assert_eq!(out, [0.0, 0.0, -1.0 / (2.0 * PI)]);
    }

    #[test]
    fn trailing_cutoff_and_warning_are_distinct() {
        let r = [1e-7, 0.0, 0.0];
        let u = [0.0, 1.0, 0.0];
        let constant = [4.0 * PI, 0.0, 0.0];
        let input = Trailing {
            n: 1,
            warning_threshold: 1e-10,
            r0: &r,
            r1: &r,
            mag0: &[1e-7],
            mag1: &[1e-7],
            u0: &u,
            u1: &u,
            constant: &constant,
        };
        let mut out = [0.0; 3];
        assert_eq!(assemble_trailing(&input, &mut out).unwrap(), 3);
        assert_eq!(out, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn trailing_sanitizes_infinity_like_numpy() {
        let input = Trailing {
            n: 1,
            warning_threshold: 0.0,
            r0: &[1.0, -1.0, 0.0],
            r1: &[0.0; 3],
            mag0: &[1.0],
            mag1: &[0.0],
            u0: &[1e308, 1e308, 0.0],
            u1: &[0.0; 3],
            constant: &[0.0; 3],
        };
        let mut out = [0.0; 3];
        assemble_trailing(&input, &mut out).unwrap();
        assert_eq!(out[2], f64::MAX / (4.0 * PI));
    }

    #[test]
    fn trailing_rejects_wrong_shape() {
        let input = Trailing {
            n: 1,
            warning_threshold: 0.0,
            r0: &[0.0; 2],
            r1: &[0.0; 3],
            mag0: &[1.0],
            mag1: &[1.0],
            u0: &[0.0; 3],
            u1: &[0.0; 3],
            constant: &[0.0; 3],
        };
        assert!(assemble_trailing(&input, &mut [0.0; 3]).is_err());
    }
}
