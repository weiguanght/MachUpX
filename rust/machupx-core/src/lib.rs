//! Two fused float64 kernels, preserving the current MachUpX NumPy semantics.
//! No Python, NumPy, BLAS, or third-party crate is needed by this Rust core.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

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
