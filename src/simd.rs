// SPDX-License-Identifier: AGPL-3.0-or-later
//! Primitives SIMD portables 100 % safe (`0 unsafe`) basées sur `wide::f64x4`.

#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks, clippy::eq_op)]
use wide::{CmpEq, CmpGt, f64x4};

/// Vérifie la finitude de tous les éléments et retourne `(all_finite, max_abs)`.
#[inline]
pub fn all_finite_max_abs(slice: &[f64]) -> (bool, f64) {
    let mut chunks = slice.chunks_exact(4);
    let mut vmax = f64x4::ZERO;
    let mut all_ok = f64x4::ZERO.cmp_eq(f64x4::ZERO);

    for chunk in &mut chunks {
        let v = f64x4::new([chunk[0], chunk[1], chunk[2], chunk[3]]);
        all_ok &= (v - v).cmp_eq(f64x4::ZERO);
        vmax = vmax.max(v.abs());
    }

    if !all_ok.all() {
        return (false, 0.0);
    }

    let arr_max = vmax.to_array();
    let mut max_abs = arr_max[0].max(arr_max[1]).max(arr_max[2].max(arr_max[3]));

    for &v in chunks.remainder() {
        if !v.is_finite() {
            return (false, 0.0);
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }

    (true, max_abs)
}

/// Retourne `max(|v|)` sur une tranche supposée finie.
#[inline]
pub fn max_abs_f64(slice: &[f64]) -> f64 {
    let mut chunks = slice.chunks_exact(4);
    let mut vmax = f64x4::ZERO;
    for chunk in &mut chunks {
        let v = f64x4::new([chunk[0], chunk[1], chunk[2], chunk[3]]);
        vmax = vmax.max(v.abs());
    }
    let arr = vmax.to_array();
    let mut m = arr[0].max(arr[1]).max(arr[2].max(arr[3]));
    for &v in chunks.remainder() {
        let av = v.abs();
        if av > m {
            m = av;
        }
    }
    m
}

/// Calcule `sum(v * inv_scale)` en `f64x4`.
#[inline]
pub fn sum_scaled_f64(slice: &[f64], inv_scale: f64) -> f64 {
    let mut chunks = slice.chunks_exact(4);
    let vinv = f64x4::splat(inv_scale);
    let mut vsum = f64x4::ZERO;
    for chunk in &mut chunks {
        let v = f64x4::new([chunk[0], chunk[1], chunk[2], chunk[3]]);
        vsum += v * vinv;
    }
    let mut sum = vsum.reduce_add();
    for &v in chunks.remainder() {
        sum += v * inv_scale;
    }
    sum
}

/// Calcule `max(|v * inv_scale - mean_s|)` en `f64x4`.
#[inline]
pub fn peak_centered_f64(slice: &[f64], inv_scale: f64, mean_s: f64) -> f64 {
    let mut chunks = slice.chunks_exact(4);
    let vinv = f64x4::splat(inv_scale);
    let vmean = f64x4::splat(mean_s);
    let mut vmax = f64x4::ZERO;
    for chunk in &mut chunks {
        let v = f64x4::new([chunk[0], chunk[1], chunk[2], chunk[3]]);
        vmax = vmax.max((v * vinv - vmean).abs());
    }
    let arr = vmax.to_array();
    let mut peak = arr[0].max(arr[1]).max(arr[2].max(arr[3]));
    for &v in chunks.remainder() {
        let c = (v * inv_scale - mean_s).abs();
        if c > peak {
            peak = c;
        }
    }
    peak
}

/// Accumulation Mel : `dst[t] += w * src[t]` pour `src[t]` fini et `> 0.0`.
#[inline]
pub fn mel_accum_row_f64(dst: &mut [f64], src: &[f64], w: f64) {
    let vw = f64x4::splat(w);
    let mut dst_chunks = dst.chunks_exact_mut(4);
    let mut src_chunks = src.chunks_exact(4);

    for (d, s) in (&mut dst_chunks).zip(&mut src_chunks) {
        let vs = f64x4::new([s[0], s[1], s[2], s[3]]);
        // Masque : fini (vs - vs == 0) et > 0
        let valid = vs.cmp_gt(f64x4::ZERO) & (vs - vs).cmp_eq(f64x4::ZERO);
        let masked = valid.blend(vs, f64x4::ZERO);
        let vd = f64x4::new([d[0], d[1], d[2], d[3]]) + vw * masked;
        let out = vd.to_array();
        d.copy_from_slice(&out);
    }

    for (d, &s) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(src_chunks.remainder())
    {
        if s.is_finite() && s > 0.0 {
            *d += w * s;
        }
    }
}

/// Produit scalaire `sum(a[i] * b[i])` en `f64x4`.
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut a_chunks = a.chunks_exact(4);
    let mut b_chunks = b.chunks_exact(4);
    let mut vsum = f64x4::ZERO;
    for (ca, cb) in (&mut a_chunks).zip(&mut b_chunks) {
        let va = f64x4::new([ca[0], ca[1], ca[2], ca[3]]);
        let vb = f64x4::new([cb[0], cb[1], cb[2], cb[3]]);
        vsum += va * vb;
    }
    let mut sum = vsum.reduce_add();
    for (&xa, &xb) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        sum += xa * xb;
    }
    sum
}

/// Fusion Wiener HPSS sur une ligne : `h_row[b] = h^p / (h^p + p_val^p)`.
/// Spécialisation SIMD `f64x4` pour `power == 2.0` et `power == 1.0`.
#[inline]
pub fn wiener_mask_row_f64(h_row: &mut [f64], p_row: &[f64], power: f64) {
    if (power - 2.0).abs() <= 1e-12 {
        let mut h_chunks = h_row.chunks_exact_mut(4);
        let mut p_chunks = p_row.chunks_exact(4);
        let vhalf = f64x4::splat(0.5);
        for (hc, pc) in (&mut h_chunks).zip(&mut p_chunks) {
            let vh = f64x4::new([hc[0], hc[1], hc[2], hc[3]]);
            let vp = f64x4::new([pc[0], pc[1], pc[2], pc[3]]);
            let m = vh.max(vp);
            let pos = m.cmp_gt(f64x4::ZERO);
            let m_safe = pos.blend(m, f64x4::ONE);
            let hn = vh / m_safe;
            let pn = vp / m_safe;
            let hp = hn * hn;
            let pp = pn * pn;
            let denom = hp + pp;
            let res = pos.blend(hp / denom, vhalf);
            hc.copy_from_slice(&res.to_array());
        }
        for (h_slot, &p_val) in h_chunks
            .into_remainder()
            .iter_mut()
            .zip(p_chunks.remainder())
        {
            let h_val = *h_slot;
            let m = h_val.max(p_val);
            *h_slot = if m > 0.0 {
                let hn = h_val / m;
                let pn = p_val / m;
                let hp = hn * hn;
                let denom = hp + pn * pn;
                if denom > 0.0 && denom.is_finite() {
                    hp / denom
                } else {
                    0.5
                }
            } else {
                0.5
            };
        }
        return;
    }

    for (h_slot, &p_val) in h_row.iter_mut().zip(p_row.iter()) {
        let h_val = *h_slot;
        let m_scale = h_val.max(p_val);
        *h_slot = if m_scale > 0.0 {
            let hp = (h_val / m_scale).powf(power);
            let pp = (p_val / m_scale).powf(power);
            let denom = hp + pp;
            if denom > 0.0 && denom.is_finite() {
                hp / denom
            } else {
                0.5
            }
        } else {
            0.5
        };
    }
}
