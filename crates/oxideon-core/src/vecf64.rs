//! The inner loops of the `f64` decompositions (QR, SVD, `eigh`), compiled for AVX2 + FMA when the CPU has them: the
//! baseline x86-64 build only has SSE2, and a plain `sum()` of products is not vectorized at all.

/// Defines `$name`, which runs `$body` under AVX2 + FMA when detected (`FMA` is true there, so `mul_add` is one
/// instruction) and as portable code otherwise (where `mul_add` would be a slow library call).
macro_rules! dispatch {
    ($(#[$doc:meta])* $name:ident($($arg:ident: $t:ty),*) $(-> $ret:ty)? = $body:ident) => {
        $(#[$doc])*
        pub(crate) fn $name($($arg: $t),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn wide($($arg: $t),*) $(-> $ret)? {
                    $body::<true>($($arg),*)
                }
                if crate::backend::simd_x86::has_avx2_fma() {
                    // SAFETY: AVX2 and FMA were detected.
                    return unsafe { wide($($arg),*) };
                }
            }
            $body::<false>($($arg),*)
        }
    };
}

#[inline(always)]
fn fma<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn dot_body<const FMA: bool>(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (mut ca, mut cb) = (a[..n].chunks_exact(16), b[..n].chunks_exact(16));
    let mut acc = [0.0f64; 16];
    for (x, y) in (&mut ca).zip(&mut cb) {
        for k in 0..16 {
            acc[k] = fma::<FMA>(x[k], y[k], acc[k]);
        }
    }
    let mut four = [0.0f64; 4];
    for (k, v) in acc.iter().enumerate() {
        four[k % 4] += v;
    }
    let tail: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(&x, &y)| x * y).sum();
    (four[0] + four[1]) + (four[2] + four[3]) + tail
}

#[inline(always)]
fn axpy_body<const FMA: bool>(y: &mut [f64], a: f64, x: &[f64]) {
    for (d, &v) in y.iter_mut().zip(x) {
        *d = fma::<FMA>(a, v, *d);
    }
}

#[inline(always)]
fn rot_body<const FMA: bool>(x: &mut [f64], y: &mut [f64], c: f64, s: f64) {
    for (p, q) in x.iter_mut().zip(y.iter_mut()) {
        let (a, b) = (*p, *q);
        *p = fma::<FMA>(c, a, -(s * b));
        *q = fma::<FMA>(s, a, c * b);
    }
}

#[inline(always)]
fn sub2_body<const FMA: bool>(v: &mut [f64], a: f64, x: &[f64], b: f64, y: &[f64]) {
    for (d, (&p, &q)) in v.iter_mut().zip(x.iter().zip(y)) {
        *d -= fma::<FMA>(a, p, b * q);
    }
}

dispatch!(
    /// `sum(a[i] * b[i])`, in 16 partial sums (the order does not depend on the CPU).
    dot(a: &[f64], b: &[f64]) -> f64 = dot_body
);
dispatch!(
    /// `y[i] += a * x[i]`.
    axpy(y: &mut [f64], a: f64, x: &[f64]) = axpy_body
);
dispatch!(
    /// The plane rotation `(x, y) <- (c x - s y, s x + c y)`.
    rot(x: &mut [f64], y: &mut [f64], c: f64, s: f64) = rot_body
);
dispatch!(
    /// `v[i] -= a * x[i] + b * y[i]`.
    sub2(v: &mut [f64], a: f64, x: &[f64], b: f64, y: &[f64]) = sub2_body
);
