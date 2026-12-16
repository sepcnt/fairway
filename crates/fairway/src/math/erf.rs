//! The error function with a small-argument approximation and an exponential tail.
//! The pieces and coefficients follow the pinned Highway/Cephes implementation.
#![allow(clippy::excessive_precision)]

macro_rules! erf {
    ($module:ident, $t:ty, $split:literal, $limit:literal, $reciprocal:literal;
     small [$($small:literal),+] / [$($small_den:literal),+];
     mid [$($mid:literal),+] / [$($mid_den:literal),+];
     large [$($large:literal),+] / [$($large_den:literal),+]) => {
        /// Error function kernels for this floating-point width.
        pub mod $module {
            const SMALL: &[$t] = &[$($small),+];
            const SMALL_DEN: &[$t] = &[$($small_den),+];
            const MID: &[$t] = &[$($mid),+];
            const MID_DEN: &[$t] = &[$($mid_den),+];
            const LARGE: &[$t] = &[$($large),+];
            const LARGE_DEN: &[$t] = &[$($large_den),+];

            #[inline(always)]
            fn poly(x: $t, p: &[$t]) -> $t {
                let (last, rest) = p.split_last().expect("nonempty coefficient tables");
                let mut y = *last;
                for &k in rest.iter().rev() {
                    y = y.mul_add(x, k);
                }
                y
            }

            /// Error function; odd with exact signed zeros.
            #[inline]
            pub fn erf(value: $t) -> $t {
                if value.is_nan() { return value; }
                let x = value.abs().min($limit);
                let z = x * x;
                let y = if x < 1.0 {
                    x * (poly(z, SMALL) / poly(z, SMALL_DEN))
                } else {
                    let (p, q) = if x < $split { (MID, MID_DEN) } else { (LARGE, LARGE_DEN) };
                    let reciprocal = if $reciprocal { 1.0 / x } else { 1.0 };
                    let w = if $reciprocal { reciprocal * reciprocal } else { x };
                    let tail = reciprocal * (poly(w, p) / poly(w, q));
                    (-crate::math::exp::$module::exp(-z)).mul_add(tail, 1.0)
                };
                y.copysign(value)
            }

            #[inline(always)]
            fn packet_poly<S, V>(x: V, p: &[$t]) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                let (last, rest) = p.split_last().expect("nonempty coefficient tables");
                let mut y = V::splat(x.token(), *last);
                for &k in rest.iter().rev() {
                    y = y.mul_add_precise(x, k);
                }
                y
            }

            /// Lane-wise error function; same approximants as the scalar variant.
            #[inline(always)]
            pub fn vector_erf<S, V>(value: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                use fearless_simd::prelude::*;
                let one = V::splat(value.token(), 1.0);
                let x = value.abs().min(V::splat(value.token(), $limit));
                let z = x * x;
                let small = x * (packet_poly::<S, V>(z, SMALL) / packet_poly::<S, V>(z, SMALL_DEN));
                let tail_input = x.max(one);
                let reciprocal = if $reciprocal { one / tail_input } else { one };
                let w = if $reciprocal { reciprocal * reciprocal } else { tail_input };
                let mid = x.simd_lt($split);
                let numerator = mid.select(packet_poly::<S, V>(w, MID), packet_poly::<S, V>(w, LARGE));
                let denominator = mid.select(packet_poly::<S, V>(w, MID_DEN), packet_poly::<S, V>(w, LARGE_DEN));
                let exp = crate::math::exp::$module::vector_exp::<S, V, false, false, true>(-z);
                let large = (-exp).mul_add_precise(reciprocal * (numerator / denominator), one);
                let result = x.simd_lt(1.0).select(small, large).copysign(value);
                value.is_nan().select(value, result)
            }
        }
    };
}

erf!(single, f32, 2.0, 14.0, true;
    small [1.128379165726710E+0, -3.761262582423300E-1, 1.128358514861418E-1, -2.685381193529856E-2, 5.188327685732524E-3, -8.010193625184903E-4, 7.853861353153693E-5] / [1.0];
    mid [5.638259427386472E-1, -2.741127028184656E-1, 3.404879937665872E-1, -4.944515323274145E-1, 6.210004621745983E-1, -5.824733027278666E-1, 3.687424674597105E-1, -1.387039388740657E-1, 2.326819970068386E-2] / [1.0];
    large [5.641895067754075E-1, -2.820767439740514E-1, 4.218463358204948E-1, -1.015265279202700E+0, 2.921019019210786E+0, -7.495518717768503E+0, 1.297719955372516E+1, -1.047766399936249E+1] / [1.0]
);

erf!(double, f64, 8.0, 37.519379347, false;
    small [5.55923013010394962768E4, 7.00332514112805075473E3, 2.23200534594684319226E3, 9.00260197203842689217E1, 9.60497373987051638749E0] / [4.92673942608635921086E4, 2.26290000613890934246E4, 4.59432382970980127987E3, 5.21357949780152679795E2, 3.35617141647503099647E1, 1.0];
    mid [5.57535335369399327526E2, 1.02755188689515710272E3, 9.34528527171957607540E2, 5.26445194995477358631E2, 1.96520832956077098242E2, 4.86371970985681366614E1, 7.46321056442269912687E0, 5.64189564831068821977E-1, 2.46196981473530512524E-10] / [5.57535340817727675546E2, 1.65666309194161350182E3, 2.24633760818710981792E3, 1.82390916687909736289E3, 9.75708501743205489753E2, 3.54937778887819891062E2, 8.67072140885989742329E1, 1.32281951154744992508E1, 1.0];
    large [2.97886665372100240670E0, 7.40974269950448939160E0, 6.16021097993053585195E0, 5.01905042251180477414E0, 1.27536670759978104416E0, 5.64189583547755073984E-1] / [3.36907645100081516050E0, 9.60896809063285878198E0, 1.70814450747565897222E1, 1.20489539808096656605E1, 9.39603524938001434673E0, 2.26052863220117276590E0, 1.0]
);
