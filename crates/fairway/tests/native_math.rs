use fairway::{
    math::{exp, hyper, log},
    prelude::*,
    random::Xoshiro,
};
macro_rules! test_math {
    ($name:ident, $t:ident, $m:ident, $u:ident, $lanes:ident, $boundary:expr) => {
        #[test]
        fn $name() {
            let mut rng = Xoshiro::new(55389);
            let boundary: $t = $boundary;
            let special = [
                0.,
                -0.,
                $t::INFINITY,
                $t::NEG_INFINITY,
                $t::NAN,
                -$t::NAN,
                $t::from_bits($t::INFINITY.to_bits() + 7),
                $t::from_bits(1),
                -$t::from_bits(1),
                $t::MIN_POSITIVE,
                1.,
                -1.,
                -1.0 + $t::EPSILON,
                0.5,
                -0.5,
                1.5,
                -1.5,
                18.715,
                -18.715,
                12.25,
                0.001,
                -0.001,
                boundary.next_down(),
                boundary,
                boundary.next_up(),
                -boundary,
                $t::MAX,
                $t::MIN,
            ];
            fn check(xs: &[$t], call: fn(&mut [$t]), reference: fn($t) -> $t) {
                let mut values = xs.to_vec();
                call(&mut values);
                for (&x, &y) in xs.iter().zip(&values) {
                    let expected = reference(x);
                    if expected.is_nan() {
                        assert!(y.is_nan(), "x={x} y={y}");
                    } else {
                        assert_eq!(
                            y.to_bits(),
                            expected.to_bits(),
                            "x={x} y={y} expected={expected}"
                        );
                    }
                }
            }
            fn packet_exp<const BASE2: bool>(xs: &mut [$t]) {
                use fearless_simd::prelude::*;
                fn packets<S: Simd, const BASE2: bool>(s: S, xs: &mut [$t]) {
                    s.vectorize(#[inline(always)] || {
                        for chunk in xs.chunks_mut(S::$lanes::LEN) {
                            let x = S::$lanes::from_fn(s, |i| chunk.get(i).copied().unwrap_or(0.0));
                            let y = exp::$m::vector_exp::<S, _, BASE2, false, true>(x);
                            chunk.copy_from_slice(&y.as_slice()[..chunk.len()]);
                        }
                    });
                }
                fairytile::select_simd!(s, simd => packets::<_, BASE2>(s, xs),
                    scalar => xs.iter_mut().for_each(|x| *x = if BASE2 { exp::$m::exp2(*x) } else { exp::$m::exp(*x) }));
            }
            let run = |xs: &[$t]| {
                let mut packets = xs.to_vec();
                let mut bulk = xs.to_vec();
                packet_exp::<false>(&mut packets);
                bulk.simd_exp_in_place();
                for ((&x, a), b) in xs.iter().zip(packets).zip(bulk) {
                    assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "exp({x}): {a} vs {b}");
                }
                check(xs, packet_exp::<true>, exp::$m::exp2);
                check(xs, SimdFloatSlice::simd_exp2_in_place, exp::$m::exp2);
                check(xs, SimdFloatSlice::simd_exp_m1_in_place, exp::$m::expm1);
                check(xs, SimdFloatSlice::simd_ln_in_place, log::$m::ln);
                check(xs, SimdFloatSlice::simd_ln_1p_in_place, log::$m::ln_1p);
                check(xs, SimdFloatSlice::simd_tanh_in_place, hyper::$m::tanh);
            };
            for i in 0..=special.len() {
                run(&special[..i]);
            }
            for n in 0..=65 {
                let xs: Vec<_> = (0..n).map(|i| (i % 23) as $t - 11.0).collect();
                check(&xs, SimdFloatSlice::simd_exp_in_place, exp::$m::exp);
            }
            let values: Vec<_> = (0..4099)
                .map(|i| {
                    if i % 2 == 0 {
                        $t::from_bits(rng.next_u64() as $u)
                    } else {
                        rng.next_u64() as i64 as $t / i64::MAX as $t * 20.0
                    }
                })
                .collect();
            run(&values);
            let powers: Vec<_> = (-1100..=1100)
                .flat_map(|x| {
                    let a = x as $t + 0.5;
                    [a.next_down(), a, a.next_up()]
                })
                .collect();
            check(&powers, packet_exp::<true>, exp::$m::exp2);
            check(&powers, SimdFloatSlice::simd_exp2_in_place, exp::$m::exp2);
        }
    };
}
test_math!(single_precision, f32, single, u32, f32s, 128.0);
test_math!(double_precision, f64, double, u64, f64s, 1024.0);
