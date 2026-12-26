use fairway::math::log::{double, single};
use fearless_simd::prelude::*;

macro_rules! log_packets {
    ($test:ident, $t:ident, $v:ident, $log:ident) => {
        #[test]
        fn $test() {
            fn check<S: Simd>(s: S, packet: fn(S::$v) -> S::$v, scalar: fn($t) -> $t) {
                let min = $t::MIN_POSITIVE.to_bits();
                let one = (1.0 as $t).to_bits();
                let small = $t::from_bits(1);
                let values = [
                    0.25, 0.75, 1.0, 1.5, 2.0, 16.0, $t::MAX, $t::MIN_POSITIVE,
                    $t::from_bits(one - 1), $t::from_bits(one + 1),
                    $t::from_bits(min - 1), $t::from_bits(min / 2), small,
                    -small, 0.0, -0.0, -$t::from_bits(one - 1), -1.0, -$t::from_bits(one + 1),
                    $t::INFINITY, $t::NEG_INFINITY, $t::NAN, -$t::NAN,
                    $t::from_bits($t::INFINITY.to_bits() + 7),
                ];

                for i in 0..values.len() {
                    // Exercise each boundary both in isolation and alongside
                    // ordinary lanes on the mixed-packet path.
                    for x in [
                        S::$v::splat(s, values[i]),
                        S::$v::from_fn(s, |lane| if lane == 0 { values[i] } else { 1.5 }),
                    ] {
                        let actual = packet(x);
                        for (&x, &y) in x.as_slice().iter().zip(actual.as_slice()) {
                            let expected = scalar(x);
                            if expected.is_nan() {
                                assert!(y.is_nan(), "x={x}, y={y}");
                            } else {
                                assert_eq!(y.to_bits(), expected.to_bits(), "x={x}, y={y}");
                            }
                        }
                    }
                }
            }

            fn portable<S: Simd>(s: S) {
                check(s, $log::vector_log::<S, _, false, 0, true>, $log::ln);
                check(s, $log::vector_log1p::<S, _, false, true>, $log::ln_1p);
                check(s, $log::vector_log::<S, _, true, 0, true>, $log::fast_ln::<true>);
                check(s, $log::vector_log::<S, _, true, 1, true>, $log::fast_log2::<true>);
                check(s, $log::vector_log::<S, _, true, 2, true>, $log::fast_log10::<true>);
                check(s, $log::vector_log1p::<S, _, true, true>, $log::fast_ln_1p::<true>);
            }
            fairytile::select_simd!(
                s,
                avx512 => {
                    portable(s);
                    check(s, $log::vector_fast_log_avx512::<_, 0>, $log::fast_ln::<true>);
                    check(s, $log::vector_fast_log_avx512::<_, 1>, $log::fast_log2::<true>);
                    check(s, $log::vector_fast_log_avx512::<_, 2>, $log::fast_log10::<true>);
                    check(s, $log::vector_fast_log1p_avx512, $log::fast_ln_1p::<true>);
                },
                avx2 => portable(s),
                portable => portable(s),
                scalar => (),
            );
        }
    };
}

log_packets!(single_precision, f32, f32s, single);
log_packets!(double_precision, f64, f64s, double);
