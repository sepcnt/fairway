//! Pair the two implementations on the same original fixture and timed scope.
use crate::{FairwaySample, Fixture, HighwayTarget, Phase};
use criterion::{BenchmarkGroup, BenchmarkId, measurement::WallTime};
use std::time::Duration;

fn samples(n: u64, expected: Option<u64>, mut run: impl FnMut() -> FairwaySample) -> Duration {
    (0..n)
        .map(|_| {
            let sample = run();
            if let Some(expected) = expected {
                assert_eq!(sample.result, expected);
            }
            sample.elapsed
        })
        .sum()
}

pub fn register_latency<'a, 'lib: 'a>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: &str,
    phase: Phase,
    target: &HighwayTarget<'_>,
    fixture: impl Fn() -> &'a Fixture<'lib>,
) {
    group.bench_function(BenchmarkId::new("Fairway", id), |b| {
        let fixture = fixture();
        let expected = fixture.expected().for_phase(fixture.shape, phase);
        b.iter_custom(|n| samples(n, expected, || fixture.fairway(phase)));
    });
    group.bench_function(BenchmarkId::new("Highway", id), |b| {
        let fixture = fixture();
        let expected = fixture.expected().for_phase(fixture.shape, phase);
        b.iter_custom(|n| {
            samples(n, expected, || {
                let sample = fixture.highway(phase, target);
                assert_eq!(sample.target, target.bits(), "wrong Highway target in pair");
                FairwaySample {
                    elapsed: Duration::from_secs_f64(sample.seconds),
                    result: sample.result,
                }
            })
        });
    });
}
