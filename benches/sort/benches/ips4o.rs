//! Native full-width sorts, independent of the pinned C++ hybrid fixture.
use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
    measurement::WallTime,
};
use fairway::{
    random::Xoshiro,
    sort::{Ips4o, Key, Order, sort_unstable_in},
};

fn register<T: Copy>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: &str,
    input: &[T],
    sort: impl Fn(&mut [T]),
) {
    group.bench_function(BenchmarkId::new(id, input.len()), |b| {
        b.iter_batched_ref(|| input.to_vec(), |xs| sort(xs), BatchSize::PerIteration)
    });
}

fn compare<T: Key + Send + Sync + 'static>(c: &mut Criterion, name: &str, input: &[T]) {
    let n = input.len();
    let mut group = c.benchmark_group(format!("ips4o/{name}"));
    group.throughput(Throughput::Elements(n as u64));
    register(&mut group, "vqsort", input, |xs| {
        sort_unstable_in(xs, Order::Ascending)
    });
    for workers in [1, 4] {
        let sorter = Ips4o::new(workers).unwrap();
        register(&mut group, &format!("ips4o-{workers}"), input, |xs| {
            sorter.sort_unstable(xs)
        });
    }
}

fn ips4o(c: &mut Criterion) {
    // Exercise both a single partition level and recursive buckets.
    for n in [1 << 18, 1 << 22] {
        let mut rng = Xoshiro::new(741);
        let keys: Vec<_> = (0..n).map(|_| rng.next_u64()).collect();
        compare(c, "u64", &keys);
        let signed: Vec<_> = keys.into_iter().map(u64::cast_signed).collect();
        compare(c, "i64", &signed);
    }
}

criterion_group!(benches, ips4o);
criterion_main!(benches);
