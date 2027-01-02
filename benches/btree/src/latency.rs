use crate::{Column, FairwaySample, Fixture, Phase};
use fairway::btree::{BTreeMap, BTreeSet, Cursor, TreeKey, TreeValue};
use std::hint::black_box;
use std::time::Instant;

// Match Highway's value-initialized batch buffers. A zero-filled vec!
// can defer allocating physical pages until the timed first write.
// Keep the allocation separate from the stores that initialize it.
fn batch_output<T: Default + Clone>(len: usize) -> Vec<T> {
    let mut out = black_box(Vec::with_capacity(len));
    out.resize(len, T::default());
    out
}

pub(crate) trait Reduce: Copy {
    fn word(self) -> u64;

    fn walk_word(self) -> u64 {
        self.word()
    }
}

impl Reduce for u32 {
    fn word(self) -> u64 {
        u64::from(self)
    }
}

impl Reduce for u64 {
    fn word(self) -> u64 {
        self
    }
}

impl Reduce for f64 {
    fn word(self) -> u64 {
        self as u64
    }

    #[inline]
    fn walk_word(self) -> u64 {
        // AArch64 already has a saturating conversion (FCVTZU).
        if cfg!(target_arch = "aarch64") {
            return self.word();
        }
        // Express the saturating cast as vectorizable integer shifts.
        // Include the sign in the exponent test: only [1, 2^64) uses the shift.
        let bits = self.to_bits();
        match bits >> 52 {
            // Align the implicit leading one with bit 63, then truncate.
            e @ 1023..=1086 => ((bits << 11) | (1 << 63)) >> (1086 - e),
            _ if self >= u64::MAX as f64 => u64::MAX,
            _ => 0, // Negative, below one, or NaN.
        }
    }
}

fn reduced(run: impl FnOnce() -> u64) -> FairwaySample {
    let start = Instant::now();
    let result = black_box(run());
    FairwaySample {
        elapsed: start.elapsed(),
        result,
    }
}

impl Fixture<'_> {
    pub(crate) unsafe fn set<K: TreeKey + Reduce>(&self, phase: Phase) -> FairwaySample {
        // SAFETY: the caller enforces the corresponding set key type.
        let (keys, queries, mutation) = unsafe {
            (
                self.column::<K>(Column::BuildKeys),
                self.column::<K>(Column::Queries),
                self.column::<K>(Column::MutationKeys),
            )
        };
        if matches!(phase, Phase::Build) {
            let start = Instant::now();
            let tree = black_box(BTreeSet::build(keys));
            return FairwaySample {
                elapsed: start.elapsed(),
                result: tree.len() as u64,
            };
        }
        if matches!(phase, Phase::Insert | Phase::Erase) {
            let mut tree = BTreeSet::new();
            let insert = Instant::now();
            for &key in mutation {
                tree.insert(key);
            }
            if matches!(phase, Phase::Insert) {
                return FairwaySample {
                    elapsed: insert.elapsed(),
                    result: tree.len() as u64,
                };
            }
            let erase_count = self.counts().erase;
            let start = Instant::now();
            for &key in &mutation[..erase_count] {
                tree.remove(&key);
            }
            let elapsed = start.elapsed();
            black_box(&tree);
            return FairwaySample { elapsed, result: 0 };
        }

        let tree = BTreeSet::build(keys);
        match phase {
            Phase::Find => {
                reduced(|| queries.iter().filter(|&key| tree.contains(key)).count() as u64)
            }
            Phase::Lower => reduced(|| {
                let mut sum = 0;
                tree.visit_lower_bounds(queries, |entry| {
                    if let Some(value) = entry {
                        sum += value.word();
                    }
                });
                sum
            }),
            Phase::Upper => reduced(|| {
                let mut sum = 0;
                tree.visit_upper_bounds(queries, |entry| {
                    if let Some(value) = entry {
                        sum += value.word();
                    }
                });
                sum
            }),
            Phase::Walk => {
                let passes = self.counts().walk_passes;
                reduced(|| {
                    let mut sum = 0;
                    for _ in 0..passes {
                        for key in tree.iter() {
                            sum += key.word();
                        }
                    }
                    sum
                })
            }
            Phase::BatchFind => {
                let mut found = batch_output(queries.len());
                let start = Instant::now();
                tree.contains_batch(queries, &mut found);
                let elapsed = start.elapsed();
                let result = black_box(found.iter().filter(|&&hit| hit).count() as u64);
                FairwaySample { elapsed, result }
            }
            Phase::BatchLower => {
                let mut positions = batch_output(queries.len());
                let start = Instant::now();
                tree.lower_bound_cursors(queries, &mut positions);
                let elapsed = start.elapsed();
                let result = black_box(
                    positions
                        .iter()
                        .filter_map(Cursor::entry)
                        .map(|(key, ())| key.word())
                        .sum(),
                );
                FairwaySample { elapsed, result }
            }
            Phase::Build | Phase::Insert | Phase::Erase => unreachable!(),
        }
    }

    pub(crate) unsafe fn map<K: TreeKey + Reduce, V: TreeValue + Reduce>(
        &self,
        phase: Phase,
    ) -> FairwaySample {
        // SAFETY: the caller enforces the corresponding map key/value types.
        let (keys, values, queries) = unsafe {
            (
                self.column::<K>(Column::BuildKeys),
                self.column::<V>(Column::BuildValues),
                self.column::<K>(Column::Queries),
            )
        };
        if matches!(phase, Phase::Build) {
            let start = Instant::now();
            let tree = black_box(BTreeMap::build_columns(keys, values, 1.0));
            return FairwaySample {
                elapsed: start.elapsed(),
                result: tree.len() as u64,
            };
        }
        if matches!(phase, Phase::Insert | Phase::Erase) {
            // Both engines iterate original key/value pairs. Assemble the
            // Rust pairs from the shared fixture before entering the timer.
            // SAFETY: the column types follow the fixed map shape.
            let (keys, values) = unsafe {
                (
                    self.column::<K>(Column::MutationKeys),
                    self.column::<V>(Column::MutationValues),
                )
            };
            let mutation: Vec<_> = keys.iter().copied().zip(values.iter().copied()).collect();
            let mut tree = BTreeMap::new();
            let insert = Instant::now();
            for &(key, value) in &mutation {
                tree.insert_unique(key, value);
            }
            if matches!(phase, Phase::Insert) {
                return FairwaySample {
                    elapsed: insert.elapsed(),
                    result: tree.len() as u64,
                };
            }
            let erase_count = self.counts().erase;
            let start = Instant::now();
            for &(key, _) in &mutation[..erase_count] {
                tree.remove(&key);
            }
            let elapsed = start.elapsed();
            black_box(&tree);
            return FairwaySample { elapsed, result: 0 };
        }

        let tree = BTreeMap::build_columns(keys, values, 1.0);
        match phase {
            Phase::Find => reduced(|| {
                let mut sum = 0;
                tree.visit_find_values(queries, |entry| {
                    if let Some(value) = entry {
                        sum += value.word();
                    }
                });
                sum
            }),
            Phase::Lower => reduced(|| {
                let mut sum = 0;
                tree.visit_lower_bounds(queries, |entry| {
                    if let Some((_, value)) = entry {
                        sum += value.word();
                    }
                });
                sum
            }),
            Phase::Upper => reduced(|| {
                let mut sum = 0;
                tree.visit_upper_bounds(queries, |entry| {
                    if let Some((_, value)) = entry {
                        sum += value.word();
                    }
                });
                sum
            }),
            Phase::Walk => {
                let passes = self.counts().walk_passes;
                reduced(|| {
                    let mut sum = 0;
                    for _ in 0..passes {
                        // Use the iterator's leaf-wise fold for the same per-entry reduction.
                        sum = tree.iter().fold(sum, |acc, (key, value)| {
                            acc + (key.word() + value.walk_word())
                        });
                    }
                    sum
                })
            }
            Phase::BatchFind => {
                let mut found = batch_output(queries.len());
                let mut values = batch_output(queries.len());
                let start = Instant::now();
                tree.lookup_batch_into(queries, &mut values, &mut found);
                let elapsed = start.elapsed();
                let result = black_box(
                    found
                        .into_iter()
                        .zip(values)
                        .filter(|(hit, _)| *hit)
                        .map(|(_, v)| v.word())
                        .sum(),
                );
                FairwaySample { elapsed, result }
            }
            Phase::BatchLower => {
                let mut positions = batch_output(queries.len());
                let start = Instant::now();
                tree.lower_bound_cursors(queries, &mut positions);
                let elapsed = start.elapsed();
                let result = black_box(
                    positions
                        .iter()
                        .filter_map(Cursor::entry)
                        .map(|(_, v)| v.word())
                        .sum(),
                );
                FairwaySample { elapsed, result }
            }
            Phase::Build | Phase::Insert | Phase::Erase => unreachable!(),
        }
    }
}

#[test]
fn walk_word_matches_saturating_cast() {
    // Both signs, every exponent (including subnormals, infinities and NaNs),
    // and significands close to both ends of each binade.
    let mask = (1_u64 << 52) - 1;
    for prefix in 0_u64..4096 {
        for fraction in [0, 1, mask / 3, mask / 2, 1 << 51, mask - 1, mask] {
            let v = f64::from_bits((prefix << 52) | fraction);
            assert_eq!(v.walk_word(), v as u64, "{v:?}");
        }
    }
}
