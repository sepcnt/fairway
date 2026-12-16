//! Criterion registration for the original stock or IPS4o/VQSort fixture.
use criterion::Criterion;
use fairway_bench_sort::{SortAdapter, SortCases};
use std::{env, error::Error, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let mut criterion = Criterion::default().configure_from_args();
    let library = env::var_os("FAIRWAY_SORT_FIXTURE")
        .ok_or("set FAIRWAY_SORT_FIXTURE to the pinned native adapter")?;
    let isa = env::var_os("FAIRWAY_BENCH_ISA");
    let hybrid = match env::var("FAIRWAY_SORT_LANE").as_deref() {
        Err(env::VarError::NotPresent) | Ok("stock") => false,
        Ok("ips4o") => true,
        _ => return Err("FAIRWAY_SORT_LANE must be stock or ips4o".into()),
    };

    // SAFETY: the native adapter comes from the project's expected fixture.
    // Benchmark callbacks execute serially with the same configured dispatch.
    let adapter = unsafe { SortAdapter::open(Path::new(&library))? };
    let target = adapter.comparison_target(isa.as_deref())?;
    let name = adapter.target_name(target);
    let first = adapter.targets().next();
    unsafe { adapter.select_target(target) };
    let _leaf = if hybrid {
        // SAFETY: this process is the sole benchmark runner for its fixtures.
        Some(unsafe { adapter.pin_ips4o_leaf(target)? })
    } else {
        None
    };
    let backend = if cfg!(feature = "internal-force-avx2") {
        "forced AVX2"
    } else {
        "native dispatch"
    };
    eprintln!("Fairway {backend} / Highway Release: {name}");

    // Enumerating the pinned preset sizes uses metadata only. Input generation
    // and existing correctness checks remain inside the selected timed batch.
    let mut warm = adapter.original_warm_cases(target);
    if hybrid {
        warm.retain(|case| case.id().starts_with("sort/direct/"));
    }
    let stock = !hybrid;
    let cold = stock
        && first.is_some_and(|first| adapter.target_name(first) == name)
        && adapter.cold_available();
    let workers: Vec<_> = if stock {
        adapter.selected_workers().collect()
    } else {
        Vec::new()
    };
    let worker_ids: Vec<_> = workers
        .iter()
        .copied()
        .map(SortAdapter::parallel_id)
        .collect();
    let micro: Vec<_> = if stock {
        adapter
            .selected_micro_cases()
            .filter(|case| {
                matches!(
                    case.id(),
                    "sort/partition/i32/desc/uniform8"
                        | "sort/partition/i64/desc/uniform8"
                        | "sort/partition/f32/desc/uniform8"
                        | "sort/base/i64/desc/uniform32"
                        | "sort/base/f32/asc/uniform32"
                        | "sort/base/u128/asc/uniform32"
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let ids = warm
        .iter()
        .map(|case| case.id())
        .chain(cold.then_some(SortAdapter::COLD_ID))
        .chain(worker_ids.iter().map(String::as_str))
        .chain(micro.iter().map(|case| case.id()));
    let matrix = SortCases::new(ids)?;
    let lane = if hybrid { "IPS4o-VQSort" } else { "Original" };
    let mut group = criterion.benchmark_group(format!("{lane}-{name}"));
    // SAFETY: registrations use only the admitted rows returned by the pinned
    // adapter and the original Fairway/Highway callbacks and parameters.
    unsafe {
        for case in &warm {
            if hybrid {
                adapter.register_ips4o_warm(&matrix, &mut group, case);
            } else {
                adapter.register_warm(&matrix, &mut group, case);
            }
        }
        if cold {
            adapter.register_cold(&matrix, &mut group);
        }
        for n in workers {
            adapter.register_parallel(&matrix, &mut group, n);
        }
        for case in &micro {
            adapter.register_micro(&matrix, &mut group, *case);
        }
    }
    group.finish();
    criterion.final_summary();
    Ok(())
}
