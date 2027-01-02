use criterion::Criterion;
use fairway_bench_btree::{Adapter, Phase, Shape, Target, register_latency};
use std::{cell::OnceCell, env, path::Path, process::ExitCode};

const SHAPES: [(Shape, &str); 4] = [
    (Shape::Set32, "set-u32"),
    (Shape::Set64, "set-u64"),
    (Shape::Map32x64, "map-u32-u64"),
    (Shape::Map64xF64, "map-u64-f64"),
];
const LATENCY: [(Phase, &str); 9] = [
    (Phase::Build, "build"),
    (Phase::Find, "find"),
    (Phase::Lower, "lower-bound"),
    (Phase::Upper, "upper-bound"),
    (Phase::Walk, "iter-walk"),
    (Phase::BatchFind, "batch-find"),
    (Phase::BatchLower, "batch-lower-bound"),
    (Phase::Insert, "dynamic-insert"),
    (Phase::Erase, "dynamic-erase"),
];
const SIZES: [usize; 13] = [
    10_000, 20_000, 30_000, 50_000, 70_000, 100_000, 200_000, 300_000, 500_000, 700_000, 1_000_000,
    2_000_000, 4_000_000,
];
fn run() -> Result<(), String> {
    let mut c = Criterion::default().configure_from_args();
    let library = env::var_os("FAIRWAY_BENCH_FIXTURE")
        .ok_or("set FAIRWAY_BENCH_FIXTURE to the built B-tree fixture")?;
    let target_name = env::var("FAIRWAY_BENCH_ISA").unwrap_or_else(|_| "AVX2".into());
    let requested = match target_name.as_str() {
        "AVX3_ZEN4" => Target::Avx3Zen4,
        "AVX3" => Target::Avx3,
        "AVX3_SPR" => Target::Avx3Spr,
        "AVX2" => Target::Avx2,
        "NEON" => Target::Neon,
        _ => return Err(format!("unsupported baseline target {target_name}")),
    };
    // SAFETY: FAIRWAY_BENCH_FIXTURE refers to the workspace's CMake-built adapter.
    let adapter = unsafe { Adapter::open(Path::new(&library)) }.map_err(|e| e.to_string())?;
    let target = adapter.select(requested).ok_or_else(|| {
        format!("this CPU and release adapter do not support exact Highway {target_name}")
    })?;

    let fairway = {
        use fairytile::dispatch::Tier;
        let backend = match Tier::best() {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Tier::Avx512(_) => "AVX512",
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Tier::Avx2(_) => "AVX2",
            #[cfg(target_arch = "aarch64")]
            Tier::Neon(_) => "NEON",
            _ => "scalar",
        };
        let correct_target = matches!(
            (backend, requested),
            ("AVX512", Target::Avx3 | Target::Avx3Zen4 | Target::Avx3Spr)
                | ("AVX2", Target::Avx2)
                | ("NEON", Target::Neon)
        );
        if !correct_target {
            return Err(format!(
                "cannot pair Fairway {backend} with Highway {target_name}"
            ));
        }
        backend
    };
    eprintln!(
        "Fairway={fairway}, Highway={target_name}; owned B-tree; input=shared deterministic Highway fixture"
    );
    for (shape, name) in SHAPES {
        for n in SIZES {
            let fixture = OnceCell::new();
            let fixture = || {
                fixture.get_or_init(|| {
                    adapter
                        .fixture(shape, n)
                        .expect("original latency fixture unavailable")
                })
            };
            let mut group =
                c.benchmark_group(format!("btree/{name}/{n}/{fairway}-vs-{target_name}"));
            for (phase, op) in LATENCY {
                let mode = format!("btree/operation/{name}/{op}/{n}");
                register_latency(&mut group, &mode, phase, &target, fixture);
            }
            group.finish();
        }
    }
    c.final_summary();
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
