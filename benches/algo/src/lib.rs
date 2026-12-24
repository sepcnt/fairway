//! Shared configuration for the original Highway Criterion fixtures.

use std::{
    env::{
        self,
        consts::{DLL_PREFIX, DLL_SUFFIX},
    },
    path::PathBuf,
};

pub fn fixture_path(name: &str) -> Result<PathBuf, &'static str> {
    let p = env::var_os("FAIRWAY_BENCH_FIXTURE")
        .map(PathBuf::from)
        .ok_or("set FAIRWAY_BENCH_FIXTURE to a CMake fixture or its build directory")?;
    Ok(if p.is_dir() {
        p.join(format!("{DLL_PREFIX}fairway_{name}_fixture{DLL_SUFFIX}"))
    } else {
        p
    })
}

// Preserve the default for direct benchmark invocations.
pub fn isa() -> String {
    env::var("FAIRWAY_BENCH_ISA").unwrap_or_else(|_| {
        if cfg!(target_arch = "aarch64") {
            "NEON"
        } else {
            "AVX2"
        }
        .into()
    })
}

pub fn fixture(name: &str) -> Result<(PathBuf, String), &'static str> {
    Ok((fixture_path(name)?, isa()))
}

// Masks from Highway's detect_targets.h. Scalar baselines need not match
// the active Fairway tier; paired SIMD fixtures must use highway_target.
pub fn target_bit(isa: &str) -> Result<i64, &'static str> {
    Ok(1 << match isa {
        "AVX3_SPR" => 4,
        "AVX3_ZEN4" => 6,
        "AVX3_DL" => 7,
        "AVX3" => 8,
        "AVX2" => 9,
        "NEON" => 28,
        "NEON_WITHOUT_AES" => 29,
        _ => return Err("unknown Highway target"),
    })
}

pub fn highway_target(isa: &str) -> Result<i64, &'static str> {
    use fairytile::dispatch::Tier;
    match (isa, Tier::best()) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX2", Tier::Avx2(_))
        | ("AVX3_SPR" | "AVX3_ZEN4" | "AVX3_DL" | "AVX3", Tier::Avx512(_)) => target_bit(isa),
        #[cfg(target_arch = "aarch64")]
        ("NEON", Tier::Neon(_)) => target_bit(isa),
        _ => Err("requested Highway ISA does not match Fairway build/host"),
    }
}

// These original fixtures instantiate only one Highway target per tier.
// Their linked Rust shim (not the Criterion executable) selects the tier.
pub fn baseline_target(isa: &str) -> Result<i64, &'static str> {
    match isa {
        "AVX2" | "AVX3_ZEN4" | "NEON" => target_bit(isa),
        _ => Err("unsupported original baseline target"),
    }
}
