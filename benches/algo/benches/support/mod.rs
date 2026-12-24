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

// LeMac only uses the stock AVX2 fixture; Math selects its own fixture family.
#[allow(dead_code)]
pub fn isa() -> String {
    env::var("FAIRWAY_BENCH_ISA").unwrap_or_else(|_| "AVX2".into())
}

#[allow(dead_code)]
pub fn fixture(name: &str) -> Result<(PathBuf, String), &'static str> {
    Ok((fixture_path(name)?, isa()))
}

// Highway target bits for fixtures that require a matching Fairway tier.
#[allow(dead_code)]
pub fn highway_target(isa: &str) -> Result<i64, &'static str> {
    use fairytile::dispatch::Tier;

    let target = match (isa, Tier::best()) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX2", Tier::Avx2(_)) => 1 << 9,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_SPR", Tier::Avx512(_)) => 1 << 4,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_ZEN4", Tier::Avx512(_)) => 1 << 6,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_DL", Tier::Avx512(_)) => 1 << 7,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3", Tier::Avx512(_)) => 1 << 8,
        #[cfg(target_arch = "aarch64")]
        ("NEON", Tier::Neon(_)) => 1 << 28,
        _ => return Err("requested Highway ISA does not match Fairway build/host"),
    };
    Ok(target)
}
