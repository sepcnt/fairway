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
