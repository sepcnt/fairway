use criterion::{Criterion, SamplingMode};
use libloading::Library;
use std::{cell::OnceCell, env, ffi::c_void, hint::black_box, path::PathBuf, time::Duration};

#[derive(Default)]
#[repr(C)]
struct State {
    data: *mut c_void,
    once: Option<unsafe extern "C" fn(*mut c_void) -> f64>,
    drop_state: Option<unsafe extern "C" fn(*mut c_void)>,
}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(drop_state) = self.drop_state {
            // SAFETY: the prepared fixture state is dropped while the library is still live.
            unsafe { drop_state(self.data) };
        }
    }
}

type Accept = unsafe extern "C" fn(i64, bool, bool) -> bool;
type Phased = unsafe extern "C" fn(i64, i32, bool, bool, *mut State) -> bool;
type Tiered = unsafe extern "C" fn(i64, bool, bool, *mut State) -> bool;
type Scalar = unsafe extern "C" fn(i64, bool, *mut State) -> bool;

#[derive(Clone, Copy)]
enum Fixture {
    Mandelbrot,
    Distribution,
    Life,
    SumHex,
}

impl Fixture {
    fn open(self, target: i64) -> Result<Loaded, Box<dyn std::error::Error>> {
        let (file, symbol) = match self {
            Self::Mandelbrot => ("mandelbrot", "mandelbrot"),
            Self::Distribution => ("distribution", "distribution"),
            Self::Life => ("life", "life"),
            Self::SumHex => ("sum_hex", "sum_hex"),
        };
        let dir = env::var_os("FAIRWAY_BENCH_FIXTURES")
            .ok_or("set FAIRWAY_BENCH_FIXTURES to the CMake fixture directory")?;
        let name = format!(
            "{}fairway_{file}_fixture{}",
            env::consts::DLL_PREFIX,
            env::consts::DLL_SUFFIX,
        );
        // SAFETY: these exact CMake-built fixture names define the ABI below.
        // The Loaded value outlives every State borrowing its callbacks.
        let library = unsafe { Library::new(PathBuf::from(dir).join(name))? };
        let prepare_name = format!("fairway_{symbol}_prepare");
        let accept_name = format!("fairway_{symbol}_accept");
        let (prepare, accept) = unsafe {
            let prepare = match self {
                Self::Mandelbrot => Prepare::Phased(*library.get(prepare_name.as_bytes())?),
                Self::Distribution | Self::Life => {
                    Prepare::Tiered(*library.get(prepare_name.as_bytes())?)
                }
                Self::SumHex => Prepare::Scalar(*library.get(prepare_name.as_bytes())?),
            };
            (prepare, *library.get::<Accept>(accept_name.as_bytes())?)
        };
        assert!(
            unsafe { accept(target, false, true) },
            "original Highway validation failed"
        );
        for simd in [false, true] {
            assert!(
                unsafe { accept(target, true, simd) },
                "original validation through Fairway failed"
            );
        }
        Ok(Loaded {
            prepare,
            _library: library,
        })
    }
}

enum Prepare {
    Phased(Phased),
    Tiered(Tiered),
    Scalar(Scalar),
}

struct Loaded {
    prepare: Prepare,
    _library: Library,
}

impl Loaded {
    fn prepare(&self, target: i64, phase: i32, simd: bool, rust: bool) -> State {
        let mut state = State::default();
        // SAFETY: the selected fixture populated the matching ABI variant.
        let accepted = unsafe {
            match self.prepare {
                Prepare::Phased(prepare) => prepare(target, phase, simd, rust, &mut state),
                Prepare::Tiered(prepare) => prepare(target, simd, rust, &mut state),
                Prepare::Scalar(prepare) => prepare(target, rust, &mut state),
            }
        };
        assert!(accepted);
        state
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut criterion = Criterion::default().configure_from_args();
    let isa = env::var("FAIRWAY_BENCH_ISA").unwrap_or_else(|_| "AVX2".to_owned());
    let target = match isa.as_str() {
        "AVX2" => 1 << 9,
        "AVX3_ZEN4" => 1 << 6,
        "AVX3_SPR" => 1 << 4,
        "NEON" => 1 << 28,
        _ => return Err("not an approved baseline target".into()),
    };
    for (fixture, name, size, phases, variants) in [
        (
            Fixture::Mandelbrot,
            "mandelbrot",
            "512x512",
            &["setup", "computation", "conversion"][..],
            &[false, true][..],
        ),
        (
            Fixture::Distribution,
            "float-distribution",
            "100000x1000",
            &[""][..],
            &[false, true][..],
        ),
        (
            Fixture::Life,
            "game-of-life",
            "512x512x50",
            &[""][..],
            &[false, true][..],
        ),
        (
            Fixture::SumHex,
            "sum-hex",
            "10000x10000",
            &[""][..],
            &[false][..],
        ),
    ] {
        let loaded = OnceCell::new();
        for (phase, name_of_phase) in phases.iter().enumerate() {
            for &simd in variants {
                let tier = if simd { "SIMD" } else { "Scalar" };
                let id = if name_of_phase.is_empty() {
                    format!("{name}/{isa}/{tier}/{size}")
                } else {
                    format!("{name}/{isa}/{tier}/{name_of_phase}/{size}")
                };
                let mut group = criterion.benchmark_group(id);
                group.sampling_mode(SamplingMode::Flat);
                for (label, rust) in [("Highway", false), ("Fairway", true)] {
                    let state = OnceCell::new();
                    group.bench_function(label, |b| {
                        let fixture = loaded.get_or_init(|| {
                            fixture
                                .open(target)
                                .unwrap_or_else(|err| panic!("cannot open {name} fixture: {err}"))
                        });
                        let state =
                            state.get_or_init(|| fixture.prepare(target, phase as i32, simd, rust));
                        let once = state.once.expect("pinned repeated operation");
                        b.iter_custom(|iters| {
                            (0..iters)
                                .map(|_| {
                                    Duration::from_secs_f64(black_box(unsafe { once(state.data) }))
                                })
                                .sum()
                        });
                    });
                }
                group.finish();
            }
        }
    }
    criterion.final_summary();
    Ok(())
}
