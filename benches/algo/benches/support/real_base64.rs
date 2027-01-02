//! Opt-in Criterion timings for an existing Base64 payload, not test vectors.
use criterion::{Criterion, Throughput};
use fairway::base64;
use fairytile::dispatch::{FORCE_AVX2, Tier};
use std::{env, error::Error, fs::File, hint::black_box, io::Read, path::Path, time::Duration};

const LIMIT: u64 = 8 * 1024 * 1024;

pub fn run(path: &Path) -> Result<(), Box<dyn Error>> {
    let isa = env::var("FAIRWAY_BENCH_ISA")?;
    match (isa.as_str(), Tier::best()) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX2", Tier::Avx2(_)) if FORCE_AVX2 => {}
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        ("AVX3_SPR", Tier::Avx512(_))
            if !FORCE_AVX2 && std::is_x86_feature_detected!("avx512fp16") => {}
        #[cfg(target_arch = "aarch64")]
        ("NEON", Tier::Neon(_)) => {}
        _ => return Err("benchmark ISA does not match host and Fairway dispatch policy".into()),
    }

    let mut input = Vec::new();
    File::open(path)?.take(LIMIT + 1).read_to_end(&mut input)?;
    if input.len() as u64 > LIMIT || input.len() < 64 {
        return Err("expected an existing payload between 64 B and 8 MiB".into());
    }
    let fixture = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("invalid fixture name")?;
    let encoded = base64::encode(&input);
    let mut decoded = vec![0; input.len()];
    assert_eq!(
        base64::decode_into(&encoded, &mut decoded)?,
        input.as_slice()
    );

    eprintln!(
        "fixture={fixture} bytes={} isa={isa} force_avx2={FORCE_AVX2} RUSTFLAGS={:?} CARGO_ENCODED_RUSTFLAGS={:?}",
        input.len(),
        env::var_os("RUSTFLAGS"),
        env::var_os("CARGO_ENCODED_RUSTFLAGS"),
    );
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2))
        .configure_from_args();
    let mut group = c.benchmark_group(format!("base64/real/{isa}/{fixture}"));
    let mut output = vec![0; encoded.len()];
    group.throughput(Throughput::Bytes(input.len() as u64));
    group.bench_function("encode", |b| {
        b.iter(|| {
            black_box(
                base64::encode_into(black_box(&input), black_box(&mut output))
                    .map(|bytes| bytes.len()),
            )
        })
    });
    group.throughput(Throughput::Bytes(encoded.len() as u64));
    group.bench_function("decode", |b| {
        b.iter(|| {
            black_box(
                base64::decode_into(black_box(&encoded), black_box(&mut decoded))
                    .map(|bytes| bytes.len()),
            )
        })
    });
    group.finish();
    c.final_summary();
    Ok(())
}
