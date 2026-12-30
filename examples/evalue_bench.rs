//! Compare isolated arithmetic on pre-existing scores. No sequence search.
//! cargo run --release --features cuda --example evalue_bench
use anyhow::{ensure, Result};
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};
use gpublast::{
    align::Scoring,
    evalue::{blosum62, Nucleotide},
};
use std::{hint::black_box, time::Instant};

const PROGRAM: &str = r#"
extern "C" __global__ void statistics(
        const int *scores, const int *lens, double *out, const int n,
        const double lambda, const double lnK, const double scale, const int protein) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int raw = scores[i];
    double bits = (lambda * raw - lnK) / log(2.0);
    double le = scale - lambda * (raw & ~1);
    if (protein) {
        double y = raw, m = 360, s = lens[i];
        double mean = 1.9*y + 24*(0.7916-1.9);
        double sd = sqrt(fmax(2*42.6028/lambda, 42.6028*y + 24*(4.96466-42.6028)));
        double sigma = fmax(2*43.6362/lambda, 43.6362*y + 24*(4.96466-43.6362));
        double x = (m - mean)/sd, z = (s - mean)/sd;
        double px = erfc(-x / sqrt(2.0))*0.5, pz = erfc(-z / sqrt(2.0))*0.5;
        double a = (m-mean)*px + sd*0.3989422804014327*exp(-0.5*x*x);
        double b = (s-mean)*pz + sd*0.3989422804014327*exp(-0.5*z*z);
        le = log((a*b + sigma*px*pz) * (scale/s)) + lnK - lambda*y;
    }
    out[i*3] = bits;
    out[i*3+1] = exp(le);
    out[i*3+2] = le / log(10.0);
}
"#;

fn median(mut step: impl FnMut() -> Result<()>) -> Result<f64> {
    let mut times = Vec::new();
    for _ in 0..11 {
        let start = Instant::now();
        step()?;
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[5])
}

fn main() -> Result<()> {
    // This example compares a fresh kernel with host math, including on
    // embedded builds. Source builds and this benchmark need NVRTC.
    ensure!(
        unsafe {
            cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
        },
        "the benchmark requires CUDA and NVRTC"
    );
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let function = ctx
        .load_module(compile_ptx(PROGRAM)?)?
        .load_function("statistics")?;
    let model = Nucleotide::new(
        Scoring {
            gap_open: 7,
            ..Default::default()
        },
        true,
        360,
        119_667_750,
        7,
    )?;
    let (lambda, lnk, even) = model.parameters();
    ensure!(even);
    println!(
        "task\thits\trust_us\trust_lut_us\tcuda_resident_us\tcuda_roundtrip_us\tmax_log10_error"
    );
    for protein in [0i32, 1] {
        let (l, k, scale) = if protein == 1 {
            (0.267, 0.041f64.ln(), 16_000_000.0)
        } else {
            (lambda, lnk, model.effective_space().ln() + lnk)
        };
        for n in [10usize, 100, 1000, 10_000, 100_000, 1_000_000] {
            // Fixed workload, 300 scores. Lengths vary independently of scores.
            let scores: Vec<i32> = (0..n).map(|i| 20 + (i * 193 % 300) as i32).collect();
            let lens: Vec<i32> = (0..n).map(|i| 100 + (i * 117 % 1403) as i32).collect();
            let mut rust = vec![0.; n * 3];
            let mut gpu = vec![0.; n * 3];
            let mut s = stream.clone_htod(&scores)?;
            let mut a = stream.clone_htod(&lens)?;
            let mut o = stream.alloc_zeros::<f64>(3 * n)?;
            let count = n as i32;
            let mut launch = |transfer| -> Result<()> {
                if transfer {
                    stream.memcpy_htod(&scores, &mut s)?;
                    if protein == 1 {
                        stream.memcpy_htod(&lens, &mut a)?;
                    }
                }
                let mut b = stream.launch_builder(&function);
                b.arg(&s)
                    .arg(&a)
                    .arg(&mut o)
                    .arg(&count)
                    .arg(&l)
                    .arg(&k)
                    .arg(&scale)
                    .arg(&protein);
                // SAFETY: n i32 inputs and 3*n f64 outputs, matching the checked kernel extent.
                unsafe {
                    b.launch(LaunchConfig::for_num_elems(n as u32))?;
                }
                if transfer {
                    stream.memcpy_dtoh(&o, &mut gpu)?;
                }
                stream.synchronize()?;
                Ok(())
            };
            launch(true)?;
            let resident = median(|| launch(false))?;
            let roundtrip = median(|| launch(true))?;
            let host = median(|| {
                for ((out, &v), &len) in rust
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(&scores)
                    .zip(&lens)
                {
                    let e = if protein == 1 {
                        blosum62(v as i64, 360, len as usize, scale as u64)
                    } else {
                        model.estimate(v as i64)
                    };
                    out.copy_from_slice(&[e.bitscore, e.evalue, e.log10_evalue]);
                }
                black_box(&rust);
                Ok(())
            })?;
            let mut max_err: f64 = 0.;
            for (i, (&r, &g)) in rust.iter().zip(&gpu).enumerate() {
                ensure!(
                    (r - g).abs() <= 1e-10 * r.abs().max(1e-200),
                    "mismatch at {i}: {r} vs {g}"
                );
                if i % 3 == 2 {
                    max_err = max_err.max((r - g).abs());
                }
            }
            let table = if protein == 0 {
                // Include table setup in each run. The example's raw scores fit this table.
                let mut out = vec![0.; 3 * n];
                let lut = median(|| {
                    let values: Vec<_> = (0..320).map(|v| model.estimate(v)).collect();
                    for (dest, &v) in out.as_chunks_mut::<3>().0.iter_mut().zip(&scores) {
                        let e = values[v as usize];
                        dest.copy_from_slice(&[e.bitscore, e.evalue, e.log10_evalue]);
                    }
                    black_box(&out);
                    Ok(())
                })?;
                ensure!(out == rust);
                format!("{lut:.3}")
            } else {
                "-".into()
            };
            let name = if protein == 1 { "protein" } else { "blastn" };
            println!(
                "{name}\t{n}\t{host:.3}\t{table}\t{resident:.3}\t{roundtrip:.3}\t{max_err:.3e}"
            );
        }
    }
    Ok(())
}
