use anyhow::Result;
use cudarc::driver::{CudaDevice, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::compile_ptx;
use image::{GrayImage, ImageReader};
use std::time::Instant;

const SOBEL_KERNEL_SRC: &str = r#"
__device__ __forceinline__ int sobel_sample(const unsigned char* in, int width, int height, int sx, int sy) {
    sx = min(max(sx, 0), width - 1);
    sy = min(max(sy, 0), height - 1);
    return (int) in[sy * width + sx];
}

extern "C" __global__ void sobel_kernel(const unsigned char* in, unsigned char* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int gx = -sobel_sample(in, width, height, x - 1, y - 1) - 2 * sobel_sample(in, width, height, x - 1, y) - sobel_sample(in, width, height, x - 1, y + 1)
             + sobel_sample(in, width, height, x + 1, y - 1) + 2 * sobel_sample(in, width, height, x + 1, y) + sobel_sample(in, width, height, x + 1, y + 1);
    int gy = -sobel_sample(in, width, height, x - 1, y - 1) - 2 * sobel_sample(in, width, height, x, y - 1) - sobel_sample(in, width, height, x + 1, y - 1)
             + sobel_sample(in, width, height, x - 1, y + 1) + 2 * sobel_sample(in, width, height, x, y + 1) + sobel_sample(in, width, height, x + 1, y + 1);

    float mag = sqrtf((float)(gx * gx + gy * gy));
    out[y * width + x] = (unsigned char) min(mag, 255.0f);
}
"#;

/// CPU reference implementation (mirrors cpuSobelEdge in the original C++ repo)
/// used here only to sanity-check that the CUDA-C++ Sobel logic we ported is
/// correct, independent of any GPU numerics.
fn cpu_sobel(gray: &[u8], width: i32, height: i32) -> Vec<u8> {
    let sample = |sx: i32, sy: i32| -> i32 {
        let sx = sx.clamp(0, width - 1);
        let sy = sy.clamp(0, height - 1);
        gray[(sy * width + sx) as usize] as i32
    };
    let mut out = vec![0u8; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let gx = -sample(x - 1, y - 1) - 2 * sample(x - 1, y) - sample(x - 1, y + 1)
                + sample(x + 1, y - 1)
                + 2 * sample(x + 1, y)
                + sample(x + 1, y + 1);
            let gy = -sample(x - 1, y - 1) - 2 * sample(x, y - 1) - sample(x + 1, y - 1)
                + sample(x - 1, y + 1)
                + 2 * sample(x, y + 1)
                + sample(x + 1, y + 1);
            let mag = ((gx * gx + gy * gy) as f32).sqrt();
            out[(y * width + x) as usize] = mag.min(255.0) as u8;
        }
    }
    out
}

fn main() -> Result<()> {
    // Input is the *blurred* grayscale image (gray -> Gaussian blur -> Sobel
    // is the original repo's pipeline order; edges_reference.png was produced
    // by running Sobel on blurred.png, not on the raw grayscale gray.png).
    let img = ImageReader::open("blurred_input.png")?.decode()?.to_luma8();
    let (width, height) = img.dimensions();
    let width = width as i32;
    let height = height as i32;
    let gray: Vec<u8> = img.into_raw();
    let n = (width * height) as usize;

    println!("Loaded blurred_input.png: {}x{} ({} px)", width, height, n);

    // --- GPU setup via cudarc (driver API + NVRTC runtime compile) ---
    let dev = CudaDevice::new(0)?;
    let ptx = compile_ptx(SOBEL_KERNEL_SRC)?;
    dev.load_ptx(ptx, "sobel_module", &["sobel_kernel"])?;
    let f = dev.get_func("sobel_module", "sobel_kernel").unwrap();

    let d_in = dev.htod_copy(gray.clone())?;
    let mut d_out = dev.alloc_zeros::<u8>(n)?;

    let block = (16u32, 16u32, 1u32);
    let grid = (
        ((width as u32) + block.0 - 1) / block.0,
        ((height as u32) + block.1 - 1) / block.1,
        1u32,
    );
    let cfg = LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
    };

    // Warmup launch (first launch pays JIT/context costs)
    unsafe {
        f.clone()
            .launch(cfg, (&d_in, &mut d_out, width, height))?;
    }
    dev.synchronize()?;

    // Timed launches. cudarc 0.12's driver module does not expose a
    // high-level CUevent wrapper (only raw FFI in `cudarc::driver::sys`),
    // so unlike the original C++ (which uses cudaEvent_t directly), timing
    // here is wall-clock around a synchronized launch loop: one
    // dev.synchronize() before the loop, N async launches back-to-back on
    // the default stream, then one synchronize() after — so per-launch
    // overhead (not queueing latency) dominates the average, closely
    // approximating what cudaEvent would measure for a kernel this cheap.
    const RUNS: u32 = 100;
    dev.synchronize()?;
    let batch_start = Instant::now();
    for _ in 0..RUNS {
        unsafe {
            f.clone()
                .launch(cfg, (&d_in, &mut d_out, width, height))?;
        }
    }
    dev.synchronize()?;
    let elapsed_ms = batch_start.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = elapsed_ms / RUNS as f64;

    println!(
        "cudarc Sobel kernel: {} runs, total {:.3} ms, avg {:.4} ms/run",
        RUNS, elapsed_ms, avg_ms
    );

    // Also measure a single-shot wall-clock launch+sync for comparison.
    let wall_start = Instant::now();
    unsafe {
        f.clone()
            .launch(cfg, (&d_in, &mut d_out, width, height))?;
    }
    dev.synchronize()?;
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    println!("Single launch+sync wall-clock: {:.4} ms", wall_ms);

    let gpu_out: Vec<u8> = dev.dtoh_sync_copy(&d_out)?;

    // --- Correctness check vs Rust CPU reference ---
    let cpu_out = cpu_sobel(&gray, width, height);
    let mut max_diff = 0i32;
    let mut num_diff = 0usize;
    for (a, b) in gpu_out.iter().zip(cpu_out.iter()) {
        let d = (*a as i32 - *b as i32).abs();
        if d != 0 {
            num_diff += 1;
        }
        if d > max_diff {
            max_diff = d;
        }
    }
    println!(
        "GPU vs Rust-CPU reference: {} / {} pixels differ, max abs diff = {}",
        num_diff, n, max_diff
    );

    // --- Correctness check vs original C++/CUDA reference output image ---
    if let Ok(ref_img) = ImageReader::open("edges_reference.png").map(|r| r.decode()) {
        let ref_img = ref_img?.to_luma8();
        if ref_img.dimensions() == (width as u32, height as u32) {
            let ref_raw = ref_img.into_raw();
            let mut max_diff_cpp = 0i32;
            let mut num_diff_cpp = 0usize;
            for (a, b) in gpu_out.iter().zip(ref_raw.iter()) {
                let d = (*a as i32 - *b as i32).abs();
                if d != 0 {
                    num_diff_cpp += 1;
                }
                if d > max_diff_cpp {
                    max_diff_cpp = d;
                }
            }
            println!(
                "GPU (cudarc) vs original C++/CUDA edges.png: {} / {} pixels differ, max abs diff = {}",
                num_diff_cpp, n, max_diff_cpp
            );
        } else {
            println!("Reference edges.png dimensions mismatch, skipping direct compare");
        }
    }

    let out_img = GrayImage::from_raw(width as u32, height as u32, gpu_out).unwrap();
    out_img.save("edges_rust_cudarc.png")?;
    println!("Wrote edges_rust_cudarc.png");

    Ok(())
}
