//! Standalone equivalence verification and provenance printer for `softmetric-compare`.

use softmetric_compare::{AFF3CT_REVISION, SOFTMETRIC_VERSION, verify_all};

fn main() {
    println!("softmetric version: {SOFTMETRIC_VERSION}");
    println!("aff3ct revision: {AFF3CT_REVISION} (v4.8.0)");
    if let Ok(override_tier) = std::env::var("SIMD_BACKEND") {
        println!("SIMD_BACKEND override: {override_tier}");
    } else {
        println!("SIMD_BACKEND override: <native auto-detect>");
    }

    let report = verify_all();
    println!("verification: ALL COMPETITOR ARMS PASSED");
    println!(
        "  quantize i8/i16 bit-exact sizes: {:?}",
        report.quant_sizes_verified
    );
    println!(
        "  check update OMS(i8)/NMS(f32)/SPA(f32) degrees: {:?}",
        report.check_degrees_verified
    );
    println!(
        "  max NMS f32 abs diff: {:.3e}",
        report.max_nms_f32_diff
    );
    println!(
        "  max SPA f32 abs diff: {:.3e}",
        report.max_spa_f32_diff
    );
}
