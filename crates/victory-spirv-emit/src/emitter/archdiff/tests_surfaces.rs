//! Census of the pixel / mesh programs that draw the G-buffer and the forward-lit surfaces, against the
//! console semantics vodka's replacements spell out (`docs/vodka-rules.md`, "G-buffer and surface programs").
//!
//! `ARCHDIFF_SURF=<name substring>[,<substring>...] ARCHDIFF_STAGE=ps|ms scripts/shell cargo nextest run -p victory-spirv-emit surfaces_census --no-capture`
//! prints per program (up to `ARCHDIFF_SURF_MAX`, default 40): translation + validation at host wave 32 and
//! counts of the instruction classes the claims are about (f16 interpolation, `image_get_lod`, quad swaps
//! (DPP quad_perm / `ds_swizzle`), `s_wqm`, exec writes before samples, exports by target).

use std::collections::BTreeMap;

use super::archive;

#[test]
fn surfaces_census() {
    let (Some(data), Ok(want)) = (archive::open(), std::env::var("ARCHDIFF_SURF")) else { return };
    let max: usize = std::env::var("ARCHDIFF_SURF_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    for filter in want.split(',') {
        for e in archive::compute(&data, filter, max) {
            let p = &e.program;
            let list = victory_shader::gfx10::decode(&p.code).unwrap_or_default();
            if std::env::var_os("ARCHDIFF_SURF_DIS").is_some() {
                for i in &list {
                    println!("  {:#06x} {}", i.offset, i.text(p.wave64));
                }
            }
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for i in &list {
                let n = i.name().unwrap_or("");
                let key = match n {
                    "v_interp_p2_f16" | "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_mov_f32" | "image_get_lod" | "s_wqm_b32"
                    | "s_wqm_b64" | "ds_swizzle_b32" | "s_sendmsg" | "v_cvt_pkrtz_f16_f32" | "v_cvt_u32_f32" | "v_cvt_i32_f32" | "v_rcp_f32" => n.to_owned(),
                    _ if n.starts_with("exp") => n.to_owned(),
                    _ if i.text(p.wave64).contains("quad_perm") => "dpp quad_perm".to_owned(),
                    _ if i.text(p.wave64).contains("row_") => "dpp row".to_owned(),
                    _ if n.starts_with("image_gather") => "image_gather".to_owned(),
                    _ => continue,
                };
                *counts.entry(key).or_default() += 1;
            }
            let tr = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                victory_shader::emit::with_host_max_wave(32, || victory_shader::emit::with_program(&e.hash, || crate::driver::translate_program(p)))
            }));
            let res = match tr {
                Ok(Ok(t)) => {
                    if let Ok(d) = std::env::var("ARCHDIFF_SURF_SPV") { let _ = std::fs::write(format!("{d}/{}.spv", e.hash), &t.spirv); }
                    match crate::validate::validate(&t.spirv) {
                        crate::validate::Validity::Invalid(m) => format!("INVALID {m}"),
                        _ => format!("ok {} words", t.spirv.len() / 4),
                    }
                },
                Ok(Err(er)) => format!("REFUSED {}", er.to_string().lines().next().unwrap_or("")),
                Err(_) => "PANIC".into(),
            };
            println!("{} {} {:?} w{} code {} | {res} | {counts:?}", e.hash, e.name, p.stage, if p.wave64 { 64 } else { 32 }, p.code.len());
        }
    }
}
