use super::*;

/// A null-desc SRV (view format 0) of a placed R9G9B9E5 texture over an R32_UINT UAV's memory asks
/// the alias owner for DXGI 67, so `cast_or_default_view` casts; it used to fall to the owner's
/// R32_UINT view with no "cast was refused" line (b13). Explicit formats and other planes stay.
#[test]
fn an_inherited_view_of_a_written_alias_is_the_placed_resources_format() {
    assert_eq!(alias_view_dxgi_with(true, 0, 67, Plane::Default), 67);
    assert_eq!(alias_view_dxgi_with(true, 26, 67, Plane::Default), 26, "explicit SRV format kept");
    assert_eq!(alias_view_dxgi_with(false, 0, 67, Plane::Default), 0, "VICTORY_ALIAS_INHERIT=0 = old");
    assert_eq!(alias_view_dxgi_with(true, 0, 67, Plane::Stencil), 0, "planes keep their own view");
    let e5 = victory_vulkan::format::from_console(67).expect("DXGI 67");
    let r32 = victory_vulkan::format::from_console(42).expect("DXGI 42");
    assert!(victory_vulkan::format::view_format_compatible(r32, e5), "castable on a MUTABLE R32_UINT UAV");
}
