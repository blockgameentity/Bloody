/// DLLs the host or our runtime provide are never taken from the title.
///
/// On a host with no `System32` to pass through to, [`HostPolicy`] allows
/// nothing, so every DLL the runtime does not serve comes from the title's
/// own folder — which is the right answer there and the same rule here.
pub(super) fn title_dll(host: &victory_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !victory_hle::registry().iter().any(|m| m.serves(dll))
}

/// Binds imports of the title's acceleration-structure builder to the
/// wrappers that answer its compacted-size queries, when they are on.
#[cfg(any(windows, target_arch = "x86_64"))]
pub(super) struct BuilderWatch<'a>(pub &'a dyn victory_loader::ImportResolver);

#[cfg(any(windows, target_arch = "x86_64"))]
impl victory_loader::ImportResolver for BuilderWatch<'_> {
    fn resolve(&self, dll: &str, symbol: &victory_pe::ImportSymbol) -> victory_loader::Resolution {
        use victory_loader::{Provenance, Resolution};
        let found = self.0.resolve(dll, symbol);
        if let Resolution::Found {
            address,
            provenance: Provenance::Title,
        } = found
            && dll.eq_ignore_ascii_case("XboxBvhBuilder.dll")
            && let victory_pe::ImportSymbol::Name { name, .. } = symbol
            && let Some(wrapper) = victory_hle::dxr::hook(name, address)
        {
            return Resolution::Found {
                address: wrapper,
                provenance: Provenance::Title,
            };
        }
        found
    }
}

/// The DLLs among `imported` (the main image's static imports) that must
/// come from the title's folder (`wanted`) but were not mapped from it:
/// none of their imports can be bound. Each named once, case ignored.
pub(super) fn absent_title_dlls(
    imported: &[&str],
    mapped: &[&str],
    wanted: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

/// Whether `dll` is a name the *system* provides, which a title never ships.
///
/// The distinction is what makes the missing-DLL check useful: a title's own
/// libraries sit beside its executable, and everything else — the API sets,
/// `KERNEL32`, `ADVAPI32`, the UCRT, the console's runtime — is the platform's.
/// A check that counted platform names as the title's would refuse every run
/// whose platform surface is not complete yet, and say "the package is
/// incomplete" about a package that is fine.
#[cfg_attr(windows, allow(dead_code))]
pub(super) fn system_dll(dll: &str) -> bool {
    let name = dll.to_ascii_lowercase();
    const PREFIXES: &[&str] = &[
        "api-ms-win-",
        "ext-ms-win-",
        "kernel32",
        "kernelbase",
        "advapi32",
        "bcrypt",
        "crypt32",
        "combase",
        "comctl32",
        "d3d",
        "dxgi",
        "dxcore",
        "dwmapi",
        "gdi32",
        "iphlpapi",
        "mf",
        "msvcp",
        "msvcrt",
        "mscoree",
        "ntdll",
        "ole32",
        "oleaut32",
        "powrprof",
        "propsys",
        "rpcrt4",
        "sechost",
        "setupapi",
        "shcore",
        "shell32",
        "shlwapi",
        "ucrtbase",
        "user32",
        "userenv",
        "uxtheme",
        "vcruntime",
        "version",
        "winhttp",
        "wininet",
        "winmm",
        "wintrust",
        "ws2_32",
        "wsock32",
        "xaudio",
        "xinput",
        "xmllite",
        "xapobase",
        "xapitrailer",
        "xapu",
        "xcurl",
        "xgameruntime",
        "xmem",
        "xaudio2",
        "x3daudio",
        "xbox",
        "opengl32",
        "dsound",
        "dinput",
        "hid",
        "cfgmgr32",
        "wldap32",
        "dbghelp",
        "psapi",
        "ncrypt",
        "dnsapi",
        "wtsapi32",
        "sensapi",
        "xmllite",
    ];
    PREFIXES.iter().any(|prefix| name.starts_with(prefix))
}

#[cfg(test)]
mod absent_tests {
    use super::absent_title_dlls;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        // The host provides kernel32, our runtime d3d12_xs; the rest are the
        // title's own (#930: the four DLLs beside the executable missing).
        let wanted = |dll: &str| {
            !["KERNEL32.dll", "d3d12_xs.dll"]
                .iter()
                .any(|h| h.eq_ignore_ascii_case(dll))
        };
        let imported = [
            "KERNEL32.dll",
            "d3d12_xs.dll",
            "XboxBvhBuilder.dll",
            "MSVCP140.dll",
            "Bink2Scarlett.dll",
            "xboxbvhbuilder.dll",
        ];
        let mapped = ["msvcp140.dll"];
        assert_eq!(
            absent_title_dlls(&imported, &mapped, &wanted),
            ["XboxBvhBuilder.dll", "Bink2Scarlett.dll"]
        );
    }

    #[test]
    fn a_complete_package_has_nothing_absent() {
        let wanted = |dll: &str| dll.starts_with("Title");
        assert!(absent_title_dlls(&["Title.dll", "Host.dll"], &["TITLE.DLL"], &wanted).is_empty());
        assert!(absent_title_dlls(&[], &[], &wanted).is_empty());
    }
}
