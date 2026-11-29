//! The table of everything we implement.

use std::sync::LazyLock;

use crate::modules;

/// One function we implement, under the name the title imports (`#n` for an
/// ordinal).
#[derive(Debug, Clone, Copy)]
pub struct HleExport {
    pub name: &'static str,
    pub address: usize,
}

/// A group of implementations and the DLL names they answer for.
#[derive(Debug)]
pub struct HleModule {
    /// Human-readable name, e.g. "kernel".
    pub name: &'static str,
    /// Lower-case DLL names served. A trailing `*` matches a prefix, which
    /// covers versioned API sets (`api-ms-win-core-libraryloader-l1-2-0.dll`).
    pub dlls: &'static [&'static str],
    pub exports: Vec<HleExport>,
}

impl HleModule {
    pub fn serves(&self, dll: &str) -> bool {
        let dll = dll.to_ascii_lowercase();
        self.dlls
            .iter()
            .any(|pattern| match pattern.strip_suffix('*') {
                Some(prefix) => dll.starts_with(prefix),
                None => dll == *pattern,
            })
    }
}

/// Declares an export whose Rust name equals the imported name.
#[macro_export]
macro_rules! hle_export {
    ($f:ident) => {
        $crate::HleExport {
            name: stringify!($f),
            address: $f as *const () as usize,
        }
    };
}

static REGISTRY: LazyLock<Vec<HleModule>> = LazyLock::new(modules::all);

/// All modules we implement.
pub fn registry() -> &'static [HleModule] {
    &REGISTRY
}

/// The exports, indexed by name once per process.
///
/// [`lookup`] runs for every import the title binds — hundreds per DLL, tens of
/// thousands in a run — and the linear scan it used to be was the difference
/// between binding being instant and being a second of a bring-up. `ahash` is
/// the right hash here: the keys are DLL and export names, which no attacker
/// chooses, so SipHash's collision resistance buys nothing and costs time.
static INDEX: LazyLock<ahash::AHashMap<&'static str, Vec<(&'static str, usize)>>> =
    LazyLock::new(|| {
        let mut index: ahash::AHashMap<&'static str, Vec<(&'static str, usize)>> =
            ahash::AHashMap::new();
        for module in registry().iter() {
            index
                .entry(module.name)
                .or_default()
                .extend(module.exports.iter().map(|e| (e.name, e.address)));
        }
        index
    });

pub(crate) fn lookup(dll: &str, name: &str) -> Option<usize> {
    // The modules that serve `dll` first, then the name in each: the DLL
    // decides which module is asked, and only that module's exports are
    // searched.
    for module in registry().iter().filter(|m| m.serves(dll)) {
        if let Some(found) = INDEX
            .get(module.name)
            .and_then(|exports| exports.iter().find(|(at, _)| *at == name))
        {
            return Some(found.1);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_names_are_unique_per_dll_pattern() {
        for module in registry() {
            let mut names: Vec<_> = module.exports.iter().map(|e| e.name).collect();
            names.sort_unstable();
            let before = names.len();
            names.dedup();
            assert_eq!(
                before,
                names.len(),
                "duplicate export in module {}",
                module.name
            );
        }
    }

    #[test]
    fn api_set_prefix_matching() {
        let m = HleModule {
            name: "t",
            dlls: &["api-ms-win-core-libraryloader-*"],
            exports: vec![],
        };
        assert!(m.serves("API-MS-WIN-CORE-LIBRARYLOADER-L1-2-0.dll"));
        assert!(!m.serves("api-ms-win-core-file-l1-1-0.dll"));
    }
}
