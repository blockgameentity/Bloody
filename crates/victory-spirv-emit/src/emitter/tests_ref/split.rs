//! One long test as several `#[test]`s: nextest runs each in a process of its own, so the parts run side by side.
//! Part `p` of `n` owns every case whose index is `p` modulo `n`.

/// Whether case `index` belongs to part `part` of `parts`.
pub(crate) fn mine(index: usize, part: usize, parts: usize) -> bool {
    index % parts == part
}

/// `split_tests!(run, PARTS: name = 0, name = 1, ...)`: one test a name, each calling `run(part, how many)`, and `PARTS`,
/// the part numbers that have a test (for [`assert_covers`]).
macro_rules! split_tests {
    ($run:ident, $parts:ident: $($name:ident = $part:literal),+ $(,)?) => {
        const $parts: &[usize] = &[$($part),+];
        $(
            #[test]
            fn $name() {
                $run($part, $parts.len());
            }
        )+
    };
}
pub(crate) use split_tests;

/// Every one of `cases` indices belongs to exactly one of the parts that have a test.
pub(crate) fn assert_covers(parts: &[usize], cases: usize) {
    for index in 0..cases {
        let owners = parts.iter().filter(|&&part| mine(index, part, parts.len())).count();
        assert_eq!(owners, 1, "case {index} of {cases} runs in {owners} parts of {parts:?}");
    }
}
