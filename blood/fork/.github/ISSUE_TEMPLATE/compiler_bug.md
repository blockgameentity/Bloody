---
name: Compiler / Language Bug
about: Report a miscompile, crash, wrong diagnostic, or std/pkg bug in the Blood compiler
title: "[compiler] "
labels: bug, compiler
---

<!-- Security issue? Do not file it here. See .github/SECURITY.md. -->

**Version**
Output of `blood --version` (or the commit you built):

**Platform**
OS / architecture (e.g. macOS 15 arm64, Linux x86_64), and `clang --version` if codegen is involved:

**Minimal reproduction**
The smallest program that shows the bug. Start from `blood new repro` if that helps.

```blood
namespace repro;

pub fn main() -> u8 {
    0
}
```

**Command**
```sh
blood check   # or: blood test, blood build repro.main -o repro && ./repro
```

**Expected vs actual**
- Expected:
- Actual (full output, including the diagnostic code if there is one):

**Kind**
<!-- Delete what does not apply. -->
- Miscompile / wrong runtime result
- Compiler crash or hang
- Accepted code that should be rejected (ownership, types, capabilities)
- Rejected code that should be accepted, or a misleading diagnostic
- `std/` or `pkg/` bug
