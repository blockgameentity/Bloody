# binfmt

Pure-Blood readers and writers for native toolchain binary formats (`caps: []`, zero `unsafe`, zero `.copy()`). Every read is bounds-checked and malformed input returns a typed refusal or `None`.

## Files

- `elf64.blood` — ELF64 and `ar` archives
- `macho64.blood`, `codesign.blood` — Mach-O 64 and ad-hoc code signatures
- `pe.blood` — PE32 / PE32+
- `dwarf_line.blood` — DWARF line tables
- `x86_isa_scan.blood` — x86-64 instruction scanning
- `endian.blood`, `patch.blood` — endian helpers and binary patching

## Tests

```sh
blood check pkg/binfmt/
blood test pkg/binfmt/
```
