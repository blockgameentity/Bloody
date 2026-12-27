# Changelog

## 0.1.3 — 2026-12-15

- `system()` and closing a pipe return 256 plus the signal number when the command is killed by a signal, like other awks.
- Faster register loops, field projection and character-class `gsub`.

## 0.1.0 — 2026-12-10

- Run awk programs from the command line or from one or more files with `-f`. Use `-F` to
  set the field separator and `-v` to assign variables before `BEGIN`.
- Field and record separators support regular expressions. Character operations decode UTF-8
  in UTF-8 locales and treat each byte as one character in the C and POSIX locales.
- `-safe` disables output redirection, pipes and `system()`.
