# blood-suggest

`blood-suggest` tries up to four local names in a temporary copy of your project. It suggests
one only if that edit checks and passes every test that reaches the definition, and no other
candidate does. You decide whether to edit the file.

For example, put this in `src/shop.blood` in a package named `shop`:

```blood
namespace shop;

pub fn total(net: u64, tax: u64) -> u64 { net + $extra }

test "taxed"  { assert total(90, 10) == 100 }
test "exempt" { assert total(15, 0) == 15 }
```

```text
$ blood-suggest src/shop.blood
src/shop.blood · shop.total · $extra
  net  0/2 tests passed
  tax  2/2 tests passed
Replace $extra with tax
```

## Build with a current compiler

Run these commands from the repository root. The tool has its own workspace.

```sh
mkdir -p target
(cd tools/blood-suggest && blood build blood_suggest.main -o ../../target/blood-suggest)
```

If your compiler has no bundled standard library, run `blood build --std-store target/suggest-std`
from the repository root first. Set `BLOOD_STD_STORE` to that directory's absolute path for the
build and subsequent runs. Use `--blood PATH` to choose the compiler that tries each edit. It must
report test selection and coverage in its JSON output.

## What counts as a suggestion

Pass a relative path to a file with one bare named typed hole,
such as `$extra`. The tool reads the local names and their printed types from `blood --json check`.
For each matching name, it replaces only the reported byte range and checks the file again.
A moved variable fails here. For each edit that checks, `blood test --all-reaching` runs the
tests that call the definition, including indirect callers.

The tool looks for the nearest workspace above the file, even when you run it from outside
that workspace. Tests in sibling packages count. If there is no workspace, it uses the nearest
package. The copy includes uncommitted changes and fixtures. It skips `.git` and `.blood`,
refuses links and special files, and uses a separate store. It removes the copy on exit.

Use `--json` for the source span, attempts and decision. The exit code tells you what to do:

| Code | Result |
| --- | --- |
| 0 | One candidate passed. |
| 1 | No unique answer. Check the results for a tie, missing or incomplete tests, a failed edit or more than four matching names. |
| 2 | The input or compiler response could not be used. Read the error on stderr. |
