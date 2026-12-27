# %TOOL% %VERSION% for Windows x86-64

%ABOUT%

This is a prebuilt Windows x86-64 (MSVC) console build: it links the Microsoft C runtime and
ships no MinGW or MSYS DLLs, so the archive runs on a stock Windows 10 or later install.

## Install

Unzip the archive anywhere and put `%TOOL%.exe` on your `PATH`.

## Check the build

    %TOOL%.exe --version

## Contents

- `%TOOL%.exe`
- `LICENSE`
- `THIRD-PARTY-NOTICES.md` (third-party component notices)
- `UNICODE-LICENSE.txt` (the Unicode data notice for the regex and text tables in the binary)

The archive's SHA-256 is published in https://anoma.ly/release/%TOOL%/cli/%CHANNEL%.json.
