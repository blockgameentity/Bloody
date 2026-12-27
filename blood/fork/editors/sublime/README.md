# Blood for Sublime Text

Syntax highlighting (`source.blood`) for `.blood` files in Sublime Text (and TextMate), generated from [`editors/textmate/blood.tmLanguage.json`](../textmate/blood.tmLanguage.json) as a legacy `.tmLanguage` XML plist with `fileTypes: ["blood"]`.

Language server support (`blood lsp`) is planned for a follow-up release; this directory provides syntax highlighting only.

## Install

Copy or symlink `blood.tmLanguage` into your Sublime Text `Packages/User/` folder:

- **macOS:** `~/Library/Application Support/Sublime Text/Packages/User/`
- **Linux:** `~/.config/sublime-text/Packages/User/`
- **Windows:** `%APPDATA%\Sublime Text\Packages\User\`

For example, from the repository root on macOS:

```sh
mkdir -p "$HOME/Library/Application Support/Sublime Text/Packages/User"
ln -sf "$(pwd)/editors/sublime/blood.tmLanguage" \
  "$HOME/Library/Application Support/Sublime Text/Packages/User/Blood.tmLanguage"
```

Open any `.blood` file and Sublime Text selects **Blood** automatically.

## Regenerating

`editors/textmate/blood.tmLanguage.json` is the single authoring copy. Whenever you edit it, regenerate `editors/sublime/blood.tmLanguage` (dropping `$schema` and inserting `fileTypes: ["blood"]` after `scopeName`) and verify with `blood test -k 'editor drift' compiler/syntax/editor_drift_tests.blood` (and `plutil -lint editors/sublime/blood.tmLanguage` on macOS):

```sh
python3 -c '
import json, plistlib
src = json.load(open("editors/textmate/blood.tmLanguage.json", encoding="utf-8"))
out = {}
for k, v in src.items():
    if k == "$schema": continue
    out[k] = v
    if k == "scopeName": out["fileTypes"] = ["blood"]
open("editors/sublime/blood.tmLanguage", "wb").write(plistlib.dumps(out, fmt=plistlib.FMT_XML, sort_keys=False))
'
```
