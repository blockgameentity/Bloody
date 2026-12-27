# Blood for VS Code

Syntax highlighting (`source.blood`) and bracket/comment editing rules for the Blood programming language, backed by TextMate (`blood.tmLanguage.json`).

Works in VS Code, Cursor, Windsurf, and VSCodium.

## Features

- TextMate syntax highlighting for `.blood` files (keywords, contextual concurrency expressions, raw identifiers, scalars, nested `${...}` interpolation, line-aligned `"""` block strings, `r"..."`/`r#"..."#` raw strings, `b"..."`/`c"..."` literals, `0b`/`0o`/`0x` integer literals, attributes, and `//`/`///` comments).
- Auto-closing brackets and quotes, `//` line-comment toggling, and brace indentation rules.
- Breakpoints in `.blood` files, for a debugger extension ([setup](#debug-a-program)).
- No language server yet: the extension doesn't start `blood lsp`, so it shows no errors, hover text or definitions.

## Install

Both ways start in the root folder of a checkout of this repository.

### Package and install a `.vsix`

```sh
cd editors/textmate
bunx @vscode/vsce package --no-dependencies
code --install-extension blood-0.1.0.vsix
```

The extension has no dependencies. Without the flag, `vsce` looks for them with npm and fails if you don't have it.

Substitute `cursor`, `windsurf`, or `codium` for `code` as needed.

### Local symlink (development)

Start VS Code first. It only notices a new link in this folder while it's running.

```sh
ln -s "$(pwd)/editors/textmate" ~/.vscode/extensions/blood
```

Reload the editor window after creating the symlink.

### Using the grammar elsewhere (Shiki, etc.)

`blood.tmLanguage.json` is a standalone TextMate grammar with scope `source.blood` and can be loaded directly into Shiki or any compatible highlighter. For Sublime Text (which reads XML plist `.tmLanguage` files instead of JSON), see [`editors/sublime/`](../sublime/README.md).

## Debug a program

This extension lets you set breakpoints in `.blood` files. To run a program and stop at them in VS Code, also install [CodeLLDB](https://github.com/vadimcn/codelldb):

```sh
code --install-extension vadimcn.vscode-lldb
```

Open the folder that holds your program's `package.blood` and add two files to it. `.vscode/tasks.json` builds the program with its symbols:

```json
{
  "version": "2.0.0",
  "tasks": [
    {
      "label": "blood build",
      "type": "process",
      "command": "blood",
      "args": ["build", "--dev", "--symbols"],
      "problemMatcher": []
    }
  ]
}
```

`.vscode/launch.json` starts it. Replace `hello` with the name of the file that `blood build` writes:

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Debug",
      "type": "lldb",
      "request": "launch",
      "program": "${workspaceFolder}/hello",
      "args": [],
      "preLaunchTask": "blood build"
    }
  ]
}
```

Click to the left of a line number to set a breakpoint, then press F5. F11 steps into a function, F10 goes to the next line, and Shift+F11 returns to the caller.

Keep `--dev`. A release build merges small functions into their callers, so there may be nothing to step into.

The debugger can't show everything yet:

| In the program | In the debugger |
| --- | --- |
| Number, `bool` | Its value |
| Array, struct | Its items or fields |
| Slice, `Vec`, `Map` | Internal fields such as the length, but no list of items |
| `str`, tuple, enum (also `Option` and `Result`), `std.Box` | `<not available>` |
| Some variables, such as a loop variable over structs | Missing from the list |

In a `--dev` build, `dbg("$x")` prints `x` with the file and line, and you can still use `x` afterwards. It works for every type that has `std.Show`. `@derive(std.Show)` adds it to a struct or enum of your own.

Tested with Blood 0.0.22, VS Code 1.151 and CodeLLDB 1.12.3 on Linux x64, in a `--dev` build. On a Mac with Apple silicon, CodeLLDB's debugger passed the same steps without VS Code. It doesn't work on Windows yet, because `--symbols` writes no source lines there.

## License

MIT — see [LICENSE](./LICENSE).
