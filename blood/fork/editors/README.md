# Editor support for Blood

Syntax grammars and editor extensions for Blood.

| Editor | What you get | How to set it up |
| --- | --- | --- |
| VS Code, Cursor, Windsurf, VSCodium | Highlighting, auto-closing brackets and quotes, toggling `//` comments, brace indentation; in VS Code also breakpoints | [Package the extension and install it](textmate/README.md#install). For VS Code, there's also a [debugger setup](textmate/README.md#debug-a-program) |
| Zed | Highlighting, auto-closing brackets and quotes, toggling `//` comments, indentation, outline | In Zed, run **zed: install dev extension** and choose `editors/zed/` in a checkout of this repository |
| Neovim | Highlighting, folds, indentation, toggling `//` comments, language server | [Install the plugin and the parser](nvim/README.md) |
| Sublime Text | Highlighting | [Copy one file](sublime/README.md#install) |

`blood lsp` is the language server. It runs over stdin and stdout, shows errors while you type, and answers hover, go to definition, symbols and folding. Completion, rename and find references aren't there yet. So far only the Neovim page shows how to start it.

The rest of this page is for working on the grammars.

## Layout

| Path | Purpose |
| --- | --- |
| `editors/tree-sitter/` | Tree-sitter grammar (`grammar.js`), hand-written external scanner (`src/scanner.c`), and queries (`queries/*.scm`). Generated parser artifacts (`src/parser.c`, ABI 15) live in [`anomalyco/tree-sitter-blood`](https://github.com/anomalyco/tree-sitter-blood). |
| `editors/textmate/` | TextMate grammar (`source.blood` in `blood.tmLanguage.json`), `language-configuration.json`, VS Code extension manifest (`package.json`), `README.md`, and `LICENSE`. |
| `editors/sublime/` | Sublime Text XML plist grammar (`blood.tmLanguage`, generated from `editors/textmate/blood.tmLanguage.json` with `fileTypes: ["blood"]`) and `README.md`. |
| `editors/zed/` | Zed extension (`extension.toml`) and language configuration (`languages/blood/`). The `*.scm` query files are plain byte-identical copies of `editors/tree-sitter/queries/`. |
| `editors/nvim/` | Neovim filetype detection (`ftdetect/blood.lua`), settings (`ftplugin/blood.lua`), indentation (`indent/blood.lua`, `lua/blood/indent.lua`), queries (`queries/blood/`), and `nvim-treesitter` and `blood lsp` setup instructions (`README.md`). |

## Tree-sitter

`editors/tree-sitter/` stores the authoring grammar (`grammar.js`), hand-written external scanner (`src/scanner.c`), and queries (`queries/*.scm`). The generated parser artifacts (`src/parser.c`, `src/grammar.json`, `src/node-types.json`, and `src/tree_sitter/*.h`, ABI 15) are gitignored here and published to [`https://github.com/anomalyco/tree-sitter-blood`](https://github.com/anomalyco/tree-sitter-blood) so editors such as Zed and Neovim can compile the parser directly with a C compiler.

After editing `editors/tree-sitter/grammar.js`, regenerate and verify locally inside `editors/tree-sitter/` (with `tree-sitter-cli` installed, or `bunx tree-sitter-cli`):

```sh
npx tree-sitter generate
npx tree-sitter parse -q -s ../../compiler/syntax/*.blood
```

### Query sync rule

`editors/tree-sitter/queries/*.scm` is the single authoring copy. Whenever you edit a query there, copy it verbatim into `editors/zed/languages/blood/`, and `highlights.scm` also into `editors/nvim/queries/blood/` (plain copies rather than symlinks, for cross-platform compatibility), and verify zero diff:

```sh
diff -ru editors/tree-sitter/queries/ editors/zed/languages/blood/ --exclude=config.toml
diff editors/tree-sitter/queries/highlights.scm editors/nvim/queries/blood/highlights.scm
```

`folds.scm` exists only for Neovim, which takes its indentation from `editors/nvim/lua/blood/indent.lua` instead of `indents.scm`.

### Known deviations

- **Newline leniency.** Blood treats newlines as statement separators. Whitespace stays in `extras`, while `src/scanner.c` enforces the compiler's line-break guards for line-leading `[`, `(`, closure-header `{` (for paren-less trailing-block calls), `.Variant`, and `.{` (including generic calls and applied member accesses), so comma-less `match` arms, list literals, inferred struct literals, and line-leading closure blocks do not merge into the previous line while multiline `.method()` chains keep working. Other line-leading `-`, `|`, and `{` remain lenient.
- **Contextual identifiers.** `_ident` covers Blood's contextual words (`ContextWord`, `view`, `dyn`, and `ExprHead` forms), and declaration/field/label positions also accept `r#` raw identifiers.
- **Standalone generic-applied expressions.** Bare applied values (`Option.None<E>`, `worker<u64>`) parse as `applied_expr`, with `prec.dynamic(1)` on `type_arguments` so an outer generic with `k` nested type-argument lists scores `k + 1` (or `k + 2` for `applied_member_expr`) over a `binary_expr` fork's `k`. The scanner's zero-width `_applied_end` guard mirrors `type_scan_close_step` (`compiler/syntax/parse/expr/type_args.blood`) before `)`, `]`, `}`, `,`, `;`, EOF, or a newline that does not continue a `MEMBER_DOT` chain (so `Option.None<u64>\nlet b = 1` and `foo(a < b<T>, c > d)` stay separate, while `Option.None<u64>\n.map(f)` stays a member chain). A negative-precedence branch guarded by zero-width `_applied_lbrace` keeps same-line `{` headers (`if f<T> { a }`, `match f<T> { ... }`) working while leaving calls (`f<T>(...)`), members (`f<T>.x`), constructors (`T<U> { ... }`), paren-less trailing-closure calls (`f<T> { x => ... }`), and same-line `<` / `>` comparisons (`a < b > c`, `f(a < b, c > d)`, `foo(i < n, a < b, c > d, x < y >> 1)`) ahead.
- **Paren-less trailing-block calls.** `call_block_expr` accepts explicit calls (`f(...) { ... }` or `f<T>(...) { ... }`) with any block or a trailing pipe closure whose first parameter is typed (`f(...) |x: T| ...`, keeping `f(...) | x | y` as bitwise OR), as well as paren-less calls (`x.with { b => ... }`, `Mod<T>.run { x => ... }`, `xs.map<T> { x => ... }`, `f { x => ... }`, `f<T> { x => ... }`) when the same-line `{` opens a brace-closure header (`=>`). Struct literals (`S { field: expr }`), headerless blocks (`x.with { 1 }`), and line-leading blocks (`x.with\n{ b => ... }`) stay separate, and enclosing header blocks keep priority over a paren-less call when followed by another block. Unlike `compiler/syntax/parse/expr.blood`, unparenthesized paren-less calls inside `if`/`while`/`for`/`match` headers, `prop ... where` guards, or `requires`/`ensures` clauses are still accepted when followed by an operator or suffix (e.g. `if x.with { a => 1 } && y { 2 }`) or when the surrounding form forces a call with no operator following (e.g. `if f<T> { a => 1 } { 2 }` or `if x.with { a => 1 } { 2 } else { 3 }`). Scanner lookahead caps nesting depth at 64 and lookahead length at 4096 advances.
- **Block string interpolation in Tree-sitter.** `block_string` is still scanned as a single flat token in Tree-sitter (deferred to scanner work); the TextMate grammar highlights escapes, `$$`, and nested `${...}` inside `"""` blocks.

## TextMate / VS Code

`editors/textmate/` is a standalone VS Code extension providing `source.blood` highlighting (`blood.tmLanguage.json`) and bracket/comment rules (`language-configuration.json`). It also works in Cursor, Windsurf, VSCodium, and any TextMate-compatible highlighter (such as Shiki).

See [editors/textmate/README.md](./textmate/README.md) for how to package it as a `.vsix` or link it.

## Sublime Text

`editors/sublime/blood.tmLanguage` is a legacy `.tmLanguage` XML plist derived from `editors/textmate/blood.tmLanguage.json` with `fileTypes: ["blood"]` (checked for drift by `compiler/syntax/editor_drift_tests.blood`). See [editors/sublime/README.md](./sublime/README.md) for installation and regeneration steps.

## Zed

`editors/zed/extension.toml` points `[grammars.blood]` at `https://github.com/anomalyco/tree-sitter-blood`, which holds the generated `src/parser.c` at its repository root. Language server configuration (`blood lsp`) is planned for a follow-up release; this extension provides syntax highlighting and language configuration only.

### SHA-pinning flow

Whenever the grammar changes:

1. Merge the change to `dev`. The `.github/workflows/sync-tree-sitter.yml` workflow regenerates `src/parser.c` and pushes the updated grammar to `https://github.com/anomalyco/tree-sitter-blood` (or regenerate locally with `npx tree-sitter generate` and update the mirror manually if needed).
2. In a follow-up commit, bump `rev` in `editors/zed/extension.toml` to that new 40-character commit SHA.

To test locally in Zed:

1. Regenerate `src/parser.c` locally with `npx tree-sitter generate` and commit it in a local clone of `tree-sitter-blood` (or a scratch git repository containing `editors/tree-sitter/`).
2. Temporarily set `repository` in `editors/zed/extension.toml` to that local repository's `file://` URL and `rev` to the commit containing `src/parser.c`.
3. In Zed, run **zed: install dev extension** and select `editors/zed/`.

## Neovim

See [editors/nvim/README.md](./nvim/README.md) for filetype detection, indentation, `nvim-treesitter` registration, and `blood lsp` setup.

After a change to the indentation, run its test. CI doesn't have Neovim, so nothing else runs it:

```sh
nvim --clean --headless --cmd 'set rtp^=editors/nvim' -l editors/nvim/test/indent.lua
```
