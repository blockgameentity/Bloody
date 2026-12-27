# `apps/bterm`

Standalone interactive terminal application (`bterm.main`, `namespace bterm`) hosting
[`pkg/ui/terminal`](../../pkg/ui/terminal/) in native `pkg/ui` windows with multi-window,
multi-tab, and resizable split-pane layouts, TOML configuration with live hot-reload and
Ghostty import, 42 built-in themes, custom monospace font family and metric tuning, native
glass/opacity support, command palette, tabbed settings modal, close confirmations, optional
drop-down Quick Terminal with global hotkey, real monospace font measurement, clipboard
copy/paste (with configurable terminal-initiated clipboard write policy), IME preedit/cursor updates, accessibility
flushing and polite overlay announcements, `pkg/ui/desktop` (`ui.desktop.open_url`,
`ui.desktop.reveal_file` for local `LinkTarget.File` clicks and config reveal, and
`ui.desktop.notify` / `ui.desktop.dismiss_notification` for `OSC 9`, `OSC 777;notify`, and
single- and multi-chunk `OSC 99` notifications plus `p=close`), `OSC 9;4` progress strips and
`OSC 22` grid pointer shapes, shell integration (`OSC 133` prompt marks and `OSC 7` /
`9;9` CWD tracking, enabled by default via `shell_integration = true`), Kitty graphics and custom-glyph GPU media sync (`sync_gpu_media` /
`release_gpu_media`, animation deadline wakeups), double-width IME cursor sizing,
pending-submit present retries, post-exit status banners, and optional headless 2x PNG capture.

## Building & running

```sh
blood build --dev bterm.main -o /tmp/bterm
/tmp/bterm
/tmp/bterm --demo
/tmp/bterm --dir ~/code --dark
/tmp/bterm --config ~/.config/bterm/config.toml
/tmp/bterm --light --cmd "ls -la"
/tmp/bterm --ws ws://127.0.0.1:4096/api/pty/<id>/connect --allow-insecure --allow-private-ips
/tmp/bterm --demo --headless-mode splits --screenshot /tmp/bterm-splits.png
/tmp/bterm --demo --headless-mode settings --screenshot /tmp/bterm-settings.png
/tmp/bterm --demo --headless-mode palette --screenshot /tmp/bterm-palette.png
/tmp/bterm --version
```

### CLI flags

- `--demo` — Show the static ANSI/Unicode/vector showcase (interactive or `--screenshot`)
- `--ws <url>` — Attach to a remote `/api/pty` WebSocket URL (single-pane mode)
- `--auth-env <var>` — Read the HTTP `Authorization` header value from `<var>` (requires `--ws`)
- `--allow-insecure` — Allow cleartext `ws://` (and `http://` resize) with `--ws`
- `--allow-private-ips` — Allow loopback/private IP addresses with `--ws`
- `--cmd <command>` — Run a non-empty shell command instead of the default/login shell (empty exits `2`)
- `--dir <path>` — Start the shell in the given working directory
- `--config <path>` — Load and save TOML configuration at `<path>` (interactive and `--demo`; `--ws` and non-demo `--screenshot` read only `clipboard_write`)
- `--dark` / `--light` — Override the configured theme with Blood Dark or Blood Light
- `--cols <n>` / `--rows <n>` — Target column/row count (default `100`x`30`; interactive windows resize after font measurement)
- `--screenshot <path>` — Render one headless 2x PNG and exit
- `--headless-mode <m>` — Initial view for `--demo --screenshot`: `terminal`, `settings`, `palette`, or `splits`
- `-V`, `--version` — Print version (`bterm 0.1.0`) and exit
- `-h`, `--help` — Print usage and exit

## Module map

| File | Prefix | Role |
|---|---|---|
| `args.blood` | `dm_` | Pure CLI parser, `VERSION`, `--auth-env` validator/resolver, and local-reveal/shell helpers |
| `notif.blood` | `dm_` | Pure `OSC 9`/`777` normalization and chunked `OSC 99` notification reassembly buffer |
| `themes.blood` | `bt_` | Pure 42-theme catalog and `light:`/`dark:` resolver |
| `layout.blood` | `ly_` | Pure arena-backed split-tree and tab workspace state machine keyed by stable IDs |
| `config.blood` | `cfg_` | Pure TOML config parser, comment-preserving editor, renderer, and Ghostty importer |
| `config_io.blood` | `cio_` | Filesystem persistence, atomic writes, change-polling reload, and Ghostty config discovery |
| `redact.blood` | `dm_` | Auth-header zeroization, stdio helpers, URL redaction, and HTTP/WS error formatting |
| `keymap.blood` | `km_` | Platform default bindings, user overrides, `HostEvent` matching, macOS hotkey mapping, and command-palette index/filter |
| `cli_cmds.blood` | `bt_` / `cli_` | Pure Ghostty-style `+` CLI info command parser and formatters (pending wiring into `args.blood`/`main.blood`) |
| `transport.blood` | `dm_` / `bt_` | Local PTY / remote WebSocket transport lifecycle, `OSC 7` CWD decoding, and shell-integration setup |
| `chrome.blood` | `bt_` / `ch_` | Pure declarative window chrome, tab bar, split view, command palette, settings modal, toasts, and confirm dialog |
| `inspector.blood` | `bt_insp_` | Pure Terminal Inspector snapshot model and overlay drawer (pending wiring into `main.blood`) |
| `worker.blood` | `dm_` / `bt_` | Single-pane threaded PTY worker (`dm_local_worker`) and multiplexed multi-pane PTY worker (`bt_mux_worker_main`) |
| `main.blood` | `dm_` / `bt_` | `bterm.main` entry point, multi-window/tab/split app host (`bt_run_app`), and single-pane host (`dm_run_single`) |

## Notes & limitations

- **Routing (`bt_run_app` vs `dm_run_single`):** interactive local sessions and `--demo` (both
  interactive and `--screenshot`, with `--headless-mode`) run the full multi-window, multi-tab,
  split-pane host (`bt_run_app`) backed by a single multiplexed `std.sys.Poll` PTY worker on
  Linux, macOS, and Windows (ConPTY pipes poll on the worker thread with 2 ms active / 10 ms idle
  timeouts and wake the UI via `blood_ui_post_event`, with an automatic inline polling fallback on
  single-worker pools, failed `Poll` setup, or inline-executed forks). `--ws` (keeping strict remote lockout:
  `allow_local_reveal = false` and no local Kitty `t=f`/`t=t`/`t=s` transfers) and `--cmd --screenshot`
  (non-demo `--screenshot`) runs use the dedicated single-pane runner (`dm_run_single`), which
  reads only `clipboard_write` from `--config` (or the default config path) and ignores other
  config settings.
- **Configuration & hot-reload:** by default `bterm` loads and saves its TOML config at
  `$XDG_CONFIG_HOME/bterm/config.toml` or `~/.config/bterm/config.toml` (`%APPDATA%\bterm\config.toml`
  on Windows), or the path passed to `--config`. Interactive edits in Settings persist via
  comment-preserving atomic updates (`cio_save_field`), and external edits are polled every
  500 ms. Headless `--demo --screenshot` runs without `--config` use `cfg_default()` for
  deterministic output.
- **Shell integration:** enabled by default (`shell_integration = true`; disable in Settings or
  `config.toml`). Stages hooks for Zsh, Bash, and Fish under the user cache directory (skipped when
  `HOME` is unset or empty) for `OSC 133` prompt marks and `OSC 7` / `9;9` CWD tracking.
- **Sizing (`--cols` / `--rows`):** interactive windows open hidden at an initial estimate,
  bind configured fonts, and call `Window.set_logical_size` once after measuring real monospace
  font metrics (applying `font_size`, `line_height`, `cell_width`, `padding_x`, and `padding_y`)
  so the PTY grid matches the requested dimensions. On macOS, windows use `tabbed: true` so
  `Cmd+W` is delivered to the app as `EV_KEY` to close panes/tabs instead of closing the window.
  On Windows, `bterm` links with `/SUBSYSTEM:WINDOWS` (attaching to the parent console only for
  `--help`, `--version`, parse and fatal startup errors, and `--screenshot` when stdio is not redirected), reserves a
  40 pt unified titlebar clear of the 138 pt host caption buttons with `HTCLIENT` cutouts for tabs
  and actions, and registers global Quick Terminal hotkeys via Win32 virtual key codes. A multi-size
  icon is staged at `assets/bterm.ico` for `Package.windows` once the pinned seed compiler advances
  past `v0.0.23`.
- **Exit behavior:** in the multi-pane host, a pane whose child exits with status `0` closes
  automatically (closing its tab if last, its window if last, and exiting when no windows remain).
  Non-zero exits keep the pane open with an inline status banner until `Enter`, `Space`, or the
  close-pane shortcut. When started with `--cmd <command>` and that initial command exits on its
  own (interactive or headless `--screenshot`), `bterm` propagates its exit code (`128 + signal`
  for signals `1..=127`, `1` for unknown or out-of-range non-zero codes) once closed; screenshot
  write failures exit `1`, and killing a still-running command on close or settle exits `0`.
- **Remote resize & auth (`--ws`):** on initial connect and debounced resize, `bterm` sends a
  best-effort 250 ms HTTP `PUT /api/pty/:ptyID` (when `pty_update_url_from_ws` matches) sharing
  `--allow-insecure` / `--allow-private-ips`. Pass `--auth-env <var>` to forward the exact HTTP
  `Authorization` header value from `<var>` on both the WebSocket upgrade handshake and HTTP
  resize requests; `bterm` rejects invalid names, unset/empty values, leading/trailing whitespace,
  and control bytes without printing the name or value, and best-effort zeroizes its own copy on
  close/error.
- **Password prompts, emoji icons & profiling:** local PTY sessions sample `line_mode()` every
  50 ms and enable `PaneState.set_password_input(true)` only for `LineMode.CanonicalNoEcho`.
  Color emoji `IconKind.Emoji` runs are gated on `Window.has_cap(ui.CAP_ICONS)`. In single-pane
  mode, set `BLOOD_BTERM_TRACE=1` (every 60 frames) or `<N>` (`2..1000`) for frame-pacing stats.
- **Screenshots (`--screenshot <path>`):** `--demo` renders and captures immediately (supporting
  `terminal`, `settings`, `palette`, and `splits`). For all other modes, `dm_run_single` polls
  the transport for up to 500 ms (2 s on Windows) until visible output settles for 80 ms or the
  session exits (extending while a DEC 2026 synchronized-output hold awaits publication or media
  syncs), drains up to 16 GPU media sync rounds, captures, and exits without appending the exit
  banner.
