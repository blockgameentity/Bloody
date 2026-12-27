<div align="center">

<img src="docs/assets/blood.svg" alt="Blood" width="320">

**一門快得離譜、能建構一切的語言。**

[官網](https://blood-lang.org) · [快速開始](#快速開始) · [指南](docs/guide/README.md) · [範例](examples/README.md)

</div>

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.zh.md">简体中文</a> |
  <a href="README.zht.md">繁體中文</a>
</p>

https://github.com/user-attachments/assets/57507bdd-90f0-4909-9957-9301376fa681

> [!WARNING]
> **Blood 目前處於早期 pre-alpha 階段，後續會有大量變動，在 1.0 之前不保證向下相容。**
> 所有權檢查器仍有[已知缺口](.github/SECURITY.md#what-blood-does-and-doesnt-protect)。密碼學與 TLS 實作尚未經過安全稽核。**請勿用於正式環境。**

Blood 是一門通用程式語言，可編譯為原生程式碼與 WebAssembly。

- **增量檢查。** `blood check` 會重複使用先前的結果，`blood test` 會略過結果不可能改變的測試。在 Blood 自身 360 萬行程式碼中，檢查一處編譯器函式的單行修改耗時約 0.2 秒。
- **易於測試。** 函式會列出自己使用的服務（如檔案系統或時鐘），因此測試可以替換這些服務。編譯器會在編譯期解析服務呼叫。
  - **基於屬性的測試（Property-based testing）** 會使用產生的輸入執行測試，並將失敗案例縮減為較小的範例。
  - **模型檢查（Model checking）** 使用 [`verify`](pkg/verify/) 函式庫，對有限模型的每一個可達狀態驗證某個條件。
- **記憶體安全。** Blood 在編譯期檢查所有權，沒有垃圾回收器，也沒有生命週期參數。
- **結構化併發。** 任務可以相互競速、平行執行，或設定時間限制。作用域會等待所有任務結束後才返回。
- **編譯期程式碼生成。** `@derive` 會產生 JSON、命令列與 HTTP 程式碼。
- **開箱即用。** 本儲存庫內建[原生 UI、SQL、HTTP 等更多函式庫](#開箱即用)。
- **小巧的 WebAssembly。** 我們的基準測試模組經 gzip 壓縮後，[比 Rust 版本小 25% 到 27%](bench/wasm/README.md#size)。

## 快速開始

在終端機中執行以下指令：

```sh
curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh &&
  sh install.sh
export PATH="$HOME/.blood/bin:$PATH"

blood new hello && cd hello
blood test
blood run
```

或者將這段提示詞貼給你的編碼 Agent：

```text
Set up Blood from https://github.com/anomalyco/blood and read its skill.
```

| 平台 | 環境需求 |
|---|---|
| macOS 15+（Apple Silicon） | Xcode Command Line Tools |
| Linux x86-64 | glibc 2.27+、Clang 16+，以及 Intel Haswell 或 AMD Zen CPU 或更新型號 |
| Linux arm64 | glibc 2.27+、Clang 16+，以及 AWS Graviton2 或 Raspberry Pi 5 CPU 或更新型號 |
| Windows 10/11 x86-64 | 實驗性支援，請參閱 [Windows 指南](docs/windows-bootstrap.md) |

若要為較舊的 CPU 建置，請設定 `BLOOD_CPU=generic`。WebAssembly 建置需要 `wasm-ld`。所有 `--target` 取值請見 [`docs/targets.md`](docs/targets.md)。

在 macOS 與 Linux 上，`blood update` 會安裝最新版本；若本機尚未安裝專案鎖定的編譯器版本，Blood 會自動下載。在 Windows 上，請重新執行安裝程式。Blood 不會傳送任何使用資料，也不會自行檢查更新。

從 v0.0.23 起，Blood 的快取不再放在專案目錄中，而是放在 `~/.cache/blood`（Windows 上為 `%LOCALAPPDATA%\blood\cache`）。如何移動、限制或清除快取，請參閱[快取說明](docs/compiler-workflow.md#the-cache)。

## 範例

將下方的範例貼到 `hello` 專案中 `main.blood` 的末尾，然後執行 `blood test`。

### 在測試中替換服務

`provide` 在此測試中為 `page_size` 提供一個記憶體檔案系統。

```rust
fn page_size() -> u64 needs { std.sys.Fs } {
    let text = std.sys.Fs.read_text("page_size.txt") ?? ""
    std.num.parse_u64(text.trim()) ?? 25
}

test "read the page size from a file" {
    provide { std.sys.MemFs } {
        std.sys.write_text("page_size.txt", "50\n")?
        assert page_size() == 50
    }
}
```

### 找出分頁錯誤

這個屬性測試會失敗，因為當最後一頁未滿時，`page_count` 會無條件捨去。

```rust
fn page_count(rows: u64) -> u64 { rows / 25 }

test "all rows fit on the pages" (seed: u64, mut random: std.Tape) {
    let rows = random.pick(1000)
    assert page_count(rows) * 25 >= rows
}
```

當種子為 0 時，`blood test` 會將輸入從 535 筆縮減到 1 筆。執行印出的 `--replay` 指令會顯示 `assertion_failed: 0 < 1`。

### 讓兩個請求競速

`race` 會採用第一個回傳的結果，取消另一個模擬請求並等待它停止。

```rust
test "the faster replica responds first" {
    provide { std.tasks.Tasks.Deterministic } {
        let source = race {
            { std.tasks.sleep(std.time.millis(40))?; "primary" },
            { std.tasks.sleep(std.time.millis(10))?; "replica" },
        }
        assert source == "replica"
    }
}
```

## 開箱即用

Blood 內建原生 UI、資料庫、網路、資料格式、壓縮等領域的函式庫，與編譯器位於同一個儲存庫中。

### 原生應用程式

`ui` 函式庫在 GPU 上繪製原生視窗，並包含控制項、版面配置、文字與動畫。

<img src="docs/assets/ui.png" alt="帶有四個開關、一個進度條與一個 Publish 按鈕的發佈檢查清單應用程式" width="400">

這段程式碼繪製開關與按鈕，並處理它們的點擊事件。[完整應用程式](pkg/ui/examples/checklist.blood)共 59 行。

```rust
v.col("card", ui.Box { style: card }) { mut v =>
    for i in 0..4u64 {
        if i > 0 { ui.kit.divider_h(mut v, "d${i}", .Dark) }
        ui.kit.switch(mut v, ITEMS[i], ITEMS[i], s.done[i], .Toggle(i), .Dark)
    }
}
ui.kit.button(mut v, "publish", label, btn, .Dark, .Publish)
```

```rust
fn on(mut s: State, move msg: Msg, move cmds: ui.Cmds<Msg>) -> ui.Cmds<Msg> {
    match msg {
        .Toggle(i) => { s.done[i] = !s.done[i]; s.published = false }
        .Publish => s.published = true
    }
    move cmds
}
```

執行該應用程式：

```sh
git clone https://github.com/anomalyco/blood && cd blood
blood run ui.checklist.main
```

在 macOS 上，`ui` 需要 Xcode Command Line Tools 16.3 或更新版本。在 Linux 上，它需要 Clang 19 或更新版本、Vulkan 驅動程式、位於 `/usr/local` 的 `wgpu-native` v29，以及 Wayland、XCB、xkbcommon、FreeType、HarfBuzz 與 Fontconfig 的開發套件。瀏覽器應用程式使用獨立的 [`ui.web`](pkg/ui/web/) 套件。

### SQL

`sql` 會將查詢結果對應為結構體（struct）。本範例使用 `bsqlite`——一個以 Blood 編寫的 SQLite 實作，同時也提供 PostgreSQL 用戶端。若要在專案中使用，請[加入](docs/guide/packages.md) `sql` 與 `sql.sqlite` 套件。

```rust
@derive(sql.Row)
struct Order { customer: str, total: i64 }

test "find orders over 100" {
    provide { std.sys.Clock.Live, sql.sqlite.Memory } {
        sql.exec_script("CREATE TABLE orders(customer TEXT, total INTEGER)")?
        let _ = sql.exec(
            "INSERT INTO orders(customer, total) VALUES(?, ?), (?, ?)",
            [sql.text("Acme"), sql.int(45), sql.text("Beacon"), sql.int(180)],
        )?
        let query = "SELECT customer, total FROM orders WHERE total > ?"
        let rows = sql.query_as<Order>(query, [sql.int(100)])?
        assert rows.len() == 1 && rows[0].customer == "Beacon"
    }
}
```

### HTTP 與 JSON

`@derive(http.Api)` 從同一份定義同時產生路由器與用戶端。測試無需開啟 socket 即可呼叫 API。本範例需要 `http` 套件。

```rust
@derive(std.Json, Eq, Show)
struct User { id: i64, name: str }

@derive(http.Api)
service Users {
    @http.get(path: "/users/{id}")
    fn get(id: i64) -> User
}

layer Users.Live: Users {
    fn get(id: i64) -> User { User { id, name: "Ada" } }
}

test "get a user" {
    provide { Users.Live, Users.Http.App, http.Call.Loopback } {
        assert Users.Http.Client { base: "http://local" }.get(42)?.name == "Ada"
    }
}
```

### 更多函式庫

| 領域 | 套件 |
|---|---|
| 應用程式與終端機 | [`ui`](pkg/ui/), [`tui`](pkg/tui/), [`terminal`](pkg/terminal/), [`vt`](pkg/vt/), [`motion`](pkg/motion/) |
| 資料庫 | [`sql`](pkg/sql/), [`bsqlite`](pkg/bsqlite/), [`pg`](pkg/pg/), [`redis`](pkg/redis/), [`kv`](pkg/kv/) |
| 網路與監控 | [`http`](pkg/http/), [`grpc`](pkg/grpc/), [`jsonrpc`](pkg/jsonrpc/), [`otel`](pkg/otel/), [`metrics`](pkg/metrics/) |
| 資料格式 | [`toml`](pkg/toml/), [`yaml`](pkg/yaml/), [`csv`](pkg/csv/), [`cbor`](pkg/cbor/), [`msgpack`](pkg/msgpack/), [`proto`](pkg/proto/), [`md`](pkg/md/) |
| 壓縮與封存 | [`std.compress`](std/compress/) (deflate, gzip, zstd), [`lz4`](pkg/lz4/), [`xz`](pkg/xz/), [`snappy`](pkg/snappy/), [`zip`](pkg/zip/), [`tar`](pkg/tar/) |
| 文字 | [`regex`](pkg/regex/), [`diff`](pkg/diff/), [`fuzzy`](pkg/fuzzy/), [`syntax`](pkg/syntax/) |
| 影像、音訊與數學 | [`image`](pkg/image/), [`audio`](pkg/audio/), [`color`](pkg/color/), [`math`](pkg/math/) |

### 工具

`blood` 指令提供建置、檢查、lint、測試、基準測試與效能分析功能，同時管理套件並內建語言伺服器。[編輯器支援](editors/README.md)涵蓋 VS Code、Zed、Neovim 與 Sublime Text。

## 儲存庫結構

| 目錄 | 內容 |
|---|---|
| [`examples/`](examples/README.md) | 小型程式 |
| [`apps/`](apps/) | 各類應用程式，包括 [`bgrep`](apps/bgrep/)、[`bfd`](apps/bfd/) 與 [`bjq`](apps/bjq/) |
| [`std/`](std/) | 標準函式庫 |
| [`pkg/`](pkg/) | 第一方套件 |
| [`editors/`](editors/README.md) | VS Code、Zed、Neovim 與 Sublime Text 的編輯器設定 |
| [`compiler/`](compiler/) | 自舉編譯器 |
| [`bench/wasm/`](bench/wasm/README.md) | WebAssembly 基準測試 |
| [`skills/blood/`](skills/blood/SKILL.md) | 供編碼 Agent 閱讀的使用說明 |

## 問題回報與授權條款

歡迎在 [issues](https://github.com/anomalyco/blood/issues) 提交 bug 回報與想法。我們目前不接受外部 pull request。安全問題請[私下回報](.github/SECURITY.md)。

Blood 採用 [MIT 授權條款](LICENSE)。
