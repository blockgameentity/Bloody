<div align="center">

<img src="docs/assets/blood.svg" alt="Blood" width="320">

**一门快得离谱、能构建一切的语言。**

[官网](https://blood-lang.org) · [快速开始](#快速开始) · [指南](docs/guide/README.md) · [示例](examples/README.md)

</div>

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.zh.md">简体中文</a> |
  <a href="README.zht.md">繁體中文</a>
</p>

https://github.com/user-attachments/assets/57507bdd-90f0-4909-9957-9301376fa681

> [!WARNING]
> **Blood 目前处于早期 pre-alpha 阶段，后续会有大量变动，在 1.0 之前不保证向后兼容。**
> 所有权检查器仍有[已知缺口](.github/SECURITY.md#what-blood-does-and-doesnt-protect)。密码学与 TLS 实现尚未经过审计。**请勿用于生产环境。**

Blood 是一门通用编程语言，可编译为原生代码和 WebAssembly。

- **增量检查。** `blood check` 会复用之前的结果，`blood test` 会跳过结果不可能发生变化的测试。在 Blood 自身 360 万行代码中，检查一处编译器函数的单行改动耗时约 0.2 秒。
- **易于测试。** 函数会列出自己使用的服务（如文件系统或时钟），因此测试可以替换这些服务。编译器在编译期解析服务调用。
  - **基于属性的测试（Property-based testing）** 使用生成的输入运行测试，并将失败缩减为较小的示例。
  - **模型检查（Model checking）** 使用 [`verify`](pkg/verify/) 库，对有限模型的每一个可达状态检验某个条件。
- **内存安全。** Blood 在编译期检查所有权，没有垃圾回收器，也没有生命周期参数。
- **结构化并发。** 任务可以相互竞速、并行运行，或设置时间限制。作用域会等待其所有任务结束后才返回。
- **编译期代码生成。** `@derive` 生成 JSON、命令行和 HTTP 代码。
- **开箱即用。** 本仓库自带[原生 UI、SQL、HTTP 等更多库](#开箱即用)。
- **小巧的 WebAssembly。** 我们的基准测试模块经 gzip 压缩后，[比 Rust 版本小 25% 到 27%](bench/wasm/README.md#size)。

## 快速开始

在终端中运行以下命令：

```sh
curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh &&
  sh install.sh
export PATH="$HOME/.blood/bin:$PATH"

blood new hello && cd hello
blood test
blood run
```

或者将这段提示词粘贴给你的编码 Agent：

```text
Set up Blood from https://github.com/anomalyco/blood and read its skill.
```

| 平台 | 环境要求 |
|---|---|
| macOS 15+（Apple Silicon） | Xcode Command Line Tools |
| Linux x86-64 | glibc 2.27+、Clang 16+，以及 Intel Haswell 或 AMD Zen CPU 或更新型号 |
| Linux arm64 | glibc 2.27+、Clang 16+，以及 AWS Graviton2 或 Raspberry Pi 5 CPU 或更新型号 |
| Windows 10/11 x86-64 | 实验性支持，参见 [Windows 指南](docs/windows-bootstrap.md) |

要为较旧的 CPU 构建，请设置 `BLOOD_CPU=generic`。WebAssembly 构建需要 `wasm-ld`。所有 `--target` 取值见 [`docs/targets.md`](docs/targets.md)。

在 macOS 和 Linux 上，`blood update` 会安装最新版本；如果本地尚未安装项目固定的编译器版本，Blood 会自动下载。在 Windows 上，请重新运行安装程序。Blood 不发送任何使用数据，也不会自行检查更新。

从 v0.0.23 起，Blood 的缓存不再放在项目目录中，而是放在 `~/.cache/blood`（Windows 上为 `%LOCALAPPDATA%\blood\cache`）。如何移动、限制或清除缓存，参见[缓存说明](docs/compiler-workflow.md#the-cache)。

## 示例

将下面的示例粘贴到 `hello` 项目中 `main.blood` 的末尾，然后运行 `blood test`。

### 在测试中替换服务

`provide` 在此测试中为 `page_size` 提供一个内存文件系统。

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

### 查找分页错误

这个属性测试会失败，因为当最后一页未满时，`page_count` 会向下取整。

```rust
fn page_count(rows: u64) -> u64 { rows / 25 }

test "all rows fit on the pages" (seed: u64, mut random: std.Tape) {
    let rows = random.pick(1000)
    assert page_count(rows) * 25 >= rows
}
```

当种子为 0 时，`blood test` 会将输入从 535 行缩减到 1 行。运行打印出的 `--replay` 命令会显示 `assertion_failed: 0 < 1`。

### 让两个请求竞速

`race` 取第一个返回的结果，取消另一个模拟请求并等待它停止。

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

## 开箱即用

Blood 自带原生 UI、数据库、网络、数据格式、压缩等领域的库，它们与编译器位于同一个仓库中。

### 原生应用

`ui` 库在 GPU 上绘制原生窗口，并包含控件、布局、文本和动画。

<img src="docs/assets/ui.png" alt="带有四个开关、一个进度条和一个 Publish 按钮的发布检查清单应用" width="400">

这段代码绘制开关和按钮，并处理它们的点击事件。[完整应用](pkg/ui/examples/checklist.blood)共 59 行。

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

运行该应用：

```sh
git clone https://github.com/anomalyco/blood && cd blood
blood run ui.checklist.main
```

在 macOS 上，`ui` 需要 Xcode Command Line Tools 16.3 或更新版本。在 Linux 上，它需要 Clang 19 或更新版本、Vulkan 驱动、位于 `/usr/local` 的 `wgpu-native` v29，以及 Wayland、XCB、xkbcommon、FreeType、HarfBuzz 和 Fontconfig 的开发包。浏览器应用使用独立的 [`ui.web`](pkg/ui/web/) 包。

### SQL

`sql` 将查询结果映射为结构体（struct）。本示例使用 `bsqlite`——一个用 Blood 编写的 SQLite 实现，同时也有 PostgreSQL 客户端。要在项目中使用它，请[添加](docs/guide/packages.md) `sql` 和 `sql.sqlite` 包。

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

### HTTP 和 JSON

`@derive(http.Api)` 从一份定义同时生成路由器和客户端。测试无需打开套接字（socket）即可调用 API。本示例需要 `http` 包。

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

### 更多库

| 领域 | 包 |
|---|---|
| 应用与终端 | [`ui`](pkg/ui/), [`tui`](pkg/tui/), [`terminal`](pkg/terminal/), [`vt`](pkg/vt/), [`motion`](pkg/motion/) |
| 数据库 | [`sql`](pkg/sql/), [`bsqlite`](pkg/bsqlite/), [`pg`](pkg/pg/), [`redis`](pkg/redis/), [`kv`](pkg/kv/) |
| 网络与监控 | [`http`](pkg/http/), [`grpc`](pkg/grpc/), [`jsonrpc`](pkg/jsonrpc/), [`otel`](pkg/otel/), [`metrics`](pkg/metrics/) |
| 数据格式 | [`toml`](pkg/toml/), [`yaml`](pkg/yaml/), [`csv`](pkg/csv/), [`cbor`](pkg/cbor/), [`msgpack`](pkg/msgpack/), [`proto`](pkg/proto/), [`md`](pkg/md/) |
| 压缩与归档 | [`std.compress`](std/compress/) (deflate, gzip, zstd), [`lz4`](pkg/lz4/), [`xz`](pkg/xz/), [`snappy`](pkg/snappy/), [`zip`](pkg/zip/), [`tar`](pkg/tar/) |
| 文本 | [`regex`](pkg/regex/), [`diff`](pkg/diff/), [`fuzzy`](pkg/fuzzy/), [`syntax`](pkg/syntax/) |
| 图像、音频与数学 | [`image`](pkg/image/), [`audio`](pkg/audio/), [`color`](pkg/color/), [`math`](pkg/math/) |

### 工具

`blood` 命令提供构建、检查、lint、测试、基准测试和性能分析功能，同时管理软件包并内置语言服务器。[编辑器支持](editors/README.md)涵盖 VS Code、Zed、Neovim 和 Sublime Text。

## 仓库结构

| 目录 | 内容 |
|---|---|
| [`examples/`](examples/README.md) | 小型程序 |
| [`apps/`](apps/) | 各类应用，包括 [`bgrep`](apps/bgrep/)、[`bfd`](apps/bfd/) 和 [`bjq`](apps/bjq/) |
| [`std/`](std/) | 标准库 |
| [`pkg/`](pkg/) | 第一方包 |
| [`editors/`](editors/README.md) | VS Code、Zed、Neovim 和 Sublime Text 的编辑器配置 |
| [`compiler/`](compiler/) | 自举编译器 |
| [`bench/wasm/`](bench/wasm/README.md) | WebAssembly 基准测试 |
| [`skills/blood/`](skills/blood/SKILL.md) | 供编码 Agent 阅读的使用说明 |

## 问题反馈与许可证

欢迎在 [issues](https://github.com/anomalyco/blood/issues) 中提交 bug 报告和想法。我们目前不接受外部 pull request。安全问题请[私下报告](.github/SECURITY.md)。

Blood 采用 [MIT 许可证](LICENSE)。
