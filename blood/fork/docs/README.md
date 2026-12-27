# Blood docs

For people working on Blood itself. To learn or use the language, start with [`blood guide`](guide/README.md) or the [Blood skill](../skills/blood/SKILL.md). To set up your editor, see [`editors/`](../editors/README.md).

| Page | Covers |
| --- | --- |
| [`compiler-workflow.md`](compiler-workflow.md) | Changing `compiler/`, `std/` or `pkg/`: edit, test, lint and build |
| [`style.md`](style.md) | House style, naming, folders, visibility, APIs, build DSLs and lint |
| [`invariants.md`](invariants.md) | Architecture invariants, canonical owners and the PR review checklist |
| [`pkg/ui`](../pkg/ui/README.md) and [`pkg/tui`](../pkg/tui/README.md) | Building native windows and terminal UIs |
| [`blood-defaults.md`](blood-defaults.md) | Runtime and `std` defaults, what each one trades away and how to override it |
| [`features/ownership-spec.md`](features/ownership-spec.md) | The sixteen ownership rules, with programs the checker accepts and refuses |
| [`releasing.md`](releasing.md) | Releasing the compiler and the command-line tools |
| [`targets.md`](targets.md) | Supported `--target` values, outputs and status |
| [`windows-bootstrap.md`](windows-bootstrap.md) | Building Blood on Windows |
| [TLS audit onboarding](../pkg/tls/tls-audit-onboarding.md) | Reviewing `pkg/tls` and `std.crypto` |
