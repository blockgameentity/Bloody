# core

Relocatable workspace member (`namespace blood_core`) providing shared value types and content-addressed helpers for assets, snapshots, caching, identity, and queries. Consumers can mount this directory under any name.

## Files

- `assets.blood` — relative UTF-8 asset paths and namespace path mapping
- `cache.blood`, `store.blood` — content-addressed digests and storage helpers
- `identity.blood`, `query.blood`, `snapshot.blood` — identifiers, queries, and snapshot records

## Tests

```sh
blood check pkg/core/
blood test pkg/core/
```
