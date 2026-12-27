# LLM gateway (1,024 slow streams)

A standalone Blood reverse proxy for streaming LLM responses on `pkg/http`, with a loopback test that holds 1,024 streams open for 65 seconds and checks every token.

## How it works

One reactor thread owns every client and upstream socket. A small `WorkerPool` handles each request just long enough to describe the upstream call, returns `Outcome.Pipe`, and is free for the next one. The reactor then splices the upstream response to the client as it arrives, so four workers are enough for 1,024 open streams.

| Piece | Primitives used |
|---|---|
| Server | `BoundServer`, `Exchange`, `BodyPlan.Worker` |
| Request setup off the reactor | `WorkerPool`, `WorkerHandler`, `WorkerLane.FromPool` |
| Streaming to the client | `Outcome.Pipe`, `PipeLane.Live` |
| No total time limit, 60 s idle limit | `ClientTimeout.streaming()` |
| No repeat DNS lookups on the reactor | `HostLookup.Cached` (5 minutes), `HostLookup.prewarm` |

| Route | Behavior |
|---|---|
| `POST /v1/chat/completions` | Forwards the JSON body and `Authorization`, streams the reply |
| `GET /v1/stream` | Forwards the query string and `Authorization`, streams the reply |
| `GET /healthz` | `200 ok`, answered on the reactor thread |

## Build and test

From a checkout with `blood` on `PATH` (outside the root `workspace.blood`):

```sh
cd examples/llm-gateway
./build.sh
./run.sh --streams 64 --duration-ms 3000 --interval-ms 500   # smoke test, about 3 seconds
./run.sh                                                     # full test, about 65 seconds
```

The self-test needs no network or API key. It runs three parts in one process: an upstream that sends one `data: tok-<k>` event every 5 seconds, the gateway, and a client that opens every stream. A passing run ends with a line like this:

```
PASS streams=1024 peak=1024 workers=4 elapsed_ms=65120 chunks_each=13
```

`peak` is the most streams that had received their `200` and were still open at one moment. The run passes only if `peak` reaches `streams` and every stream gets a `200`, all of its tokens in order, and a clean end. Otherwise it prints `FAIL` with counts, and the first error on stderr.

Exit codes: `0` passed, `1` failed, `2` could not start (bad flags, or a limit that is too low).

**Open files:** the self-test uses four sockets per stream, about 4,100 in total, because it holds both ends of every connection. `--serve` uses two per stream, a little over 2,048. `run.sh` tries to raise the limit. If you start the binary yourself, use `ulimit -n 8192` or higher. The program checks for room first and says so if there isn't enough.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--streams N` | `1024` | Streams to open, or to allow with `--serve` |
| `--duration-ms D` | `65000` | Least time each stream stays open |
| `--interval-ms I` | `5000` | Gap between tokens, at most `50000` |
| `--chunks K` | `D / I`, rounded up | Tokens per stream. Alone, it sets the gap to `D / K`. With `--interval-ms`, it replaces `--duration-ms` |
| `--workers W` | `0` (auto, at most 4) | Gateway workers. A count above the host's limit exits with `2` |

## Proxy to a real upstream

```sh
./run.sh --serve --upstream http://127.0.0.1:9000 --port 8080
curl -N http://127.0.0.1:8080/v1/chat/completions -d '{"stream":true}'
```

This is an example, not a production gateway:

- It listens on loopback only, without TLS or authentication of its own.
- It allows plain HTTP and private addresses upstream, which the test needs.
- `https://` upstreams use `pkg/tls`, which is early pre-alpha and unaudited.
- After 5 minutes a cached address expires, and the next lookup runs on the reactor thread. `HostCache.run_refresher` moves that to the background.
