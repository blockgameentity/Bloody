# Opt-in concurrency benchmarks

[CPU waves](tasks/README.md) exercise the scoped pool, thread limit and thread IDs.
[Loopback ingress](ingress/README.md) also needs the admission queue, CPU budget and
cooperative stops. Neither package belongs to the default workspace.

## Register and build

Start in the repository root in Bash with a compatible `blood` on `PATH`. The
commands below build the compiler, standard library and both benchmarks from the
same commit. Only the disposable copy under `target/` gets a smaller workspace, so the default
workspace and checkout stay untouched.
Use separate stores for the bootstrap compiler and the compiler it builds.

```bash
set -euo pipefail
rev=$(git rev-parse --verify HEAD)
mkdir -p target
run=$(mktemp -d target/concurrency.XXXXXX)
git archive "$rev" -- . ':(exclude).github' | tar -x -C "$run"
cd "$run"
mkdir -p target
printf 'source=%s\n' "$rev" > target/sources.log
cat target/sources.log
export BLOOD_OBJ_CACHE=0
unset BLOOD_THREADS BLOOD_RT_SCRUB BLOOD_RT_NOCACHE
printf 'Workspace { members: ["std", "compiler", "pkg/**"] }\n' > workspace.blood
blood --version 2>&1 | tee -a target/sources.log
compiler="$PWD/target/blood-dev"
blood --db "$PWD/.blood/bootstrap" build --dev blood.drive.main -o "$compiler"
printf 'Workspace { members: ["std", "bench/tasks", "bench/ingress"] }\n' > workspace.blood
db="$PWD/.blood/bench"
"$compiler" --version 2>&1 | tee -a target/sources.log
"$compiler" --db "$db" load .
"$compiler" --db "$db" --read-only-store check bench/tasks/ bench/ingress/
"$compiler" --db "$db" --read-only-store lint bench/tasks/ bench/ingress/
"$compiler" --db "$db" --read-only-store test bench/ingress/
"$compiler" --db "$db" --read-only-store build bench.tasks.main -o "$PWD/target/waves"
"$compiler" --db "$db" --read-only-store build ingress.main -o "$PWD/target/ingress"
```

Only the compiler uses `--dev`. Both benchmarks are optimized standalone programs.
Check them with allocator diagnostics before collecting timings:

```bash
for shape in packed nested; do
    BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 BLOOD_THREADS=2 SHAPE=$shape \
        WARMUP=1 ROUNDS=2 target/waves
done
BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 target/ingress 1
```

## Measure

Stay in the disposable copy. Use a host with at least eight available workers. Record
the hardware, OS and both compiler versions alongside `target/sources.log`. Keep the
logs, including failures. Each shape and width gets a fresh process.

```bash
for w in 1 2 4 8; do
    for shape in packed nested; do
        BLOOD_THREADS=$w SHAPE=$shape WARMUP=8 ROUNDS=101 target/waves \
            > "target/$shape-$w.log" 2>&1
    done
done
target/ingress 4 > target/ingress.log 2>&1
```

CPU logs include every timed wave. Ingress logs include all four phases of every
round. Treat round 1 as a checked warmup and report rounds 2–4 individually. For an
aggregate rate, divide the sum of counts by the sum of elapsed times for the same
phase. Keep successful work separate from refusals.
