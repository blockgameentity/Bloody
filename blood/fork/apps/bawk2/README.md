# bawk2

POSIX `awk` interpreter written in pure Blood with typed register bytecode, explicit string-pool ownership, and `pkg/regex`-backed POSIX ERE matching.

## Build and run

```sh
blood build bawk2.main -o target/bawk
./target/bawk [-F fs] [-v var=value] [-f progfile | -e prog | 'prog'] [--posix] [-safe] [--version] [file ...]
```

## Tests

```sh
blood check apps/bawk2/
blood test apps/bawk2/
```