#!/bin/bash
# Inspect a *separate* strace -f -qq -ttt -s 512 -e trace=execve,execveat run
# of dev-x64-edit-oracle.sh, from BEFORE cold worker startup. Don't benchmark
# under ptrace. Count even failed exec attempts in the resident windows.
set -eu
: "${BLOOD_COMPILER:?same compiler used for the trace}"
test "$#" = 2 || { echo "usage: $0 ORACLE_DIR EXEC_TRACE" >&2; exit 2; }
test -s "$1/columns" && test -s "$1/times" && test -s "$2" || exit 1
LC_ALL=C awk -v root="$1" -v cc="$(realpath "$BLOOD_COMPILER")" '
NR==FNR {
    if ($3==0 || $1=="fresh") next
    file=root "/" $3 "." $1 ".window"
    if ((getline window < file)!=1 || split(window, w)!=3) exit 1
    close(file)
    if (w[1]<=stop[n] || w[1]>=w[2] || w[2]>=w[3]) exit 1
    ++n; lane[n]=$1; start[n]=w[1]; built[n]=w[2]; stop[n]=w[3]
    next
}
$3~/^execve(at)?\(/ {
    for (i=1;i<=n;++i) if ($2>=start[i] && $2<=stop[i]) {
        if (index($0,"execve(\"" cc "\",") && $2<built[i]) ++compile[i]
        else if (index($0,"execve(\"./program\",") && $2>=built[i]) ++launch[i]
        else if (lane[i]=="live") { print "unexpected exec: " $0; ++extra }
        else if ($0~/ = 0$/) {
            split($0,x,"\""); sub(/^.*\//,"",x[2]); ++tools[x[2]]
        }
    }
}
END {
    for (i=1;i<=n;++i) {
        if (compile[i]!=1 || launch[i]!=1) { print "missing or duplicate build/run in window " i; exit 1 }
        ++windows[lane[i]]
    }
    if (!n || windows["live"]!=windows["llvm"] || extra) exit 1
    print "warm resident windows:", windows["live"], "(one build and one launcher per edit, zero other exec attempts)"
    for (t in tools) print "warm LLVM tool:", t, tools[t]
}' "$1/times" "$2"
