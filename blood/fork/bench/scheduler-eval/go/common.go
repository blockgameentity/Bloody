// Shared kernel of the Go rivals: the mixing step, the checksum fold, the clocks and the
// nearest-rank percentile, identical to the Blood, Rust and C copies.
package main

import (
	"fmt"
	"sort"
	"syscall"
	"time"
)

// splitmix64 finalizer: every workload's unit of CPU work and of checksum folding.
func mix(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// steps sequentially dependent mixing steps: no closed form, no vector form.
func spin(seed, steps uint64) uint64 {
	x := seed
	for i := uint64(0); i < steps; i++ {
		x = mix(x ^ i)
	}
	return x
}

func fold(acc, v uint64) uint64 { return mix(acc ^ v) }

var epoch = time.Now()

func nowNs() uint64 { return uint64(time.Since(epoch)) }

// CPU time every thread of this process has used so far, user and system.
func cpuNs() uint64 {
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		panic(err)
	}
	return uint64(ru.Utime.Nano() + ru.Stime.Nano())
}

// A measured region: where it began, then how long it took, in monotonic and process CPU time.
type span struct{ wall, cpu uint64 }

func regionBegin() span {
	cpu := cpuNs()
	return span{nowNs(), cpu}
}

func (begin span) end() span {
	wall := nowNs() - begin.wall
	return span{wall, cpuNs() - begin.cpu}
}

func (took span) fields() string { return fmt.Sprintf("elapsed_ns=%d cpu_ns=%d", took.wall, took.cpu) }

func sortU64(v []uint64) { sort.Slice(v, func(i, j int) bool { return v[i] < v[j] }) }

// Nearest-rank percentile of an ascending slice.
func pct(sorted []uint64, p uint64) uint64 {
	return sorted[(uint64(len(sorted))*p+99)/100-1]
}

// A commutative digest of values that arrive in scheduler order.
type tally struct{ sum, xor, count uint64 }

func (t *tally) add(v uint64) {
	t.sum += v
	t.xor ^= mix(v)
	t.count++
}

func (t *tally) merge(o tally) {
	t.sum += o.sum
	t.xor ^= o.xor
	t.count += o.count
}

func (t tally) checksum() uint64 { return mix(t.sum ^ mix(t.xor^t.count)) }

type msg struct{ a, b uint64 }
