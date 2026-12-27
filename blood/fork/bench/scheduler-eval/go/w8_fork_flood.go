// w8: fork flood. Two bursts of 50,000 tiny goroutines, started in index order and folded in
// index order, with 200 ms of idle between them so the second burst meets a parked scheduler.
package main

import (
	"fmt"
	"sync"
	"time"
)

const (
	w8Tasks  = 50000
	w8Steps  = 32
	w8IdleNs = 200000000
)

func w8Burst(base uint64) uint64 {
	out := make([]uint64, w8Tasks)
	var wg sync.WaitGroup
	wg.Add(w8Tasks)
	for i := uint64(0); i < w8Tasks; i++ {
		go func(i uint64) {
			out[i] = spin(base+i+1, w8Steps)
			wg.Done()
		}(i)
	}
	wg.Wait()
	acc := uint64(0)
	for _, v := range out {
		acc = fold(acc, v)
	}
	return acc
}

func w8ForkFlood() string {
	region := regionBegin()
	first := w8Burst(0)
	burst1 := region.end()
	time.Sleep(w8IdleNs)
	resumed := regionBegin()
	second := w8Burst(w8Tasks)
	burst2 := resumed.end()
	return fmt.Sprintf("tasks=%d elapsed_ns=%d cpu_ns=%d idle_cpu_ns=%d burst1_ns=%d burst2_ns=%d checksum=%d",
		w8Tasks*2, burst1.wall+burst2.wall, burst1.cpu+burst2.cpu, resumed.cpu-region.cpu-burst1.cpu, burst1.wall, burst2.wall,
		fold(fold(0, first), second))
}
