// w3: compute mixed with a real blocking system call. One goroutine per task; every task
// alternates a short compute burst with a 200 us blocking sleep made as a raw system call, so
// the runtime sees a blocked thread, not a parked goroutine.
package main

import (
	"fmt"
	"sync"
)

const (
	w3Tasks   = 256
	w3Rounds  = 8
	w3Steps   = 8192
	w3SleepNs = 200000
)

func w3MixedBlocking() string {
	region := regionBegin()
	out := make([]uint64, w3Tasks)
	var wg sync.WaitGroup
	wg.Add(w3Tasks)
	for t := uint64(0); t < w3Tasks; t++ {
		go func(t uint64) {
			x := t + 1
			for r := 0; r < w3Rounds; r++ {
				x = spin(x, w3Steps)
				blockingSleep(w3SleepNs)
			}
			out[t] = x
			wg.Done()
		}(t)
	}
	wg.Wait()
	acc := uint64(0)
	for _, v := range out {
		acc = fold(acc, v)
	}
	took := region.end()
	return fmt.Sprintf("tasks=%d blocked_ns=%d %s checksum=%d", w3Tasks, w3Tasks*w3Rounds*w3SleepNs, took.fields(), acc)
}
