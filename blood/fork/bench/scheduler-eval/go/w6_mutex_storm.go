// w6: 64 goroutines contend on one mutex around a tiny critical section. The guarded counter
// makes the digest independent of which goroutine wins each acquisition.
package main

import (
	"fmt"
	"sync"
)

const (
	w6Tasks = 64
	w6Iters = 20000
)

func w6MutexStorm() string {
	var mu sync.Mutex
	var n, acc uint64
	var wg sync.WaitGroup
	wg.Add(w6Tasks)
	region := regionBegin()
	for t := 0; t < w6Tasks; t++ {
		go func() {
			for i := 0; i < w6Iters; i++ {
				mu.Lock()
				n++
				acc ^= mix(n)
				mu.Unlock()
			}
			wg.Done()
		}()
	}
	wg.Wait()
	took := region.end()
	return fmt.Sprintf("tasks=%d ops=%d %s checksum=%d", w6Tasks, n, took.fields(), mix(acc^n))
}
