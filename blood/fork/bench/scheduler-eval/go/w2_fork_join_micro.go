// w2: recursive fork-join. A Fibonacci-shaped tree whose every internal node starts a goroutine
// for its deeper child, runs the shallower one inline and waits: fib(27) - 1 forks around tiny leaves.
package main

import (
	"fmt"
	"sync"
)

const (
	w2Depth     = 26
	w2LeafSteps = 8
	w2Forks     = 196417
)

func w2Tree(depth, seed uint64) uint64 {
	if depth < 2 {
		return spin(seed, w2LeafSteps)
	}
	var left uint64
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		left = w2Tree(depth-1, mix(seed))
		wg.Done()
	}()
	right := w2Tree(depth-2, mix(seed^1))
	wg.Wait()
	return mix(left ^ mix(right^depth))
}

func w2ForkJoinMicro() string {
	region := regionBegin()
	checksum := w2Tree(w2Depth, 1)
	took := region.end()
	return fmt.Sprintf("tasks=%d %s checksum=%d", w2Forks, took.fields(), checksum)
}
