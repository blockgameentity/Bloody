// w1: parallel compute scaling. One goroutine per item, started in index order; results are
// folded in index order.
package main

import (
	"fmt"
	"sync"
)

const (
	w1Items     = 1024
	w1SkewSteps = 48
	// The triangle's mean item, so both shapes total w1Items * w1BalancedSteps steps.
	w1BalancedSteps = 24552
)

func w1ComputeScaling(skewed bool) string {
	region := regionBegin()
	out := make([]uint64, w1Items)
	var wg sync.WaitGroup
	wg.Add(w1Items)
	for i := uint64(0); i < w1Items; i++ {
		steps := uint64(w1BalancedSteps)
		if skewed {
			steps = i * w1SkewSteps
		}
		go func(i, steps uint64) {
			out[i] = spin(i+1, steps)
			wg.Done()
		}(i, steps)
	}
	wg.Wait()
	acc := uint64(0)
	for _, v := range out {
		acc = fold(acc, v)
	}
	took := region.end()
	return fmt.Sprintf("tasks=%d steps=%d %s checksum=%d", w1Items, w1Items*w1BalancedSteps, took.fields(), acc)
}
