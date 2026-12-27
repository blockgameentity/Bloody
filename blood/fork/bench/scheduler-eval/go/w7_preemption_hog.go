// w7: wake lag under CPU hogs. Sixteen probe goroutines each follow an absolute 1 ms schedule
// (sleep until the next deadline, record how late the wake was, compute for about 50 us) while
// hogs goroutines each run one unbroken compute loop of about 50 ms.
package main

import (
	"fmt"
	"sync"
	"time"
)

const (
	w7Probes     = 16
	w7ProbeIters = 50
	w7PeriodNs   = 1000000
	w7ProbeSteps = 15000
	w7HogSteps   = 15000000
)

func w7PreemptionHog(hogs int) string {
	hogValue := make([]uint64, hogs)
	hogNs := make([]uint64, hogs)
	probeValue := make([]uint64, w7Probes)
	probeLags := make([][]uint64, w7Probes)
	var wg sync.WaitGroup
	wg.Add(hogs + w7Probes)
	region := regionBegin()
	start := region.wall
	for h := 0; h < hogs; h++ {
		go func(h int) {
			begin := nowNs()
			hogValue[h] = spin(1000+uint64(h), w7HogSteps)
			hogNs[h] = nowNs() - begin
			wg.Done()
		}(h)
	}
	for p := 0; p < w7Probes; p++ {
		go func(p int) {
			lags := make([]uint64, 0, w7ProbeIters)
			x := uint64(p) + 1
			for k := uint64(0); k < w7ProbeIters; k++ {
				due := start + (k+1)*w7PeriodNs
				if now := nowNs(); now < due {
					time.Sleep(time.Duration(due - now))
				}
				lag := uint64(0)
				if woke := nowNs(); woke > due {
					lag = woke - due
				}
				lags = append(lags, lag)
				x = spin(x, w7ProbeSteps)
			}
			probeValue[p] = x
			probeLags[p] = lags
			wg.Done()
		}(p)
	}
	wg.Wait()
	acc, hogTotal := uint64(0), uint64(0)
	for h := 0; h < hogs; h++ {
		acc = fold(acc, hogValue[h])
		hogTotal += hogNs[h]
	}
	lags := make([]uint64, 0, w7Probes*w7ProbeIters)
	for p := 0; p < w7Probes; p++ {
		acc = fold(acc, probeValue[p])
		lags = append(lags, probeLags[p]...)
	}
	took := region.end()
	sortU64(lags)
	return fmt.Sprintf("hogs=%d probes=%d samples=%d %s hog_ns=%d lag_p50_ns=%d lag_p99_ns=%d lag_max_ns=%d checksum=%d",
		hogs, w7Probes, len(lags), took.fields(), hogTotal/uint64(hogs), pct(lags, 50), pct(lags, 99), lags[len(lags)-1], acc)
}
