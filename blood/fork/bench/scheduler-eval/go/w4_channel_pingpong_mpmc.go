// w4: bounded channels. pingpong times each 1:1 round trip over two capacity-1 channels;
// mpmc pushes four producers' streams through one capacity-64 channel to four consumers.
package main

import (
	"fmt"
	"sync"
	"sync/atomic"
)

const (
	w4Rounds      = 5000
	w4Pairs       = 4
	w4PerProducer = 25000
	w4Cap         = 64
)

func w4Pingpong() string {
	req := make(chan uint64, 1)
	resp := make(chan uint64, 1)
	var rtt []uint64
	acc := uint64(0)
	var wg sync.WaitGroup
	wg.Add(2)
	region := regionBegin()
	go func() {
		for v := range req {
			resp <- mix(v)
		}
		wg.Done()
	}()
	go func() {
		rtt = make([]uint64, w4Rounds)
		for i := uint64(0); i < w4Rounds; i++ {
			sent := nowNs()
			req <- i
			v := <-resp
			rtt[i] = nowNs() - sent
			acc = fold(acc, v)
		}
		close(req)
		wg.Done()
	}()
	wg.Wait()
	took := region.end()
	sortU64(rtt)
	return fmt.Sprintf("msgs=%d %s p50_ns=%d p99_ns=%d checksum=%d", w4Rounds*2, took.fields(), pct(rtt, 50), pct(rtt, 99), acc)
}

func w4Mpmc() string {
	ch := make(chan uint64, w4Cap)
	live := int64(w4Pairs)
	tallies := make([]tally, w4Pairs)
	var wg sync.WaitGroup
	wg.Add(2 * w4Pairs)
	region := regionBegin()
	// Producer and consumer alternate, so two running tasks are enough to move messages.
	for k := uint64(0); k < w4Pairs; k++ {
		// The last producer to finish closes the channel.
		go func(p uint64) {
			for i := uint64(0); i < w4PerProducer; i++ {
				ch <- mix(p*w4PerProducer + i)
			}
			if atomic.AddInt64(&live, -1) == 0 {
				close(ch)
			}
			wg.Done()
		}(k)
		go func(t *tally) {
			for v := range ch {
				t.add(v)
			}
			wg.Done()
		}(&tallies[k])
	}
	wg.Wait()
	var total tally
	for _, t := range tallies {
		total.merge(t)
	}
	took := region.end()
	return fmt.Sprintf("msgs=%d %s checksum=%d", total.count, took.fields(), total.checksum())
}

func w4ChannelPingpongMpmc(mode string) string {
	if mode == "pingpong" {
		return w4Pingpong()
	}
	return w4Mpmc()
}
