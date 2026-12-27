// w5: the shape of a sharded server. Each shard goroutine blocks on its own request channel,
// one client goroutine sends bursts and collects replies, and the main goroutine parks as the
// supervisor until the last burst or the watchdog.
package main

import (
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

const (
	w5Bursts     = 40
	w5Burst      = 64
	w5IdleNs     = 1000000
	w5Steps      = 1024
	w5Cap        = 64
	w5WatchdogNs = 2000000000
)

func w5ServerShards(shards int, head string) string {
	reqs := make([]chan msg, shards)
	for i := range reqs {
		reqs[i] = make(chan msg, w5Cap)
	}
	resp := make(chan msg, w5Cap)
	done := make(chan struct{})
	var served atomic.Uint64
	var total tally
	var lat []uint64
	busyNs := uint64(0)
	var wg sync.WaitGroup
	wg.Add(shards + 1)
	region := regionBegin()
	for i := 0; i < shards; i++ {
		// A request is { id, send time }; its reply is { result, send time }.
		go func(req chan msg) {
			for m := range req {
				resp <- msg{spin(m.a+1, w5Steps), m.b}
			}
			wg.Done()
		}(reqs[i])
	}
	go func() {
		lat = make([]uint64, 0, w5Bursts*w5Burst)
		for burst := uint64(0); burst < w5Bursts; burst++ {
			begin := nowNs()
			for k := uint64(0); k < w5Burst; k++ {
				id := burst*w5Burst + k
				reqs[id%uint64(shards)] <- msg{id, nowNs()}
			}
			for k := 0; k < w5Burst; k++ {
				m := <-resp
				lat = append(lat, nowNs()-m.b)
				total.add(m.a)
				served.Add(1)
			}
			busyNs += nowNs() - begin
			time.Sleep(w5IdleNs)
		}
		for _, req := range reqs {
			close(req)
		}
		close(done)
		wg.Done()
	}()
	select {
	case <-done:
	case <-time.After(w5WatchdogNs):
		fmt.Printf("%s shards=%d status=TIMEOUT served=%d elapsed_ns=%d checksum=0\n", head, shards, served.Load(), region.end().wall)
		os.Exit(3)
	}
	took := region.end()
	wg.Wait()
	sortU64(lat)
	return fmt.Sprintf("shards=%d status=OK served=%d %s busy_ns=%d p50_ns=%d p99_ns=%d checksum=%d",
		shards, total.count, took.fields(), busyNs, pct(lat, 50), pct(lat, 99), total.checksum())
}
