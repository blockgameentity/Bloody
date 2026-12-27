// Brownout benchmarks w9..w16: identical work, metrics and checksums to the Blood, Rust and C copies.
package main

import (
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

func bitrev12(x uint64) uint64 {
	v := x & 0xFFF
	var r uint64
	for i := 0; i < 12; i++ {
		r = (r << 1) | (v & 1)
		v >>= 1
	}
	return r
}

func w9DeadConnPool(n uint64, head string) string {
	credits := make(chan uint64, 128)
	done := make(chan struct{})
	var completed, tRecStart, tRecEnd atomic.Uint64
	var mu sync.Mutex
	var t tally
	var wg sync.WaitGroup
	region := regionBegin()
	wg.Add(int(n))
	for i := uint64(0); i < n; i++ {
		go func(i uint64) {
			defer wg.Done()
			c := <-credits
			var v uint64
			if c != 0 {
				v = spin(i+1, 4096)
			}
			mu.Lock()
			t.add(v)
			mu.Unlock()
			if completed.Add(1) == n {
				tRecEnd.Store(nowNs())
				close(done)
			}
		}(i)
	}
	time.Sleep(100 * time.Millisecond)
	tRecStart.Store(nowNs())
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := uint64(0); i < n; i++ {
			credits <- i + 1
		}
	}()
	timer := time.NewTimer(2 * time.Second)
	select {
	case <-done:
		timer.Stop()
	case <-timer.C:
		took := region.end()
		fmt.Printf("%s status=TIMEOUT rpcs=%d completed=%d %s checksum=0\n", head, n, completed.Load(), took.fields())
		os.Exit(3)
	}
	wg.Wait()
	took := region.end()
	rs, re := tRecStart.Load(), tRecEnd.Load()
	var recNs uint64
	if re > rs {
		recNs = re - rs
	}
	return fmt.Sprintf("status=OK rpcs=%d completed=%d recover_ns=%d %s checksum=%d", n, n, recNs, took.fields(), t.checksum())
}

func w10PidsCliff(waves uint64) string {
	const perWave = uint64(512)
	runWave := func(offset uint64) uint64 {
		out := make([]uint64, perWave)
		var wg sync.WaitGroup
		wg.Add(int(perWave))
		for i := uint64(0); i < perWave; i++ {
			go func(i uint64) {
				out[i] = spin(offset+i+1, 8192)
				wg.Done()
			}(i)
		}
		wg.Wait()
		var a uint64
		for _, v := range out {
			a = fold(a, v)
		}
		return a
	}
	acc := runWave(0)
	lats := make([]uint64, waves)
	region := regionBegin()
	for w := uint64(0); w < waves; w++ {
		t0 := nowNs()
		wa := runWave((w + 1) * perWave)
		lats[w] = nowNs() - t0
		acc = fold(acc, wa)
	}
	took := region.end()
	sortU64(lats)
	return fmt.Sprintf("waves=%d jobs=%d wave_p50_ns=%d wave_p99_ns=%d wave_max_ns=%d %s checksum=%d",
		waves, waves*perWave, pct(lats, 50), pct(lats, 99), lats[len(lats)-1], took.fields(), acc)
}

func w11CancelledAgents(rounds uint64) string {
	lats := make([]uint64, rounds)
	var acc uint64
	region := regionBegin()
	for r := uint64(0); r < rounds; r++ {
		ch := make(chan uint64, 8)
		for k := uint64(0); k < 8; k++ {
			ch <- r*1000 + k + 1
		}
		closedCh := make(chan struct{})
		cancelCh := make(chan struct{})
		var mu sync.Mutex
		var t tally
		var rwg sync.WaitGroup
		rwg.Add(1)
		go func() {
			defer rwg.Done()
			time.Sleep(250 * time.Millisecond)
			close(closedCh)
		}()
		var wwg sync.WaitGroup
		wwg.Add(24)
		for i := uint64(0); i < 24; i++ {
			go func(i uint64) {
				defer wwg.Done()
				v := spin(r*100+i+1, 16384)
				select {
				case ch <- v:
				case <-cancelCh:
					mu.Lock()
					t.add(v)
					mu.Unlock()
				case <-closedCh:
					mu.Lock()
					t.add(v)
					mu.Unlock()
				}
			}(i)
		}
		time.Sleep(10 * time.Millisecond)
		tCancel := nowNs()
		close(cancelCh)
		wwg.Wait()
		tExit := nowNs()
		rwg.Wait()
		for {
			select {
			case v := <-ch:
				t.add(v)
			default:
				goto drained
			}
		}
	drained:
		if tExit > tCancel {
			lats[r] = tExit - tCancel
		}
		acc = fold(acc, t.checksum())
	}
	took := region.end()
	sortU64(lats)
	return fmt.Sprintf("rounds=%d cancel_p50_ns=%d cancel_p99_ns=%d cancel_max_ns=%d %s checksum=%d",
		rounds, pct(lats, 50), pct(lats, 99), lats[len(lats)-1], took.fields(), acc)
}

func w12ForkCallerRuns(n, waves uint64) string {
	subLats := make([]uint64, 0, waves*n)
	gaps := make([]uint64, 0, waves*(n/32+1))
	var acc uint64
	region := regionBegin()
	for w := uint64(0); w < waves; w++ {
		out := make([]uint64, n)
		var wg sync.WaitGroup
		wg.Add(int(n))
		lastCtl := nowNs()
		for i := uint64(0); i < n; i++ {
			steps := uint64(8192)
			if (i & 31) == 0 {
				steps = 300000
			}
			seed := w*100000 + i + 1
			ts := nowNs()
			go func(i, seed, steps uint64) {
				out[i] = spin(seed, steps)
				wg.Done()
			}(i, seed, steps)
			subLats = append(subLats, nowNs()-ts)
			if (i & 31) == 31 {
				now := nowNs()
				gaps = append(gaps, now-lastCtl)
				lastCtl = now
			}
		}
		wg.Wait()
		var wa uint64
		for _, v := range out {
			wa = fold(wa, v)
		}
		acc = fold(acc, wa)
	}
	took := region.end()
	sortU64(subLats)
	sortU64(gaps)
	return fmt.Sprintf("n=%d waves=%d inline_runs=0 sub_p99_ns=%d sub_max_ns=%d gap_p99_ns=%d gap_max_ns=%d %s checksum=%d",
		n, waves, pct(subLats, 99), subLats[len(subLats)-1], pct(gaps, 99), gaps[len(gaps)-1], took.fields(), acc)
}

func w13LockedShards(useLock bool, rounds uint64) string {
	var mus [4]sync.Mutex
	var cells [4]uint64
	lats := make([]uint64, 0, rounds*64)
	var acc uint64
	region := regionBegin()
	for r := uint64(0); r < rounds; r++ {
		base := r * 100
		var sOut [4]uint64
		var pVal [64]uint64
		var pLat [64]uint64
		var wg sync.WaitGroup
		wg.Add(4)
		for s := 0; s < 4; s++ {
			go func(s int) {
				defer wg.Done()
				if useLock {
					mus[s].Lock()
					cells[s] = spin(base+uint64(s)+1, 24000000)
					sOut[s] = cells[s]
					mus[s].Unlock()
				} else {
					sOut[s] = spin(base+uint64(s)+1, 24000000)
				}
			}(s)
		}
		epochNs := nowNs() + 5000000
		wg.Add(64)
		for k := uint64(0); k < 64; k++ {
			due := epochNs + k*1000000
			if now := nowNs(); now < due {
				time.Sleep(time.Duration(due - now))
			}
			go func(k, due uint64) {
				defer wg.Done()
				v := spin(base+10+k, 1024)
				done := nowNs()
				pVal[k] = v
				if done > due {
					pLat[k] = done - due
				}
			}(k, due)
		}
		wg.Wait()
		a := fold(fold(fold(sOut[0], sOut[1]), sOut[2]), sOut[3])
		for k := 0; k < 64; k++ {
			lats = append(lats, pLat[k])
			a = fold(a, pVal[k])
		}
		acc = fold(acc, a)
	}
	took := region.end()
	sortU64(lats)
	mode := "nolock"
	if useLock {
		mode = "lock"
	}
	return fmt.Sprintf("mode=%s rounds=%d health_p50_ns=%d health_p99_ns=%d blackout_max_ns=%d %s checksum=%d",
		mode, rounds, pct(lats, 50), pct(lats, 99), lats[len(lats)-1], took.fields(), acc)
}

func w14Wakequake(waves uint64) string {
	first4 := make([]uint64, waves)
	wLats := make([]uint64, waves)
	var acc uint64
	region := regionBegin()
	for w := uint64(0); w < waves; w++ {
		gate := make(chan struct{})
		var count, t4th atomic.Uint64
		var out [48]uint64
		var wg sync.WaitGroup
		wg.Add(48)
		for i := uint64(0); i < 48; i++ {
			go func(i uint64) {
				defer wg.Done()
				<-gate
				v := spin(w*100+i+1, 2000000)
				if count.Add(1) == 4 {
					t4th.Store(nowNs())
				}
				out[i] = v
			}(i)
		}
		time.Sleep(15 * time.Millisecond)
		tGo := nowNs()
		close(gate)
		wg.Wait()
		done := nowNs()
		f4 := t4th.Load()
		if f4 > tGo {
			first4[w] = f4 - tGo
		}
		if done > tGo {
			wLats[w] = done - tGo
		}
		var wa uint64
		for _, v := range out {
			wa = fold(wa, v)
		}
		acc = fold(acc, wa)
	}
	took := region.end()
	sortU64(first4)
	sortU64(wLats)
	return fmt.Sprintf("waves=%d subs=48 first4_p50_ns=%d first4_p99_ns=%d wave_p99_ns=%d %s checksum=%d",
		waves, pct(first4, 50), pct(first4, 99), pct(wLats, 99), took.fields(), acc)
}

func w15JoinOrder(order string, waves uint64) string {
	const n = uint64(4096)
	wLats := make([]uint64, waves)
	jLats := make([]uint64, 0, waves*n)
	var acc uint64
	region := regionBegin()
	for w := uint64(0); w < waves; w++ {
		t0 := nowNs()
		chs := make([]chan uint64, n)
		for i := uint64(0); i < n; i++ {
			c := make(chan uint64, 1)
			chs[i] = c
			go func(seed uint64, c chan uint64) {
				c <- spin(seed, 256)
			}(w*n+i+1, c)
		}
		var wa uint64
		for k := uint64(0); k < n; k++ {
			idx := bitrev12(k)
			if order == "fifo" {
				idx = k
			} else if order == "rev" {
				idx = n - 1 - k
			}
			tj := nowNs()
			v := <-chs[idx]
			jLats = append(jLats, nowNs()-tj)
			wa = fold(wa, v)
		}
		wLats[w] = nowNs() - t0
		acc = fold(acc, wa)
	}
	took := region.end()
	sortU64(wLats)
	sortU64(jLats)
	return fmt.Sprintf("order=%s waves=%d n=%d wave_p50_ns=%d wave_p99_ns=%d join_p99_ns=%d %s checksum=%d",
		order, waves, n, pct(wLats, 50), pct(wLats, 99), pct(jLats, 99), took.fields(), acc)
}

func w16DrainPoison(doDrain bool) string {
	const perProd = uint64(65536)
	const epochs = uint64(10)
	ch := make(chan uint64, 1024)
	pre := make([]uint64, 0, 3)
	post := make([]uint64, 0, 6)
	var t tally
	region := regionBegin()
	for ep := uint64(0); ep < epochs; ep++ {
		if ep == 4 {
			for k := uint64(0); k < 1024; k++ {
				ch <- mix(0xBEEF0000 + k)
			}
			if doDrain {
				buf := make([]uint64, 0, 1024)
				for {
					select {
					case v := <-ch:
						buf = append(buf, v)
					default:
						goto flushed
					}
				}
			flushed:
				for _, v := range buf {
					t.add(v)
				}
			} else {
				for k := 0; k < 1024; k++ {
					t.add(<-ch)
				}
			}
		}
		t0 := nowNs()
		var wg sync.WaitGroup
		wg.Add(3)
		for p := uint64(0); p < 3; p++ {
			go func(base uint64) {
				defer wg.Done()
				for i := uint64(0); i < perProd; i++ {
					ch <- mix(base + i)
				}
			}(ep*1000000 + p*perProd + 1)
		}
		var ct tally
		for i := uint64(0); i < perProd*3; i++ {
			ct.add(<-ch)
		}
		wg.Wait()
		dt := nowNs() - t0
		if ep >= 1 && ep <= 3 {
			pre = append(pre, dt)
		}
		if ep >= 4 {
			post = append(post, dt)
		}
		t.merge(ct)
	}
	took := region.end()
	sortU64(pre)
	sortU64(post)
	preMed, postMed := pre[len(pre)/2], post[len(post)/2]
	var ratio uint64
	if preMed > 0 {
		ratio = (postMed * 1000) / preMed
	}
	mode := "control"
	if doDrain {
		mode = "drain"
	}
	return fmt.Sprintf("mode=%s epochs=%d pre_ns=%d post_ns=%d ratio_x1000=%d %s checksum=%d",
		mode, epochs, preMed, postMed, ratio, took.fields(), t.checksum())
}