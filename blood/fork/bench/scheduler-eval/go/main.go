// scheduler-eval WORKLOAD THREADS [ARG]: runs one workload once and prints one RESULT line.
package main

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
)

func main() {
	args := append(os.Args[1:], "", "", "")
	workload, arg := args[0], args[2]
	threads, _ := strconv.Atoi(args[1])
	if threads <= 0 {
		fmt.Fprintln(os.Stderr, "usage: scheduler-eval w1..w16 THREADS [ARG]")
		os.Exit(2)
	}
	runtime.GOMAXPROCS(threads)
	head := fmt.Sprintf("RESULT workload=%s runtime=go threads=%d", workload, threads)
	switch workload {
	case "w1":
		fmt.Println(head, w1ComputeScaling(arg == "skewed"))
	case "w2":
		fmt.Println(head, w2ForkJoinMicro())
	case "w3":
		fmt.Println(head, w3MixedBlocking())
	case "w4":
		fmt.Println(head, w4ChannelPingpongMpmc(arg))
	case "w5":
		shards := threads
		if arg != "" {
			var err error
			shards, err = strconv.Atoi(arg)
			if err != nil || shards <= 0 {
				os.Exit(2)
			}
		}
		fmt.Println(head, w5ServerShards(shards, head))
	case "w6":
		fmt.Println(head, w6MutexStorm())
	case "w7":
		fmt.Println(head, w7PreemptionHog(threads))
	case "w8":
		fmt.Println(head, w8ForkFlood())
	case "w9":
		n := uint64(64)
		if v, err := strconv.ParseUint(arg, 10, 64); err == nil && v > 0 {
			n = v
		}
		fmt.Println(head, w9DeadConnPool(n, head))
	case "w10":
		w := uint64(64)
		if v, err := strconv.ParseUint(arg, 10, 64); err == nil && v > 0 {
			w = v
		}
		fmt.Println(head, w10PidsCliff(w))
	case "w11":
		r := uint64(16)
		if v, err := strconv.ParseUint(arg, 10, 64); err == nil && v > 0 {
			r = v
		}
		fmt.Println(head, w11CancelledAgents(r))
	case "w12":
		n := uint64(8192)
		if v, err := strconv.ParseUint(arg, 10, 64); err == nil && v > 0 {
			n = v
		}
		fmt.Println(head, w12ForkCallerRuns(n, 8))
	case "w13":
		fmt.Println(head, w13LockedShards(arg != "nolock", 8))
	case "w14":
		fmt.Println(head, w14Wakequake(16))
	case "w15":
		ord := "bitrev"
		if arg != "" {
			ord = arg
		}
		fmt.Println(head, w15JoinOrder(ord, 32))
	case "w16":
		fmt.Println(head, w16DrainPoison(arg != "control"))
	default:
		os.Exit(2)
	}
}
