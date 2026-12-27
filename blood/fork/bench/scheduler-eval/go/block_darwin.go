package main

import "syscall"

// A real blocking system call: the thread parks in the kernel for ns nanoseconds
// (select(2) with no descriptors, since package syscall has no nanosleep on Darwin). An
// interrupted select resumes until the deadline.
func blockingSleep(ns uint64) {
	deadline := nowNs() + ns
	for now := nowNs(); now < deadline; now = nowNs() {
		tv := syscall.NsecToTimeval(int64(deadline - now))
		if err := syscall.Select(0, nil, nil, nil, &tv); err != nil && err != syscall.EINTR {
			panic(err)
		}
	}
}
