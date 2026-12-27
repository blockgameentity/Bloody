package main

import "syscall"

// A real blocking system call: the thread parks in the kernel for ns nanoseconds. An
// interrupted nanosleep resumes with the time that was left.
func blockingSleep(ns uint64) {
	ts := syscall.NsecToTimespec(int64(ns))
	for {
		err := syscall.Nanosleep(&ts, &ts)
		if err == nil {
			return
		}
		if err != syscall.EINTR {
			panic(err)
		}
	}
}
