//go:build windows

package main

import "os/exec"

func assignChildOnStart(cmd *exec.Cmd) {
	assignChildToJob(cmd)
}
