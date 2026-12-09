//go:build !windows

package main

import "os/exec"

func assignChildOnStart(_ *exec.Cmd) {}
