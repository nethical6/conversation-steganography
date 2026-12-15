//go:build !windows

package main

import "os"

// openTerminal opens the terminal itself for a hidden prompt, since standard
// input may be a pipe.
func openTerminal() (in, out *os.File, err error) {
	tty, err := os.OpenFile("/dev/tty", os.O_RDWR, 0)
	if err != nil {
		return nil, nil, err
	}
	return tty, tty, nil
}

// enableTerminalEscapes is needed only on Windows.
func enableTerminalEscapes() {}
