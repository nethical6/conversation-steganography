//go:build windows

package main

import (
	"os"

	"golang.org/x/sys/windows"
)

// openTerminal opens the console itself for a hidden prompt, since standard
// input may be a pipe.
func openTerminal() (in, out *os.File, err error) {
	in, err = os.OpenFile("CONIN$", os.O_RDWR, 0)
	if err != nil {
		return nil, nil, err
	}
	out, err = os.OpenFile("CONOUT$", os.O_RDWR, 0)
	if err != nil {
		in.Close()
		return nil, nil, err
	}
	return in, out, nil
}

// enableTerminalEscapes turns on the escape sequences the chat uses to clear
// its progress line. Windows Terminal has them on already; the older console
// window needs to be asked.
func enableTerminalEscapes() {
	for _, f := range []*os.File{os.Stdout, os.Stderr} {
		handle := windows.Handle(f.Fd())
		var mode uint32
		if windows.GetConsoleMode(handle, &mode) == nil {
			_ = windows.SetConsoleMode(handle, mode|windows.ENABLE_VIRTUAL_TERMINAL_PROCESSING)
		}
	}
}
