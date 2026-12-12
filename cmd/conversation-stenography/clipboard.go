package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"runtime"
	"strings"
)

// clipboardCommand is a program that writes stdin to, or prints, the system
// clipboard.
type clipboardCommand struct {
	name string
	args []string
}

// Tests replace these to keep the real clipboard untouched.
var (
	writeClipboard = writeSystemClipboard
	readClipboard  = readSystemClipboard
)

func clipboardCommands(write bool) []clipboardCommand {
	switch runtime.GOOS {
	case "darwin":
		if write {
			return []clipboardCommand{{"pbcopy", nil}}
		}
		return []clipboardCommand{{"pbpaste", nil}}
	case "windows":
		if write {
			return []clipboardCommand{{"clip", nil}}
		}
		return []clipboardCommand{{"powershell", []string{"-NoProfile", "-Command", "Get-Clipboard -Raw"}}}
	}
	var commands []clipboardCommand
	if os.Getenv("WAYLAND_DISPLAY") != "" {
		if write {
			commands = append(commands, clipboardCommand{"wl-copy", nil})
		} else {
			commands = append(commands, clipboardCommand{"wl-paste", []string{"--no-newline"}})
		}
	}
	if write {
		return append(commands, clipboardCommand{"xclip", []string{"-selection", "clipboard"}}, clipboardCommand{"xsel", []string{"--clipboard", "--input"}})
	}
	return append(commands, clipboardCommand{"xclip", []string{"-selection", "clipboard", "-o"}}, clipboardCommand{"xsel", []string{"--clipboard", "--output"}})
}

var errNoClipboard = errors.New("no clipboard tool found (install pbcopy, wl-clipboard, xclip or xsel)")

func writeSystemClipboard(text string) error {
	for _, command := range clipboardCommands(true) {
		path, err := exec.LookPath(command.name)
		if err != nil {
			continue
		}
		cmd := exec.Command(path, command.args...)
		cmd.Stdin = strings.NewReader(text)
		return cmd.Run()
	}
	return errNoClipboard
}

func readSystemClipboard() (string, error) {
	for _, command := range clipboardCommands(false) {
		path, err := exec.LookPath(command.name)
		if err != nil {
			continue
		}
		var out bytes.Buffer
		cmd := exec.Command(path, command.args...)
		cmd.Stdout = &out
		if err := cmd.Run(); err != nil {
			return "", err
		}
		return strings.ReplaceAll(out.String(), "\r\n", "\n"), nil
	}
	return "", errNoClipboard
}
