package main

import (
	"bytes"
	"encoding/base64"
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
	// powershell commands pass the text as base64 of its UTF-8 bytes. clip.exe
	// and PowerShell's pipes use the console's code page, which would change
	// any character outside it, and a changed character breaks the message.
	powershell bool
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
			return []clipboardCommand{{name: "pbcopy"}}
		}
		return []clipboardCommand{{name: "pbpaste"}}
	case "windows":
		return []clipboardCommand{{name: "powershell", powershell: true}}
	}
	var commands []clipboardCommand
	if os.Getenv("WAYLAND_DISPLAY") != "" {
		if write {
			commands = append(commands, clipboardCommand{name: "wl-copy"})
		} else {
			commands = append(commands, clipboardCommand{name: "wl-paste", args: []string{"--no-newline"}})
		}
	}
	if write {
		commands = append(commands, clipboardCommand{name: "xclip", args: []string{"-selection", "clipboard"}}, clipboardCommand{name: "xsel", args: []string{"--clipboard", "--input"}})
	} else {
		commands = append(commands, clipboardCommand{name: "xclip", args: []string{"-selection", "clipboard", "-o"}}, clipboardCommand{name: "xsel", args: []string{"--clipboard", "--output"}})
	}
	// Under WSL the Windows clipboard is the one the messaging apps use.
	if insideWSL() {
		commands = append(commands, clipboardCommand{name: "powershell.exe", powershell: true})
	}
	return commands
}

func insideWSL() bool {
	if os.Getenv("WSL_DISTRO_NAME") != "" {
		return true
	}
	version, err := os.ReadFile("/proc/version")
	return err == nil && bytes.Contains(bytes.ToLower(version), []byte("microsoft"))
}

func powershellArgs(script string) []string {
	return []string{"-NoProfile", "-NonInteractive", "-Command", script}
}

// powershellSetClipboard is the script that puts text on the clipboard.
func powershellSetClipboard(text string) string {
	encoded := base64.StdEncoding.EncodeToString([]byte(text))
	return "Set-Clipboard -Value ([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('" + encoded + "')))"
}

// powershellGetClipboard prints the clipboard as base64 of its UTF-8 bytes.
const powershellGetClipboard = "[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes([string](Get-Clipboard -Raw)))"

func clipboardHint() string {
	switch runtime.GOOS {
	case "darwin":
		return "pbcopy should come with macOS"
	case "windows":
		return "PowerShell should come with Windows"
	}
	return "install wl-clipboard (Wayland), xclip or xsel"
}

var errNoClipboard = errors.New("no clipboard tool found (" + clipboardHint() + ")")

func writeSystemClipboard(text string) error {
	for _, command := range clipboardCommands(true) {
		path, err := exec.LookPath(command.name)
		if err != nil {
			continue
		}
		if command.powershell {
			return exec.Command(path, powershellArgs(powershellSetClipboard(text))...).Run()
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
		args := command.args
		if command.powershell {
			args = powershellArgs(powershellGetClipboard)
		}
		var out bytes.Buffer
		cmd := exec.Command(path, args...)
		cmd.Stdout = &out
		if err := cmd.Run(); err != nil {
			return "", err
		}
		text := out.String()
		if command.powershell {
			decoded, err := base64.StdEncoding.DecodeString(strings.TrimSpace(text))
			if err != nil {
				return "", errors.New("PowerShell returned the clipboard in an unexpected form")
			}
			text = string(decoded)
		}
		return strings.ReplaceAll(text, "\r\n", "\n"), nil
	}
	return "", errNoClipboard
}
