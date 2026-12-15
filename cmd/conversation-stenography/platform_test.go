package main

import (
	"encoding/base64"
	"regexp"
	"strings"
	"testing"
)

func TestPowerShellClipboardKeepsEveryCharacter(t *testing.T) {
	text := "café — “quoted” 👋\nsecond bubble's line"
	script := powershellSetClipboard(text)
	// Only base64 reaches PowerShell, so no code page or quote can change it.
	match := regexp.MustCompile(`^Set-Clipboard -Value \(\[Text\.Encoding\]::UTF8\.GetString\(\[Convert\]::FromBase64String\('([A-Za-z0-9+/=]+)'\)\)\)$`).FindStringSubmatch(script)
	if match == nil {
		t.Fatalf("script %q", script)
	}
	decoded, err := base64.StdEncoding.DecodeString(match[1])
	if err != nil || string(decoded) != text {
		t.Fatalf("PowerShell would set %q, %v", decoded, err)
	}
}

func TestPythonCandidatesPerSystem(t *testing.T) {
	windows := pythonCandidates("windows")
	if strings.Join(windows[0], " ") != "py -3.12" {
		t.Fatalf("Windows starts with %v", windows[0])
	}
	for _, candidate := range windows {
		if strings.HasPrefix(candidate[0], "python3.") {
			t.Fatalf("Windows has no %s", candidate[0])
		}
	}
	if linux := pythonCandidates("linux"); strings.Join(linux[0], " ") != "python3.12" {
		t.Fatalf("Linux starts with %v", linux[0])
	}
	for goos, want := range map[string]string{"windows": "winget", "linux": "apt", "darwin": "brew"} {
		if hint := pythonInstallHint(goos); !strings.Contains(hint, want) {
			t.Errorf("%s hint %q", goos, hint)
		}
	}
}

func TestSetupCodeMatchesAcrossSystems(t *testing.T) {
	windows := localGenerativeConfig{
		Runtime: "transformers", Python: `C:\Users\José\.conversation-stenography\venv\Scripts\python.exe`,
		Model:    `C:\Users\José\.cache\huggingface\hub\models--openai-community--gpt2\snapshots\607a30d7`,
		Revision: "607a30d7", TopN: 8, Prompt: "The weather today is",
	}
	linux := windows
	linux.Python = "/home/sam/.conversation-stenography/venv/bin/python"
	linux.Model = "/home/sam/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d7"
	if got := modelIdentity(windows); got != "openai-community/gpt2@607a30d7" {
		t.Fatalf("Windows model identity %q", got)
	}
	if setupCode(windows) != setupCode(linux) {
		t.Fatal("the same setup gives different codes on Windows and Linux")
	}
}
