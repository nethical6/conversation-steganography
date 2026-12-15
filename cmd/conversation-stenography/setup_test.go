package main

import (
	"bufio"
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSetupCodeIgnoresMachinePaths(t *testing.T) {
	alex := localGenerativeConfig{
		Runtime: "mlx", Python: "/Users/alex/.conversation-stenography/venv/bin/python",
		Model:    "/Users/alex/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925",
		Revision: "7f0dc925", TopN: 256, Prompt: "P",
	}
	samir := alex
	samir.Python = "/home/samir/venv/bin/python"
	samir.Model = "/home/samir/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925"
	if setupCode(alex) != setupCode(samir) {
		t.Fatal("setup code depends on paths on this machine")
	}
	if got := modelIdentity(alex); got != "mlx-community/Llama-3.2-3B-Instruct-4bit@7f0dc925" {
		t.Fatalf("model identity %q", got)
	}
	for name, change := range map[string]func(*localGenerativeConfig){
		"revision": func(c *localGenerativeConfig) { c.Revision = "other" },
		"runtime":  func(c *localGenerativeConfig) { c.Runtime = "transformers" },
		"top_n":    func(c *localGenerativeConfig) { c.TopN = 8 },
		"prompt":   func(c *localGenerativeConfig) { c.Prompt = "Q" },
	} {
		other := alex
		change(&other)
		if setupCode(other) == setupCode(alex) {
			t.Errorf("changing %s kept the setup code", name)
		}
	}
	// A missing value and its default describe the same setup.
	explicit := alex
	explicit.MaxQuestions, explicit.MaxBubbleChars, explicit.HistoryMessages = 2, 320, 6
	if setupCode(explicit) != setupCode(alex) {
		t.Fatal("defaults change the setup code")
	}
	if code := setupCode(alex); len(code) != 9 || code[4] != '-' {
		t.Fatalf("code %q is not XXXX-XXXX", code)
	}
}

func TestFindModel(t *testing.T) {
	var available []modelChoice // what a Windows or Linux machine offers
	for _, m := range modelCatalog {
		if !m.MacOnly {
			available = append(available, m)
		}
	}
	for choice, want := range map[string]string{"1": "llama-1b-cpu", "2": "gpt2", "GPT2": "gpt2", "openai-community/gpt2-medium": "gpt2-medium"} {
		got, err := findModel(available, choice)
		if err != nil || got.ID != want {
			t.Errorf("findModel(%q) = %q, %v; want %q", choice, got.ID, err, want)
		}
	}
	if _, err := findModel(available, "4"); err == nil {
		t.Error("out-of-range number accepted")
	}
	if _, err := findModel(available, "llama-3b"); err == nil || !strings.Contains(err.Error(), "Apple Silicon") {
		t.Errorf("MLX model on another machine: %v", err)
	}
	if _, err := findModel(available, "nonsense"); err == nil || !strings.Contains(err.Error(), "gpt2-medium") {
		t.Errorf("unknown model error does not list the choices: %v", err)
	}
	for _, m := range modelCatalog {
		if m.ID == "" {
			t.Errorf("%s has no short name", m.HuggingFace)
		}
	}
}

func TestBackendScriptExtractsBundledFiles(t *testing.T) {
	home := t.TempDir()
	setHome(t, home)
	script, err := backendScript("mlx")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(script, filepath.Join(home, ".conversation-stenography", "backend")) || filepath.Base(script) != "mlx_model.py" {
		t.Fatalf("script at %s", script)
	}
	// The MLX backend imports the shared request loop from its own folder.
	if !fileExists(filepath.Join(filepath.Dir(script), "stego_backend.py")) {
		t.Fatal("shared backend module was not written")
	}
	again, err := backendScript("transformers")
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Dir(again) != filepath.Dir(script) || filepath.Base(again) != "hf_model.py" {
		t.Fatalf("second runtime at %s", again)
	}
	if _, err := backendScript("onnx"); err == nil {
		t.Fatal("unknown runtime accepted")
	}
}

func TestConfigPathPrefersExistingLocalFile(t *testing.T) {
	home := t.TempDir()
	setHome(t, home)
	t.Setenv("CONVERSATION_STENOGRAPHY_CONFIG", "")
	t.Setenv("DECALGO_CONFIG", "")
	work := t.TempDir()
	previous, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(work); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chdir(previous) })

	if got := configPath(); got != filepath.Join(home, ".conversation-stenography", "config.json") {
		t.Fatalf("default config at %s", got)
	}
	if err := os.WriteFile("conversation-stenography.local.json", []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if got := configPath(); got != "conversation-stenography.local.json" {
		t.Fatalf("existing local config ignored: %s", got)
	}
}

func TestSetupStopsWhenInputEnds(t *testing.T) {
	home := t.TempDir()
	setHome(t, home)
	t.Setenv("CONVERSATION_STENOGRAPHY_CONFIG", filepath.Join(home, "config.json"))
	err := runSetupWizard(nil, strings.NewReader(""), &bytes.Buffer{}, &bytes.Buffer{})
	if !errors.Is(err, errInputEnded) {
		t.Fatalf("got %v", err)
	}
	if fileExists(filepath.Join(home, ".conversation-stenography", "venv")) {
		t.Fatal("setup created an environment nobody asked for")
	}
}

func TestSetupRejectsUnknownModelFlag(t *testing.T) {
	setHome(t, t.TempDir())
	err := runSetupWizard([]string{"-model", "gpt-9"}, strings.NewReader(""), &bytes.Buffer{}, &bytes.Buffer{})
	if err == nil || !strings.Contains(err.Error(), "gpt2") {
		t.Fatalf("got %v", err)
	}
}

func TestDoctorWithoutSettings(t *testing.T) {
	t.Setenv("CONVERSATION_STENOGRAPHY_CONFIG", filepath.Join(t.TempDir(), "missing.json"))
	var out bytes.Buffer
	if err := runDoctor(&out); err == nil {
		t.Fatal("doctor passed without settings")
	}
	if !strings.Contains(out.String(), "setup") {
		t.Fatalf("doctor does not say how to fix it: %s", out.String())
	}
}

func TestDoctorReportsBrokenPython(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("CONVERSATION_STENOGRAPHY_CONFIG", path)
	setHome(t, t.TempDir())
	t.Setenv("CONVERSATION_STENOGRAPHY_PYTHON", "")
	t.Setenv("CONVERSATION_STENOGRAPHY_MODEL", "")
	missing := t.TempDir()
	broken := localGenerativeConfig{Runtime: "mlx", Python: filepath.Join(missing, "python"), Model: filepath.Join(missing, "model")}
	if err := saveLocalGenerativeConfig(path, broken); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	err := runDoctor(&out)
	if err == nil || !strings.Contains(err.Error(), "2 problem") {
		t.Fatalf("got %v; output:\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "Setup code:") {
		t.Fatalf("no setup code:\n%s", out.String())
	}
}

func TestPrompterLeavesTheRestOfTheInput(t *testing.T) {
	ask := newPrompter(strings.NewReader("1\n/status\n/quit"), &bytes.Buffer{})
	if answer, err := ask.line("Pick one", "1"); err != nil || answer != "1" {
		t.Fatalf("got %q, %v", answer, err)
	}
	scanner := bufio.NewScanner(ask.reader)
	var rest []string
	for scanner.Scan() {
		rest = append(rest, scanner.Text())
	}
	if strings.Join(rest, "|") != "/status|/quit" {
		t.Fatalf("the chat would see %q", rest)
	}
	if answer, err := newPrompter(strings.NewReader(""), &bytes.Buffer{}).line("Name", "x"); !errors.Is(err, errInputEnded) {
		t.Fatalf("empty input gave %q, %v", answer, err)
	}
	if answer, err := newPrompter(strings.NewReader("  alex  "), &bytes.Buffer{}).line("Name", ""); err != nil || answer != "alex" {
		t.Fatalf("last line without newline gave %q, %v", answer, err)
	}
}
