package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	conversationstenography "github.com/nethical6/conversation-steganography"
)

// localGenerativeConfig mirrors the settings file written by setup.
type localGenerativeConfig struct {
	Runtime           string  `json:"runtime"`
	Python            string  `json:"python"`
	Model             string  `json:"model"`
	Revision          string  `json:"revision"`
	Prompt            string  `json:"prompt"`
	TopN              int     `json:"top_n"`
	Coding            string  `json:"coding"`
	Temperature       float64 `json:"temperature"`
	Secure            bool    `json:"secure"`
	Conversation      string  `json:"conversation"`
	Direction         string  `json:"direction"`
	FinishTokens      int     `json:"finish_tokens"`
	ChainSystem       string  `json:"chain_system"`
	StrictStyle       bool    `json:"strict_style"`
	CandidatePool     int     `json:"candidate_pool"`
	RefreshSentences  bool    `json:"refresh_sentences"`
	CarrierTrials     int     `json:"carrier_trials"`
	NaturalnessSlack  float64 `json:"naturalness_slack"`
	SemanticJudge     bool    `json:"semantic_judge"`
	SemanticThreshold float64 `json:"semantic_threshold"`
	LengthBias        float64 `json:"length_bias"`
	// MaxQuestions caps question marks per carrier (0 means 2, negative
	// lifts the cap). MaxBubbleChars splits long carriers into chat bubbles
	// of about this many characters (0 means 320). HistoryMessages is how
	// many earlier messages the model sees (0 means 6, negative means all).
	MaxQuestions    int `json:"max_questions,omitempty"`
	MaxBubbleChars  int `json:"max_bubble_chars,omitempty"`
	HistoryMessages int `json:"history_messages,omitempty"`
}

// chainConfig is the conversation chain configuration a local config file
// describes. Both peers need the same values.
func chainConfig(local localGenerativeConfig) conversationstenography.GenerativeConfig {
	return conversationstenography.GenerativeConfig{
		Prompt: local.Prompt, TopN: local.TopN, Coding: local.Coding,
		Temperature: local.Temperature, FinishTokens: local.FinishTokens, ChainSystem: local.ChainSystem,
		StrictStyle: local.StrictStyle, CandidatePool: local.CandidatePool, RefreshSentences: local.RefreshSentences,
		CarrierTrials: local.CarrierTrials, NaturalnessSlack: local.NaturalnessSlack, SemanticJudge: local.SemanticJudge,
		SemanticThreshold: local.SemanticThreshold, LengthBias: local.LengthBias,
		MaxQuestions: local.MaxQuestions, MaxBubbleChars: local.MaxBubbleChars, HistoryMessages: local.HistoryMessages,
	}
}

func loadLocalGenerativeConfig(path string) (localGenerativeConfig, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return localGenerativeConfig{}, nil
	}
	if err != nil {
		return localGenerativeConfig{}, fmt.Errorf("read %s: %w", path, err)
	}
	var cfg localGenerativeConfig
	if err := json.Unmarshal(b, &cfg); err != nil {
		return cfg, fmt.Errorf("parse %s: %w", path, err)
	}
	return cfg, nil
}

func envOr(name, fallback string) string {
	if value := os.Getenv(name); value != "" {
		return value
	}
	// Accept the former product's variables so existing installations continue
	// to work during the rename.
	if strings.HasPrefix(name, "CONVERSATION_STENOGRAPHY_") {
		legacy := "DECALGO_" + strings.TrimPrefix(name, "CONVERSATION_STENOGRAPHY_")
		if value := os.Getenv(legacy); value != "" {
			return value
		}
	}
	return fallback
}

func defaultString(value, fallback string) string {
	if value != "" {
		return value
	}
	return fallback
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// dataDir is where the tool keeps everything it creates: settings, the
// Python environment, the extracted model backends and conversations.
func dataDir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("find home directory: %w", err)
	}
	return filepath.Join(home, ".conversation-stenography"), nil
}

// configPath finds the settings file. A file in the current folder or next to
// the program, where earlier versions kept it, wins over the default in the
// data directory, so existing setups keep working wherever they live.
func configPath() string {
	if configured := envOr("CONVERSATION_STENOGRAPHY_CONFIG", ""); configured != "" {
		return configured
	}
	dirs := []string{"."}
	if executable, err := os.Executable(); err == nil {
		dirs = append(dirs, filepath.Dir(executable))
	}
	for _, dir := range dirs {
		for _, name := range []string{"conversation-stenography.local.json", "decalgo.local.json"} {
			if candidate := filepath.Join(dir, name); fileExists(candidate) {
				return candidate
			}
		}
	}
	if base, err := dataDir(); err == nil {
		return filepath.Join(base, "config.json")
	}
	return "conversation-stenography.local.json"
}

// backendScript writes the Python backends bundled in the binary to the data
// directory and returns the script that serves the given runtime. The folder
// is named after the files' contents, so an upgraded binary never runs the
// scripts of an older one.
func backendScript(runtimeName string) (string, error) {
	var script string
	switch runtimeName {
	case "mlx":
		script = "mlx_model.py"
	case "transformers":
		script = "hf_model.py"
	default:
		return "", fmt.Errorf("unknown runtime %q (expected mlx or transformers)", runtimeName)
	}
	entries, err := fs.ReadDir(conversationstenography.PythonBackends, "python")
	if err != nil {
		return "", err
	}
	files := make(map[string][]byte, len(entries))
	digest := sha256.New()
	for _, entry := range entries {
		data, err := conversationstenography.PythonBackends.ReadFile("python/" + entry.Name())
		if err != nil {
			return "", err
		}
		files[entry.Name()] = data
		var lengths [16]byte
		binary.BigEndian.PutUint64(lengths[:8], uint64(len(entry.Name())))
		binary.BigEndian.PutUint64(lengths[8:], uint64(len(data)))
		digest.Write(lengths[:])
		digest.Write([]byte(entry.Name()))
		digest.Write(data)
	}
	base, err := dataDir()
	if err != nil {
		return "", err
	}
	parent := filepath.Join(base, "backend")
	dir := filepath.Join(parent, hex.EncodeToString(digest.Sum(nil))[:12])
	if fileExists(filepath.Join(dir, script)) {
		return filepath.Join(dir, script), nil
	}
	if err := os.MkdirAll(parent, 0700); err != nil {
		return "", fmt.Errorf("create backend directory: %w", err)
	}
	staging, err := os.MkdirTemp(parent, ".staging-")
	if err != nil {
		return "", fmt.Errorf("create backend directory: %w", err)
	}
	defer os.RemoveAll(staging)
	for name, data := range files {
		if err := os.WriteFile(filepath.Join(staging, name), data, 0600); err != nil {
			return "", fmt.Errorf("write model backend: %w", err)
		}
	}
	// Another copy of the program may have won the race; its files are the same.
	if err := os.Rename(staging, dir); err != nil && !fileExists(filepath.Join(dir, script)) {
		return "", fmt.Errorf("install model backend: %w", err)
	}
	return filepath.Join(dir, script), nil
}

// modelSettings says which model process to start. Flags and environment
// variables override the settings file.
type modelSettings struct {
	Python, Runtime, Model, Revision string
}

func addModelFlags(flags *flag.FlagSet, local localGenerativeConfig) *modelSettings {
	settings := &modelSettings{}
	flags.StringVar(&settings.Model, "model", envOr("CONVERSATION_STENOGRAPHY_MODEL", local.Model), "Hugging Face model name or local directory")
	flags.StringVar(&settings.Revision, "revision", envOr("CONVERSATION_STENOGRAPHY_REVISION", defaultString(local.Revision, "main")), "pinned model revision")
	flags.StringVar(&settings.Python, "python", envOr("CONVERSATION_STENOGRAPHY_PYTHON", defaultString(local.Python, "python3")), "Python interpreter")
	flags.StringVar(&settings.Runtime, "runtime", envOr("CONVERSATION_STENOGRAPHY_RUNTIME", defaultString(local.Runtime, "transformers")), "transformers or mlx")
	return settings
}

// apply returns local with the model settings that are actually in use.
func (m modelSettings) apply(local localGenerativeConfig) localGenerativeConfig {
	local.Python, local.Runtime, local.Model, local.Revision = m.Python, m.Runtime, m.Model, m.Revision
	return local
}

func (m modelSettings) start(ctx context.Context) (*conversationstenography.ProcessModel, error) {
	if m.Model == "" {
		return nil, errors.New("no model is configured: run 'conversation-stenography setup' first")
	}
	script, err := backendScript(m.Runtime)
	if err != nil {
		return nil, err
	}
	args := []string{script, "--model", m.Model, "--revision", m.Revision}
	if m.Runtime == "transformers" {
		args = append(args, "--device", "cpu", "--dtype", "float32")
	}
	model, err := conversationstenography.NewProcessModel(ctx, m.Python, args...)
	if err != nil {
		return nil, fmt.Errorf("%w\n  Run 'conversation-stenography doctor' to check your setup", err)
	}
	return model, nil
}

// modelIdentity names the model the same way on every machine. Downloaded
// models sit under a path that includes the user's home folder, so the
// Hugging Face repository stands in for it.
func modelIdentity(local localGenerativeConfig) string {
	// Backslashes too, so a Windows path reads the same on any system.
	model := strings.ReplaceAll(filepath.ToSlash(local.Model), "\\", "/")
	if i := strings.LastIndex(model, "/models--"); i >= 0 {
		repo := model[i+len("/models--"):]
		if j := strings.Index(repo, "/"); j >= 0 {
			repo = repo[:j]
		}
		model = strings.Replace(repo, "--", "/", 1)
	} else if info, err := os.Stat(local.Model); err == nil && info.IsDir() {
		model = filepath.Base(local.Model)
	}
	return model + "@" + local.Revision
}

// setupCode is a short fingerprint of everything two people must have in
// common to read each other's messages: the model, its revision, the runtime
// and every setting that shapes the cover text. Paths on this machine are
// left out, so two matching setups show the same code.
func setupCode(local localGenerativeConfig) string {
	shared := local
	shared.Model = modelIdentity(local)
	shared.Python, shared.Revision, shared.Conversation, shared.Direction, shared.Secure = "", "", "", "", false
	if shared.MaxQuestions == 0 {
		shared.MaxQuestions = 2
	}
	if shared.MaxBubbleChars == 0 {
		shared.MaxBubbleChars = 320
	}
	if shared.HistoryMessages == 0 {
		shared.HistoryMessages = 6
	}
	data, err := json.Marshal(shared)
	if err != nil {
		return "unknown"
	}
	sum := sha256.Sum256(data)
	code := strings.ToUpper(hex.EncodeToString(sum[:4]))
	return code[:4] + "-" + code[4:]
}
