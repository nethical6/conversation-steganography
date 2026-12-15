package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

// modelChoice describes a pre-configured model the user can pick from.
type modelChoice struct {
	ID          string // short name for "setup -model"
	Name        string // display name
	HuggingFace string // HF repo
	Runtime     string // "mlx" or "transformers"
	Description string // short one-liner
	MacOnly     bool   // true for MLX models
	Packages    string // required pip packages
}

var modelCatalog = []modelChoice{
	{
		ID:          "llama-3b",
		Name:        "Llama 3.2 3B Instruct (MLX, 4-bit) — recommended for Apple Silicon",
		HuggingFace: "mlx-community/Llama-3.2-3B-Instruct-4bit",
		Runtime:     "mlx",
		Description: "Small, fast, great quality. ~2 GB. Best for M1/M2/M3 Macs.",
		MacOnly:     true,
		Packages:    "mlx-lm huggingface-hub",
	},
	{
		ID:          "llama-1b",
		Name:        "Llama 3.2 1B Instruct (MLX, 4-bit) — lightweight for Apple Silicon",
		HuggingFace: "mlx-community/Llama-3.2-1B-Instruct-4bit",
		Runtime:     "mlx",
		Description: "Tiny, very fast. ~1 GB. Slightly lower quality.",
		MacOnly:     true,
		Packages:    "mlx-lm huggingface-hub",
	},
	{
		ID:          "llama-8b",
		Name:        "Llama 3.1 8B Instruct (MLX, 4-bit) — best quality for Apple Silicon",
		HuggingFace: "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
		Runtime:     "mlx",
		Description: "Highest quality carriers. ~5 GB. Needs 8 GB+ RAM.",
		MacOnly:     true,
		Packages:    "mlx-lm huggingface-hub",
	},
	{
		ID:          "llama-1b-cpu",
		Name:        "Llama 3.2 1B Instruct (PyTorch) — any system; use this with Windows or Linux",
		HuggingFace: "unsloth/Llama-3.2-1B-Instruct",
		Runtime:     "transformers",
		Description: "Natural chat text on the CPU of any system. ~2.5 GB download, ~6 GB of memory.",
		MacOnly:     false,
		Packages:    "torch transformers huggingface-hub",
	},
	{
		ID:          "gpt2",
		Name:        "GPT-2 (Transformers) — works everywhere, no GPU needed",
		HuggingFace: "openai-community/gpt2",
		Runtime:     "transformers",
		Description: "Small classic model. ~500 MB. Works on any system with Python.",
		MacOnly:     false,
		Packages:    "torch transformers huggingface-hub",
	},
	{
		ID:          "gpt2-medium",
		Name:        "GPT-2 Medium (Transformers) — better quality, still CPU-friendly",
		HuggingFace: "openai-community/gpt2-medium",
		Runtime:     "transformers",
		Description: "Better text quality. ~1.5 GB. CPU or GPU.",
		MacOnly:     false,
		Packages:    "torch transformers huggingface-hub",
	},
}

// defaultPromptForModel returns a reasonable default prompt for the given runtime.
func defaultPromptForModel(m modelChoice) string {
	if strings.Contains(strings.ToLower(m.HuggingFace), "llama") {
		return "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nWrite only one cohesive, concise message to a close friend. Stay on the current topic, make each sentence follow naturally from the last, and ask at most one question. Use ordinary casual language. Never repeat a point, invent people, add labels, or mention instructions or hidden data.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHey! How was your day?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nPretty good, I just got home. How about yours?<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nNot bad. I finally watched that movie we talked about.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
	}
	return "The weather today is"
}

// defaultChainSystemForModel returns a reasonable default chain_system prompt.
func defaultChainSystemForModel(m modelChoice) string {
	if strings.Contains(strings.ToLower(m.HuggingFace), "llama") {
		return "Write a short, natural reply to a close friend — 2 to 4 sentences, one topic, casual language. If the chat just started, share one small detail about your day. At most one question. No lists, labels, sign-offs, or repetition. Output only the message text."
	}
	return ""
}

// modelsForThisMachine lists the models that run here; MLX needs Apple Silicon.
func modelsForThisMachine() []modelChoice {
	appleSilicon := runtime.GOOS == "darwin" && runtime.GOARCH == "arm64"
	var available []modelChoice
	for _, m := range modelCatalog {
		if !m.MacOnly || appleSilicon {
			available = append(available, m)
		}
	}
	return available
}

func modelIDs() string {
	ids := make([]string, len(modelCatalog))
	for i, m := range modelCatalog {
		ids[i] = m.ID
	}
	return strings.Join(ids, ", ")
}

// findModel resolves "setup -model": a number from the wizard's list, a short
// name or a Hugging Face repository.
func findModel(available []modelChoice, choice string) (modelChoice, error) {
	if n, err := strconv.Atoi(choice); err == nil {
		if n >= 1 && n <= len(available) {
			return available[n-1], nil
		}
		return modelChoice{}, fmt.Errorf("choose a model from 1 to %d", len(available))
	}
	for _, m := range modelCatalog {
		if strings.EqualFold(choice, m.ID) || strings.EqualFold(choice, m.HuggingFace) {
			for _, here := range available {
				if here.ID == m.ID {
					return m, nil
				}
			}
			return modelChoice{}, fmt.Errorf("%s needs a Mac with Apple Silicon; on this machine choose one of: %s", m.ID, availableIDs(available))
		}
	}
	return modelChoice{}, fmt.Errorf("unknown model %q; choose one of: %s", choice, availableIDs(available))
}

func availableIDs(available []modelChoice) string {
	ids := make([]string, len(available))
	for i, m := range available {
		ids[i] = m.ID
	}
	return strings.Join(ids, ", ")
}

// commandName is how to run this program again: its bare name when that is on
// the PATH, otherwise the path it was started with.
func commandName() string {
	name := filepath.Base(os.Args[0])
	if _, err := exec.LookPath(name); err == nil {
		return name
	}
	return os.Args[0]
}

func runSetupWizard(args []string, in io.Reader, out, errOut io.Writer) error {
	flags := flag.NewFlagSet("setup", flag.ContinueOnError)
	flags.SetOutput(errOut)
	modelFlag := flags.String("model", "", "model to install: "+modelIDs()+" (or its number in the list)")
	pythonFlag := flags.String("python", "", "Python 3.9+ to build the environment from (default: found automatically)")
	yes := flags.Bool("yes", false, "use the defaults and install without asking")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("setup does not accept positional arguments")
	}
	ask := newPrompter(in, out)

	fmt.Fprintln(out, "  ┌─────────────────────────────────────┐")
	fmt.Fprintln(out, "  │          ⚙️  Setup Wizard            │")
	fmt.Fprintln(out, "  └─────────────────────────────────────┘")
	fmt.Fprintln(out)

	// --- Step 1: Choose model ---
	available := modelsForThisMachine()
	var chosen modelChoice
	if *modelFlag != "" || *yes {
		var err error
		if chosen, err = findModel(available, defaultString(*modelFlag, "1")); err != nil {
			return err
		}
	} else {
		fmt.Fprintln(out, "  Step 1/3: Choose a language model")
		fmt.Fprintln(out, "  The model writes the innocent-looking text that hides your")
		fmt.Fprintln(out, "  messages. You and your friend must pick the same one.")
		if len(available) == len(modelCatalog) {
			fmt.Fprintln(out, "  Talking to someone on Windows, Linux or an Intel Mac? Both pick")
			fmt.Fprintln(out, "  llama-1b-cpu: the MLX models only run on Apple Silicon.")
		} else {
			fmt.Fprintln(out, "  (The MLX models need an Apple Silicon Mac, so a friend on a Mac")
			fmt.Fprintln(out, "  must pick the same model as you, such as llama-1b-cpu.)")
		}
		fmt.Fprintln(out)
		for i, m := range available {
			marker := "  "
			if i == 0 {
				marker = "→ "
			}
			fmt.Fprintf(out, "  %s[%d] %s\n", marker, i+1, m.Name)
			fmt.Fprintf(out, "       %s\n\n", m.Description)
		}
		for {
			answer, err := ask.line(fmt.Sprintf("  Pick a model [1-%d]", len(available)), "1")
			if err != nil {
				return err
			}
			if chosen, err = findModel(available, answer); err == nil {
				break
			}
			fmt.Fprintln(errOut, "  ⚠", err)
		}
	}
	fmt.Fprintf(out, "\n  Model: %s\n\n", chosen.Name)

	// --- Step 2: Python environment ---
	fmt.Fprintln(out, "  Step 2/3: Python environment")
	pythonPath, err := pythonEnvironment(*pythonFlag, out, errOut)
	if err != nil {
		return err
	}
	if missing := checkMissingPackages(pythonPath, chosen); len(missing) > 0 {
		fmt.Fprintf(out, "  The model needs these Python packages: %s\n", strings.Join(missing, ", "))
		if chosen.Runtime == "transformers" {
			fmt.Fprintln(out, "  (PyTorch alone is a download of several hundred MB.)")
		}
		install := *yes
		if !install {
			if install, err = ask.confirm(fmt.Sprintf("  Install them into %s?", pythonPath)); err != nil {
				return err
			}
		}
		if !install {
			fmt.Fprintln(out)
			fmt.Fprintln(out, "  Install them yourself, then run setup again:")
			fmt.Fprintf(out, "    %s -m pip install %s\n", pythonPath, strings.Join(missing, " "))
			return fmt.Errorf("required packages not installed: %s", strings.Join(missing, ", "))
		}
		fmt.Fprintln(out)
		fmt.Fprintln(out, "  📦 Installing packages...")
		fmt.Fprintln(out)
		if err := installPackages(pythonPath, missing, out, errOut); err != nil {
			fmt.Fprintln(out)
			fmt.Fprintln(out, "  You can install them yourself, then run setup again:")
			fmt.Fprintf(out, "    %s -m pip install %s\n", pythonPath, strings.Join(missing, " "))
			return fmt.Errorf("package installation failed: %w", err)
		}
		if stillMissing := checkMissingPackages(pythonPath, chosen); len(stillMissing) > 0 {
			return fmt.Errorf("installation finished but packages still cannot be imported: %s", strings.Join(stillMissing, ", "))
		}
		fmt.Fprintln(out, "  ✅ Packages installed.")
	} else {
		fmt.Fprintln(out, "  ✅ Required packages are installed.")
	}
	fmt.Fprintln(out)

	// --- Step 3: Download ---
	fmt.Fprintln(out, "  Step 3/3: Download the model")
	fmt.Fprintf(out, "  Downloading %s (already downloaded files are reused)...\n", chosen.HuggingFace)
	fmt.Fprintln(out)

	modelPath, revision, err := downloadModel(pythonPath, chosen, out)
	if err != nil {
		fmt.Fprintln(errOut)
		fmt.Fprintln(errOut, "  ⚠ Model download failed:", err)
		fmt.Fprintln(errOut)
		if *yes {
			return fmt.Errorf("model download failed: %w", err)
		}
		fmt.Fprintln(errOut, "  Check your internet connection and run setup again, or download it")
		fmt.Fprintf(errOut, "  yourself (hf download %s) and give its folder below.\n\n", chosen.HuggingFace)
		modelPath, err = ask.line("  Local model folder (Enter to stop)", "")
		if err != nil {
			return err
		}
		if modelPath == "" {
			return errors.New("model download failed; run setup again when you are online")
		}
		if pathErr := validateModelPath(modelPath); pathErr != nil {
			return fmt.Errorf("invalid local model path: %w", pathErr)
		}
		revision = "main"
	}

	// --- Build config ---
	topN := 256
	// GPT-2 reads at most 1,024 tokens, and its carriers are long.
	historyMessages := 6
	if strings.HasPrefix(chosen.HuggingFace, "openai-community/gpt2") {
		topN = 8
		historyMessages = 3
	}

	cfg := localGenerativeConfig{
		Runtime:           chosen.Runtime,
		Python:            pythonPath,
		Model:             modelPath,
		Revision:          revision,
		Prompt:            defaultPromptForModel(chosen),
		ChainSystem:       defaultChainSystemForModel(chosen),
		TopN:              topN,
		Coding:            "arithmetic",
		Temperature:       1.0,
		FinishTokens:      32,
		StrictStyle:       true,
		CandidatePool:     8,
		RefreshSentences:  false,
		CarrierTrials:     2,
		NaturalnessSlack:  0.35,
		SemanticJudge:     false,
		SemanticThreshold: -6.0,
		LengthBias:        0.1,
		MaxQuestions:      2,
		MaxBubbleChars:    320,
		HistoryMessages:   historyMessages,
		Secure:            true,
		Conversation:      "default-chat",
		Direction:         "sender-to-receiver",
	}

	path := configPath()
	if err := saveLocalGenerativeConfig(path, cfg); err != nil {
		return err
	}
	// The backends are written now so the first chat does not fail on them.
	if _, err := backendScript(chosen.Runtime); err != nil {
		return err
	}

	command := commandName()
	fmt.Fprintln(out)
	fmt.Fprintln(out, "  ┌─────────────────────────────────────┐")
	fmt.Fprintln(out, "  │          ✅  Setup complete!         │")
	fmt.Fprintln(out, "  └─────────────────────────────────────┘")
	fmt.Fprintln(out)
	fmt.Fprintf(out, "  Model:       %s\n", chosen.Name)
	fmt.Fprintf(out, "  Settings:    %s\n", path)
	fmt.Fprintf(out, "  Setup code:  %s\n", setupCode(cfg))
	fmt.Fprintln(out)
	fmt.Fprintln(out, "  Your friend needs the same setup. They run:")
	fmt.Fprintf(out, "    conversation-stenography setup -model %s\n", chosen.ID)
	fmt.Fprintln(out, "  and should see the same setup code. If the codes differ, you")
	fmt.Fprintln(out, "  won't be able to read each other's messages.")
	fmt.Fprintln(out)
	fmt.Fprintln(out, "  Next:")
	fmt.Fprintf(out, "    %s simulate   try both sides on this device\n", command)
	fmt.Fprintf(out, "    %s            start a conversation\n", command)
	fmt.Fprintln(out)

	return nil
}

func validatePython(python string) error {
	cmd := pythonCommand(python, "-c", "import sys; print('%d.%d' % sys.version_info[:2]); raise SystemExit(sys.version_info < (3, 9))")
	output, err := cmd.CombinedOutput()
	if err != nil {
		detail := strings.TrimSpace(string(output))
		if detail != "" {
			return fmt.Errorf("Python %q is unavailable or older than 3.9 (%s): %w", python, detail, err)
		}
		return fmt.Errorf("Python %q is unavailable or older than 3.9: %w", python, err)
	}
	return nil
}

// pythonCommand runs Python with UTF-8 pipes, so paths and text with
// characters outside the Windows code page come through intact.
func pythonCommand(python string, args ...string) *exec.Cmd {
	cmd := exec.Command(python, args...)
	cmd.Env = append(os.Environ(), "PYTHONIOENCODING=utf-8")
	return cmd
}

// pythonCandidates are the commands setup tries, in order, to find Python.
// Versions that PyTorch and MLX publish packages for come first. Windows
// installs the py launcher rather than versioned names; its "python3" may be
// the Microsoft Store placeholder, which fails the version check.
func pythonCandidates(goos string) [][]string {
	versions := []string{"3.12", "3.11", "3.13", "3.10"}
	var candidates [][]string
	if goos == "windows" {
		for _, version := range versions {
			candidates = append(candidates, []string{"py", "-" + version})
		}
		return append(candidates, []string{"py", "-3"}, []string{"python"}, []string{"python3"})
	}
	for _, version := range versions {
		candidates = append(candidates, []string{"python" + version})
	}
	return append(candidates, []string{"python3"}, []string{"python3.9"}, []string{"python"})
}

// findPython returns the path of the first Python 3.9+ it finds. Asking the
// interpreter for its own path resolves launchers such as py.
func findPython() (string, error) {
	for _, candidate := range pythonCandidates(runtime.GOOS) {
		path, err := exec.LookPath(candidate[0])
		if err != nil {
			continue
		}
		args := append(append([]string{}, candidate[1:]...), "-c", "import sys; print(sys.executable)")
		output, err := pythonCommand(path, args...).Output()
		if err != nil {
			continue
		}
		if executable := strings.TrimSpace(string(output)); executable != "" && validatePython(executable) == nil {
			return executable, nil
		}
	}
	return "", fmt.Errorf("no Python 3.9 or newer was found: %s, then run setup again (or pass -python PATH)", pythonInstallHint(runtime.GOOS))
}

func pythonInstallHint(goos string) string {
	switch goos {
	case "darwin":
		return "install it with 'brew install python@3.12' or from https://www.python.org/downloads/"
	case "windows":
		return "install it with 'winget install Python.Python.3.12' or from https://www.python.org/downloads/"
	}
	return "install it with your package manager, for example 'sudo apt install python3 python3-venv' or 'sudo dnf install python3'"
}

func inVirtualEnvironment(python string) bool {
	output, err := pythonCommand(python, "-c", "import sys; print(int(sys.prefix != sys.base_prefix))").Output()
	return err == nil && strings.TrimSpace(string(output)) == "1"
}

// pythonEnvironment returns the interpreter that runs the model. Setup keeps
// its own virtual environment in the data directory, so it never changes the
// system's packages or another project's. A -python that is already a
// virtual environment is used as it is; any other Python only creates the
// tool's environment.
func pythonEnvironment(requested string, out, errOut io.Writer) (string, error) {
	base, err := dataDir()
	if err != nil {
		return "", err
	}
	venvDir := filepath.Join(base, "venv")
	venvPython := filepath.Join(venvDir, "bin", "python")
	if runtime.GOOS == "windows" {
		venvPython = filepath.Join(venvDir, "Scripts", "python.exe")
	}

	if requested != "" {
		if err := validatePython(requested); err != nil {
			return "", err
		}
		if inVirtualEnvironment(requested) {
			fmt.Fprintf(out, "  Using %s\n", requested)
			return requested, nil
		}
	} else if validatePython(venvPython) == nil {
		fmt.Fprintf(out, "  Using the environment at %s\n", venvDir)
		return venvPython, nil
	}

	interpreter := requested
	if interpreter == "" {
		if interpreter, err = findPython(); err != nil {
			return "", err
		}
	}
	fmt.Fprintf(out, "  Creating a private Python environment at %s\n", venvDir)
	fmt.Fprintf(out, "  (from %s)...\n", interpreter)
	if err := os.MkdirAll(base, 0700); err != nil {
		return "", fmt.Errorf("create %s: %w", base, err)
	}
	// --clear replaces an environment whose Python was removed or upgraded.
	create := pythonCommand(interpreter, "-m", "venv", "--clear", venvDir)
	create.Stdout = out
	create.Stderr = errOut
	if err := create.Run(); err != nil {
		if runtime.GOOS == "linux" {
			return "", fmt.Errorf("create virtual environment (on Debian or Ubuntu, install it first: sudo apt install python3-venv): %w", err)
		}
		return "", fmt.Errorf("create virtual environment: %w", err)
	}
	if err := validatePython(venvPython); err != nil {
		return "", fmt.Errorf("the new environment at %s does not work: %w", venvDir, err)
	}
	return venvPython, nil
}

// probePackages checks which Python packages are importable.
func probePackages(python string, packages []string) (available, missing []string) {
	script := `import importlib.util, sys
for name in sys.argv[1:]:
    if importlib.util.find_spec(name) is not None:
        print(name)
`
	output, err := pythonCommand(python, append([]string{"-c", script}, packages...)...).Output()
	if err != nil {
		return nil, append([]string(nil), packages...)
	}
	found := make(map[string]bool, len(packages))
	for _, pkg := range strings.Fields(string(output)) {
		found[pkg] = true
	}
	for _, pkg := range packages {
		if found[pkg] {
			available = append(available, pkg)
		} else {
			missing = append(missing, pkg)
		}
	}
	return
}

// checkMissingPackages returns packages required for the chosen model that
// the given Python interpreter doesn't have.
func checkMissingPackages(python string, model modelChoice) []string {
	// Always need huggingface_hub for downloading
	required := []string{"huggingface_hub"}

	switch model.Runtime {
	case "mlx":
		required = append(required, "mlx_lm")
	case "transformers":
		required = append(required, "torch", "transformers")
	}

	available, _ := probePackages(python, required)
	found := make(map[string]bool, len(available))
	for _, pkg := range available {
		found[pkg] = true
	}
	var missing []string
	for _, pkg := range required {
		if !found[pkg] {
			// Convert import name back to pip name
			pipName := strings.ReplaceAll(pkg, "_", "-")
			missing = append(missing, pipName)
		}
	}
	return missing
}

// installPackages runs pip install for the given packages, streaming output
// so the user can see progress.
func installPackages(python string, packages []string, out, errOut io.Writer) error {
	if len(packages) == 0 {
		return nil
	}
	if err := pythonCommand(python, "-m", "pip", "--version").Run(); err != nil {
		fmt.Fprintln(out, "  pip is not available; trying Python's ensurepip...")
		bootstrap := pythonCommand(python, "-m", "ensurepip", "--upgrade")
		bootstrap.Stdout = out
		bootstrap.Stderr = errOut
		if bootstrapErr := bootstrap.Run(); bootstrapErr != nil {
			return fmt.Errorf("pip is unavailable and ensurepip failed: %w", bootstrapErr)
		}
	}

	var others []string
	for _, pkg := range packages {
		if pkg == "torch" && runtime.GOOS == "linux" {
			// The model runs on the CPU, and the default Linux package pulls in
			// several GB of CUDA libraries it would never use.
			fmt.Fprintln(out, "  Installing the CPU-only build of PyTorch...")
			if err := pipInstall(python, out, errOut, "--index-url", torchCPUIndex, "torch"); err != nil {
				return err
			}
			continue
		}
		others = append(others, pkg)
	}
	if len(others) == 0 {
		return nil
	}
	return pipInstall(python, out, errOut, others...)
}

const torchCPUIndex = "https://download.pytorch.org/whl/cpu"

func pipInstall(python string, out, errOut io.Writer, args ...string) error {
	cmd := pythonCommand(python, append([]string{"-m", "pip", "install", "--upgrade"}, args...)...)
	cmd.Stdout = out
	cmd.Stderr = errOut
	if err := cmd.Run(); err != nil {
		return fmt.Errorf(
			"%s -m pip install failed: %w (if this Python is externally managed, select or create a virtual environment and rerun setup)",
			python, err,
		)
	}
	return nil
}

const downloadPathMarker = "CONVERSATION_STENOGRAPHY_MODEL_PATH="

// modelFilePatterns are the files of a model repository that setup downloads.
var modelFilePatterns = []string{"*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"}

// downloadModel uses the huggingface_hub installed in the selected interpreter.
// This avoids depending on a console script being on PATH. Only a marked final
// line is parsed, so progress messages and ANSI color codes can never corrupt
// the path saved in the config.
func downloadModel(python string, m modelChoice, out io.Writer) (modelPath, revision string, err error) {
	fmt.Fprintf(out, "  Fetching model files (this can take several minutes)...\n")
	script := `import os, sys
try:
    from huggingface_hub import snapshot_download
    # Only what the model needs: weights, configuration and tokenizer. Some
    # repositories also carry the weights for other frameworks, which would
    # make GPT-2 a 5 GB download instead of 550 MB.
    path = snapshot_download(repo_id=sys.argv[1], allow_patterns=sys.argv[2:])
except Exception as exc:
    print("Model download failed: " + str(exc), file=sys.stderr)
    raise SystemExit(1)
print("` + downloadPathMarker + `" + os.path.realpath(path))
`
	cmd := pythonCommand(python, append([]string{"-c", script, m.HuggingFace}, modelFilePatterns...)...)
	cmd.Stderr = out
	output, err := cmd.Output()
	if err != nil {
		return "", "", fmt.Errorf("download %s with %s: %w", m.HuggingFace, python, err)
	}

	for _, line := range strings.Split(string(output), "\n") {
		if strings.HasPrefix(line, downloadPathMarker) {
			modelPath = strings.TrimSpace(strings.TrimPrefix(line, downloadPathMarker))
		}
	}
	if err := validateModelPath(modelPath); err != nil {
		return "", "", err
	}
	fmt.Fprintln(out, "  Download complete!")

	revision = filepath.Base(modelPath)
	if revision == "" || revision == "." || revision == "/" {
		revision = "main"
	}
	return modelPath, revision, nil
}

func validateModelPath(path string) error {
	if path == "" {
		return errors.New("download completed without returning a model path")
	}
	info, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("download returned unusable model path %q: %w", path, err)
	}
	if !info.IsDir() {
		return fmt.Errorf("download returned model path %q, which is not a directory", path)
	}
	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer_config.json"} {
		if _, err := os.Stat(filepath.Join(path, name)); err == nil {
			return nil
		}
	}
	return fmt.Errorf("downloaded directory %q does not look like a Hugging Face model", path)
}

func saveLocalGenerativeConfig(path string, cfg localGenerativeConfig) error {
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal config: %w", err)
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return fmt.Errorf("create config directory %s: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, ".conversation-stenography-config-*")
	if err != nil {
		return fmt.Errorf("create temporary config: %w", err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(0600); err != nil {
		tmp.Close()
		return fmt.Errorf("secure temporary config: %w", err)
	}
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		return fmt.Errorf("write temporary config: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close temporary config: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("replace config %s: %w", path, err)
	}
	return nil
}
