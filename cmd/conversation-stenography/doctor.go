package main

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
)

// runDoctor checks every piece the chat needs, without loading the model,
// and says how to fix what is broken.
func runDoctor(out io.Writer) error {
	problems := 0
	check := func(ok bool, label, detail, fix string) {
		mark := "✅"
		if !ok {
			mark = "❌"
			problems++
		}
		fmt.Fprintf(out, "  %s %-14s %s\n", mark, label, detail)
		if !ok && fix != "" {
			fmt.Fprintf(out, "     %-14s → %s\n", "", fix)
		}
	}
	rerunSetup := "run: " + commandName() + " setup"

	path := configPath()
	if !fileExists(path) {
		check(false, "Settings", "none found", rerunSetup)
		return fmt.Errorf("not set up yet")
	}
	local, err := loadLocalGenerativeConfig(path)
	if err != nil {
		check(false, "Settings", err.Error(), rerunSetup)
		return fmt.Errorf("the settings file cannot be read")
	}
	check(true, "Settings", path, "")

	settings := modelSettings{
		Python:   envOr("CONVERSATION_STENOGRAPHY_PYTHON", defaultString(local.Python, "python3")),
		Runtime:  envOr("CONVERSATION_STENOGRAPHY_RUNTIME", defaultString(local.Runtime, "transformers")),
		Model:    envOr("CONVERSATION_STENOGRAPHY_MODEL", local.Model),
		Revision: envOr("CONVERSATION_STENOGRAPHY_REVISION", defaultString(local.Revision, "main")),
	}
	local = settings.apply(local)

	pythonOK := validatePython(settings.Python) == nil
	version := ""
	if output, err := exec.Command(settings.Python, "--version").CombinedOutput(); err == nil {
		version = " (" + strings.TrimSpace(string(output)) + ")"
	}
	check(pythonOK, "Python", settings.Python+version, rerunSetup)

	if pythonOK {
		missing := checkMissingPackages(settings.Python, modelChoice{Runtime: settings.Runtime})
		if len(missing) == 0 {
			check(true, "Packages", "everything the "+settings.Runtime+" runtime needs", "")
		} else {
			check(false, "Packages", "missing "+strings.Join(missing, ", "),
				fmt.Sprintf("run: %s -m pip install %s", settings.Python, strings.Join(missing, " ")))
		}
	}

	switch info, err := os.Stat(settings.Model); {
	case settings.Model == "":
		check(false, "Model", "none configured", rerunSetup)
	case err == nil && info.IsDir():
		if err := validateModelPath(settings.Model); err != nil {
			check(false, "Model", err.Error(), rerunSetup)
		} else {
			check(true, "Model", modelIdentity(local), "")
		}
	case strings.HasPrefix(settings.Model, "/") || strings.HasPrefix(settings.Model, "."):
		check(false, "Model", settings.Model+" is missing", rerunSetup)
	default:
		check(true, "Model", settings.Model+" (downloaded on first use)", "")
	}

	if script, err := backendScript(settings.Runtime); err != nil {
		check(false, "Backend", err.Error(), "check that your home folder is writable")
	} else {
		check(true, "Backend", script, "")
	}

	clipboard := ""
	for _, command := range clipboardCommands(true) {
		if _, err := exec.LookPath(command.name); err == nil {
			clipboard = command.name
			break
		}
	}
	if clipboard != "" {
		fmt.Fprintf(out, "  ✅ %-14s %s\n", "Clipboard", clipboard)
	} else {
		fmt.Fprintf(out, "  ⚠️  %-14s none found: /copy will not work, so copy bubbles by hand\n", "Clipboard")
		fmt.Fprintf(out, "     %-14s → install wl-clipboard, xclip or xsel\n", "")
	}

	fmt.Fprintln(out)
	fmt.Fprintf(out, "  Setup code: %s\n", setupCode(local))
	fmt.Fprintln(out, "  Your friend's doctor must show the same code, or you won't be able")
	fmt.Fprintln(out, "  to read each other's messages.")
	if problems > 0 {
		return fmt.Errorf("found %d problem(s)", problems)
	}
	return nil
}
