package main

import (
	"bufio"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime/debug"
	"strconv"
	"strings"
)

const banner = `
  ╔══════════════════════════════════════════════════╗
  ║       🔒  Conversation Stenography — hidden chat   ║
  ║     Hide secret messages in normal-looking text  ║
  ╚══════════════════════════════════════════════════╝
`

const usage = `Conversation Stenography — hide secret messages inside natural chat text

Usage:
  conversation-stenography                    Set up on first run, then chat
  conversation-stenography chat               Start or resume a conversation
  conversation-stenography simulate           Try it: two people on this device
  conversation-stenography setup              Choose a model and install it
  conversation-stenography doctor             Check the setup and show your setup code
  conversation-stenography conversations      List saved conversations
  conversation-stenography version            Show which version this is

Setup without questions (tell your friend the same -model):
  conversation-stenography setup -model {{default}} -yes
  Models: {{models}}

Advanced:
  conversation-stenography chat -conversation NAME -me NAME
  conversation-stenography chain-send    -from NAME [-state FILE] < plaintext > record.json
  conversation-stenography chain-receive [-state FILE] < record.json > plaintext
  conversation-stenography chain-show    [-state FILE]
  conversation-stenography chain-chat    -as NAME [-state FILE]

Everything the tool creates lives in {{data}}.
Type /quit to leave any interactive mode.`

// version is set by release builds; go install reports the module version.
var version = "dev"

func programVersion() string {
	if version != "dev" {
		return version
	}
	if info, ok := debug.ReadBuildInfo(); ok && info.Main.Version != "" && info.Main.Version != "(devel)" {
		return info.Main.Version
	}
	return version
}

func main() {
	enableTerminalEscapes()
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run(args []string, in io.Reader, out, errOut io.Writer) error {
	if len(args) == 0 {
		return runDefault(in, out, errOut)
	}

	mode := args[0]
	if mode == "help" || mode == "-h" || mode == "--help" {
		data, err := dataDir()
		if err != nil {
			data = "~/.conversation-stenography"
		}
		fmt.Fprintln(out, strings.NewReplacer("{{models}}", modelIDs(), "{{data}}", data, "{{default}}", modelsForThisMachine()[0].ID).Replace(usage))
		return nil
	}
	if mode == "version" || mode == "--version" || mode == "-v" {
		fmt.Fprintln(out, "conversation-stenography", programVersion())
		return nil
	}

	switch mode {
	case "setup":
		return runSetupWizard(args[1:], in, out, errOut)
	case "doctor":
		if len(args) != 1 {
			return errors.New("doctor takes no arguments")
		}
		return runDoctor(out)
	case "chat":
		return runQuickChat(args[1:], in, out, errOut)
	case "simulate":
		return runSimulation(args[1:], in, out, errOut)
	case "conversations":
		if len(args) != 1 {
			return errors.New("conversations takes no arguments")
		}
		return listConversations(out)
	case "chain-send", "chain-receive", "chain-show", "chain-chat":
		return runChain(mode, args[1:], in, out, errOut)
	default:
		return fmt.Errorf("unknown command %q — run \"conversation-stenography help\" to see available commands", mode)
	}
}

// runDefault is what happens when you run the CLI with no arguments.
// If no config exists, it launches the setup wizard. If config exists, it
// launches interactive chat mode.
func runDefault(in io.Reader, out, errOut io.Writer) error {
	fmt.Fprint(out, banner)
	if !fileExists(configPath()) {
		fmt.Fprintln(out, "  Welcome! Let's get you set up.")
		fmt.Fprintln(out)
		return runSetupWizard(nil, in, out, errOut)
	}
	return runQuickChat(nil, in, out, errOut)
}

// runQuickChat is a friendlier wrapper around the chat subcommand. Without
// flags it offers the recent conversations, or asks for the conversation's
// name and yours.
func runQuickChat(args []string, in io.Reader, out, errOut io.Writer) error {
	if len(args) > 0 {
		return runChain("chat", args, in, out, errOut)
	}
	if !fileExists(configPath()) {
		return errors.New("not set up yet: run 'conversation-stenography setup' first")
	}
	ask := newPrompter(in, out)

	fmt.Fprintln(out, "  ┌─────────────────────────────────────┐")
	fmt.Fprintln(out, "  │          Start a conversation        │")
	fmt.Fprintln(out, "  └─────────────────────────────────────┘")
	fmt.Fprintln(out)

	if recent := recentConversations(); len(recent) > 0 {
		fmt.Fprintln(out, "  Recent conversations:")
		for i, entry := range recent {
			fmt.Fprintf(out, "    [%d] %s  (you are %s)\n", i+1, entry.Conversation, entry.Me)
		}
		fmt.Fprintln(out, "    [n] Start a new conversation")
		fmt.Fprintln(out)
		for {
			answer, err := ask.line("  Pick one", "1")
			if err != nil {
				return err
			}
			if strings.EqualFold(answer, "n") {
				break
			}
			if n, err := strconv.Atoi(answer); err == nil && n >= 1 && n <= len(recent) {
				fmt.Fprintln(out)
				return runChain("chat", []string{"-conversation", recent[n-1].Conversation, "-me", recent[n-1].Me}, ask.reader, out, errOut)
			}
			fmt.Fprintf(errOut, "  ⚠ Type a number from 1 to %d, or n.\n", len(recent))
		}
		fmt.Fprintln(out)
	}

	fmt.Fprintln(out, "  Give the conversation a name. Your friend must type exactly the")
	fmt.Fprintln(out, "  same name (it is case-sensitive), so agree on it together.")
	fmt.Fprintln(out)
	conversation, err := ask.line("  Conversation name", "")
	if err != nil {
		return err
	}
	if conversation == "" {
		return errors.New("the conversation needs a name")
	}

	fmt.Fprintln(out)
	fmt.Fprintln(out, "  What's your name in this conversation? Your friend will need it")
	fmt.Fprintln(out, "  too, to read your messages.")
	fmt.Fprintln(out)
	me, err := ask.line("  Your name", "")
	if err != nil {
		return err
	}
	if me == "" {
		return errors.New("your name cannot be empty")
	}

	fmt.Fprintln(out)
	return runChain("chat", []string{"-conversation", conversation, "-me", me}, ask.reader, out, errOut)
}

// prompter asks questions on the terminal and fails cleanly when input ends,
// rather than quietly taking defaults that would install or download things.
// It reads exactly one line per question, so whatever reads reader afterwards,
// such as the chat, sees the rest of the input.
type prompter struct {
	reader *bufio.Reader
	out    io.Writer
}

func newPrompter(in io.Reader, out io.Writer) *prompter {
	return &prompter{reader: bufio.NewReader(in), out: out}
}

var errInputEnded = errors.New("cancelled: input ended before the question was answered")

// line asks a question and returns the trimmed answer, or fallback when the
// answer is empty. A non-empty fallback is shown in brackets.
func (p *prompter) line(question, fallback string) (string, error) {
	if fallback != "" {
		fmt.Fprintf(p.out, "%s [%s]: ", question, fallback)
	} else {
		fmt.Fprintf(p.out, "%s: ", question)
	}
	text, err := p.reader.ReadString('\n')
	if err != nil && !(errors.Is(err, io.EOF) && text != "") {
		if errors.Is(err, io.EOF) {
			fmt.Fprintln(p.out)
			return "", errInputEnded
		}
		return "", err
	}
	if answer := strings.TrimSpace(text); answer != "" {
		return answer, nil
	}
	return fallback, nil
}

// confirm asks a yes/no question whose default is yes.
func (p *prompter) confirm(question string) (bool, error) {
	answer, err := p.line(question+" [Y/n]", "")
	if err != nil {
		return false, err
	}
	answer = strings.ToLower(answer)
	return answer != "n" && answer != "no", nil
}
