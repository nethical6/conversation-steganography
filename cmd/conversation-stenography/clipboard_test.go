package main

import (
	"bufio"
	"bytes"
	"context"
	"path/filepath"
	"strings"
	"testing"

	conversationstenography "github.com/nethical6/conversation-steganography"
)

// stubClipboard replaces the system clipboard for one test.
func stubClipboard(t *testing.T, contents string) *[]string {
	t.Helper()
	var written []string
	oldWrite, oldRead := writeClipboard, readClipboard
	writeClipboard = func(text string) error { written = append(written, text); return nil }
	readClipboard = func() (string, error) { return contents, nil }
	t.Cleanup(func() { writeClipboard, readClipboard = oldWrite, oldRead })
	return &written
}

func TestCopyWalksThroughBubbles(t *testing.T) {
	written := stubClipboard(t, "")
	sent := sentBubbles{bubbles: []string{"one.", "two.", "three."}}
	var out, errOut bytes.Buffer
	for _, argument := range []string{"", "", "1", "", "", ""} {
		sent.copy(&out, &errOut, argument)
	}
	if got := strings.Join(*written, "|"); got != "one.|two.|one.|two.|three." {
		t.Fatalf("copied %q", got)
	}
	if !strings.Contains(errOut.String(), "All bubbles were copied") {
		t.Fatalf("no notice after the last bubble: %q", errOut.String())
	}
	errOut.Reset()
	sent.copy(&out, &errOut, "4")
	if !strings.Contains(errOut.String(), "from 1 to 3") {
		t.Fatalf("out-of-range bubble accepted: %q", errOut.String())
	}
}

func TestCopyReportsMissingClipboard(t *testing.T) {
	stubClipboard(t, "")
	writeClipboard = func(string) error { return errNoClipboard }
	sent := sentBubbles{bubbles: []string{"one."}}
	var out, errOut bytes.Buffer
	sent.copy(&out, &errOut, "")
	if !strings.Contains(errOut.String(), "no clipboard tool") {
		t.Fatalf("got %q", errOut.String())
	}
}

func TestPasteBlockInsertsClipboard(t *testing.T) {
	stubClipboard(t, "second bubble.\nthird bubble.")
	scanner := bufio.NewScanner(strings.NewReader("first bubble.\n/clip\n/end\n"))
	got, ok := readCarrierBlock(scanner, &bytes.Buffer{})
	if !ok || got != "first bubble.\nsecond bubble.\nthird bubble." {
		t.Fatalf("got %q, %v", got, ok)
	}
}

func TestChatCopiesFirstBubbleAfterSending(t *testing.T) {
	written := stubClipboard(t, "")
	key := []byte("0123456789abcdef0123456789abcdef")
	cfg := conversationstenography.GenerativeConfig{Prompt: "P", TopN: 8, Coding: "arithmetic", Temperature: 1}
	chain, err := conversationstenography.NewConversationChain(simulationTestModel{}, key, "copy", cfg)
	if err != nil {
		t.Fatal(err)
	}
	state := persistedChainState{Version: chainStateVersion, Conversation: "copy", Decrypted: map[string]string{}}
	statePath := filepath.Join(t.TempDir(), "state.json")
	var out, errOut bytes.Buffer
	session := chatSession{chain: chain, state: &state, statePath: statePath, stateKey: key, me: "alex", platformMode: true}
	if err := session.run(context.Background(), strings.NewReader("hello\n/quit\n"), &out, &errOut); err != nil {
		t.Fatal(err)
	}
	if len(state.Records) != 1 || len(*written) != 1 {
		t.Fatalf("records %d, copies %d; stderr %q", len(state.Records), len(*written), errOut.String())
	}
	first := conversationstenography.SplitCarrierBubbles(state.Records[0].Encrypted)[0]
	if (*written)[0] != first || !strings.Contains(out.String(), "[1] "+first) || !strings.Contains(out.String(), "Copied bubble 1") {
		t.Fatalf("copied %q; output:\n%s", (*written)[0], out.String())
	}
}

func TestChainConfigCarriesEveryField(t *testing.T) {
	cfg := chainConfig(localGenerativeConfig{TopN: 9, MaxQuestions: 3, MaxBubbleChars: 200, HistoryMessages: 4, LengthBias: 0.2})
	if cfg.TopN != 9 || cfg.MaxQuestions != 3 || cfg.MaxBubbleChars != 200 || cfg.HistoryMessages != 4 || cfg.LengthBias != 0.2 {
		t.Fatalf("got %#v", cfg)
	}
}
