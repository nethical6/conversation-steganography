package main

import (
	"bytes"
	"context"
	"fmt"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	conversationstenography "github.com/nethical6/conversation-steganography"
)

// stubSecrets answers the hidden phrase prompts in order.
func stubSecrets(t *testing.T, answers ...string) *int {
	t.Helper()
	t.Setenv("CONVERSATION_STENOGRAPHY_SECRET", "")
	t.Setenv("DECALGO_SECRET", "")
	t.Setenv("CONVERSATION_STENOGRAPHY_KEY", "")
	t.Setenv("DECALGO_KEY", "")
	asked := 0
	old := readSecret
	readSecret = func(string) (string, error) {
		if asked >= len(answers) {
			return "", fmt.Errorf("asked for a phrase %d times", asked+1)
		}
		asked++
		return answers[asked-1], nil
	}
	t.Cleanup(func() { readSecret = old })
	return &asked
}

func TestGeneratePhrase(t *testing.T) {
	phrase, err := generatePhrase()
	if err != nil {
		t.Fatal(err)
	}
	if !regexp.MustCompile(`^[a-z2-9]{4}(-[a-z2-9]{4}){4}$`).MatchString(phrase) || strings.ContainsAny(phrase, "ilo01") {
		t.Fatalf("phrase %q", phrase)
	}
	if _, err := conversationstenography.DeriveKeyFromPhrase(phrase, "c"); err != nil {
		t.Fatalf("generated phrase is not accepted: %v", err)
	}
}

func TestNewConversationGeneratesPhraseOnEnter(t *testing.T) {
	stubSecrets(t, "")
	var out bytes.Buffer
	key, _, err := unlockConversation("plans", filepath.Join(t.TempDir(), "state.json"), &out, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	phrase := regexp.MustCompile(`Your new phrase:\s+(\S+)`).FindStringSubmatch(out.String())
	if phrase == nil {
		t.Fatalf("no phrase shown:\n%s", out.String())
	}
	want, _ := conversationstenography.DeriveKeyFromPhrase(phrase[1], "plans")
	if !bytes.Equal(key, want) {
		t.Fatal("key does not come from the phrase that was shown")
	}
}

func TestNewConversationConfirmsTypedPhrase(t *testing.T) {
	phrase := "purple elephant dances under crimson moonlight"
	asked := stubSecrets(t, "too short", phrase, "purple elephant dances", phrase, phrase)
	var errOut bytes.Buffer
	key, _, err := unlockConversation("plans", filepath.Join(t.TempDir(), "state.json"), &bytes.Buffer{}, &errOut)
	if err != nil {
		t.Fatal(err)
	}
	if *asked != 5 || !strings.Contains(errOut.String(), "16 characters") || !strings.Contains(errOut.String(), "differ") {
		t.Fatalf("asked %d times; stderr:\n%s", *asked, errOut.String())
	}
	want, _ := conversationstenography.DeriveKeyFromPhrase(phrase, "plans")
	if !bytes.Equal(key, want) {
		t.Fatal("wrong key")
	}
}

func TestSavedConversationRetriesWrongPhrase(t *testing.T) {
	phrase := "purple elephant dances under crimson moonlight"
	key, _ := conversationstenography.DeriveKeyFromPhrase(phrase, "plans")
	path := filepath.Join(t.TempDir(), "state.json")
	saved := persistedChainState{Version: chainStateVersion, Conversation: "plans", Decrypted: map[string]string{},
		Records: []conversationstenography.ChainRecord{{From: "bob", Encrypted: "hi"}}}
	if err := saveChainState(path, saved, key); err != nil {
		t.Fatal(err)
	}
	stubSecrets(t, "purple elephant dances under crimson moonlite", phrase)
	var errOut bytes.Buffer
	_, state, err := unlockConversation("plans", path, &bytes.Buffer{}, &errOut)
	if err != nil {
		t.Fatal(err)
	}
	if len(state.Records) != 1 || !strings.Contains(errOut.String(), "does not open") {
		t.Fatalf("records %d; stderr %q", len(state.Records), errOut.String())
	}

	stubSecrets(t, "wrong wrong wrong wrong", "wrong wrong wrong wrong", "wrong wrong wrong wrong")
	if _, _, err := unlockConversation("plans", path, &bytes.Buffer{}, &bytes.Buffer{}); err == nil || !strings.Contains(err.Error(), "3 tries") {
		t.Fatalf("got %v", err)
	}
}

func TestRecentConversations(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	if got := recentConversations(); len(got) != 0 {
		t.Fatalf("fresh home has %v", got)
	}
	for i := 0; i < maxRecentConversations+2; i++ {
		if err := rememberConversation(fmt.Sprintf("chat-%d", i), "alex"); err != nil {
			t.Fatal(err)
		}
	}
	if err := rememberConversation("chat-3", "alex"); err != nil {
		t.Fatal(err)
	}
	recent := recentConversations()
	if len(recent) != maxRecentConversations {
		t.Fatalf("kept %d conversations", len(recent))
	}
	if recent[0].Conversation != "chat-3" || recent[1].Conversation != fmt.Sprintf("chat-%d", maxRecentConversations+1) {
		t.Fatalf("order %v", recent)
	}
	for _, entry := range recent[1:] {
		if entry.Conversation == "chat-3" {
			t.Fatal("conversation listed twice")
		}
	}
	var out bytes.Buffer
	if err := listConversations(&out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "chat-3  (you are alex)") {
		t.Fatalf("list:\n%s", out.String())
	}
}

func TestPasteDefaultsToTheOtherPerson(t *testing.T) {
	stubClipboard(t, "")
	key := []byte("0123456789abcdef0123456789abcdef")
	cfg := conversationstenography.GenerativeConfig{Prompt: "P", TopN: 8, Coding: "arithmetic", Temperature: 1}
	alice, err := conversationstenography.NewConversationChain(simulationTestModel{}, key, "paste", cfg)
	if err != nil {
		t.Fatal(err)
	}
	bob, err := conversationstenography.NewConversationChain(simulationTestModel{}, key, "paste", cfg)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	var input strings.Builder
	for i, text := range []string{"first secret", "second secret"} {
		record, err := alice.Send(ctx, "Alice", []byte(text))
		if err != nil {
			t.Fatal(err)
		}
		input.WriteString("/paste\n")
		if i == 0 {
			input.WriteString("Alice\n") // nobody else has written yet, so Bob is asked
		}
		input.WriteString(strings.Join(conversationstenography.SplitCarrierBubbles(record.Encrypted), "\n") + "\n/end\n")
	}
	input.WriteString("/quit\n")

	state := persistedChainState{Version: chainStateVersion, Conversation: "paste", Decrypted: map[string]string{}}
	session := chatSession{chain: bob, state: &state, statePath: filepath.Join(t.TempDir(), "bob.json"), stateKey: key, me: "Bob", platformMode: true}
	var out, errOut bytes.Buffer
	if err := session.run(ctx, strings.NewReader(input.String()), &out, &errOut); err != nil {
		t.Fatal(err)
	}
	text := out.String()
	if strings.Count(text, "Who sent it?") != 1 || !strings.Contains(text, "first secret") || !strings.Contains(text, "second secret") {
		t.Fatalf("output:\n%s\nstderr:\n%s", text, errOut.String())
	}
}

func TestDefaultSenderNeedsExactlyOneOtherPerson(t *testing.T) {
	state := persistedChainState{Records: []conversationstenography.ChainRecord{{From: "me"}, {From: "bob"}, {From: "bob"}}}
	session := chatSession{state: &state, me: "me"}
	if got := session.defaultSender(); got != "bob" {
		t.Fatalf("got %q", got)
	}
	state.Records = append(state.Records, conversationstenography.ChainRecord{From: "carol"})
	if got := session.defaultSender(); got != "" {
		t.Fatalf("group chat defaulted to %q", got)
	}
}
