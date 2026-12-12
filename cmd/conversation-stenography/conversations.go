package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// defaultConversationState, listConversations, and safeStateName manage the
// per-conversation state files stored under
// ~/.conversation-stenography/conversations/ for the "chat" subcommand.

// recentConversation is a conversation the chat can resume without asking for
// its name and the user's name again. State file names already contain both
// (lowercased), so recent.json reveals no more than the files beside it; the
// messages stay encrypted.
type recentConversation struct {
	Conversation string `json:"conversation"`
	Me           string `json:"me"`
}

const maxRecentConversations = 8

func recentConversationsPath() (string, error) {
	base, err := dataDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "recent.json"), nil
}

// recentConversations lists conversations from the most recently opened.
func recentConversations() []recentConversation {
	path, err := recentConversationsPath()
	if err != nil {
		return nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var recent []recentConversation
	if json.Unmarshal(data, &recent) != nil {
		return nil
	}
	return recent
}

// rememberConversation moves a conversation to the top of the recent list.
func rememberConversation(conversation, me string) error {
	path, err := recentConversationsPath()
	if err != nil {
		return err
	}
	recent := []recentConversation{{Conversation: conversation, Me: me}}
	for _, entry := range recentConversations() {
		if entry != recent[0] && len(recent) < maxRecentConversations {
			recent = append(recent, entry)
		}
	}
	data, err := json.MarshalIndent(recent, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	temporary := path + ".tmp"
	if err := os.WriteFile(temporary, append(data, '\n'), 0600); err != nil {
		return err
	}
	return os.Rename(temporary, path)
}

func defaultConversationState(conversation, me string) (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("find home directory: %w", err)
	}
	digest := sha256.Sum256([]byte(conversation + "\x00" + me))
	name := safeStateName(conversation) + "--" + safeStateName(me) + "--" + fmt.Sprintf("%x", digest[:5]) + ".json"
	renamed := filepath.Join(home, ".conversation-stenography", "conversations", name)
	legacy := filepath.Join(home, ".decalgo", "conversations", name)
	if _, err := os.Stat(renamed); errors.Is(err, os.ErrNotExist) {
		if _, legacyErr := os.Stat(legacy); legacyErr == nil {
			return legacy, nil
		}
	}
	return renamed, nil
}

func listConversations(out io.Writer) error {
	home, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	count := 0
	seen := make(map[string]bool)
	for _, entry := range recentConversations() {
		if count == 0 {
			fmt.Fprintln(out, "Recent conversations (resume with: conversation-stenography chat):")
		}
		fmt.Fprintf(out, "  %s  (you are %s)\n", entry.Conversation, entry.Me)
		if path, err := defaultConversationState(entry.Conversation, entry.Me); err == nil {
			seen[filepath.Base(path)] = true
		}
		count++
	}
	listedRecent := count > 0
	for _, directory := range []string{
		filepath.Join(home, ".conversation-stenography", "conversations"),
		filepath.Join(home, ".decalgo", "conversations"),
	} {
		entries, err := os.ReadDir(directory)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return fmt.Errorf("list conversations: %w", err)
		}
		for _, entry := range entries {
			if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" || seen[entry.Name()] {
				continue
			}
			if listedRecent {
				fmt.Fprintln(out, "Other saved conversation files:")
				listedRecent = false
			}
			fmt.Fprintln(out, strings.TrimSuffix(entry.Name(), ".json"))
			seen[entry.Name()] = true
			count++
		}
	}
	if count == 0 {
		fmt.Fprintln(out, "No local conversations yet.")
	}
	return nil
}

func safeStateName(value string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(value) {
		if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' {
			b.WriteRune(r)
		} else if b.Len() > 0 && !strings.HasSuffix(b.String(), "-") {
			b.WriteByte('-')
		}
		if b.Len() >= 32 {
			break
		}
	}
	name := strings.Trim(b.String(), "-")
	if name == "" {
		return "conversation"
	}
	return name
}
