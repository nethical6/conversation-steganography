package main

import (
	"crypto/rand"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"math/big"
	"strings"

	conversationstenography "github.com/nethical6/conversation-steganography"

	"golang.org/x/term"
)

// generativeKey reads the plain CONVERSATION_STENOGRAPHY_KEY used by the (non-phrase-based)
// generative codec secure mode.
func generativeKey() ([]byte, error) {
	keyText := strings.TrimSpace(envOr("CONVERSATION_STENOGRAPHY_KEY", ""))
	if keyText == "" {
		return nil, errors.New("CONVERSATION_STENOGRAPHY_KEY is required in secure mode")
	}
	key, err := base64.StdEncoding.DecodeString(keyText)
	if err != nil || len(key) < 16 {
		return nil, errors.New("CONVERSATION_STENOGRAPHY_KEY must be base64 encoding of at least 16 bytes")
	}
	return key, nil
}

// conversationKey resolves the key for a conversation chain, preferring a
// shared secret phrase (CONVERSATION_STENOGRAPHY_SECRET, or an interactive prompt) over the
// legacy CONVERSATION_STENOGRAPHY_KEY.
func conversationKey(conversation string, allowPrompt bool, errOut io.Writer) ([]byte, error) {
	phrase := envOr("CONVERSATION_STENOGRAPHY_SECRET", "")
	keyText := strings.TrimSpace(envOr("CONVERSATION_STENOGRAPHY_KEY", ""))
	if phrase == "" && allowPrompt && keyText == "" {
		var err error
		if phrase, err = readSecret("Shared secret phrase: "); err != nil {
			return nil, err
		}
	}
	if phrase != "" {
		key, err := conversationstenography.DeriveKeyFromPhrase(phrase, conversation)
		if err != nil {
			return nil, err
		}
		fmt.Fprintln(errOut, "Using the shared phrase; it is not stored in conversation state.")
		return key, nil
	}
	if keyText != "" {
		key, err := base64.StdEncoding.DecodeString(keyText)
		if err != nil || len(key) < 16 {
			return nil, errors.New("CONVERSATION_STENOGRAPHY_KEY must be base64 encoding of at least 16 bytes")
		}
		return key, nil
	}
	return nil, errors.New("set CONVERSATION_STENOGRAPHY_SECRET to the physically shared phrase (or CONVERSATION_STENOGRAPHY_KEY)")
}

// readSecret reads one line from the terminal without showing it. Tests
// replace it.
var readSecret = readTerminalSecret

func readTerminalSecret(prompt string) (string, error) {
	in, out, err := openTerminal()
	if err != nil {
		return "", errors.New("cannot prompt for the secret phrase; set CONVERSATION_STENOGRAPHY_SECRET")
	}
	defer in.Close()
	if out != in {
		defer out.Close()
	}
	fmt.Fprint(out, prompt)
	secret, err := term.ReadPassword(int(in.Fd()))
	fmt.Fprintln(out)
	if err != nil {
		return "", fmt.Errorf("read secret phrase: %w", err)
	}
	return string(secret), nil
}

const phraseAttempts = 3

// unlockConversation gets the key for an interactive chat and loads its saved
// state. A saved conversation asks for the phrase until it opens the state. A
// new one takes a phrase typed twice, or generates one when the user just
// presses Enter.
func unlockConversation(conversation, statePath string, out, errOut io.Writer) ([]byte, persistedChainState, error) {
	if envOr("CONVERSATION_STENOGRAPHY_SECRET", "") != "" || envOr("CONVERSATION_STENOGRAPHY_KEY", "") != "" {
		key, err := conversationKey(conversation, false, errOut)
		if err != nil {
			return nil, persistedChainState{}, err
		}
		state, err := loadChainState(statePath, conversation, key)
		return key, state, err
	}

	if fileExists(statePath) {
		for attempt := 1; attempt <= phraseAttempts; attempt++ {
			phrase, err := readSecret("  Shared secret phrase: ")
			if err != nil {
				return nil, persistedChainState{}, err
			}
			key, err := conversationstenography.DeriveKeyFromPhrase(phrase, conversation)
			if err == nil {
				state, loadErr := loadChainState(statePath, conversation, key)
				if !errors.Is(loadErr, errWrongPhrase) {
					return key, state, loadErr
				}
			}
			fmt.Fprintln(errOut, "  ⚠ That phrase does not open this conversation.")
		}
		return nil, persistedChainState{}, fmt.Errorf("the phrase did not open %q after %d tries", conversation, phraseAttempts)
	}

	fmt.Fprintln(out, "  This is a new conversation. You and your friend need the same")
	fmt.Fprintln(out, "  secret phrase. Type the one you agreed on, or press Enter to")
	fmt.Fprintln(out, "  create a strong one now.")
	fmt.Fprintln(out)
	for attempt := 1; attempt <= phraseAttempts; attempt++ {
		phrase, err := readSecret("  Shared secret phrase: ")
		if err != nil {
			return nil, persistedChainState{}, err
		}
		if strings.TrimSpace(phrase) == "" {
			if phrase, err = generatePhrase(); err != nil {
				return nil, persistedChainState{}, err
			}
			fmt.Fprintln(out)
			fmt.Fprintf(out, "  🔑 Your new phrase:  %s\n", phrase)
			fmt.Fprintln(out)
			fmt.Fprintln(out, "  Give it to your friend in person, never through the chat app.")
			fmt.Fprintln(out, "  It is not saved anywhere: keep it somewhere safe, such as a")
			fmt.Fprintln(out, "  password manager. You will type it each time you open this chat.")
			fmt.Fprintln(out)
		} else if len(phrase) < 16 {
			fmt.Fprintln(errOut, "  ⚠ The phrase needs at least 16 characters. Try a few random words.")
			continue
		} else if again, err := readSecret("  Type it again to confirm: "); err != nil {
			return nil, persistedChainState{}, err
		} else if again != phrase {
			fmt.Fprintln(errOut, "  ⚠ The two phrases differ. Try again.")
			continue
		}
		key, err := conversationstenography.DeriveKeyFromPhrase(phrase, conversation)
		if err != nil {
			return nil, persistedChainState{}, err
		}
		state, err := loadChainState(statePath, conversation, key)
		return key, state, err
	}
	return nil, persistedChainState{}, errors.New("no secret phrase was set")
}

// phraseAlphabet leaves out characters that are easy to confuse when read
// aloud or copied by hand (i, l, o, 0, 1).
const phraseAlphabet = "abcdefghjkmnpqrstuvwxyz23456789"

// generatePhrase returns a random phrase of five four-character groups,
// about 99 bits of entropy.
func generatePhrase() (string, error) {
	groups := make([]string, 5)
	limit := big.NewInt(int64(len(phraseAlphabet)))
	for i := range groups {
		var group [4]byte
		for j := range group {
			n, err := rand.Int(rand.Reader, limit)
			if err != nil {
				return "", fmt.Errorf("generate phrase: %w", err)
			}
			group[j] = phraseAlphabet[n.Int64()]
		}
		groups[i] = string(group[:])
	}
	return strings.Join(groups, "-"), nil
}
