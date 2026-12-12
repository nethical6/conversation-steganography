package main

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	conversationstenography "github.com/nethical6/conversation-steganography"
)

// chatSession drives the "chain-chat" and "chat" interactive REPLs: reading
// commands, dispatching sends/receives, and persisting state after every
// accepted message.
type chatSession struct {
	chain        *conversationstenography.ConversationChain
	state        *persistedChainState
	statePath    string
	stateKey     []byte
	me           string // the local sender; /as changes it in chain-chat
	platformMode bool   // the friendly "chat" interface rather than chain-chat
	setupCode    string
	friend       string // the last sender /paste decoded
	sent         sentBubbles
}

func (s *chatSession) run(ctx context.Context, in io.Reader, out, errOut io.Writer) error {
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 4096), 16*1024*1024)
	if s.platformMode {
		fmt.Fprintln(out)
		fmt.Fprintln(out, "  ┌─────────────────────────────────────┐")
		fmt.Fprintln(out, "  │        🔒  Secure Chat Active       │")
		fmt.Fprintln(out, "  └─────────────────────────────────────┘")
		fmt.Fprintln(out)
		fmt.Fprintf(out, "  Conversation:  %s\n", s.state.Conversation)
		fmt.Fprintf(out, "  You are:       %s\n", s.me)
		fmt.Fprintf(out, "  Setup code:    %s  (your friend's must match)\n", s.setupCode)
		fmt.Fprintln(out)
		fmt.Fprintln(out, "  HOW TO USE:")
		fmt.Fprintln(out, "  • Type a message and press Enter → generates cover text to send")
		fmt.Fprintln(out, "    (long messages become a few chat bubbles; send each one)")
		fmt.Fprintln(out, "  • /copy → copy the next bubble to your clipboard")
		fmt.Fprintln(out, "  • /paste → decode a message your friend sent you")
		fmt.Fprintln(out, "  • /help → see all commands")
		fmt.Fprintln(out, "  • /quit → save and exit")
		fmt.Fprintln(out)
	} else {
		fmt.Fprintf(out, "Group chain ready as %s. Type /help for commands.\n", s.me)
	}
	for {
		fmt.Fprintf(out, "%s> ", s.me)
		if !scanner.Scan() {
			return scanner.Err()
		}
		line := scanner.Text()
		switch {
		case line == "/quit" || line == "/exit":
			fmt.Fprintln(out, "\n  Chat saved. Goodbye! 👋")
			return nil
		case line == "/help":
			if s.platformMode {
				fmt.Fprintln(out, `
  ┌─ Commands ─────────────────────────────────────────┐
  │                                                     │
  │  Messaging:                                         │
  │    Just type      Send a message (generates cover)  │
  │    /copy [N]      Copy bubble N (default: the next) │
  │    /paste [NAME]  Decode bubbles from NAME          │
  │                   (default: your friend; /clip      │
  │                   pastes the clipboard)             │
  │    /send          Multi-line message (end with /end)│
  │                                                     │
  │  Info:                                              │
  │    /show          Show conversation history         │
  │    /status        Show sync info                    │
  │    /record N      Re-print transport record N       │
  │                                                     │
  │  Other:                                             │
  │    /quit          Save and exit                     │
  │                                                     │
  └─────────────────────────────────────────────────────┘`)
			} else {
				fmt.Fprintln(out, `Commands:
  /as NAME          switch the local sender
  /paste [NAME]     paste a raw messaging-app carrier, one bubble per line
                    (/clip inserts the clipboard); finish with /end. NAME
                    defaults to the only other participant
  /copy [N]         copy bubble N of the last sent carrier (default: the next)
  /send             type a multiline plaintext; finish with /end
  /receive JSON     accept a one-line record from another participant
  /show             print from|decrypted|encrypted history
  /status           show identity, state path, and next global index
  /record INDEX     print one transport record as JSON
  /quit             save and exit
Any other line is encrypted and sent as the active participant.`)
			}
		case strings.HasPrefix(line, "/as "):
			name := strings.TrimSpace(strings.TrimPrefix(line, "/as "))
			if name == "" {
				fmt.Fprintln(errOut, "sender name cannot be empty")
				continue
			}
			s.me = name
			fmt.Fprintf(out, "Now sending as %s.\n", s.me)
		case line == "/copy" || strings.HasPrefix(line, "/copy "):
			s.sent.copy(out, errOut, strings.TrimSpace(strings.TrimPrefix(line, "/copy")))
		case line == "/show":
			if err := showChainState(out, *s.state, "table"); err != nil {
				return err
			}
		case line == "/status":
			fmt.Fprintf(out, "conversation=%q me=%q next_index=%d sync=%s setup_code=%s state=%s\n", s.state.Conversation, s.me, len(s.state.Records), s.chain.SyncCode(), s.setupCode, s.statePath)
		case strings.HasPrefix(line, "/record "):
			var index int
			if _, err := fmt.Sscanf(strings.TrimSpace(strings.TrimPrefix(line, "/record ")), "%d", &index); err != nil || index < 0 || index >= len(s.state.Records) {
				fmt.Fprintln(errOut, "invalid record index")
				continue
			}
			fmt.Fprint(out, "record> ")
			if err := json.NewEncoder(out).Encode(s.state.Records[index]); err != nil {
				return err
			}
		case line == "/paste" || strings.HasPrefix(line, "/paste "):
			sender := strings.TrimSpace(strings.TrimPrefix(line, "/paste"))
			if sender == "" {
				sender = s.defaultSender()
			}
			if sender == "" {
				fmt.Fprintln(out, "  Who sent it? Type their name exactly as they chose it")
				fmt.Fprint(out, "  (it is case-sensitive): ")
				if !scanner.Scan() {
					return scanner.Err()
				}
				if sender = strings.TrimSpace(scanner.Text()); sender == "" {
					fmt.Fprintln(errOut, "  ⚠ Sender name cannot be empty. Usage: /paste TheirName")
					continue
				}
			}
			fmt.Fprintln(out)
			fmt.Fprintf(out, "  Paste the message received from %s below, one bubble per line,\n", sender)
			fmt.Fprintln(out, "  or type /clip to paste from the clipboard. Type /end when done:")
			fmt.Fprintln(out)
			carrier, ok := readCarrierBlock(scanner, errOut)
			if !ok {
				return scanner.Err()
			}
			if strings.TrimSpace(carrier) == "" {
				fmt.Fprintln(errOut, "  ⚠ Nothing was pasted.")
				continue
			}
			plaintext, accepted, err := s.chain.Receive(ctx, sender, carrier)
			if err != nil {
				fmt.Fprintln(errOut, "  ⚠ Could not decode:", err)
				fmt.Fprintln(errOut, "    Check that every bubble was pasted exactly and in order, that")
				fmt.Fprintf(errOut, "    %q is the exact name the sender chose, and that your setup\n", sender)
				fmt.Fprintf(errOut, "    codes match (yours is %s).\n", s.setupCode)
				continue
			}
			s.friend = sender
			s.state.Records = s.chain.Records()
			s.state.Decrypted[fmt.Sprint(accepted.Index)] = base64.StdEncoding.EncodeToString(plaintext)
			if err := saveChainState(s.statePath, *s.state, s.stateKey); err != nil {
				return err
			}
			fmt.Fprintf(out, "\n  📩 Message from %s:\n  %s\n\n", sender, plaintext)
		case line == "/send":
			fmt.Fprintln(out, "  Type your message, then /end on a new line:")
			plaintext, ok := readInteractiveBlock(scanner)
			if !ok {
				return scanner.Err()
			}
			if err := s.send(ctx, out, errOut, plaintext); err != nil {
				return err
			}
		case strings.HasPrefix(line, "/receive "):
			encoded := strings.TrimSpace(strings.TrimPrefix(line, "/receive "))
			var incoming conversationstenography.ChainRecord
			if err := json.Unmarshal([]byte(encoded), &incoming); err != nil {
				fmt.Fprintln(errOut, "invalid record:", err)
				continue
			}
			if incoming.Index != uint64(len(s.state.Records)) || incoming.SenderSequence != nextSenderSequence(s.state.Records, incoming.From) {
				fmt.Fprintln(errOut, "receive failed: record metadata does not match expected order")
				continue
			}
			plaintext, accepted, err := s.chain.Receive(ctx, incoming.From, incoming.Encrypted)
			if err != nil {
				fmt.Fprintln(errOut, "receive failed:", err)
				continue
			}
			if incoming.Index != accepted.Index || incoming.SenderSequence != accepted.SenderSequence {
				fmt.Fprintln(errOut, "receive failed: record metadata does not match expected order")
				continue
			}
			s.state.Records = s.chain.Records()
			s.state.Decrypted[fmt.Sprint(accepted.Index)] = base64.StdEncoding.EncodeToString(plaintext)
			if err := saveChainState(s.statePath, *s.state, s.stateKey); err != nil {
				return err
			}
			fmt.Fprintf(out, "decrypted[%d] %s> %s\n", accepted.Index, accepted.From, plaintext)
		case strings.HasPrefix(line, "/"):
			fmt.Fprintln(errOut, "  Unknown command. Type /help to see available commands.")
		default:
			if err := s.send(ctx, out, errOut, line); err != nil {
				return err
			}
		}
	}
}

// defaultSender is who /paste decodes from when no name is given: the one
// other person in the conversation, counting the last sender /paste decoded.
// In a group, or before anyone else has written, there is no default.
func (s *chatSession) defaultSender() string {
	others := map[string]bool{}
	if s.friend != "" && s.friend != s.me {
		others[s.friend] = true
	}
	for _, record := range s.state.Records {
		if record.From != s.me {
			others[record.From] = true
		}
	}
	if len(others) != 1 {
		return ""
	}
	for name := range others {
		return name
	}
	return ""
}

func readInteractiveBlock(scanner *bufio.Scanner) (string, bool) {
	var lines []string
	for scanner.Scan() {
		if scanner.Text() == "/end" {
			return strings.Join(lines, "\n"), true
		}
		lines = append(lines, scanner.Text())
	}
	return "", false
}

// readCarrierBlock reads a pasted carrier up to /end. A /clip line inserts
// the clipboard contents.
func readCarrierBlock(scanner *bufio.Scanner, errOut io.Writer) (string, bool) {
	var lines []string
	for scanner.Scan() {
		switch line := scanner.Text(); line {
		case "/end":
			return strings.Join(lines, "\n"), true
		case "/clip":
			text, err := readClipboard()
			if err != nil {
				fmt.Fprintln(errOut, "  ⚠ Could not read the clipboard:", err)
				continue
			}
			lines = append(lines, text)
		default:
			lines = append(lines, line)
		}
	}
	return "", false
}

// sentBubbles remembers the bubbles of the last sent carrier for /copy.
type sentBubbles struct {
	bubbles []string
	next    int // index of the bubble /copy copies by default
}

func (s *sentBubbles) copy(out, errOut io.Writer, argument string) {
	if len(s.bubbles) == 0 {
		fmt.Fprintln(errOut, "  ⚠ Nothing to copy yet: send a message first.")
		return
	}
	index := s.next
	if argument != "" {
		var number int
		if _, err := fmt.Sscanf(argument, "%d", &number); err != nil || number < 1 || number > len(s.bubbles) {
			fmt.Fprintf(errOut, "  ⚠ Choose a bubble from 1 to %d.\n", len(s.bubbles))
			return
		}
		index = number - 1
	}
	if index >= len(s.bubbles) {
		fmt.Fprintln(errOut, "  ⚠ All bubbles were copied. Use /copy N to copy one again.")
		return
	}
	if err := writeClipboard(s.bubbles[index]); err != nil {
		fmt.Fprintln(errOut, "  ⚠ Could not copy:", err)
		return
	}
	s.next = index + 1
	fmt.Fprintf(out, "  📋 Copied bubble %d of %d.", index+1, len(s.bubbles))
	if s.next < len(s.bubbles) {
		fmt.Fprintf(out, " After sending it, /copy copies bubble %d.", s.next+1)
	}
	fmt.Fprintln(out)
}

func (s *chatSession) send(ctx context.Context, out, errOut io.Writer, plaintext string) error {
	if plaintext == "" {
		fmt.Fprintln(errOut, "  Message cannot be empty.")
		return nil
	}
	fmt.Fprint(out, "  ⏳ Generating cover text...")
	record, err := s.chain.Send(ctx, s.me, []byte(plaintext))
	fmt.Fprint(out, "\r\033[K") // clear the thinking indicator
	if err != nil {
		fmt.Fprintln(errOut, "  ⚠ Send failed:", err)
		return nil
	}
	s.state.Records = s.chain.Records()
	s.state.Decrypted[fmt.Sprint(record.Index)] = base64.StdEncoding.EncodeToString([]byte(plaintext))
	if err := saveChainState(s.statePath, *s.state, s.stateKey); err != nil {
		return err
	}
	s.sent = sentBubbles{bubbles: conversationstenography.SplitCarrierBubbles(record.Encrypted)}
	if s.platformMode {
		fmt.Fprintln(out)
		if len(s.sent.bubbles) == 1 {
			fmt.Fprintln(out, "  ┌─── SEND THIS in your messaging app ───┐")
		} else {
			fmt.Fprintf(out, "  ┌─── SEND THESE %d MESSAGES in order ───┐\n", len(s.sent.bubbles))
		}
		fmt.Fprintln(out)
		for i, bubble := range s.sent.bubbles {
			fmt.Fprintf(out, "  [%d] %s\n", i+1, bubble)
		}
		fmt.Fprintln(out)
		fmt.Fprintln(out, "  └─── END — send as "+s.me+" ───────────────┘")
		s.sent.copy(out, errOut, "")
		fmt.Fprintln(out)
	} else {
		fmt.Fprintf(out, "%s\nsent[%d] %s\nrecord> ", record.Encrypted, record.Index, record.From)
		if err := json.NewEncoder(out).Encode(record); err != nil {
			return err
		}
	}
	return nil
}

func nextSenderSequence(records []conversationstenography.ChainRecord, from string) uint64 {
	var sequence uint64
	for _, record := range records {
		if record.From == from {
			sequence++
		}
	}
	return sequence
}
