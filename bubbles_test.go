package conversationstenography

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"sort"
	"strings"
	"testing"
)

// bubbleModel is a masking backend over single-character tokens that ends a
// sentence every few tokens and, right after one, prefers its end-of-turn
// token the way a chat model does.
type bubbleModel struct{ masks map[string]map[int]bool }

const bubbleVocabulary = "abcde .!"

func newBubbleModel() *bubbleModel { return &bubbleModel{masks: map[string]map[int]bool{}} }

func (*bubbleModel) Fingerprint() string { return "bubble-v1" }
func (*bubbleModel) Tokenize(_ context.Context, text string) ([]int, error) {
	ids := make([]int, 0, len(text))
	for _, r := range text {
		if id := strings.IndexRune(bubbleVocabulary, r); id >= 0 {
			ids = append(ids, id)
		} else {
			ids = append(ids, 1000+int(r))
		}
	}
	return ids, nil
}
func (*bubbleModel) Detokenize(_ context.Context, ids []int) (string, error) {
	var b strings.Builder
	for _, id := range ids {
		if id < len(bubbleVocabulary) {
			b.WriteByte(bubbleVocabulary[id])
		} else {
			b.WriteRune(rune(id - 1000))
		}
	}
	return b.String(), nil
}
func (*bubbleModel) Next(context.Context, []int, int) ([]TokenCandidate, error) {
	return nil, errors.New("bubbleModel only serves masked requests")
}
func (m *bubbleModel) EnsureMask(_ context.Context, name string, exclude func(string) bool) error {
	set := map[int]bool{}
	for id := range bubbleVocabulary {
		if exclude(bubbleVocabulary[id : id+1]) {
			set[id] = true
		}
	}
	m.masks[name] = set
	return nil
}
func (m *bubbleModel) NextMasked(_ context.Context, req NextRequest) (NextResult, error) {
	var out []TokenCandidate
	for id := range bubbleVocabulary {
		excluded := false
		for _, name := range req.Masks {
			excluded = excluded || m.masks[name][id]
		}
		if excluded {
			continue
		}
		score := float64((len(req.Tokens)*7 + id*13) % 17)
		if id == 6 && len(req.Visible)%6 == 5 {
			score = 100
		}
		out = append(out, TokenCandidate{ID: id, LogProb: score, Text: bubbleVocabulary[id : id+1]})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].LogProb == out[j].LogProb {
			return out[i].ID < out[j].ID
		}
		return out[i].LogProb > out[j].LogProb
	})
	result := NextResult{Candidates: out[:req.TopN]}
	if len(req.EndTokens) != 0 {
		result.HasEnd, result.EndScore = true, -100
		if n := len(req.Visible); n > 0 && (req.Visible[n-1] == 6 || req.Visible[n-1] == 7) {
			result.EndScore = 100
		}
	}
	return result, nil
}

func newBubbleCodec(t *testing.T) *GenerativeCodec {
	t.Helper()
	codec, err := NewGenerativeCodec(newBubbleModel(), GenerativeConfig{Prompt: "P", TopN: 4, Coding: "arithmetic",
		FinishTokens: 8, BubbleSeparator: "||", BubbleEnds: []string{"#", "multi-token end"}})
	if err != nil {
		t.Fatal(err)
	}
	return codec
}

func TestCarrierSplitsIntoBubblesWhereTheModelEndsItsTurn(t *testing.T) {
	ctx := context.Background()
	codec := newBubbleCodec(t)
	rng := rand.New(rand.NewSource(5))
	sawSeveral := false
	for size := 0; size <= 40; size++ {
		want := make([]byte, size)
		rng.Read(want)
		text, _, err := codec.EncodeUnframedWithMetrics(ctx, want)
		if err != nil {
			t.Fatalf("size %d encode: %v", size, err)
		}
		bubbles := strings.Split(text, "\n")
		sawSeveral = sawSeveral || len(bubbles) > 1
		for i, bubble := range bubbles {
			if bubble == "" || bubble != strings.TrimSpace(bubble) {
				t.Fatalf("size %d bubble %d is not trim-stable: %q", size, i, bubble)
			}
			if i < len(bubbles)-1 && !endsSentenceExactly(bubble) {
				t.Fatalf("size %d bubble %d closed mid-sentence: %q", size, i, bubble)
			}
		}
		// Messaging apps and terminals may add whitespace around each bubble.
		messy := " " + strings.ReplaceAll(text, "\n", "  \r\n\r\n  ") + "\n"
		candidates, err := codec.DecodeUnframedCandidates(ctx, messy)
		if err != nil {
			t.Fatalf("size %d decode: %v", size, err)
		}
		found := false
		for _, candidate := range candidates {
			found = found || bytes.Equal(candidate, want)
		}
		if !found {
			t.Fatalf("size %d payload missing from %d candidates; carrier %q", size, len(candidates), text)
		}
	}
	if !sawSeveral {
		t.Fatal("no carrier used more than one bubble")
	}
}

func TestFramedBubbleRoundTrip(t *testing.T) {
	ctx := context.Background()
	codec := newBubbleCodec(t)
	want := []byte("framed payload spanning several chat bubbles")
	text, err := codec.Encode(ctx, want)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, "\n") {
		t.Fatalf("expected several bubbles: %q", text)
	}
	got, err := codec.Decode(ctx, text)
	if err != nil || !bytes.Equal(got, want) {
		t.Fatalf("got %q, %v", got, err)
	}
	// Dropping the last bubble must not decode.
	bubbles := strings.Split(text, "\n")
	if _, err := codec.Decode(ctx, strings.Join(bubbles[:len(bubbles)-1], "\n")); err == nil {
		t.Fatal("carrier without its last bubble decoded")
	}
}

func TestBubblesRequireArithmeticCoding(t *testing.T) {
	if _, err := NewGenerativeCodec(fakeModel{"fixture-v1"}, GenerativeConfig{Prompt: "P", TopN: 8, Coding: "uniform", BubbleSeparator: "\n\n"}); err == nil {
		t.Fatal("bubbles accepted with uniform coding")
	}
	if _, err := NewGenerativeCodec(fakeModel{"fixture-v1"}, GenerativeConfig{Prompt: "P", TopN: 8, Coding: "arithmetic", RefreshSentences: true, BubbleSeparator: "\n\n"}); err == nil {
		t.Fatal("bubbles accepted with sentence refresh")
	}
}

func TestChainDefaultsChooseBubbleFormat(t *testing.T) {
	llama := withChainDefaults(GenerativeConfig{Coding: "arithmetic", ChainSystem: "Reply casually."})
	if llama.BubbleSeparator != "\n\n" || !reflect.DeepEqual(llama.BubbleEnds, []string{"\n\n", "<|eot_id|>"}) {
		t.Fatalf("llama defaults: %#v", llama)
	}
	plain := withChainDefaults(GenerativeConfig{Coding: "arithmetic", Prompt: "The weather today is"})
	if plain.BubbleSeparator != "\n\n" || !reflect.DeepEqual(plain.BubbleEnds, []string{"\n\n"}) {
		t.Fatalf("plain defaults: %#v", plain)
	}
	if framed := withChainDefaults(GenerativeConfig{Coding: "arithmetic", RefreshSentences: true}); framed.BubbleSeparator != "" {
		t.Fatalf("bubbles enabled with sentence refresh: %#v", framed)
	}
}

func TestChainReceivesBubblesPastedWithExtraWhitespace(t *testing.T) {
	ctx := context.Background()
	cfg := GenerativeConfig{Prompt: "P", TopN: 4, Coding: "arithmetic", FinishTokens: 8, MaxBubbleChars: 40}
	key := []byte("0123456789abcdef0123456789abcdef")
	sender, err := NewConversationChain(newBubbleModel(), key, "bubbles", cfg)
	if err != nil {
		t.Fatal(err)
	}
	receiver, err := NewConversationChain(newBubbleModel(), key, "bubbles", cfg)
	if err != nil {
		t.Fatal(err)
	}
	message := []byte("a message long enough to need more than one forty character bubble")
	record, err := sender.Send(ctx, "bob", message)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(record.Encrypted, "\n") {
		t.Fatalf("expected several bubbles: %q", record.Encrypted)
	}
	pasted := "  " + strings.ReplaceAll(record.Encrypted, "\n", " \r\n\r\n ") + " \n"
	got, accepted, err := receiver.Receive(ctx, "bob", pasted)
	if err != nil || !bytes.Equal(got, message) {
		t.Fatalf("got %q, %v", got, err)
	}
	if accepted.Encrypted != record.Encrypted {
		t.Fatalf("receiver stored %q; sender stored %q", accepted.Encrypted, record.Encrypted)
	}
}

func TestCarrierRejectionChecksEachBubble(t *testing.T) {
	if got := carrierRejection("Good morning to you.\nHow was the trip?", 2, true); got != "" {
		t.Fatalf("natural bubbles rejected: %s", got)
	}
	if got := carrierRejection("Good morning to you.\nand then", 2, true); got != "bubble 2 does not end with a full sentence" {
		t.Fatalf("got %q", got)
	}
	// A phrase may recur across bubbles, as it does in real chats.
	if got := carrierRejection("I will see you soon.\nI will see you soon then.", 2, true); got != "" {
		t.Fatalf("cross-bubble repetition rejected: %s", got)
	}
	if got := carrierRejection("Ok.\nWhy?\nReally?\nNo?", 2, true); got != "3 questions, limit 2" {
		t.Fatalf("got %q", got)
	}
}

// requestLog records the model context of every candidate request.
type requestLog struct {
	*bubbleModel
	contexts []string
}

func (m *requestLog) NextMasked(ctx context.Context, req NextRequest) (NextResult, error) {
	m.contexts = append(m.contexts, fmt.Sprint(req.Tokens))
	return m.bubbleModel.NextMasked(ctx, req)
}

// Real backends reuse their KV cache only for one-token extensions, so their
// logits depend on the order of requests. The decoder must therefore replay
// the encoder's requests exactly, including the probe the encoder makes to
// decide where a bubble ends.
func TestDecoderReplaysEncoderModelRequests(t *testing.T) {
	ctx := context.Background()
	model := &requestLog{bubbleModel: newBubbleModel()}
	codec, err := NewGenerativeCodec(model, GenerativeConfig{Prompt: "P", TopN: 4, Coding: "arithmetic",
		FinishTokens: 8, BubbleSeparator: "||", BubbleEnds: []string{"#"}})
	if err != nil {
		t.Fatal(err)
	}
	payload := []byte("several bubbles of payload")
	for _, framed := range []bool{false, true} {
		model.contexts = nil
		var text string
		if framed {
			text, err = codec.Encode(ctx, payload)
		} else {
			text, _, err = codec.EncodeUnframedWithMetrics(ctx, payload)
		}
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(text, "\n") {
			t.Fatalf("expected several bubbles: %q", text)
		}
		encoded := model.contexts
		model.contexts = nil
		if framed {
			_, err = codec.Decode(ctx, text)
		} else {
			_, err = codec.DecodeUnframedCandidates(ctx, text)
		}
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(model.contexts, encoded) {
			t.Fatalf("framed=%v: decoder made %d model requests, encoder %d; sequences differ", framed, len(model.contexts), len(encoded))
		}
	}
}
