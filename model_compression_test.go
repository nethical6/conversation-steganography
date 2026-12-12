package conversationstenography

import (
	"bytes"
	"context"
	"errors"
	"hash/fnv"
	"math"
	"sort"
	"strings"
	"testing"
)

// compressionModel is a byte-level model whose next-token distribution
// favors the bytes that follow the previous byte somewhere in its corpus, so
// corpus-like text is predictable and anything else still has some mass.
type compressionModel struct {
	bias map[int]float64 // added to some scores to simulate a disagreeing peer
}

const (
	compressionEndID  = 256
	compressionVocab  = 257
	compressionCorpus = "the quick brown fox jumps over the lazy dog and then meets a friend for coffee. see you soon!"
)

func (compressionModel) Fingerprint() string { return "compression-v1" }

func (compressionModel) Tokenize(_ context.Context, text string) ([]int, error) {
	if text == "<end>" {
		return []int{compressionEndID}, nil
	}
	ids := make([]int, len(text))
	for i := 0; i < len(text); i++ {
		ids[i] = int(text[i])
	}
	return ids, nil
}

func (compressionModel) Detokenize(_ context.Context, ids []int) (string, error) {
	var b []byte
	for _, id := range ids {
		if id == compressionEndID {
			b = append(b, "<end>"...)
		} else {
			b = append(b, byte(id))
		}
	}
	return string(b), nil
}

func (m compressionModel) score(context []int, id int) float64 {
	last := -1
	if len(context) > 0 {
		last = context[len(context)-1]
	}
	h := fnv.New32a()
	h.Write([]byte{byte(last), byte(last >> 8), byte(id), byte(id >> 8)})
	score := float64(h.Sum32()%1000) / 1000
	for i := 0; last >= 0 && i+1 < len(compressionCorpus); i++ {
		if int(compressionCorpus[i]) == last && int(compressionCorpus[i+1]) == id {
			score += 6
			break
		}
	}
	if id == compressionEndID && (last == '.' || last == '!') {
		score += 8
	}
	return score + m.bias[id]
}

// Next offers lowercase letters only, so carriers stay printable.
func (m compressionModel) Next(_ context.Context, tokens []int, n int) ([]TokenCandidate, error) {
	if n > 26 {
		return nil, errors.New("compressionModel offers at most 26 candidates")
	}
	out := make([]TokenCandidate, 26)
	for i := range out {
		id := 'a' + i
		out[i] = TokenCandidate{ID: id, LogProb: m.score(tokens, id), Text: string(rune(id))}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].LogProb > out[j].LogProb })
	return out[:n], nil
}

func (compressionModel) VocabularySize() int { return compressionVocab }

func (m compressionModel) Distribution(_ context.Context, tokens []int, topK, endToken int) (Distribution, error) {
	var all []TokenCandidate
	peak := math.Inf(-1)
	scores := make([]float64, compressionVocab)
	for id := 0; id < compressionVocab; id++ {
		scores[id] = m.score(tokens, id)
		peak = math.Max(peak, scores[id])
		if id != endToken {
			all = append(all, TokenCandidate{ID: id, LogProb: scores[id]})
		}
	}
	sum := 0.0
	for _, s := range scores {
		sum += math.Exp(s - peak)
	}
	sort.SliceStable(all, func(i, j int) bool { return all[i].LogProb > all[j].LogProb })
	return Distribution{Candidates: all[:topK], LogSumExp: peak + math.Log(sum), EndScore: scores[endToken]}, nil
}

var compressionSamples = []string{
	"the quick brown fox jumps over the lazy dog.",
	"see you soon!",
	"a",
	"zzz qqq xxx",
	"café at noon? ☕",
	"the dog meets a friend for coffee and then the fox jumps over the lazy dog. see you soon!",
}

func newTestCompressor(t *testing.T, model compressionModel, topK int) *modelCompressor {
	t.Helper()
	compressor, err := newModelCompressor(context.Background(), model, "Text message:\n", "<end>")
	if err != nil || compressor == nil {
		t.Fatalf("compressor %v, %v", compressor, err)
	}
	if topK > 0 {
		compressor.topK = topK
	}
	return compressor
}

func TestModelCompressionRoundTrip(t *testing.T) {
	ctx := context.Background()
	// A small top-k forces many tokens through the escape path.
	for _, topK := range []int{0, 16, 1} {
		compressor := newTestCompressor(t, compressionModel{}, topK)
		for _, sample := range compressionSamples {
			packed, ok, err := compressor.compress(ctx, []byte(sample))
			if err != nil || !ok {
				t.Fatalf("top-k %d compress %q: ok=%v %v", topK, sample, ok, err)
			}
			if len(packed) > 0 && packed[len(packed)-1] == 0 {
				t.Fatalf("top-k %d: trailing zero byte kept for %q", topK, sample)
			}
			got, err := compressor.decompress(ctx, packed)
			if err != nil || string(got) != sample {
				t.Fatalf("top-k %d decompress %q: got %q, %v", topK, sample, got, err)
			}
		}
	}
}

func TestModelCompressionBeatsStaticPacking(t *testing.T) {
	compressor := newTestCompressor(t, compressionModel{}, 0)
	sample := []byte(compressionSamples[len(compressionSamples)-1])
	packed, ok, err := compressor.compress(context.Background(), sample)
	if err != nil || !ok {
		t.Fatal(ok, err)
	}
	_, static, err := packMessageDetached(sample, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Even this bigram model halves the size; a real model does far better.
	if len(packed)*3 > len(static)*2 {
		t.Fatalf("model packing %d bytes; static %d", len(packed), len(static))
	}
}

func TestModelCompressionRefusesTextItCannotReproduce(t *testing.T) {
	compressor := newTestCompressor(t, compressionModel{}, 0)
	for _, sample := range []string{"", "\xff\xfe invalid utf-8", strings.Repeat("x", maxModelCompressionTokens+1)} {
		if _, ok, err := compressor.compress(context.Background(), []byte(sample)); ok || err != nil {
			t.Fatalf("compressed %q: ok=%v %v", sample[:min(len(sample), 20)], ok, err)
		}
	}
}

// A receiver whose model scores differ must get an error, never other text.
func TestModelDecompressionDetectsDisagreeingModels(t *testing.T) {
	ctx := context.Background()
	sender := newTestCompressor(t, compressionModel{}, 16)
	receiver := newTestCompressor(t, compressionModel{bias: map[int]float64{'e': 0.4, 'o': -0.3, ' ': 0.2}}, 16)
	failures := 0
	for _, sample := range compressionSamples {
		packed, _, err := sender.compress(ctx, []byte(sample))
		if err != nil {
			t.Fatal(err)
		}
		got, err := receiver.decompress(ctx, packed)
		if err != nil {
			failures++
			continue
		}
		if string(got) != sample {
			t.Fatalf("disagreeing model silently decoded %q as %q", sample, got)
		}
	}
	if failures == 0 {
		t.Fatal("perturbation never changed decoding; the test proves nothing")
	}
}

func TestChainCompressesWithTheModel(t *testing.T) {
	ctx := context.Background()
	key := []byte("0123456789abcdef0123456789abcdef")
	cfg := GenerativeConfig{Prompt: "P", TopN: 8, Coding: "arithmetic", Temperature: 1, CompressionEnd: "<end>"}
	sender, err := NewConversationChain(compressionModel{}, key, "model-packing", cfg)
	if err != nil {
		t.Fatal(err)
	}
	receiver, err := NewConversationChain(compressionModel{}, key, "model-packing", cfg)
	if err != nil {
		t.Fatal(err)
	}
	message := []byte(compressionSamples[0])
	mode, body, err := sender.pack(ctx, message)
	if err != nil {
		t.Fatal(err)
	}
	if mode != messageModel {
		t.Fatalf("packed with mode %d (%d bytes); want the model", mode, len(body))
	}
	budget, err := sender.EncodingBudget(ctx, message)
	if err != nil || budget.PackedBytes != len(body) {
		t.Fatalf("budget %#v, %v", budget, err)
	}
	record, err := sender.Send(ctx, "bob", message)
	if err != nil {
		t.Fatal(err)
	}
	got, _, err := receiver.Receive(ctx, "bob", record.Encrypted)
	if err != nil || !bytes.Equal(got, message) {
		t.Fatalf("got %q, %v", got, err)
	}
	// Short phrases skip the model pass.
	if mode, _, err := sender.pack(ctx, []byte("ok")); err != nil || mode == messageModel {
		t.Fatalf("short phrase mode %d, %v", mode, err)
	}
}

func TestModelPackingModeFollowsTheStaticModes(t *testing.T) {
	if messagePhraseBase+len(commonMessages) > messageModel {
		t.Fatalf("phrase modes reach %d, past the model mode %d", messagePhraseBase+len(commonMessages)-1, messageModel)
	}
	modes := packingModes()
	if modes[len(modes)-1] != messageModel {
		t.Fatal("model mode is not a packing mode")
	}
}
