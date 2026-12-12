package conversationstenography

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// TokenCandidate is one possible next token and its model score. LogProb may
// contain an unnormalised logit; only the ordering is used by the codec.
type TokenCandidate struct {
	ID      int     `json:"id"`
	LogProb float64 `json:"score"`
	Text    string  `json:"text,omitempty"`
}

// LanguageModel is the deterministic, token-level surface required by the
// generative codec. Sender and receiver must use implementations with the same
// Fingerprint, tokenizer, weights, and candidate filtering rules.
type LanguageModel interface {
	Fingerprint() string
	Tokenize(context.Context, string) ([]int, error)
	Detokenize(context.Context, []int) (string, error)
	Next(context.Context, []int, int) ([]TokenCandidate, error)
}

type copySafeLanguageModel interface {
	NextCopySafe(context.Context, []int, []int, int) ([]TokenCandidate, error)
}

const (
	defaultMaxQuestions   = 2
	defaultMaxBubbleChars = 320
	// minBubbleTokens keeps the encoder from closing a bubble right after
	// opening it.
	minBubbleTokens = 6
)

// GenerativeConfig is shared protocol state, not a secret.
type GenerativeConfig struct {
	Prompt            string
	ChainSystem       string
	TopN              int
	Coding            string
	Temperature       float64
	FinishTokens      int
	StrictStyle       bool
	CandidatePool     int
	RefreshSentences  bool
	CarrierTrials     int
	NaturalnessSlack  float64
	SemanticJudge     bool
	SemanticThreshold float64
	LengthBias        float64
	// MaxQuestions caps the question marks in a carrier. Once the carrier
	// holds that many, tokens containing "?" are no longer candidates. Zero
	// means the default (2); a negative value lifts the cap while generating
	// (the human-writing check still rejects more than four).
	MaxQuestions int
	// BubbleSeparator is model context placed between chat bubbles, such as
	// a paragraph break. When set, the encoder closes a bubble at a sentence
	// end where the model would rather break or end its turn, and continues
	// the same payload in a new bubble, so long messages read like several
	// short texts instead of one wall of text. The carrier joins bubbles with
	// "\n"; each may be sent as its own message. Requires arithmetic coding
	// without RefreshSentences.
	BubbleSeparator string
	// BubbleEnds are texts of single tokens, such as "\n\n" or "<|eot_id|>",
	// that close a bubble when the model prefers one of them to every
	// permitted token. Texts that are not a single token are ignored. Only
	// the encoder uses them.
	BubbleEnds []string
	// MaxBubbleChars closes a bubble at the next sentence end once it holds
	// this many characters, even if the model would go on. Zero means 320.
	MaxBubbleChars int
	// HistoryMessages is how many earlier chat messages a conversation chain
	// puts in the model prompt. Older messages still bind the hash chain but
	// no longer cost context, so long chats keep working on models with a
	// short context window and every message costs the same time. Zero means
	// 6; a negative value keeps the whole history.
	HistoryMessages int
	// CompressionPrompt and CompressionEnd let a conversation chain compress
	// plaintext with the model before hiding it: the message is coded as
	// model tokens after the prompt, ended by the single token
	// CompressionEnd. Chains fill in defaults for the prompt format; the
	// codec itself does not use them.
	CompressionPrompt string
	CompressionEnd    string
	ModelFingerprint  string
	// TokenCallback is called with each generated token's text as it is
	// selected, providing real-time streaming of the carrier generation.
	TokenCallback func(string)
}

// GenerativeCodec embeds framed bytes in deterministic next-token choices.
// It is stateless: each text starts from Config.Prompt.
type GenerativeCodec struct {
	model LanguageModel
	cfg   GenerativeConfig
	bits  int
}

func NewGenerativeCodec(model LanguageModel, cfg GenerativeConfig) (*GenerativeCodec, error) {
	if model == nil {
		return nil, errors.New("language model is required")
	}
	if cfg.Prompt == "" {
		return nil, errors.New("prompt must not be empty")
	}
	if cfg.TopN < 2 {
		return nil, errors.New("top-n must be greater than one")
	}
	if cfg.Coding == "" {
		cfg.Coding = "uniform"
	}
	if cfg.Coding != "uniform" && cfg.Coding != "huffman" && cfg.Coding != "arithmetic" {
		return nil, errors.New("coding must be uniform, huffman, or arithmetic")
	}
	if cfg.Coding == "uniform" && cfg.TopN&(cfg.TopN-1) != 0 {
		return nil, errors.New("top-n must be a power of two for uniform coding")
	}
	if cfg.Coding == "arithmetic" && uint64(cfg.TopN) >= arithmeticTotal {
		return nil, fmt.Errorf("top-n must be below %d for arithmetic coding", arithmeticTotal)
	}
	if cfg.Temperature == 0 {
		cfg.Temperature = 1
	}
	if cfg.Temperature < 0.1 || cfg.Temperature > 2 {
		return nil, errors.New("temperature must be between 0.1 and 2")
	}
	if cfg.FinishTokens < 0 || cfg.FinishTokens > 128 {
		return nil, errors.New("finish-tokens must be between 0 and 128")
	}
	if cfg.CandidatePool == 0 {
		cfg.CandidatePool = 4
	}
	if cfg.CandidatePool < 1 || cfg.CandidatePool > 16 {
		return nil, errors.New("candidate-pool must be between 1 and 16")
	}
	if cfg.CarrierTrials == 0 {
		cfg.CarrierTrials = 1
	}
	if cfg.CarrierTrials < 1 || cfg.CarrierTrials > 32 {
		return nil, errors.New("carrier-trials must be between 1 and 32")
	}
	if cfg.NaturalnessSlack == 0 {
		cfg.NaturalnessSlack = 0.35
	}
	if cfg.NaturalnessSlack < 0 || cfg.NaturalnessSlack > 2 {
		return nil, errors.New("naturalness-slack must be between 0 and 2")
	}
	if cfg.SemanticThreshold < -10 || cfg.SemanticThreshold > 10 {
		return nil, errors.New("semantic-threshold must be between -10 and 10")
	}
	if cfg.LengthBias < 0 || cfg.LengthBias > 1 {
		return nil, errors.New("length-bias must be between 0 and 1")
	}
	if cfg.MaxQuestions == 0 {
		cfg.MaxQuestions = defaultMaxQuestions
	}
	if cfg.MaxQuestions < 0 {
		cfg.MaxQuestions = -1
	}
	if cfg.MaxQuestions > 64 {
		return nil, errors.New("max-questions must be at most 64")
	}
	if cfg.BubbleSeparator != "" {
		if cfg.Coding != "arithmetic" {
			return nil, errors.New("chat bubbles require arithmetic coding")
		}
		if cfg.RefreshSentences {
			return nil, errors.New("chat bubbles cannot be combined with refresh-sentences")
		}
	}
	if cfg.MaxBubbleChars == 0 {
		cfg.MaxBubbleChars = defaultMaxBubbleChars
	}
	if cfg.MaxBubbleChars < 40 || cfg.MaxBubbleChars > 4000 {
		return nil, errors.New("max-bubble-chars must be between 40 and 4000")
	}
	if cfg.ModelFingerprint == "" {
		cfg.ModelFingerprint = model.Fingerprint()
	}
	if cfg.ModelFingerprint != model.Fingerprint() {
		return nil, fmt.Errorf("model fingerprint mismatch: configured %q, loaded %q", cfg.ModelFingerprint, model.Fingerprint())
	}
	return &GenerativeCodec{model: model, cfg: cfg, bits: bits.TrailingZeros(uint(cfg.TopN))}, nil
}

func (c *GenerativeCodec) Config() GenerativeConfig { return c.cfg }

type CarrierMetrics struct {
	DataTokens        int
	FinishTokens      int
	VisibleCharacters int
	MeanLogitRegret   float64
	WorstLogitRegret  float64
	totalLogitRegret  float64
}

func (m *CarrierMetrics) observe(candidates []TokenCandidate, selected int) {
	if m == nil {
		return
	}
	regret := candidates[0].LogProb - candidates[selected].LogProb
	if regret < 0 {
		regret = 0
	}
	m.DataTokens++
	m.totalLogitRegret += regret
	if regret > m.WorstLogitRegret {
		m.WorstLogitRegret = regret
	}
}

// Encode frames payload with a variable-length byte count and returns generated text.
func (c *GenerativeCodec) Encode(ctx context.Context, payload []byte) (string, error) {
	return c.encode(ctx, payload, nil, true)
}

func (c *GenerativeCodec) EncodeWithMetrics(ctx context.Context, payload []byte) (string, CarrierMetrics, error) {
	metrics := CarrierMetrics{}
	text, err := c.encode(ctx, payload, &metrics, true)
	if metrics.DataTokens > 0 {
		metrics.MeanLogitRegret = metrics.totalLogitRegret / float64(metrics.DataTokens)
	}
	metrics.VisibleCharacters = utf8.RuneCountInString(text)
	return text, metrics, err
}

func (c *GenerativeCodec) EncodeUnframedWithMetrics(ctx context.Context, payload []byte) (string, CarrierMetrics, error) {
	metrics := CarrierMetrics{}
	text, err := c.encode(ctx, payload, &metrics, false)
	if metrics.DataTokens > 0 {
		metrics.MeanLogitRegret = metrics.totalLogitRegret / float64(metrics.DataTokens)
	}
	metrics.VisibleCharacters = utf8.RuneCountInString(text)
	return text, metrics, err
}

// carrierState is what a reader of the carrier has seen so far. Every token
// filter is derived from it, so the encoder and the decoder ask the model for
// identical candidate sets at every position.
type carrierState struct {
	context      []int // model context: prompt, separators, any refreshed prompt, and carrier tokens
	visible      []int // carrier tokens, all bubbles
	starts       []int // index in visible where each bubble begins
	bubbleText   strings.Builder
	questions    int // question marks in the carrier so far
	sinceRefresh int
}

func newCarrierState(prompt []int) *carrierState {
	// visible is non-nil from the start so the first token is copy-safety checked too.
	return &carrierState{context: append([]int(nil), prompt...), visible: []int{}, starts: []int{0}}
}

// bubble returns the tokens of the bubble being written. Bubbles are
// tokenized separately when received, so copy safety is judged per bubble.
func (s *carrierState) bubble() []int { return s.visible[s.starts[len(s.starts)-1]:] }

func (s *carrierState) push(candidate TokenCandidate) {
	s.context = append(s.context, candidate.ID)
	s.visible = append(s.visible, candidate.ID)
	s.bubbleText.WriteString(candidate.Text)
	s.questions += strings.Count(candidate.Text, "?")
	s.sinceRefresh++
}

func (s *carrierState) startBubble(separator []int) {
	s.context = append(s.context, separator...)
	s.starts = append(s.starts, len(s.visible))
	s.bubbleText.Reset()
}

// bubbles reports whether a carrier may span several chat bubbles.
func (c *GenerativeCodec) bubbles() bool { return c.cfg.BubbleSeparator != "" }

// bubbleTokens holds the token ids of the bubble separator and of the
// BubbleEnds that are single tokens.
type bubbleTokens struct {
	separator []int
	ends      []int
}

func (c *GenerativeCodec) bubbleTokens(ctx context.Context) (bubbleTokens, error) {
	var tokens bubbleTokens
	if !c.bubbles() {
		return tokens, nil
	}
	separator, err := c.model.Tokenize(ctx, c.cfg.BubbleSeparator)
	if err != nil {
		return tokens, fmt.Errorf("tokenize bubble separator: %w", err)
	}
	if len(separator) == 0 {
		return tokens, errors.New("bubble separator tokenizes to nothing")
	}
	tokens.separator = separator
	for _, text := range c.cfg.BubbleEnds {
		end, err := c.model.Tokenize(ctx, text)
		if err != nil {
			return tokens, fmt.Errorf("tokenize bubble end %q: %w", text, err)
		}
		if len(end) == 1 {
			tokens.ends = append(tokens.ends, end[0])
		}
	}
	return tokens, nil
}

// masks lists the token sets excluded at the state's next position.
func (c *GenerativeCodec) masks(s *carrierState) []string {
	var masks []string
	if c.cfg.StrictStyle {
		masks = append(masks, "style")
	}
	if c.cfg.MaxQuestions >= 0 && s.questions >= c.cfg.MaxQuestions {
		// An instruction-tuned model that is never allowed to end its turn
		// keeps handing it back with another question, and the carrier then
		// fails the human-writing check. Cap questions while generating.
		masks = append(masks, "question")
	}
	if c.bubbles() {
		// Bubbles are split on line breaks and trimmed when received, so
		// they must not contain the former or start with whitespace.
		masks = append(masks, "newline")
		if len(s.bubble()) == 0 {
			masks = append(masks, "lead")
		}
	}
	return masks
}

func (c *GenerativeCodec) nextAt(ctx context.Context, s *carrierState, ends []int) (NextResult, error) {
	return c.next(ctx, NextRequest{Tokens: s.context, Visible: s.bubble(), TopN: c.cfg.TopN, Masks: c.masks(s), EndTokens: ends})
}

func (c *GenerativeCodec) candidates(ctx context.Context, s *carrierState) ([]TokenCandidate, error) {
	result, err := c.nextAt(ctx, s, nil)
	return result.Candidates, err
}

// closesBubble decides, for the encoder only, whether to end the current
// bubble before the next token: at a sentence end, once the model prefers a
// bubble end token to every permitted one or the bubble has grown long.
// The decoder needs no such rule: it sees where bubbles end.
func (c *GenerativeCodec) closesBubble(s *carrierState, result NextResult) bool {
	if !c.bubbles() || len(s.bubble()) < minBubbleTokens {
		return false
	}
	text := s.bubbleText.String()
	if !endsSentenceExactly(text) {
		return false
	}
	if utf8.RuneCountInString(text) >= c.cfg.MaxBubbleChars {
		return true
	}
	return result.HasEnd && len(result.Candidates) > 0 && result.EndScore >= result.Candidates[0].LogProb
}

// choose appends the selected candidate to the carrier being encoded.
func (c *GenerativeCodec) choose(s *carrierState, candidate TokenCandidate) {
	s.push(candidate)
	if c.cfg.TokenCallback != nil {
		c.cfg.TokenCallback(candidate.Text)
	}
}

func findCandidate(candidates []TokenCandidate, token int) int {
	for i, candidate := range candidates {
		if candidate.ID == token {
			return i
		}
	}
	return -1
}

func (c *GenerativeCodec) encode(ctx context.Context, payload []byte, metrics *CarrierMetrics, framed bool) (string, error) {
	if uint64(len(payload)) > uint64(^uint32(0)) {
		return "", errors.New("payload is too large")
	}
	data := payload
	if framed {
		data = binary.AppendUvarint(nil, uint64(len(payload)))
		data = append(data, payload...)
	}
	prompt, err := c.model.Tokenize(ctx, c.cfg.Prompt)
	if err != nil {
		return "", fmt.Errorf("tokenize prompt: %w", err)
	}
	st := newCarrierState(prompt)
	bubbles, err := c.bubbleTokens(ctx)
	if err != nil {
		return "", err
	}
	if c.cfg.Coding == "arithmetic" {
		readOffset := 0
		sourceBit := func(offset int) int {
			if offset < len(data)*8 {
				return readBits(data, offset, 1)
			}
			if (offset-len(data)*8)%2 == 0 {
				return 1
			}
			return 0
		}
		decoder := newArithmeticDecoder(func() int { bit := sourceBit(readOffset); readOffset++; return bit })
		confirmed := 0
		desynchronized := false
		encoder := newArithmeticEncoder(func(bit int) {
			want := sourceBit(confirmed)
			if bit != want {
				desynchronized = true
			}
			confirmed++
		})
		// The frame length makes the stream self-delimiting. Stop as soon as
		// every frame bit has been forced by the chosen token intervals; an
		// additional sentinel would carry no information and lengthen every
		// carrier.
		targetBits := len(data) * 8
		for confirmed < targetBits {
			var ends []int
			if len(st.bubble()) >= minBubbleTokens {
				ends = bubbles.ends
			}
			result, err := c.nextAt(ctx, st, ends)
			if err != nil {
				return "", err
			}
			if c.closesBubble(st, result) {
				st.startBubble(bubbles.separator)
				if c.cfg.TokenCallback != nil {
					c.cfg.TokenCallback("\n")
				}
				if result, err = c.nextAt(ctx, st, nil); err != nil {
					return "", err
				}
			}
			candidates := result.Candidates
			frequencies, err := makeFrequencies(candidates, c.cfg.Temperature, c.cfg.LengthBias)
			if err != nil {
				return "", err
			}
			symbol := decoder.symbol(frequencies)
			encoder.symbol(symbol, frequencies)
			if desynchronized {
				return "", errors.New("arithmetic coder desynchronized")
			}
			metrics.observe(candidates, symbol)
			c.choose(st, candidates[symbol])
			if confirmed < targetBits && c.cfg.RefreshSentences && sentenceEnded(candidates[symbol].Text, st.sinceRefresh) {
				st.context, err = c.refreshedContext(ctx, st.visible)
				if err != nil {
					return "", err
				}
				st.sinceRefresh = 0
			}
			if len(st.visible) > len(data)*64+1024 {
				return "", fmt.Errorf("arithmetic coder failed to make progress after %d tokens (%d/%d bits confirmed)", len(st.visible), confirmed, targetBits)
			}
		}
	} else {
		bitOffset := 0
		for bitOffset < len(data)*8 {
			candidates, err := c.candidates(ctx, st)
			if err != nil {
				return "", err
			}
			var selected int
			if c.cfg.Coding == "huffman" {
				tree, err := buildHuffman(candidates, c.cfg.Temperature)
				if err != nil {
					return "", err
				}
				leaf := tree
				for leaf.candidate < 0 {
					bit := readBits(data, bitOffset, 1)
					bitOffset++
					if bit == 0 {
						leaf = leaf.left
					} else {
						leaf = leaf.right
					}
				}
				selected = leaf.candidate
			} else {
				selected = readBits(data, bitOffset, c.bits)
				bitOffset += c.bits
			}
			metrics.observe(candidates, selected)
			c.choose(st, candidates[selected])
		}
	}
	return c.finish(ctx, st, metrics)
}

// finish appends greedy tokens until the carrier ends a sentence, then checks
// that every bubble re-tokenizes to exactly the chosen tokens.
func (c *GenerativeCodec) finish(ctx context.Context, st *carrierState, metrics *CarrierMetrics) (string, error) {
	ended := func() (bool, error) {
		text, err := c.model.Detokenize(ctx, st.bubble())
		if err != nil {
			return false, fmt.Errorf("inspect generated ending: %w", err)
		}
		if c.bubbles() {
			return endsSentenceExactly(text), nil
		}
		return endsSentence(text), nil
	}
	done, err := ended()
	if err != nil {
		return "", err
	}
	for i := 0; !done && i < c.cfg.FinishTokens; i++ {
		candidates, err := c.candidates(ctx, st)
		if err != nil {
			return "", err
		}
		if metrics != nil {
			metrics.FinishTokens++
		}
		c.choose(st, candidates[0])
		if done, err = ended(); err != nil {
			return "", err
		}
	}
	parts := make([]string, len(st.starts))
	for i, start := range st.starts {
		end := len(st.visible)
		if i+1 < len(st.starts) {
			end = st.starts[i+1]
		}
		tokens := st.visible[start:end]
		text, err := c.model.Detokenize(ctx, tokens)
		if err != nil {
			return "", fmt.Errorf("detokenize generated tokens: %w", err)
		}
		if err := c.checkRoundTrip(ctx, text, tokens); err != nil {
			return "", err
		}
		if c.bubbles() && (text == "" || text != strings.TrimSpace(text) || strings.ContainsAny(text, "\r\n")) {
			return "", fmt.Errorf("%w: bubble %d has surrounding whitespace or a line break", errNotTransportSafe, i+1)
		}
		parts[i] = text
	}
	return strings.Join(parts, "\n"), nil
}

// SplitCarrierBubbles splits a received carrier into its chat bubbles: one per
// non-empty line, with surrounding whitespace removed. Carriers never contain
// that whitespace, so this undoes what messaging apps and terminals add.
func SplitCarrierBubbles(text string) []string {
	var bubbles []string
	for _, line := range strings.Split(text, "\n") {
		if line = strings.TrimSpace(line); line != "" {
			bubbles = append(bubbles, line)
		}
	}
	return bubbles
}

// observedCarrier is a received carrier tokenized bubble by bubble.
type observedCarrier struct {
	tokens []int
	starts []int
}

func (c *GenerativeCodec) observe(ctx context.Context, text string) (observedCarrier, error) {
	parts := []string{text}
	if c.bubbles() {
		parts = SplitCarrierBubbles(text)
	}
	observed := observedCarrier{starts: []int{0}}
	for i, part := range parts {
		ids, err := c.model.Tokenize(ctx, part)
		if err != nil {
			return observed, fmt.Errorf("tokenize generated text: %w", err)
		}
		if i > 0 {
			observed.starts = append(observed.starts, len(observed.tokens))
		}
		observed.tokens = append(observed.tokens, ids...)
	}
	return observed, nil
}

// minDataEnd is the earliest token position where the payload may end. The
// encoder never opens a bubble once the payload is complete, so with several
// bubbles the payload ends inside the last one.
func (o observedCarrier) minDataEnd() int {
	if len(o.starts) > 1 {
		return o.starts[len(o.starts)-1] + 1
	}
	return 0
}

// followBubbles opens a new bubble in st when position starts one in the
// observed carrier; next is the index of the next bubble start to look for.
//
// Before adding the separator it repeats the request the encoder made at that
// position to decide to close the bubble. Backends reuse their KV cache only
// for one-token extensions and recompute the prefix otherwise, which changes
// the logits in the last bits. Bit-identical logits on both sides therefore
// need the decoder to make exactly the encoder's sequence of requests.
func (c *GenerativeCodec) followBubbles(ctx context.Context, o observedCarrier, st *carrierState, position int, next *int, separator []int) error {
	if *next < len(o.starts) && o.starts[*next] == position {
		if _, err := c.nextAt(ctx, st, nil); err != nil {
			return err
		}
		st.startBubble(separator)
		*next++
	}
	return nil
}

// errNotTransportSafe marks carriers that would not survive being copied as
// plain text. Another carrier trial may still succeed.
var errNotTransportSafe = errors.New("tokenizer cannot losslessly represent generated token sequence")

func (c *GenerativeCodec) checkRoundTrip(ctx context.Context, text string, generated []int) error {
	// Text transport is only reversible if the tokenizer recreates the exact IDs.
	roundTrip, err := c.model.Tokenize(ctx, text)
	if err != nil {
		return fmt.Errorf("validate generated text: %w", err)
	}
	if equalInts(generated, roundTrip) {
		return nil
	}
	position := 0
	for position < len(generated) && position < len(roundTrip) && generated[position] == roundTrip[position] {
		position++
	}
	var generatedID, roundTripID int = -1, -1
	if position < len(generated) {
		generatedID = generated[position]
	}
	if position < len(roundTrip) {
		roundTripID = roundTrip[position]
	}
	return fmt.Errorf("%w: mismatch at %d (%d != %d; lengths %d/%d)", errNotTransportSafe, position, generatedID, roundTripID, len(generated), len(roundTrip))
}

// Decode reconstructs the framed payload from a complete generated text.
func (c *GenerativeCodec) Decode(ctx context.Context, text string) ([]byte, error) {
	carrier, err := c.observe(ctx, text)
	if err != nil {
		return nil, err
	}
	prompt, err := c.model.Tokenize(ctx, c.cfg.Prompt)
	if err != nil {
		return nil, fmt.Errorf("tokenize prompt: %w", err)
	}
	st := newCarrierState(prompt)
	if c.cfg.Coding == "arithmetic" {
		return c.decodeArithmetic(ctx, carrier, st)
	}
	// Bubbles require arithmetic coding, so this carrier is a single bubble.
	observed := carrier.tokens
	decoded := make([]byte, 0, len(observed))
	bitOffset := 0
	dataEnd := len(observed)
	for position, token := range observed {
		candidates, err := c.candidates(ctx, st)
		if err != nil {
			return nil, err
		}
		bucket := findCandidate(candidates, token)
		if bucket < 0 {
			return nil, fmt.Errorf("token %d is outside the top-%d candidate set at generated position %d", token, c.cfg.TopN, len(st.context))
		}
		if c.cfg.Coding == "huffman" {
			tree, err := buildHuffman(candidates, c.cfg.Temperature)
			if err != nil {
				return nil, err
			}
			code, ok := tree.codeFor(bucket, nil)
			if !ok {
				return nil, errors.New("internal Huffman code error")
			}
			for _, bit := range code {
				decoded = appendBit(decoded, bitOffset, bit)
				bitOffset++
			}
		} else {
			for i := c.bits - 1; i >= 0; i-- {
				decoded = appendBit(decoded, bitOffset, (bucket>>uint(i))&1)
				bitOffset++
			}
		}
		st.push(candidates[bucket])
		if bitOffset >= 8 {
			headerBytes, declaredBytes, ready, frameErr := declaredFrame(decoded)
			if frameErr != nil {
				return nil, frameErr
			}
			if ready {
				declaredBits := (headerBytes + declaredBytes) * 8
				if bitOffset >= declaredBits {
					paddingOK := true
					for i := declaredBits; i < bitOffset; i++ {
						if readBits(decoded, i, 1) != 0 {
							paddingOK = false
							break
						}
					}
					if paddingOK {
						dataEnd = position + 1
						break
					}
				}
			}
		}
	}
	if err := c.verifyFinish(ctx, st, observed[dataEnd:]); err != nil {
		return nil, err
	}
	headerBytes, want, ready, err := declaredFrame(decoded)
	if err != nil {
		return nil, err
	}
	if !ready {
		return nil, errors.New("generated text is too short to contain a frame")
	}
	if want > len(decoded)-headerBytes {
		return nil, fmt.Errorf("truncated generated text: frame declares %d bytes, recovered %d", want, len(decoded)-headerBytes)
	}
	wantBits := (headerBytes + want) * 8
	if bitOffset < wantBits {
		return nil, errors.New("generated text contains an incomplete frame")
	}
	for i := wantBits; i < bitOffset; i++ {
		if readBits(decoded, i, 1) != 0 {
			return nil, errors.New("generated text has non-zero trailing data")
		}
	}
	if c.cfg.Coding == "uniform" {
		expectedTokens := (wantBits + c.bits - 1) / c.bits
		if dataEnd != expectedTokens {
			return nil, fmt.Errorf("generated text has %d data tokens; frame requires %d", dataEnd, expectedTokens)
		}
	}
	return append([]byte(nil), decoded[headerBytes:headerBytes+want]...), nil
}

// verifyFinish checks that the tokens after the data are the greedy choices
// the encoder appends to end the sentence.
func (c *GenerativeCodec) verifyFinish(ctx context.Context, st *carrierState, finishing []int) error {
	if len(finishing) > c.cfg.FinishTokens {
		return errors.New("generated text has too many finishing tokens")
	}
	for _, token := range finishing {
		candidates, err := c.candidates(ctx, st)
		if err != nil {
			return err
		}
		if token != candidates[0].ID {
			return errors.New("generated text has an invalid finishing token")
		}
		st.push(candidates[0])
	}
	return nil
}

// DecodeUnframedCandidates recovers the small set of whole-byte payloads that
// could have ended at the observed arithmetic token boundaries. The caller
// must use authentication to select one; no unauthenticated candidate is safe
// to accept as plaintext.
func (c *GenerativeCodec) DecodeUnframedCandidates(ctx context.Context, text string) ([][]byte, error) {
	if c.cfg.Coding != "arithmetic" {
		return nil, errors.New("unframed decoding requires arithmetic coding")
	}
	if c.cfg.RefreshSentences {
		return nil, errors.New("unframed decoding does not support sentence context refresh")
	}
	carrier, err := c.observe(ctx, text)
	if err != nil {
		return nil, err
	}
	prompt, err := c.model.Tokenize(ctx, c.cfg.Prompt)
	if err != nil {
		return nil, fmt.Errorf("tokenize prompt: %w", err)
	}
	bubbles, err := c.bubbleTokens(ctx)
	if err != nil {
		return nil, err
	}
	st := newCarrierState(prompt)
	observed := carrier.tokens
	decoded := make([]byte, 0, len(observed))
	bitOffset := 0
	encoder := newArithmeticEncoder(func(bit int) { decoded = appendBit(decoded, bitOffset, bit); bitOffset++ })
	offsets := make([]int, len(observed)+1)
	greedy := make([]bool, len(observed))
	nextBubble := 1
	for position, token := range observed {
		if err := c.followBubbles(ctx, carrier, st, position, &nextBubble, bubbles.separator); err != nil {
			return nil, err
		}
		candidates, err := c.candidates(ctx, st)
		if err != nil {
			return nil, err
		}
		symbol := findCandidate(candidates, token)
		if symbol < 0 {
			return nil, fmt.Errorf("token %d is outside the arithmetic candidate set", token)
		}
		frequencies, err := makeFrequencies(candidates, c.cfg.Temperature, c.cfg.LengthBias)
		if err != nil {
			return nil, err
		}
		encoder.symbol(symbol, frequencies)
		greedy[position] = symbol == 0
		st.push(candidates[symbol])
		offsets[position+1] = bitOffset
	}
	firstEnd := len(observed) - c.cfg.FinishTokens
	if minimum := carrier.minDataEnd(); firstEnd < minimum {
		firstEnd = minimum
	}
	return unframedPayloads(decoded, offsets, greedy, firstEnd)
}

// unframedPayloads lists the whole-byte payloads that could end at a token
// boundary at or after firstEnd, given that every later token is greedy.
func unframedPayloads(decoded []byte, offsets []int, greedy []bool, firstEnd int) ([][]byte, error) {
	count := len(greedy)
	suffixGreedy := make([]bool, count+1)
	suffixGreedy[count] = true
	for i := count - 1; i >= 0; i-- {
		suffixGreedy[i] = greedy[i] && suffixGreedy[i+1]
	}
	if firstEnd < 0 {
		firstEnd = 0
	}
	seen := make(map[string]struct{})
	var payloads [][]byte
	for dataEnd := firstEnd; dataEnd <= count; dataEnd++ {
		if !suffixGreedy[dataEnd] {
			continue
		}
		if dataEnd == 0 {
			if _, duplicate := seen[""]; !duplicate {
				payloads = append(payloads, []byte{})
				seen[""] = struct{}{}
			}
			continue
		}
		previousBits := offsets[dataEnd-1]
		confirmedBits := offsets[dataEnd]
		for byteLength := previousBits/8 + 1; byteLength*8 <= confirmedBits; byteLength++ {
			targetBits := byteLength * 8
			valid := true
			for bit := targetBits; bit < confirmedBits; bit++ {
				want := 1
				if (bit-targetBits)%2 == 1 {
					want = 0
				}
				if readBits(decoded, bit, 1) != want {
					valid = false
					break
				}
			}
			if !valid || byteLength > len(decoded) {
				continue
			}
			payload := append([]byte(nil), decoded[:byteLength]...)
			key := string(payload)
			if _, duplicate := seen[key]; duplicate {
				continue
			}
			seen[key] = struct{}{}
			payloads = append(payloads, payload)
		}
	}
	if len(payloads) == 0 {
		return nil, errors.New("generated text contains no complete unframed arithmetic payload")
	}
	return payloads, nil
}

func (c *GenerativeCodec) decodeArithmetic(ctx context.Context, carrier observedCarrier, st *carrierState) ([]byte, error) {
	bubbles, err := c.bubbleTokens(ctx)
	if err != nil {
		return nil, err
	}
	observed := carrier.tokens
	decoded := make([]byte, 0, len(observed))
	bitOffset := 0
	encoder := newArithmeticEncoder(func(bit int) { decoded = appendBit(decoded, bitOffset, bit); bitOffset++ })
	dataEnd := -1
	nextBubble := 1
	for position, token := range observed {
		if err := c.followBubbles(ctx, carrier, st, position, &nextBubble, bubbles.separator); err != nil {
			return nil, err
		}
		candidates, err := c.candidates(ctx, st)
		if err != nil {
			return nil, err
		}
		symbol := findCandidate(candidates, token)
		if symbol < 0 {
			return nil, fmt.Errorf("token %d is outside the arithmetic candidate set", token)
		}
		frequencies, err := makeFrequencies(candidates, c.cfg.Temperature, c.cfg.LengthBias)
		if err != nil {
			return nil, err
		}
		encoder.symbol(symbol, frequencies)
		st.push(candidates[symbol])
		if bitOffset >= 8 {
			headerBytes, want, ready, frameErr := declaredFrame(decoded)
			if frameErr != nil {
				return nil, frameErr
			}
			if ready {
				wantBits := (headerBytes + want) * 8
				if bitOffset >= wantBits {
					dataEnd = position + 1
					break
				}
			}
		}
		if c.cfg.RefreshSentences && sentenceEnded(candidates[symbol].Text, st.sinceRefresh) {
			st.context, err = c.refreshedContext(ctx, st.visible)
			if err != nil {
				return nil, err
			}
			st.sinceRefresh = 0
		}
	}
	if dataEnd < 0 {
		return nil, errors.New("generated text contains an incomplete arithmetic frame")
	}
	if dataEnd < carrier.minDataEnd() {
		return nil, errors.New("generated text continues in another bubble after its payload")
	}
	headerBytes, want, ready, err := declaredFrame(decoded)
	if err != nil {
		return nil, err
	}
	if !ready {
		return nil, errors.New("generated text contains an incomplete arithmetic frame")
	}
	wantBits := (headerBytes + want) * 8
	if bitOffset < wantBits || len(decoded) < headerBytes+want {
		return nil, errors.New("generated text contains a truncated arithmetic frame")
	}
	if err := c.verifyFinish(ctx, st, observed[dataEnd:]); err != nil {
		return nil, err
	}
	return append([]byte(nil), decoded[headerBytes:headerBytes+want]...), nil
}

func declaredFrame(decoded []byte) (headerBytes, payloadBytes int, ready bool, err error) {
	length, n := binary.Uvarint(decoded)
	if n == 0 {
		return 0, 0, false, nil
	}
	if n < 0 || length > uint64(^uint32(0)) {
		return 0, 0, false, errors.New("generated text contains an invalid frame length")
	}
	return n, int(length), true, nil
}

func sentenceEnded(tokenText string, tokensSinceRefresh int) bool {
	return tokensSinceRefresh >= 48 && endsSentence(tokenText)
}

// endsSentenceExactly reports whether text ends with sentence punctuation and
// nothing after it, not even whitespace.
func endsSentenceExactly(text string) bool {
	return strings.HasSuffix(text, ".") || strings.HasSuffix(text, "!") || strings.HasSuffix(text, "?")
}

func endsSentence(text string) bool {
	trimmed := strings.TrimSpace(text)
	return strings.HasSuffix(trimmed, ".") || strings.HasSuffix(trimmed, "!") || strings.HasSuffix(trimmed, "?")
}

func (c *GenerativeCodec) refreshedContext(ctx context.Context, visibleTokens []int) ([]int, error) {
	visible, err := c.model.Detokenize(ctx, visibleTokens)
	if err != nil {
		return nil, fmt.Errorf("detokenize visible context: %w", err)
	}
	prompt := c.cfg.Prompt + visible +
		"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nContinue the same casual thought with one more ordinary sentence. Do not add labels or formatting.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
	tokens, err := c.model.Tokenize(ctx, prompt)
	if err != nil {
		return nil, fmt.Errorf("refresh sentence context: %w", err)
	}
	return tokens, nil
}

func appendBit(dst []byte, offset, bit int) []byte {
	if offset/8 >= len(dst) {
		dst = append(dst, 0)
	}
	if bit != 0 {
		dst[offset/8] |= 1 << uint(7-offset%8)
	}
	return dst
}

// next returns exactly req.TopN candidates, best first, none of which is
// excluded by req.Masks. Backends that implement MaskingLanguageModel filter
// on their side; for any other model a wider candidate pool is requested and
// filtered here. Both paths pick the highest-scoring permitted tokens.
func (c *GenerativeCodec) next(ctx context.Context, req NextRequest) (NextResult, error) {
	if masking, ok := c.model.(MaskingLanguageModel); ok {
		for _, name := range req.Masks {
			if err := masking.EnsureMask(ctx, name, tokenMasks[name]); err != nil {
				return NextResult{}, err
			}
		}
		result, err := masking.NextMasked(ctx, req)
		if err != nil {
			return NextResult{}, fmt.Errorf("predict next token: %w", err)
		}
		if len(result.Candidates) != req.TopN {
			return NextResult{}, fmt.Errorf("model returned %d candidates; want %d", len(result.Candidates), req.TopN)
		}
		sortCandidates(result.Candidates)
		seen := make(map[int]struct{}, len(result.Candidates))
		for _, candidate := range result.Candidates {
			if _, ok := seen[candidate.ID]; ok {
				return NextResult{}, fmt.Errorf("model returned duplicate candidate token %d", candidate.ID)
			}
			seen[candidate.ID] = struct{}{}
			if name, excluded := maskExcludes(req.Masks, candidate.Text); excluded {
				return NextResult{}, fmt.Errorf("model returned token %d (%q) excluded by mask %q", candidate.ID, candidate.Text, name)
			}
		}
		return result, nil
	}
	want := req.TopN
	requested := want
	if c.cfg.StrictStyle && len(req.Masks) > 0 {
		requested *= c.cfg.CandidatePool
	}
	for {
		var got []TokenCandidate
		var err error
		if safe, ok := c.model.(copySafeLanguageModel); ok && req.Visible != nil {
			got, err = safe.NextCopySafe(ctx, req.Tokens, req.Visible, requested)
		} else {
			got, err = c.model.Next(ctx, req.Tokens, requested)
		}
		if err != nil {
			return NextResult{}, fmt.Errorf("predict next token: %w", err)
		}
		if len(got) != requested {
			return NextResult{}, fmt.Errorf("model returned %d candidates; want %d", len(got), requested)
		}
		sortCandidates(got)
		seen := make(map[int]struct{}, len(got))
		filtered := make([]TokenCandidate, 0, want)
		for _, candidate := range got {
			if _, ok := seen[candidate.ID]; ok {
				return NextResult{}, fmt.Errorf("model returned duplicate candidate token %d", candidate.ID)
			}
			seen[candidate.ID] = struct{}{}
			if _, excluded := maskExcludes(req.Masks, candidate.Text); excluded {
				continue
			}
			filtered = append(filtered, candidate)
			if len(filtered) == want {
				return NextResult{Candidates: filtered}, nil
			}
		}
		if requested >= want*c.cfg.CandidatePool {
			return NextResult{}, fmt.Errorf("only %d of %d model candidates passed visible-text filtering; need %d", len(filtered), requested, want)
		}
		requested = want * c.cfg.CandidatePool
	}
}

func sortCandidates(candidates []TokenCandidate) {
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].LogProb == candidates[j].LogProb {
			return candidates[i].ID < candidates[j].ID
		}
		return candidates[i].LogProb > candidates[j].LogProb
	})
}

var disallowedVisibleWords = map[string]struct{}{
	"assistant": {}, "example": {}, "format": {}, "input": {}, "instruction": {}, "instructions": {},
	"message": {}, "messages": {}, "metadata": {}, "note": {}, "output": {}, "prompt": {}, "prompts": {},
	"participant": {}, "participants": {},
	"recipient": {}, "recipients": {}, "response": {}, "role": {}, "sender": {}, "sent": {}, "system": {},
	"timestamp": {}, "transcript": {}, "user": {}, "analysis": {},
}

func ordinaryVisibleToken(text string) bool {
	if text == "" {
		return false
	}
	if strings.ContainsAny(text, "\r\n\t0123456789#{}[]()<>*`|\\\":~&=+_^%$@/") {
		return false
	}
	if strings.ContainsAny(text, "“”„‟«»（）【】") {
		return false
	}
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return false
	}
	hasLetter := false
	for _, r := range trimmed {
		if unicode.IsLetter(r) {
			hasLetter = true
			break
		}
	}
	if !hasLetter && !strings.Contains(".,!?;'", trimmed) {
		return false
	}
	word := strings.ToLower(strings.Trim(text, " .,!?;'-_"))
	_, banned := disallowedVisibleWords[word]
	return !banned
}

func readBits(src []byte, offset, count int) int {
	v := 0
	for i := 0; i < count; i++ {
		v <<= 1
		pos := offset + i
		if pos < len(src)*8 && src[pos/8]&(1<<uint(7-pos%8)) != 0 {
			v |= 1
		}
	}
	return v
}

func writeBits(dst []byte, offset, count, value int) {
	for i := 0; i < count; i++ {
		pos := offset + i
		if pos >= len(dst)*8 {
			return
		}
		if value&(1<<uint(count-1-i)) != 0 {
			dst[pos/8] |= 1 << uint(7-pos%8)
		}
	}
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
