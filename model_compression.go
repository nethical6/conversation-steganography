package conversationstenography

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"sort"
	"unicode/utf8"
)

// messageModel marks a message compressed with the language model itself:
// arithmetic coding of its tokens under the model's next-token distribution.
// Ordinary sentences shrink to a fraction of what the static packers reach.
const messageModel = 68

const (
	// modelCompressionTopK tokens get their own symbol; any other token is
	// coded as an escape followed by its id.
	modelCompressionTopK = 255
	// maxModelCompressionTokens bounds the work on both sides and keeps the
	// compression context well inside every supported model's window.
	maxModelCompressionTokens = 512
)

// Distribution is a model's next-token distribution, summarized.
type Distribution struct {
	// Candidates are the most likely tokens, end token excluded, ordered by
	// raw score. LogProb holds the raw score.
	Candidates []TokenCandidate
	// LogSumExp is the log normalizer over the whole vocabulary.
	LogSumExp float64
	EndScore  float64
}

// DistributionModel is implemented by backends that expose the full
// next-token distribution. A conversation chain then compresses plaintext
// with the model before hiding it.
type DistributionModel interface {
	VocabularySize() int
	Distribution(ctx context.Context, tokens []int, topK, endToken int) (Distribution, error)
}

// modelCompressor codes text as model tokens. Its tables depend on bit-exact
// model scores, like the carrier coding does; decompression also re-encodes
// what it decoded, so a receiver whose scores differ gets an error rather
// than different text.
type modelCompressor struct {
	model  LanguageModel
	dist   DistributionModel
	prompt []int
	end    int
	vocab  int
	topK   int
}

// newModelCompressor returns nil when the model cannot compress: it has no
// distribution interface, or the end text is not a single token.
func newModelCompressor(ctx context.Context, model LanguageModel, prompt, end string) (*modelCompressor, error) {
	dist, ok := model.(DistributionModel)
	if !ok || prompt == "" || end == "" {
		return nil, nil
	}
	vocab := dist.VocabularySize()
	if vocab < 3 {
		return nil, nil
	}
	promptIDs, err := model.Tokenize(ctx, prompt)
	if err != nil {
		return nil, fmt.Errorf("tokenize compression prompt: %w", err)
	}
	endIDs, err := model.Tokenize(ctx, end)
	if err != nil {
		return nil, fmt.Errorf("tokenize compression end: %w", err)
	}
	if len(promptIDs) == 0 || len(endIDs) != 1 || endIDs[0] < 0 || endIDs[0] >= vocab {
		return nil, nil
	}
	topK := modelCompressionTopK
	if topK > vocab-1 {
		topK = vocab - 1
	}
	return &modelCompressor{model: model, dist: dist, prompt: promptIDs, end: endIDs[0], vocab: vocab, topK: topK}, nil
}

// modelTable is the coding alphabet at one position: the top tokens, then
// end, then escape.
type modelTable struct {
	ids         []int
	frequencies frequencyTable
}

func (t modelTable) endSymbol() int    { return len(t.ids) }
func (t modelTable) escapeSymbol() int { return len(t.ids) + 1 }

func (m *modelCompressor) table(ctx context.Context, context []int) (modelTable, error) {
	d, err := m.dist.Distribution(ctx, context, m.topK, m.end)
	if err != nil {
		return modelTable{}, err
	}
	if len(d.Candidates) != m.topK {
		return modelTable{}, fmt.Errorf("model distribution returned %d tokens; want %d", len(d.Candidates), m.topK)
	}
	candidates := append([]TokenCandidate(nil), d.Candidates...)
	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].LogProb == candidates[j].LogProb {
			return candidates[i].ID < candidates[j].ID
		}
		return candidates[i].LogProb > candidates[j].LogProb
	})
	table := modelTable{ids: make([]int, len(candidates))}
	weights := make([]float64, len(candidates)+2)
	seen := make(map[int]bool, len(candidates))
	listed := 0.0
	for i, candidate := range candidates {
		if candidate.ID < 0 || candidate.ID >= m.vocab || candidate.ID == m.end || seen[candidate.ID] {
			return modelTable{}, fmt.Errorf("model distribution returned an invalid token %d", candidate.ID)
		}
		seen[candidate.ID] = true
		table.ids[i] = candidate.ID
		weights[i] = math.Exp(candidate.LogProb - d.LogSumExp)
		listed += weights[i]
	}
	weights[table.endSymbol()] = math.Exp(d.EndScore - d.LogSumExp)
	listed += weights[table.endSymbol()]
	weights[table.escapeSymbol()] = math.Max(1-listed, 0)
	sum := 0.0
	for _, weight := range weights {
		if math.IsNaN(weight) || math.IsInf(weight, 0) {
			return modelTable{}, errors.New("invalid model distribution")
		}
		sum += weight
	}
	if sum <= 0 {
		return modelTable{}, errors.New("invalid model distribution")
	}
	table.frequencies = quantizeWeights(weights, sum)
	return table, nil
}

func (m *modelCompressor) idBits() int { return bits.Len(uint(m.vocab - 1)) }

var halfTable = frequencyTable{cumulative: []uint64{0, arithmeticTotal / 2, arithmeticTotal}}

// modelStep is one coded symbol and, for an escape, the token id.
type modelStep struct {
	table  modelTable
	symbol int
	id     int
}

func (m *modelCompressor) encodeSteps(steps []modelStep) []byte {
	var out []byte
	bitOffset := 0
	encoder := newArithmeticEncoder(func(bit int) { out = appendBit(out, bitOffset, bit); bitOffset++ })
	for _, step := range steps {
		encoder.symbol(step.symbol, step.table.frequencies)
		if step.symbol == step.table.escapeSymbol() {
			for i := m.idBits() - 1; i >= 0; i-- {
				encoder.symbol((step.id>>uint(i))&1, halfTable)
			}
		}
	}
	encoder.finish()
	// The decoder reads zeros past the end, so trailing zero bytes are free.
	return bytes.TrimRight(out, "\x00")
}

// compress returns the model coding of plaintext, or ok=false when the text
// cannot be coded: invalid UTF-8, too long, or not reproduced exactly by
// detokenizing its tokens.
func (m *modelCompressor) compress(ctx context.Context, plaintext []byte) (packed []byte, ok bool, err error) {
	if len(plaintext) == 0 || !utf8.Valid(plaintext) {
		return nil, false, nil
	}
	ids, err := m.model.Tokenize(ctx, string(plaintext))
	if err != nil {
		return nil, false, fmt.Errorf("tokenize message: %w", err)
	}
	if len(ids) == 0 || len(ids) > maxModelCompressionTokens {
		return nil, false, nil
	}
	text, err := m.model.Detokenize(ctx, ids)
	if err != nil {
		return nil, false, fmt.Errorf("detokenize message: %w", err)
	}
	if text != string(plaintext) {
		return nil, false, nil
	}
	context := append([]int(nil), m.prompt...)
	steps := make([]modelStep, 0, len(ids)+1)
	for _, id := range ids {
		if id < 0 || id >= m.vocab {
			return nil, false, nil
		}
		table, err := m.table(ctx, context)
		if err != nil {
			return nil, false, err
		}
		step := modelStep{table: table, symbol: table.escapeSymbol(), id: id}
		for i, listed := range table.ids {
			if listed == id {
				step.symbol = i
				break
			}
		}
		steps = append(steps, step)
		context = append(context, id)
	}
	table, err := m.table(ctx, context)
	if err != nil {
		return nil, false, err
	}
	steps = append(steps, modelStep{table: table, symbol: table.endSymbol()})
	return m.encodeSteps(steps), true, nil
}

func (m *modelCompressor) decompress(ctx context.Context, packed []byte) ([]byte, error) {
	readOffset := 0
	decoder := newArithmeticDecoder(func() int {
		bit := 0
		if readOffset < len(packed)*8 {
			bit = readBits(packed, readOffset, 1)
		}
		readOffset++
		return bit
	})
	context := append([]int(nil), m.prompt...)
	var ids []int
	var steps []modelStep
	for {
		if len(ids) > maxModelCompressionTokens {
			return nil, errors.New("model-compressed message is too long")
		}
		table, err := m.table(ctx, context)
		if err != nil {
			return nil, err
		}
		step := modelStep{table: table, symbol: decoder.symbol(table.frequencies)}
		if step.symbol == table.endSymbol() {
			steps = append(steps, step)
			break
		}
		if step.symbol == table.escapeSymbol() {
			for i := 0; i < m.idBits(); i++ {
				step.id = step.id<<1 | decoder.symbol(halfTable)
			}
			if step.id >= m.vocab {
				return nil, errors.New("model-compressed message names an invalid token")
			}
		} else {
			step.id = table.ids[step.symbol]
		}
		steps = append(steps, step)
		ids = append(ids, step.id)
		context = append(context, step.id)
	}
	if !bytes.Equal(m.encodeSteps(steps), packed) {
		return nil, errors.New("model-compressed message does not re-encode identically; the peers' models disagree")
	}
	text, err := m.model.Detokenize(ctx, ids)
	if err != nil {
		return nil, fmt.Errorf("detokenize message: %w", err)
	}
	return []byte(text), nil
}
