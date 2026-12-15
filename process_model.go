package conversationstenography

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
)

// ProcessModel connects to a persistent line-delimited JSON model process.
// The bundled python/hf_model.py implements this protocol with Transformers/PyTorch.
type ProcessModel struct {
	cmd         *exec.Cmd
	in          io.WriteCloser
	out         *bufio.Reader
	fingerprint string
	vocabSize   int
	mu          sync.Mutex

	maskMu sync.Mutex
	vocab  []string
	masks  map[string]bool
}

type modelRequest struct {
	Op            string   `json:"op"`
	Text          string   `json:"text,omitempty"`
	Tokens        []int    `json:"tokens,omitempty"`
	VisibleTokens []int    `json:"visible_tokens"`
	TopN          int      `json:"top_n,omitempty"`
	Masks         []string `json:"masks,omitempty"`
	EndTokens     []int    `json:"end_tokens,omitempty"`
	TopK          int      `json:"top_k,omitempty"`
	EndToken      *int     `json:"end_token,omitempty"`
	Name          string   `json:"name,omitempty"`
	IDs           []int    `json:"ids,omitempty"`
}

type modelResponse struct {
	OK          bool             `json:"ok"`
	Error       string           `json:"error,omitempty"`
	Fingerprint string           `json:"fingerprint,omitempty"`
	VocabSize   int              `json:"vocab_size,omitempty"`
	Text        string           `json:"text,omitempty"`
	Texts       []string         `json:"texts,omitempty"`
	Tokens      []int            `json:"tokens,omitempty"`
	Candidates  []TokenCandidate `json:"candidates,omitempty"`
	EndScore    *float64         `json:"end_score,omitempty"`
	LogSumExp   float64          `json:"lse,omitempty"`
}

func NewProcessModel(ctx context.Context, command string, args ...string) (*ProcessModel, error) {
	cmd := exec.CommandContext(ctx, command, args...)
	// Requests carry UTF-8 text. Python on Windows would read its pipes in the
	// ANSI code page and tokenize different text than its peer.
	cmd.Env = append(os.Environ(), "PYTHONIOENCODING=utf-8")
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	var stderr bytesBuffer
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	m := &ProcessModel{cmd: cmd, in: in, out: bufio.NewReader(out)}
	response, err := m.call(modelRequest{Op: "info"})
	if err != nil {
		_ = m.Close()
		if stderr.String() != "" {
			return nil, fmt.Errorf("start model process: %w: %s", err, stderr.String())
		}
		return nil, fmt.Errorf("start model process: %w", err)
	}
	if response.Fingerprint == "" {
		_ = m.Close()
		return nil, fmt.Errorf("model process returned an empty fingerprint")
	}
	m.fingerprint = response.Fingerprint
	m.vocabSize = response.VocabSize
	return m, nil
}

// bytesBuffer collects the model process's stderr. The exec package writes to
// it from its own goroutine, so access is locked.
type bytesBuffer struct {
	mu sync.Mutex
	b  []byte
}

func (b *bytesBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.b = append(b.b, p...)
	return len(p), nil
}

func (b *bytesBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return string(b.b)
}

func (m *ProcessModel) Fingerprint() string { return m.fingerprint }

func (m *ProcessModel) Tokenize(ctx context.Context, text string) ([]int, error) {
	r, err := m.callContext(ctx, modelRequest{Op: "tokenize", Text: text})
	return r.Tokens, err
}

func (m *ProcessModel) Detokenize(ctx context.Context, tokens []int) (string, error) {
	r, err := m.callContext(ctx, modelRequest{Op: "detokenize", Tokens: tokens})
	return r.Text, err
}

func (m *ProcessModel) Next(ctx context.Context, tokens []int, topN int) ([]TokenCandidate, error) {
	r, err := m.callContext(ctx, modelRequest{Op: "next", Tokens: tokens, TopN: topN})
	return r.Candidates, err
}

// NextCopySafe excludes token transitions that a tokenizer would merge when
// the generated carrier is copied as plain text.
func (m *ProcessModel) NextCopySafe(ctx context.Context, tokens, visibleTokens []int, topN int) ([]TokenCandidate, error) {
	r, err := m.callContext(ctx, modelRequest{Op: "next", Tokens: tokens, VisibleTokens: visibleTokens, TopN: topN})
	return r.Candidates, err
}

// Distribution returns the topK most likely next tokens with raw scores, the
// end token excluded, the log normalizer over the whole vocabulary, and the
// end token's raw score.
func (m *ProcessModel) Distribution(ctx context.Context, tokens []int, topK, endToken int) (Distribution, error) {
	end := endToken
	r, err := m.callContext(ctx, modelRequest{Op: "dist", Tokens: tokens, TopK: topK, EndToken: &end})
	if err != nil {
		return Distribution{}, err
	}
	if r.EndScore == nil {
		return Distribution{}, errors.New("model distribution has no end score")
	}
	return Distribution{Candidates: r.Candidates, LogSumExp: r.LogSumExp, EndScore: *r.EndScore}, nil
}

// VocabularySize reports how many token ids the backend's tokenizer defines.
func (m *ProcessModel) VocabularySize() int { return m.vocabSize }

// EnsureMask defines the named token set on the backend once per process. The
// predicate is evaluated here, in Go, over every token's standalone text, so
// the backend never needs its own copy of the filtering rules.
func (m *ProcessModel) EnsureMask(ctx context.Context, name string, exclude func(string) bool) error {
	m.maskMu.Lock()
	defer m.maskMu.Unlock()
	if m.masks[name] {
		return nil
	}
	if m.vocab == nil {
		r, err := m.callContext(ctx, modelRequest{Op: "vocab"})
		if err != nil {
			return fmt.Errorf("read model vocabulary: %w", err)
		}
		if len(r.Texts) == 0 {
			return fmt.Errorf("model process returned an empty vocabulary")
		}
		m.vocab = r.Texts
	}
	ids := make([]int, 0, len(m.vocab)/4)
	for id, text := range m.vocab {
		if exclude(text) {
			ids = append(ids, id)
		}
	}
	if _, err := m.callContext(ctx, modelRequest{Op: "mask", Name: name, IDs: ids}); err != nil {
		return fmt.Errorf("define token mask %q: %w", name, err)
	}
	if m.masks == nil {
		m.masks = make(map[string]bool)
	}
	m.masks[name] = true
	return nil
}

// NextMasked returns exactly req.TopN candidates after the backend has
// excluded special tokens, every named mask, and (when req.Visible is not
// nil) tokens that would merge with the visible text when copied.
func (m *ProcessModel) NextMasked(ctx context.Context, req NextRequest) (NextResult, error) {
	wire := modelRequest{Op: "next", Tokens: req.Tokens, VisibleTokens: req.Visible, TopN: req.TopN, Masks: req.Masks, EndTokens: req.EndTokens}
	r, err := m.callContext(ctx, wire)
	if err != nil {
		return NextResult{}, err
	}
	result := NextResult{Candidates: r.Candidates}
	if r.EndScore != nil {
		result.EndScore, result.HasEnd = *r.EndScore, true
	}
	return result, nil
}

func (m *ProcessModel) callContext(ctx context.Context, req modelRequest) (modelResponse, error) {
	select {
	case <-ctx.Done():
		return modelResponse{}, ctx.Err()
	default:
	}
	return m.call(req)
}

func (m *ProcessModel) call(req modelRequest) (modelResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	b, err := json.Marshal(req)
	if err != nil {
		return modelResponse{}, err
	}
	b = append(b, '\n')
	if _, err := m.in.Write(b); err != nil {
		return modelResponse{}, err
	}
	line, err := m.out.ReadBytes('\n')
	if err != nil {
		return modelResponse{}, err
	}
	var response modelResponse
	if err := json.Unmarshal(line, &response); err != nil {
		return modelResponse{}, fmt.Errorf("invalid model response: %w", err)
	}
	if !response.OK {
		return modelResponse{}, fmt.Errorf("model process: %s", response.Error)
	}
	return response, nil
}

func (m *ProcessModel) Close() error {
	if m.in != nil {
		_ = m.in.Close()
	}
	if m.cmd != nil && m.cmd.Process != nil {
		_ = m.cmd.Process.Kill()
	}
	if m.cmd != nil {
		return m.cmd.Wait()
	}
	return nil
}
