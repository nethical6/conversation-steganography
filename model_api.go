package conversationstenography

import (
	"context"
	"strings"
	"unicode"
	"unicode/utf8"
)

// NextRequest asks a backend for the TopN best next-token candidates.
type NextRequest struct {
	Tokens []int
	// Visible holds the carrier tokens a reader will see. When non-nil, the
	// backend drops candidates that would re-tokenize differently once the
	// text is copied.
	Visible []int
	TopN    int
	// Masks names token sets defined with EnsureMask that must be excluded.
	Masks []string
	// EndTokens asks for the highest raw score among these tokens as well,
	// taken before any masking. Nil asks for none.
	EndTokens []int
}

type NextResult struct {
	Candidates []TokenCandidate
	EndScore   float64
	HasEnd     bool
}

// MaskingLanguageModel is implemented by backends that apply token filters
// themselves, so only TopN candidates cross the process boundary.
type MaskingLanguageModel interface {
	EnsureMask(ctx context.Context, name string, exclude func(text string) bool) error
	NextMasked(ctx context.Context, req NextRequest) (NextResult, error)
}

// tokenMasks are the only token filters the codec applies. Each predicate
// reports whether a token, judged by its standalone text, is excluded. The Go
// predicates are the single source of truth: backends receive the resulting
// id sets rather than reimplementing the rules.
var tokenMasks = map[string]func(string) bool{
	"style":    func(text string) bool { return !ordinaryVisibleToken(text) },
	"question": func(text string) bool { return strings.Contains(text, "?") },
	"newline":  func(text string) bool { return strings.ContainsAny(text, "\r\n") },
	"lead":     startsWithSpace,
}

func maskExcludes(masks []string, text string) (string, bool) {
	for _, name := range masks {
		if tokenMasks[name](text) {
			return name, true
		}
	}
	return "", false
}

func startsWithSpace(text string) bool {
	r, size := utf8.DecodeRuneInString(text)
	return size > 0 && unicode.IsSpace(r)
}
