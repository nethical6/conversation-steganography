package conversationstenography

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"testing"
)

func TestProcessModelProtocol(t *testing.T) {
	t.Setenv("CONVERSATION_STENOGRAPHY_MODEL_HELPER", "1")
	ctx := context.Background()
	model, err := NewProcessModel(ctx, os.Args[0], "-test.run=TestProcessModelProtocol")
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	if got := model.Fingerprint(); got != "helper-v1" {
		t.Fatalf("fingerprint %q", got)
	}
	ids, err := model.Tokenize(ctx, "abc")
	if err != nil || !equalInts(ids, []int{97, 98, 99}) {
		t.Fatalf("tokenize: %v, %v", ids, err)
	}
	text, err := model.Detokenize(ctx, ids)
	if err != nil || text != "abc" {
		t.Fatalf("detokenize: %q, %v", text, err)
	}
	candidates, err := model.Next(ctx, ids, 4)
	if err != nil || len(candidates) != 4 {
		t.Fatalf("next: %v, %v", candidates, err)
	}
	if model.VocabularySize() != len(helperVocabulary) {
		t.Fatalf("vocabulary size %d", model.VocabularySize())
	}
	if err := model.EnsureMask(ctx, "style", tokenMasks["style"]); err != nil {
		t.Fatal(err)
	}
	result, err := model.NextMasked(ctx, NextRequest{Tokens: ids, TopN: 3, Masks: []string{"style"}, EndTokens: []int{12, 9}})
	if err != nil {
		t.Fatal(err)
	}
	if !result.HasEnd || result.EndScore != -9 {
		t.Fatalf("end score %v %v", result.EndScore, result.HasEnd)
	}
	for _, candidate := range result.Candidates {
		if !ordinaryVisibleToken(candidate.Text) {
			t.Fatalf("masked candidate returned: %#v", result.Candidates)
		}
	}
	if len(result.Candidates) != 3 || result.Candidates[0].ID != 0 || result.Candidates[1].ID != 2 {
		t.Fatalf("unexpected masked candidates: %#v", result.Candidates)
	}
}

// helperVocabulary is the fake backend's token text by id; ids 1 and 3 fail
// the style filter.
var helperVocabulary = []string{" hi", " #tag", " there", "\n", " friend", " how", " are", " you", "?", " ok"}

func runModelHelper() {
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 4096), 1<<20)
	encoder := json.NewEncoder(os.Stdout)
	masks := map[string]map[int]bool{}
	for scanner.Scan() {
		var request modelRequest
		if err := json.Unmarshal(scanner.Bytes(), &request); err != nil {
			return
		}
		response := modelResponse{OK: true}
		switch request.Op {
		case "info":
			response.Fingerprint = "helper-v1"
			response.VocabSize = len(helperVocabulary)
		case "tokenize":
			for _, r := range request.Text {
				response.Tokens = append(response.Tokens, int(r))
			}
		case "detokenize":
			for _, id := range request.Tokens {
				response.Text += string(rune(id))
			}
		case "vocab":
			response.Texts = helperVocabulary
		case "mask":
			masks[request.Name] = map[int]bool{}
			for _, id := range request.IDs {
				masks[request.Name][id] = true
			}
		case "next":
			for id := 0; len(response.Candidates) < request.TopN && id < len(helperVocabulary); id++ {
				excluded := false
				for _, name := range request.Masks {
					excluded = excluded || masks[name][id]
				}
				if !excluded {
					response.Candidates = append(response.Candidates, TokenCandidate{ID: id, LogProb: float64(-id), Text: helperVocabulary[id]})
				}
			}
			if len(request.EndTokens) != 0 {
				score := math.Inf(-1)
				for _, end := range request.EndTokens {
					score = math.Max(score, float64(-end))
				}
				response.EndScore = &score
			}
		default:
			response.OK = false
			response.Error = fmt.Sprintf("unknown op %s (%s)", request.Op, strconv.Itoa(request.TopN))
		}
		if err := encoder.Encode(response); err != nil {
			return
		}
	}
}

func TestMain(m *testing.M) {
	if os.Getenv("CONVERSATION_STENOGRAPHY_MODEL_HELPER") == "1" {
		runModelHelper()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func TestProcessModelTalksUTF8ToPython(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("stands in for Python with a shell script")
	}
	// The stand-in reports the encoding Python would use as its fingerprint.
	script := `read line; printf '{"ok":true,"fingerprint":"%s","vocab_size":1}\n' "$PYTHONIOENCODING"`
	model, err := NewProcessModel(context.Background(), "/bin/sh", "-c", script)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	if got := model.Fingerprint(); got != "utf-8" {
		t.Fatalf("PYTHONIOENCODING=%q", got)
	}
}
