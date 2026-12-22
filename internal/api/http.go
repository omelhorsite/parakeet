// Package api serves an OpenAI-compatible transcription endpoint backed by a
// single resident Parakeet worker.
package api

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"math"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/omelhorsite/parakeet/internal/engine"
)

const (
	ModelID     = "parakeet-oms"
	Description = "Parakeet OMS: multilingual speech recognition with word timestamps, optimized for Apple Silicon. Based on NVIDIA Parakeet TDT 0.6B v3 (CC BY 4.0)."
	maxFile     = 500_000_000
	maxWaiting  = 8
)

// Aliases callers may already send; they all run Parakeet.
var aliases = map[string]bool{ModelID: true, "parakeet-tdt-0.6b-v3": true}

var language = regexp.MustCompile(`^(auto|[a-z]{2,3})([-_][a-z0-9]{2,4})?$`)

type Engine interface {
	Transcribe(ctx context.Context, path string, opts engine.Options, seconds float64) (*engine.Result, error)
	Unload()
}

type Service struct {
	Key, FFmpeg string
	Engine      Engine
	Idle        time.Duration
	FileLimit   int64

	once    sync.Once
	run     chan struct{} // one transcription at a time
	uploads chan struct{} // uploads and conversions in progress
	mu      sync.Mutex
	waiting int
	busy    bool
	timer   *time.Timer
}

func (s *Service) init() {
	s.once.Do(func() {
		s.run = make(chan struct{}, 1)
		s.uploads = make(chan struct{}, 4)
		if s.FileLimit == 0 {
			s.FileLimit = maxFile
		}
		if s.Idle == 0 {
			s.Idle = 15 * time.Minute
		}
	})
}

func sendJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, status int, code, message string) {
	kind := "invalid_request_error"
	if status >= 500 {
		kind = "server_error"
	}
	sendJSON(w, status, map[string]any{"error": map[string]string{"type": kind, "code": code, "message": message}})
}

var (
	errForm  = errors.New("invalid form")
	errModel = errors.New("invalid model")
	errBusy  = errors.New("busy")
)

func respondError(w http.ResponseWriter, err error) {
	var large *http.MaxBytesError
	switch {
	case errors.Is(err, errLarge), errors.As(err, &large):
		fail(w, 413, "too_large", "Audio exceeds 500 MB or 12 hours.")
	case errors.Is(err, errUnusable):
		fail(w, 422, "unusable_audio", "Expected decodable audio of at least 0.1 seconds.")
	case errors.Is(err, errBusy), errors.Is(err, engine.ErrMemory):
		w.Header().Set("Retry-After", "10")
		fail(w, 429, "busy", "The transcription queue is full.")
	case errors.Is(err, errForm):
		fail(w, 400, "invalid_form", "Expected file, model and optional language, vocals, response_format and timestamp_granularities[] in multipart/form-data.")
	case errors.Is(err, errModel):
		fail(w, 400, "invalid_model", "Unsupported transcription model.")
	case errors.Is(err, engine.ErrWorker):
		// The engine failed on this file: retrying it will not help.
		fail(w, 500, "engine_failed", "The engine could not transcribe this audio.")
	default:
		fail(w, 503, "unavailable", "Transcription is temporarily unavailable.")
	}
}

func authorized(path string, r *http.Request) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || !st.Mode().IsRegular() || st.Mode().Perm() != 0600 || st.Size() > 4096 {
		return false, errors.New("key unavailable")
	}
	token, err := io.ReadAll(io.LimitReader(f, 4097))
	token = bytes.TrimSpace(token)
	if err != nil || len(token) == 0 {
		return false, errors.New("key unavailable")
	}
	auth := r.Header.Values("Authorization")
	return len(auth) == 1 && subtle.ConstantTimeCompare([]byte(auth[0]), append([]byte("Bearer "), token...)) == 1, nil
}

func (s *Service) models() []map[string]any {
	return []map[string]any{{"id": ModelID, "object": "model", "created": 0, "owned_by": "oms",
		"type": "audio.transcription", "description": Description, "word_timestamps": true,
		"languages": languages}}
}

// The 25 European languages Parakeet TDT 0.6B v3 was trained on.
var languages = []string{"bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk"}

func (s *Service) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.init()
	w.Header().Set("Cache-Control", "no-store")
	if r.Method == "GET" && r.URL.Path == "/health" {
		s.mu.Lock()
		busy, waiting := s.busy, s.waiting
		s.mu.Unlock()
		sendJSON(w, 200, map[string]any{"ok": true, "models": []string{ModelID}, "busy": busy, "queue": waiting})
		return
	}
	ok, err := authorized(s.Key, r)
	if err != nil {
		respondError(w, err)
		return
	}
	if !ok {
		w.Header().Set("WWW-Authenticate", "Bearer")
		fail(w, 401, "invalid_api_key", "Invalid bearer token.")
		return
	}
	switch {
	case r.Method == "GET" && r.URL.Path == "/v1/models":
		sendJSON(w, 200, map[string]any{"object": "list", "data": s.models()})
	case r.Method == "POST" && r.URL.Path == "/v1/audio/transcriptions":
		s.transcribe(w, r)
	default:
		fail(w, 404, "not_found", "Unknown route.")
	}
}

type form struct {
	model, language, format string
	words, segments, vocals bool
}

func (s *Service) parse(w http.ResponseWriter, r *http.Request, dir string) (form, string, error) {
	f := form{language: "auto", format: "json"}
	kind, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || kind != "multipart/form-data" {
		return f, "", errForm
	}
	r.Body = http.MaxBytesReader(w, r.Body, s.FileLimit+65536)
	mr, err := r.MultipartReader()
	if err != nil {
		return f, "", errForm
	}
	in := ""
	seen := map[string]bool{}
	for {
		part, err := mr.NextRawPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return f, "", partError(err)
		}
		name := part.FormName()
		if name == "timestamp_granularities" {
			name = "timestamp_granularities[]"
		}
		if seen[name] && name != "timestamp_granularities[]" {
			return f, "", errForm
		}
		seen[name] = true
		if name == "file" {
			size := r.ContentLength
			if size <= 0 {
				size = s.FileLimit // chunked upload: assume the largest
			}
			if err = checkDisk(dir, min(s.FileLimit, max(size, 1<<20))*3); err != nil {
				return f, "", err
			}
			in = filepath.Join(dir, "input")
			out, err := os.OpenFile(in, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
			if err != nil {
				return f, "", err
			}
			n, err := io.Copy(out, io.LimitReader(part, s.FileLimit+1))
			out.Close()
			if err != nil {
				return f, "", partError(err)
			}
			if n > s.FileLimit {
				return f, "", errLarge
			}
			continue
		}
		v, err := io.ReadAll(io.LimitReader(part, 257))
		if err != nil {
			return f, "", partError(err)
		}
		if len(v) > 256 || part.FileName() != "" || !utf8.Valid(v) {
			return f, "", errForm
		}
		value := strings.TrimSpace(string(v))
		switch name {
		case "model":
			f.model = value
		case "language":
			if value != "" {
				f.language = strings.ToLower(value)
			}
		case "response_format":
			f.format = value
		case "timestamp_granularities[]":
			switch value {
			case "word":
				f.words = true
			case "segment":
				f.segments = true
			default:
				return f, "", errForm
			}
		case "vocals":
			// OMS extension: the file is an isolated vocal stem (singing).
			switch value {
			case "true", "1":
				f.vocals = true
			case "false", "0", "":
			default:
				return f, "", errForm
			}
		case "temperature":
			// Parakeet decodes greedily; accept the OpenAI default only.
			if value != "" && value != "0" && value != "0.0" {
				return f, "", errForm
			}
		default:
			return f, "", errForm
		}
	}
	if in == "" || f.model == "" || !language.MatchString(f.language) {
		return f, "", errForm
	}
	// "pt-PT" and "pt_PT" mean "pt": the engine works per language.
	f.language, _, _ = strings.Cut(strings.ReplaceAll(f.language, "_", "-"), "-")
	if !aliases[f.model] {
		return f, "", errModel
	}
	switch f.format {
	case "json", "text", "verbose_json":
	default:
		return f, "", errForm
	}
	if (f.words || f.segments) && f.format != "verbose_json" {
		return f, "", errForm
	}
	return f, in, r.Context().Err()
}

func partError(err error) error {
	var large *http.MaxBytesError
	if errors.As(err, &large) {
		return errLarge
	}
	return errForm
}

func (s *Service) enter(ctx context.Context) (func(), error) {
	s.mu.Lock()
	if s.waiting >= maxWaiting {
		s.mu.Unlock()
		return nil, errBusy
	}
	s.waiting++
	s.mu.Unlock()
	select {
	case s.run <- struct{}{}:
	case <-ctx.Done():
		s.mu.Lock()
		s.waiting--
		s.mu.Unlock()
		return nil, ctx.Err()
	}
	s.mu.Lock()
	s.waiting--
	s.busy = true
	if s.timer != nil {
		s.timer.Stop()
	}
	s.mu.Unlock()
	return func() {
		s.mu.Lock()
		s.busy = false
		s.timer = time.AfterFunc(s.Idle, func() {
			select {
			case s.run <- struct{}{}:
				s.Engine.Unload()
				<-s.run
			default:
			}
		})
		s.mu.Unlock()
		<-s.run
	}, nil
}

func (s *Service) transcribe(w http.ResponseWriter, r *http.Request) {
	select {
	case s.uploads <- struct{}{}:
	default:
		respondError(w, errBusy)
		return
	}
	held := true
	release := func() {
		if held {
			held = false
			<-s.uploads
		}
	}
	defer release()
	dir, err := scratch()
	if err != nil {
		respondError(w, err)
		return
	}
	defer os.RemoveAll(dir)
	f, in, err := s.parse(w, r, dir)
	if err != nil {
		respondError(w, err)
		return
	}
	wav, seconds, err := decode(r.Context(), s.FFmpeg, in, dir)
	os.Remove(in)
	release()
	if err != nil {
		respondError(w, err)
		return
	}
	leave, err := s.enter(r.Context())
	if err != nil {
		respondError(w, err)
		return
	}
	started := time.Now()
	res, err := s.Engine.Transcribe(r.Context(), wav, engine.Options{Language: f.language, Vocals: f.vocals}, seconds)
	leave()
	if err != nil {
		respondError(w, err)
		return
	}
	finish(res, f.language, seconds)
	w.Header().Set("X-OMS-Model", ModelID)
	w.Header().Set("X-OMS-Processing-Ms", itoa(time.Since(started).Milliseconds()))
	switch f.format {
	case "text":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		io.WriteString(w, res.Text+"\n")
	case "json":
		sendJSON(w, 200, map[string]any{"text": res.Text})
	default:
		out := map[string]any{"task": "transcribe", "model": ModelID, "language": res.Language, "duration": res.Duration, "text": res.Text, "segments": res.Segments}
		if f.words || !f.segments {
			out["words"] = res.Words
		}
		sendJSON(w, 200, out)
	}
}

func itoa(n int64) string { b, _ := json.Marshal(n); return string(b) }

// finish fills what the worker may omit and enforces a valid word timeline:
// finite, non-negative, ordered, inside the clip.
func finish(res *engine.Result, requested string, seconds float64) {
	res.Duration = seconds
	if res.Language == "" && requested != "auto" {
		res.Language = requested
	}
	words := res.Words[:0]
	last := 0.0
	for _, w := range res.Words {
		w.Word = strings.TrimSpace(w.Word)
		if w.Word == "" || math.IsNaN(w.Start) || math.IsNaN(w.End) {
			continue
		}
		w.Start = math.Min(math.Max(w.Start, last), seconds)
		w.End = math.Min(math.Max(w.End, w.Start), seconds)
		last = w.Start
		words = append(words, w)
	}
	res.Words = words
	if res.Words == nil {
		res.Words = []engine.Word{}
	}
	if len(res.Segments) == 0 {
		res.Segments = segment(res.Words, res.Language)
	}
	for i := range res.Segments {
		res.Segments[i].ID = i
	}
	if res.Segments == nil {
		res.Segments = []engine.Segment{}
	}
	if strings.TrimSpace(res.Text) == "" && len(res.Words) > 0 {
		parts := make([]string, len(res.Words))
		for i, w := range res.Words {
			parts[i] = w.Word
		}
		res.Text = strings.Join(parts, " ")
	}
	res.Text = strings.TrimSpace(res.Text)
}

// segment groups words at sentence ends, pauses over 0.8 s or 30 s spans.
func segment(words []engine.Word, lang string) []engine.Segment {
	var out []engine.Segment
	var cur []string
	var start, end float64
	flush := func() {
		if len(cur) > 0 {
			out = append(out, engine.Segment{ID: len(out), Start: start, End: end, Text: strings.Join(cur, " "), Language: lang})
			cur = nil
		}
	}
	for _, w := range words {
		if len(cur) > 0 && (w.Start-end > 0.8 || w.End-start > 30) {
			flush()
		}
		if len(cur) == 0 {
			start = w.Start
		}
		cur = append(cur, w.Word)
		end = w.End
		if strings.HasSuffix(w.Word, ".") || strings.HasSuffix(w.Word, "?") || strings.HasSuffix(w.Word, "!") {
			flush()
		}
	}
	flush()
	return out
}
