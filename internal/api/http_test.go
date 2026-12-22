package api

import (
	"bytes"
	"context"
	"encoding/json"
	"mime/multipart"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/omelhorsite/parakeet/internal/engine"
)

type fake struct {
	lang   string
	vocals bool
}

func (f *fake) Transcribe(_ context.Context, path string, opts engine.Options, seconds float64) (*engine.Result, error) {
	if _, err := os.Stat(path); err != nil {
		return nil, err
	}
	f.lang, f.vocals = opts.Language, opts.Vocals
	return &engine.Result{Text: "olá meeting link.", Language: "pt", Words: []engine.Word{
		{Word: "olá", Start: 0.1, End: 0.4}, {Word: "meeting", Start: 0.5, End: 0.8}, {Word: "link.", Start: 0.7, End: 9}}}, nil
}
func (f *fake) Unload() {}

func setup(t *testing.T) (*Service, *fake, string) {
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		ffmpeg = "/opt/homebrew/bin/ffmpeg"
	}
	dir := t.TempDir()
	key := filepath.Join(dir, "key")
	os.WriteFile(key, []byte("secret-token\n"), 0600)
	wav := filepath.Join(dir, "a.wav")
	if exec.Command(ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=440:d=2", wav).Run() != nil {
		t.Skip("ffmpeg unavailable")
	}
	f := &fake{}
	return &Service{Key: key, FFmpeg: ffmpeg, Engine: f}, f, wav
}

func post(t *testing.T, s *Service, wav string, fields map[string][]string) *httptest.ResponseRecorder {
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	fw, _ := mw.CreateFormFile("file", "a.wav")
	b, _ := os.ReadFile(wav)
	fw.Write(b)
	for k, vs := range fields {
		for _, v := range vs {
			mw.WriteField(k, v)
		}
	}
	mw.Close()
	req := httptest.NewRequest("POST", "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	req.Header.Set("Authorization", "Bearer secret-token")
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	return rec
}

func TestVerboseWords(t *testing.T) {
	s, f, wav := setup(t)
	rec := post(t, s, wav, map[string][]string{"model": {ModelID}, "language": {"pt-PT"}, "vocals": {"true"}, "response_format": {"verbose_json"}, "timestamp_granularities[]": {"word", "segment"}})
	if rec.Code != 200 {
		t.Fatal(rec.Code, rec.Body.String())
	}
	var out struct {
		Language string
		Duration float64
		Words    []engine.Word
		Segments []engine.Segment
	}
	json.Unmarshal(rec.Body.Bytes(), &out)
	if f.lang != "pt" || !f.vocals || out.Language != "pt" || out.Duration < 1.99 || out.Duration > 2.01 || len(out.Words) != 3 || len(out.Segments) != 1 {
		t.Fatalf("%+v", out)
	}
	// Overlap and overrun are clamped into an ordered timeline inside the clip.
	if w := out.Words[2]; w.Start < out.Words[1].Start || w.End > out.Duration {
		t.Fatalf("%+v", w)
	}
}

func TestRejects(t *testing.T) {
	s, _, wav := setup(t)
	for name, fields := range map[string]map[string][]string{
		"model":    {"model": {"whisper-1"}},
		"missing":  {},
		"words":    {"model": {ModelID}, "timestamp_granularities[]": {"word"}},
		"unknown":  {"model": {ModelID}, "prompt": {"x"}},
		"language": {"model": {ModelID}, "language": {"pt-PT!"}},
	} {
		if rec := post(t, s, wav, fields); rec.Code != 400 {
			t.Errorf("%s: %d", name, rec.Code)
		}
	}
	req := httptest.NewRequest("GET", "/v1/models", nil)
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != 401 {
		t.Fatal(rec.Code)
	}
	req.Header.Set("Authorization", "Bearer secret-token")
	rec = httptest.NewRecorder()
	s.ServeHTTP(rec, req)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), ModelID) {
		t.Fatal(rec.Code, rec.Body.String())
	}
}

func TestText(t *testing.T) {
	s, _, wav := setup(t)
	rec := post(t, s, wav, map[string][]string{"model": {ModelID}, "response_format": {"text"}})
	if rec.Code != 200 || rec.Body.String() != "olá meeting link.\n" {
		t.Fatal(rec.Code, rec.Body.String())
	}
}
