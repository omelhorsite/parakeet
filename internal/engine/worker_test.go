package engine

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// A shell stand-in for the native worker: echoes the request id back.
const script = `while IFS= read -r line; do
id=$(printf '%s' "$line" | sed -E 's/.*"id":"([^"]*)".*/\1/')
case "$line" in
  *crash*) exit 3;;
  *slow*) sleep 5;;
esac
printf '{"id":"%s","text":"ok","language":"en","words":[{"word":"ok","start":0,"end":0.5}]}\n' "$id"
done`

func worker(t *testing.T) *Worker {
	p := filepath.Join(t.TempDir(), "w.sh")
	os.WriteFile(p, []byte(script), 0700)
	return &Worker{Command: []string{"/bin/sh", p}}
}

func TestResidentWorker(t *testing.T) {
	w := worker(t)
	defer w.Unload()
	for i := 0; i < 3; i++ {
		r, err := w.Transcribe(context.Background(), "/x.wav", Options{Language: "auto"}, 1)
		if err != nil || r.Text != "ok" || len(r.Words) != 1 {
			t.Fatal(r, err)
		}
	}
	pid := w.PID()
	if pid == 0 {
		t.Fatal("not resident")
	}
	if _, err := w.Transcribe(context.Background(), "/crash.wav", Options{Language: "auto"}, 1); err == nil {
		t.Fatal("expected failure")
	}
	// The next request starts a fresh worker.
	if r, err := w.Transcribe(context.Background(), "/x.wav", Options{Language: "auto"}, 1); err != nil || r.Text != "ok" || w.PID() == pid {
		t.Fatal(r, err)
	}
}

func TestCancelAndTimeout(t *testing.T) {
	w := worker(t)
	defer w.Unload()
	w.Timeout = func(float64) time.Duration { return 300 * time.Millisecond }
	start := time.Now()
	if _, err := w.Transcribe(context.Background(), "/slow.wav", Options{Language: "auto"}, 1); err == nil || time.Since(start) > 4*time.Second {
		t.Fatal(err, time.Since(start))
	}
	w.Timeout = nil
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	if _, err := w.Transcribe(ctx, "/slow.wav", Options{Language: "auto"}, 1); err == nil || w.PID() != 0 {
		t.Fatal(err)
	}
}
