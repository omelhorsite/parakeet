// Package engine keeps one native Parakeet worker resident and talks to it
// over JSON lines: one request on stdin, one reply on stdout, one at a time.
package engine

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type Word struct {
	Word       string   `json:"word"`
	Start      float64  `json:"start"`
	End        float64  `json:"end"`
	Confidence *float64 `json:"confidence,omitempty"`
}

type Segment struct {
	ID       int     `json:"id"`
	Start    float64 `json:"start"`
	End      float64 `json:"end"`
	Text     string  `json:"text"`
	Language string  `json:"language,omitempty"`
}

type Result struct {
	Text     string    `json:"text"`
	Language string    `json:"language"`
	Duration float64   `json:"duration"`
	Words    []Word    `json:"words"`
	Segments []Segment `json:"segments"`
}

var (
	ErrWorker = errors.New("worker failed")
	ErrMemory = errors.New("insufficient memory")
)

// Worker owns the child process. Transcribe is serialised by the caller's
// queue, but the mutex keeps the pipe consistent if that ever changes.
type Worker struct {
	Command []string // executable and arguments, e.g. [bin, --serve, --model, dir]
	MaxRSS  int64    // bytes; the child is killed above this
	MinFree int      // percent free per memory_pressure before a cold start
	Timeout func(float64) time.Duration

	mu     sync.Mutex
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Reader
	seq    int
}

func (w *Worker) start() error {
	if w.MinFree > 0 {
		if free, ok := FreePercent(); ok && free < w.MinFree {
			return ErrMemory
		}
	}
	cmd := exec.Command(w.Command[0], w.Command[1:]...)
	cmd.Stderr = os.Stderr
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	in, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err = cmd.Start(); err != nil {
		return err
	}
	w.cmd, w.stdin, w.stdout = cmd, in, bufio.NewReaderSize(out, 1<<20)
	return nil
}

// Unload stops the child and returns its memory to the system.
func (w *Worker) Unload() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.stop()
}

func (w *Worker) stop() {
	if w.cmd == nil {
		return
	}
	w.stdin.Close()
	done := make(chan struct{})
	go func(c *exec.Cmd) { c.Wait(); close(done) }(w.cmd)
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		syscall.Kill(-w.cmd.Process.Pid, syscall.SIGKILL)
		<-done
	}
	w.cmd, w.stdin, w.stdout = nil, nil, nil
}

type request struct {
	ID       string `json:"id"`
	Path     string `json:"path"`
	Language string `json:"language"`
	Vocals   bool   `json:"vocals,omitempty"`
}

// Options per request. Vocals enables RMS voice detection for separated
// singing stems instead of the speech segmenter.
type Options struct {
	Language string
	Vocals   bool
}

type reply struct {
	Result
	ID    string `json:"id"`
	Error string `json:"error"`
}

func (w *Worker) Transcribe(ctx context.Context, path string, opts Options, seconds float64) (*Result, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.cmd == nil {
		if err := w.start(); err != nil {
			return nil, err
		}
	}
	w.seq++
	id := strconv.Itoa(w.seq)
	line, _ := json.Marshal(request{id, path, opts.Language, opts.Vocals})
	if _, err := w.stdin.Write(append(line, '\n')); err != nil {
		w.stop()
		return nil, ErrWorker
	}
	timeout := 2*time.Minute + time.Duration(seconds*float64(time.Second))/10
	if w.Timeout != nil {
		timeout = w.Timeout(seconds)
	}
	got := make(chan []byte, 1)
	fail := make(chan error, 1)
	go func(r *bufio.Reader) {
		b, err := r.ReadBytes('\n')
		if err != nil {
			fail <- err
			return
		}
		got <- b
	}(w.stdout)
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	for {
		select {
		case b := <-got:
			var r reply
			if json.Unmarshal(b, &r) != nil || r.ID != id {
				w.stop()
				return nil, ErrWorker
			}
			if r.Error != "" {
				return nil, fmt.Errorf("%w: %s", ErrWorker, firstLine(r.Error))
			}
			res := r.Result
			return &res, nil
		case <-fail:
			w.stop()
			return nil, ErrWorker
		case <-ctx.Done():
			// The worker cannot be interrupted mid-file; restart it cold.
			w.stop()
			return nil, ctx.Err()
		case <-deadline.C:
			w.stop()
			return nil, ErrWorker
		case <-tick.C:
			if w.MaxRSS > 0 {
				if rss, ok := RSS(w.cmd.Process.Pid); ok && rss > w.MaxRSS {
					w.stop()
					return nil, ErrMemory
				}
			}
		}
	}
}

func (w *Worker) PID() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.cmd == nil {
		return 0
	}
	return w.cmd.Process.Pid
}

func firstLine(s string) string {
	s, _, _ = strings.Cut(s, "\n")
	if len(s) > 200 {
		s = s[:200]
	}
	return s
}

// RSS of the process tree root, in bytes.
func RSS(pid int) (int64, bool) {
	out, err := exec.Command("/bin/ps", "-o", "rss=", "-p", strconv.Itoa(pid)).Output()
	if err != nil {
		return 0, false
	}
	kb, err := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
	return kb * 1024, err == nil
}

// FreePercent reads "System-wide memory free percentage" from memory_pressure.
func FreePercent() (int, bool) {
	out, err := exec.Command("/usr/bin/memory_pressure", "-Q").Output()
	if err != nil {
		return 0, false
	}
	for _, line := range strings.Split(string(out), "\n") {
		if _, v, ok := strings.Cut(line, "free percentage:"); ok {
			n, err := strconv.Atoi(strings.TrimSuffix(strings.TrimSpace(v), "%"))
			return n, err == nil
		}
	}
	return 0, false
}
