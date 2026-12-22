package api

import (
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
)

const (
	rate       = 16000
	maxSeconds = 12 * 60 * 60
)

var (
	errLarge    = errors.New("audio too large")
	errUnusable = errors.New("unusable audio")
	errDisk     = errors.New("insufficient scratch space")
)

// Containers only: playlists (HLS, concat) could pull other local files.
const formats = "wav,w64,aiff,caf,ogg,mp3,flac,aac,amr,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"

// scratch is a private directory for one request; the worker needs paths.
func scratch() (string, error) {
	return os.MkdirTemp("", "parakeet-server-*")
}

// CleanScratch removes request directories left by an interrupted process.
func CleanScratch() {
	dirs, _ := filepath.Glob(filepath.Join(os.TempDir(), "parakeet-server-*"))
	for _, d := range dirs {
		os.RemoveAll(d)
	}
}

func checkDisk(dir string, need int64) error {
	var s syscall.Statfs_t
	if syscall.Statfs(dir, &s) != nil || int64(s.Bavail)*int64(s.Bsize) < need+(2<<30) {
		return errDisk
	}
	return nil
}

// decode converts any ffmpeg-readable input to canonical 16 kHz mono PCM16
// WAV and returns its duration counted in decoded samples.
func decode(ctx context.Context, ffmpeg, in, dir string) (string, float64, error) {
	out := filepath.Join(dir, "audio.wav")
	cmd := exec.CommandContext(ctx, ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
		"-protocol_whitelist", "file", "-format_whitelist", formats, "-i", in, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
		"-t", "43201", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact",
		"-c:a", "pcm_s16le", "-f", "wav", out)
	cmd.Stdout, cmd.Stderr = io.Discard, io.Discard
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return "", 0, ctx.Err()
		}
		return "", 0, errUnusable
	}
	f, err := os.Open(out)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	var h [44]byte
	if _, err = io.ReadFull(f, h[:]); err != nil || string(h[:4]) != "RIFF" || string(h[36:40]) != "data" {
		return "", 0, errUnusable
	}
	st, err := f.Stat()
	if err != nil {
		return "", 0, err
	}
	samples := (st.Size() - 44) / 2
	seconds := float64(samples) / rate
	if seconds > maxSeconds {
		return "", 0, errLarge
	}
	if seconds < 0.1 {
		return "", 0, errUnusable
	}
	return out, seconds, nil
}
