package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/omelhorsite/parakeet/internal/api"
	"github.com/omelhorsite/parakeet/internal/engine"
)

type config struct {
	Key, FFmpeg string
	Worker      []string // native worker command, kept resident between requests
	Port        int
	ListenIP    string // optional second address, for example a VPN or LAN IP
	MaxRSSMiB   int64  // worker RSS ceiling
	MinFreePct  int    // memory_pressure free percentage required for a cold start
	IdleMinutes int
}

func main() {
	if len(os.Args) != 2 {
		log.Fatal("usage: parakeet-server config.json")
	}
	b, err := os.ReadFile(os.Args[1])
	var c config
	if err != nil || json.Unmarshal(b, &c) != nil || c.Key == "" || c.FFmpeg == "" || len(c.Worker) == 0 || c.Port < 1 || c.Port > 65535 {
		log.Fatal("invalid configuration")
	}
	if ip := net.ParseIP(c.ListenIP); c.ListenIP != "" && (ip == nil || ip.To4() == nil || ip.IsUnspecified() || ip.IsLoopback()) {
		log.Fatal("invalid ListenIP: use one specific IPv4 address")
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()
	if err = run(ctx, c); err != nil {
		log.Fatal("listener unavailable")
	}
}

func run(ctx context.Context, c config) error {
	api.CleanScratch()
	worker := &engine.Worker{Command: c.Worker, MaxRSS: c.MaxRSSMiB << 20, MinFree: c.MinFreePct}
	defer worker.Unload()
	service := &api.Service{Key: c.Key, FFmpeg: c.FFmpeg, Engine: worker, Idle: time.Duration(c.IdleMinutes) * time.Minute}
	srv := http.Server{Handler: service, ReadHeaderTimeout: 10 * time.Second, ReadTimeout: 15 * time.Minute,
		IdleTimeout: 60 * time.Second, WriteTimeout: 60 * time.Minute, MaxHeaderBytes: 32768,
		ErrorLog: log.New(io.Discard, "", 0)}
	defer srv.Close()
	fail := make(chan error, 2)
	addresses := []string{"127.0.0.1"}
	if c.ListenIP != "" {
		addresses = append(addresses, c.ListenIP)
	}
	for _, ip := range addresses {
		ln, err := net.Listen("tcp4", net.JoinHostPort(ip, strconv.Itoa(c.Port)))
		if err != nil {
			return err
		}
		defer ln.Close()
		go func() { fail <- srv.Serve(ln) }()
	}
	select {
	case err := <-fail:
		if !errors.Is(err, http.ErrServerClosed) {
			return err
		}
	case <-ctx.Done():
	}
	return nil
}
