# Parakeet for Apple Silicon

Fast local speech recognition for Macs, with word timestamps, 25 European languages and speech that switches language mid-sentence. It runs [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) on the GPU and the Neural Engine behind an OpenAI-style HTTP API.

On a base Apple M6 with 16 GB, one hour of Portuguese audio takes **4.77 s, about 755× real time**. That is the median of 14 runs with the engine already loaded. It includes reading the WAV, inference and JSON output, but not startup, ffmpeg conversion or HTTP transfer. Other languages, short clips and other chips are slower: the fastest path is only enabled where we measured no loss of quality.

The engine is Swift, C++ and Core ML. The server is Go. There is no Python at runtime.

## Install

You need Xcode with its command line tools, the Go version in `go.mod`, Python 3.9 or later (standard library only, used by the installer), ffmpeg, an APFS disk and about 9 GB free. We run it on macOS 27 on Apple M4 and M6.

```bash
git clone https://github.com/omelhorsite/parakeet
cd parakeet
ops/deploy.sh
```

This downloads and verifies the weights (603 MiB), installs everything in `~/Library/Application Support/parakeet` and starts a LaunchAgent on `127.0.0.1:5151`. The first request after an install can take over a minute, because Core ML compiles the model for the Neural Engine.

The server listens on loopback only. To add one more address, such as a VPN or LAN IP, set `PARAKEET_LISTEN_IP` on the first install or `ListenIP` in `config.json`. Traffic is plain HTTP.

To uninstall:

```bash
launchctl bootout "gui/$(id -u)/pt.omelhorsite.parakeet"
rm ~/Library/LaunchAgents/pt.omelhorsite.parakeet.plist
rm -r ~/Library/Application\ Support/parakeet
```

## Transcribe

The installer creates an API key in `client.key`.

```bash
root="$HOME/Library/Application Support/parakeet"
{ printf 'Authorization: Bearer '; cat "$root/client.key"; } |
  curl -fsS -H @- -F file=@recording.m4a -F model=parakeet-oms \
    -F response_format=verbose_json -F 'timestamp_granularities[]=word' \
    http://127.0.0.1:5151/v1/audio/transcriptions
```

| Field | Values |
| --- | --- |
| `file` | Any audio ffmpeg can read, up to 500 MB and 12 hours |
| `model` | `parakeet-oms` (required) |
| `language` | `auto` (default) or an ISO 639-1 code. Set it when you know it. Long speech in `pt`, `es`, `fr` and `en` then gets a second read that reduces gaps and drift into English |
| `vocals` | `true` for an isolated singing voice track |
| `response_format` | `json` (default), `text` or `verbose_json` |
| `timestamp_granularities[]` | `word` and/or `segment`, only with `verbose_json` |

`verbose_json` returns `task`, `model`, `language`, `duration`, `text`, `segments` and `words`. Each segment has its own language, and each word has `start`, `end` and `confidence`. Silence returns `und` as the language.

The engine transcribes one file at a time and up to eight requests wait. `GET /health` is public and everything else needs the key.

| HTTP | Meaning |
| --- | --- |
| 400 | Invalid form, model or language |
| 401 | Missing or wrong key |
| 413 | Over 500 MB or 12 hours |
| 422 | Audio that ffmpeg cannot decode, or shorter than 0.1 s |
| 429 | Queue full, or not enough free memory to start the engine |
| 500 | The engine failed on this file |
| 503 | Engine or key unavailable |

You can also skip the server. The engine reads 16 kHz mono PCM WAV files directly, once the models are installed:

```bash
~/Library/Application\ Support/parakeet/engine/parakeet audio.wav
```

## Languages

Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian.

Other languages do not fail cleanly: the model writes text that resembles a language it knows. We saw this with Catalan and Basque.

## How it works

- **Windows:** audio is cut at pauses into windows of up to 15 s with 800 ms of shared context.
- **Two reads:** long speech is read again on a different grid where the first read is uncertain, and `native/Fusion.swift` merges both by confidence. This costs time, but skipping it raised the error rate in our tests.
- **Two devices:** in Portuguese and French over 90 s, windows run on the GPU and the Neural Engine at once. The base M4 has its own routing, because its GPU was slower under load. With less than 5 GB of free disk, the engine skips the Neural Engine and uses the GPU.
- **Decoder:** TDT decoding runs in batches on the CPU, with SME instructions where the chip has them and Accelerate elsewhere.
- **Memory:** the engine exits after 15 idle minutes. It is stopped above 3 GiB, and only starts with at least 25% of memory free. You can change these limits in `config.json`.

`native/patch-model.swift` changes the Core ML graph so that some layers can use local attention. The weights are unchanged. The engine and `engine/models` must be installed together.

## Development

```bash
go vet ./... && go test -race ./...
native/build.sh
```

`ASR_STATS=1` prints timings and window counts to stderr. `native/compare.py` checks that two engine builds give identical responses, and expects `models` next to each binary.

## Licences

The code is [MIT](LICENSE). The weights are downloaded separately and keep their own licences:

- **Speech model:** [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), CC BY 4.0, in the [FluidInference Core ML conversion](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml), with the graph changes described above.
- **Language classifier:** [fastText lid.176](https://fasttext.cc/docs/en/language-identification.html), CC BY-SA 3.0.
- **fastText source:** included in `native/third_party`, MIT.

This project is not affiliated with NVIDIA.
