"""Compare complete --serve responses, including word times and confidences."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def responses(binary, inputs):
    with subprocess.Popen(
        [str(binary.resolve()), "--serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as worker:
        try:
            for index, (path, language) in enumerate(inputs):
                req = dict(id=str(index), path=str(path.resolve()), language=language)
                worker.stdin.write(json.dumps(req).encode() + b"\n")
                worker.stdin.flush()
                result = json.loads(worker.stdout.readline())
                if result.get("id") != req["id"] or "error" in result:
                    raise ValueError(f"request {index} failed")
                last = 0
                for word in result["words"]:
                    if not last <= word["start"] < word["end"] <= result["duration"]:
                        raise ValueError(f"invalid word time in request {index}")
                    last = word["end"]
                yield hashlib.sha256(json.dumps(result, sort_keys=True).encode()).digest()
        finally:
            worker.stdin.close()
        if worker.wait():
            raise RuntimeError("engine failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("wav", type=Path, nargs="+")
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()
    inputs = [(path, args.language) for path in args.wav]
    expected = list(responses(args.baseline, inputs))
    actual = list(responses(args.candidate, inputs))
    failures = [i for i, pair in enumerate(zip(expected, actual)) if pair[0] != pair[1]]
    if failures:
        sys.exit(f"different responses at indices {failures}")
    print(f"{len(actual)} identical responses")


if __name__ == "__main__":
    main()
