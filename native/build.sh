#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p tmp/obj
for src in third_party/fastText/src/*.cc Language.cpp Engine.cpp; do
    obj=tmp/obj/$(basename "$src").o
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ] || [ Engine.h -nt "$obj" ] || [ build.sh -nt "$obj" ]; then
        clang++ -O3 -std=c++17 -Ithird_party/fastText/src -c "$src" -o "$obj"
    fi
done
swiftc -O -whole-module-optimization -import-objc-header Engine.h -lc++ tmp/obj/*.o Recognizer.swift Audio.swift Vad.swift Fusion.swift main.swift -o tmp/parakeet
mv tmp/parakeet parakeet
