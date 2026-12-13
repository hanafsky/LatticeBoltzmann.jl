#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output/{bin,clips,previews}
swiftc -O src/tgv.swift -o output/bin/tgv-render
if [[ ${1:-} == --test ]]; then
    output/bin/tgv-render --test | ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s 480x270 -i - -vf tile=3x3 -frames:v 1 output/previews/tgv-check.png
else
    output/bin/tgv-render | ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s 1920x1080 -r 30 -i - -c:v libx264 -crf 16 -preset fast -pix_fmt yuv420p -movflags +faststart output/clips/tgv.mp4
fi
