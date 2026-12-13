#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output/{bin,clips,previews}
swiftc -O src/tgv.swift -o output/bin/drop-render
if [[ ${1:-} == --test ]]; then
    output/bin/drop-render --drop --test | ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s 480x270 -i - -vf tile=3x3 -frames:v 1 output/previews/drop-check.png
else
    output/bin/drop-render --drop | ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s 3840x2160 -r 30 -i - -vf scale=1920:1080:flags=lanczos -c:v libx264 -crf 16 -preset fast -pix_fmt yuv420p -movflags +faststart output/clips/drop.mp4
fi
