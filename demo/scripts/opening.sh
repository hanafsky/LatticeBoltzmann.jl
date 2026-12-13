#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output/{bin,clips,previews}
swiftc -O src/opening.swift -o output/bin/opening-render
ff=(ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s 3840x2160 -r 30 -i -)
if [[ ${1:-} == --test ]]; then
    output/bin/opening-render --test | "${ff[@]}" -vf scale=480:270,tile=3x3 -frames:v 1 output/previews/opening-check.png
else
    output/bin/opening-render | "${ff[@]}" -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart output/clips/opening-4k.mp4
    ffmpeg -loglevel error -y -i output/clips/opening-4k.mp4 -vf scale=1920:1080:flags=lanczos -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart output/clips/opening.mp4
    ffmpeg -loglevel error -y -ss 5 -i output/clips/opening-4k.mp4 -frames:v 1 output/previews/opening.png
fi
