#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output/{bin,clips,previews}
swiftc -O src/topology.swift -o output/bin/topology-render
ff=(ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s 1920x1080 -r 30 -i -)
if [[ ${1:-} == --test ]]; then
    output/bin/topology-render --test | "${ff[@]}" -vf scale=480:270,tile=3x3 -frames:v 1 output/previews/topology-check.png
else
    output/bin/topology-render | "${ff[@]}" -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart output/clips/topology.mp4
fi
