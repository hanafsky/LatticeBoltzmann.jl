#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output/{bin,clips,previews}
mkdir -p output/reel
encode() {
    ffmpeg -v error -y -f rawvideo -pix_fmt rgba -s 3840x2160 -r 60 -i - -vf "fade=in:d=0.24,fade=out:st=$2:d=0.24" -c:v h264_videotoolbox -b:v 48M -pix_fmt yuv420p -g 60 "output/reel/$1.mp4"
}
if [[ ${1:-all} == all || ${1:-} == fields ]]; then
    swiftc -O src/promo.swift -o output/bin/fields
    for s in tgv drop wake; do
        output/bin/fields "$s" | encode "$s" 11.76
    done
fi
if [[ ${1:-all} == all || ${1:-} == titles ]]; then
    swiftc -O src/opening.swift -o output/bin/logo
    swiftc -O src/topology.swift -o output/bin/design
    output/bin/logo --promo | encode intro 5.76
    output/bin/logo --outro | encode outro 3.76
    output/bin/design --promo | encode design 13.76
fi
if [[ ${1:-all} == all || ${1:-} == mix ]]; then
    clang -O2 src/score.c -o output/bin/score
    output/bin/score | ffmpeg -v error -y -f f32le -ar 48000 -ac 2 -i - output/score.wav
    cd output/reel
    printf "file '%s.mp4'\n" intro wake tgv drop design outro > cuts.txt
    ffmpeg -v error -y -f concat -safe 0 -i cuts.txt -i ../score.wav -c:v copy -c:a aac -b:a 256k -movflags +faststart ../promo-4k.mp4
    ffmpeg -v error -y -i ../promo-4k.mp4 -vf scale=1920:1080:flags=lanczos -c:v h264_videotoolbox -b:v 12M -pix_fmt yuv420p -c:a copy -movflags +faststart ../promo.mp4
    ffmpeg -v error -y -i ../promo.mp4 -vf "select='eq(n,300)+eq(n,570)+eq(n,1140)+eq(n,1620)+eq(n,1950)+eq(n,2480)+eq(n,2760)+eq(n,3240)+eq(n,3480)',scale=480:270,tile=3x3" -frames:v 1 ../promo-check.jpg
fi
