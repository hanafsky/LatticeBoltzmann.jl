# Writes the logo and the favicon of the documentation from the mark in `demo/assets/mark.svg`:
#
# - `docs/src/assets/logo-dark.svg`: the mark itself, made for a dark background
#   (Documenter shows it with the dark themes).
# - `docs/src/assets/logo.svg`: the same mark for the light themes, with the white middle
#   stroke drawn in the navy of the demo palette.
# - `docs/src/assets/favicon.ico`: 16, 32 and 48 pixel images of the mark on a navy rounded
#   square, rasterized here (thicker strokes, so that they survive at 16 pixels).
#
# Run with `julia docs/make_logo.jl` from the root of the repository. Only Base is used.

const ROOT = dirname(@__DIR__)
const ASSETS = joinpath(ROOT, "docs", "src", "assets")

# Colours of the demo palette (demo/assets/shot-plan.json)
const NAVY = "#050D1D"
const CYAN = "#43DAF4"
const WHITE = "#F4FAFF"
const ORANGE = "#FFA858"

function write_logos()
    mark = read(joinpath(ROOT, "demo", "assets", "mark.svg"), String)
    occursin("color=\"$WHITE\"", mark) || error("unexpected mark.svg: the white stroke was not found")
    write(joinpath(ASSETS, "logo-dark.svg"), mark)
    write(joinpath(ASSETS, "logo.svg"), replace(mark, "color=\"$WHITE\"" => "color=\"$NAVY\""))
end

# ---------------------------------------------------------------------------
# Favicon
# ---------------------------------------------------------------------------

rgb(hex) = ntuple(k -> parse(Int, hex[2k:2k+1]; base = 16) / 255, 3)

# One stroke of the mark in the coordinates of mark.svg: a dot at (x, y) and the cubic curve
# M36 0 C122 0 137 -92 282 -32 relative to it.
function curve(x, y; n = 200)
    p0, p1, p2, p3 = (36.0, 0.0), (122.0, 0.0), (137.0, -92.0), (282.0, -32.0)
    return [(x + (1 - t)^3 * p0[1] + 3(1 - t)^2 * t * p1[1] + 3(1 - t) * t^2 * p2[1] + t^3 * p3[1],
             y + (1 - t)^3 * p0[2] + 3(1 - t)^2 * t * p1[2] + 3(1 - t) * t^2 * p2[2] + t^3 * p3[2])
            for t in range(0, 1; length = n)]
end

function segment_distance(p, a, b)
    v, w = (b[1] - a[1], b[2] - a[2]), (p[1] - a[1], p[2] - a[2])
    t = clamp((v[1] * w[1] + v[2] * w[2]) / (v[1]^2 + v[2]^2), 0, 1)
    return hypot(w[1] - t * v[1], w[2] - t * v[2])
end

const STROKES = ((36.0, 80.0, CYAN), (68.0, 136.0, WHITE), (36.0, 192.0, ORANGE))
const STROKE_WIDTH = 30.0   # 18 in mark.svg
const DOT_RADIUS = 23.0     # 15 in mark.svg
# The part of mark.svg that holds the strokes (with the thicker strokes), centred in the square
const BOX = (8.0, 12.0, 376.0, 220.0)   # xmin, ymin, xmax, ymax

"""
Colour (r, g, b, alpha) of the favicon at the point `(u, v)` of the unit square.
"""
function sample(u, v, polylines)
    ## rounded square
    r = 0.22
    du, dv = max(r - u, u - (1 - r), 0), max(r - v, v - (1 - r), 0)
    hypot(du, dv) > r && return (0.0, 0.0, 0.0, 0.0)
    ## map the square onto the box of the mark, keeping the aspect ratio
    w = BOX[3] - BOX[1]
    pad = 0.08
    s = w / (1 - 2pad)
    x = BOX[1] + (u - pad) * s
    y = (BOX[2] + BOX[4]) / 2 + (v - 0.5) * s
    for ((x0, y0, colour), line) in zip(STROKES, polylines)
        hypot(x - x0, y - y0) <= DOT_RADIUS && return (rgb(colour)..., 1.0)
        d = minimum(segment_distance((x, y), line[k], line[k+1]) for k in 1:length(line)-1)
        d <= STROKE_WIDTH / 2 && return (rgb(colour)..., 1.0)
    end
    return (rgb(NAVY)..., 1.0)
end

function render(n; supersample = 8)
    polylines = [curve(x, y) for (x, y, _) in STROKES]
    image = zeros(UInt8, 4, n, n)   # BGRA, rows from the top
    for j in 1:n, i in 1:n
        acc = zeros(4)
        for b in 1:supersample, a in 1:supersample
            u = (i - 1 + (a - 0.5) / supersample) / n
            v = (j - 1 + (b - 0.5) / supersample) / n
            c = sample(u, v, polylines)
            acc .+= (c[1] * c[4], c[2] * c[4], c[3] * c[4], c[4])
        end
        acc ./= supersample^2
        α = acc[4]
        rgbout = α > 0 ? acc[1:3] ./ α : zeros(3)
        image[:, i, j] .= round.(UInt8, 255 .* clamp.((rgbout[3], rgbout[2], rgbout[1], α), 0, 1))
    end
    return image
end

# An ICO file with one 32-bit BMP image per size (BITMAPINFOHEADER, rows from the bottom,
# followed by an all-zero AND mask).
function write_ico(path, sizes)
    images = map(sizes) do n
        pixels = render(n)
        io = IOBuffer()
        mask_row = 4 * cld(n, 32)
        write(io, UInt32(40), Int32(n), Int32(2n), UInt16(1), UInt16(32), UInt32(0),
              UInt32(4n * n + mask_row * n), Int32(0), Int32(0), UInt32(0), UInt32(0))
        for j in n:-1:1
            write(io, pixels[:, :, j])
        end
        write(io, zeros(UInt8, mask_row * n))
        take!(io)
    end
    open(path, "w") do io
        write(io, UInt16(0), UInt16(1), UInt16(length(sizes)))
        offset = 6 + 16 * length(sizes)
        for (n, data) in zip(sizes, images)
            write(io, UInt8(n), UInt8(n), UInt8(0), UInt8(0), UInt16(1), UInt16(32),
                  UInt32(length(data)), UInt32(offset))
            offset += length(data)
        end
        foreach(data -> write(io, data), images)
    end
    return path
end

write_logos()
write_ico(joinpath(ASSETS, "favicon.ico"), (16, 32, 48))
