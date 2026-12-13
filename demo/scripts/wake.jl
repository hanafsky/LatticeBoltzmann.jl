# # The Beauty of Flow — 円柱後流の試写
#
# 既存の Re = 100 の計算条件を使い、円柱から下流約 7 直径までを切り出す。
module WakePreview
using LatticeBoltzmann
const SHEDDING_REPORT = false
include(joinpath(@__DIR__, "..", "..", "scripts", "08_cylinder_vortex_shedding.jl"))

# ## 符号付き渦度
#
# 格子間隔は 1。全フレームで色の基準を固定し、上から順に RGB を書き込む。
function render!(rgb, u, body)
    for row in axes(rgb, 3), col in axes(rgb, 2)
        i, j = col + 6, 83 - row
        ω = (u[i+1,j,2] - u[i-1,j,2] - u[i,j+1,1] + u[i,j-1,1]) / 2
        color = ω > 0 ? (255, 115, 56) : (38, 220, 245)
        t = tanh(abs(ω) / 0.008)
        for k in 1:3
            base = (5, 12, 26)[k]
            rgb[k,col,row] = body[i,j] ? 244 : round(UInt8, base + t*(color[k]-base))
        end
    end
end

function preview()
    out = joinpath(mkpath(joinpath(@__DIR__, "..", "output", "clips")), "wake.mp4")
    rgb = zeros(UInt8, 3, 144, 81)
    s = shedding_setup(20)
    step!(s.sim, 30000)
    cmd = `ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 144x81 -r 30 -i pipe:0
           -vf scale=1280:720:flags=bicubic -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart $out`
    open(cmd, "w") do io
        for frame in 1:180
            step!(s.sim, 28)
            render!(rgb, velocity(s.sim), s.body)
            write(io, rgb)
        end
    end
    println(out)
end

preview()
end
