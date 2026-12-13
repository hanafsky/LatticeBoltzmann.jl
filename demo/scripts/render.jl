# # 円柱後流の近景と全景
module WakeFilm
const dir = mkpath(joinpath(@__DIR__, "..", "output", "clips"))
const palette = map(-4096:4096) do n
    t = abs(n)/4096
    hue = n > 0 ? (255, 105, 42) : (22, 195, 248)
    ntuple(3) do k
        base = (4, 10, 23)[k]
        a = base + t*(hue[k]-base)
        round(UInt8, a + t^6 * (255-a)*0.55)
    end
end

# 格子中心 x = 1:879、y = 0.5:163.5。渦度を双線形補間し、円柱の輪郭は解析形状で描く。
function paint!(rgb, field, width, left)
    scale = width / size(rgb,2)
    Threads.@threads for row in axes(rgb,3)
        y = 82 + (size(rgb,3)/2-row+0.5)*scale
        j = floor(Int,y+0.5)
        b = y+0.5-j
        for col in axes(rgb,2)
            x = left + (col-0.5)*scale
            i = floor(Int,x)
            a = x-i
            ω = (1-b)*((1-a)*field[i,j]+a*field[i+1,j]) +
                b*((1-a)*field[i,j+1]+a*field[i+1,j+1])
            color = palette[4097 + round(Int,4096*tanh(ω/0.004))]
            coverage = clamp(0.5+(20-sqrt((x-80)^2+(y-80)^2))/scale,0,1)
            for k in 1:3
                rgb[k,col,row] = round(UInt8, color[k]+coverage*(244-color[k]))
            end
        end
    end
end

function film(wide)
    height = wide ? 400 : 800
    rgb = zeros(UInt8,3,1920,height)
    field = zeros(Float32,879,164)
    out = joinpath(dir, wide ? "wake-wide.mp4" : "wake-film.mp4")
    cmd = `ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1920x$height -r 30 -i pipe:0
           -c:v libx264 -preset fast -crf 15 -pix_fmt yuv420p -movflags +faststart $out`
    open(joinpath(dir,"..","data","omega.f32")) do data
        open(cmd,"w") do io
            for frame in 1:600
                read!(data,field)
                t = clamp((frame-150)/270,0,1)
                z = t^3*(10-15t+6t^2)
                width = wide ? 768.0 : 192+192z
                paint!(rgb,field,width,wide ? 2.0 : 80-0.19width)
                write(io,rgb)
            end
        end
    end
    println(out)
end
film(false)
film(true)
end
