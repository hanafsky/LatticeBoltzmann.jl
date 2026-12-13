import AppKit
import Metal

let scene = CommandLine.arguments[1]
let wake = scene == "wake", drop = scene == "drop"
let width = wake ? 879 : 96, height = wake ? 164 : 96, depth = wake ? 1 : 96
let strideBytes = drop ? 2 : 4
let bytes = width*height*depth*strideBytes
let gpu = MTLCreateSystemDefaultDevice()!
let source = try String(contentsOfFile:"src/"+scene+".metal",encoding:.utf8)
let pipeline = try gpu.makeComputePipelineState(function:gpu.makeLibrary(source:source,options:nil).makeFunction(name:"film")!)
let queue = gpu.makeCommandQueue()!
let file = wake ? "omega.f32" : (drop ? "drop.r16" : "tgv.rg16")
let data = try Data(contentsOf:URL(fileURLWithPath:"output/data/"+file),options:.mappedIfSafe)
let last = wake ? 599 : 120
precondition(data.count == (last+1)*bytes)
let desc = MTLTextureDescriptor()
desc.textureType = .type3D
desc.width = width
desc.height = height
desc.depth = depth
desc.storageMode = .shared
desc.pixelFormat = wake ? .r32Float : (drop ? .r16Float : .rg16Float)
let fields = [gpu.makeTexture(descriptor:desc)!,gpu.makeTexture(descriptor:desc)!]
let w = 3840, h = 2160
let pixels = gpu.makeBuffer(length:w*h*4,options:.storageModeShared)!
var loaded = [-1,-1]
let caption = wake ? ("01   /   D2Q9      Re 100","Vortex shedding") :
    (drop ? ("03   /   TWO-PHASE FLOW","Surface tension") : ("02   /   D3Q27      Re 1600","Taylor–Green vortex"))
func draw(_ f:Int) throws {
    let t = Double(f)/719
    let pos = t*Double(last), i = min(Int(pos),last-1)
    for k in i...i+1 where loaded[k%2] != k {
        data.withUnsafeBytes { raw in
            fields[k%2].replace(region:MTLRegionMake3D(0,0,0,width,height,depth),mipmapLevel:0,slice:0,
                withBytes:raw.baseAddress!+k*bytes,bytesPerRow:strideBytes*width,bytesPerImage:strideBytes*width*height)
        }
        loaded[k%2] = k
    }
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    enc.setTexture(fields[i%2],index:0)
    enc.setTexture(fields[(i+1)%2],index:1)
    enc.setBuffer(pixels,offset:0,index:0)
    var param = SIMD2<Float>(Float(t),Float(pos-Double(i)))
    enc.setBytes(&param,length:8,index:1)
    enc.dispatchThreads(MTLSize(width:w,height:h,depth:1),threadsPerThreadgroup:MTLSize(width:16,height:8,depth:1))
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    if let error = cmd.error { throw error }
    if f<255 {
        let c = CGContext(data:pixels.contents(),width:w,height:h,bitsPerComponent:8,bytesPerRow:w*4,
            space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue)!
        NSGraphicsContext.current = NSGraphicsContext(cgContext:c,flipped:false)
        let a = max(0,min(1,Double(f-15)/38,Double(255-f)/40))
        c.setAlpha(a)
        c.setShadow(offset:.zero,blur:15,color:NSColor.black.cgColor)
        let y = 144.0-46*(1-a)
        (caption.0 as NSString).draw(at:NSPoint(x:178,y:y+140),withAttributes:[.font:NSFont.monospacedSystemFont(ofSize:43,weight:.medium),.foregroundColor:NSColor(srgbRed:0.42,green:0.91,blue:1,alpha:1)])
        (caption.1 as NSString).draw(at:NSPoint(x:174,y:y),withAttributes:[.font:NSFont.systemFont(ofSize:108,weight:.semibold),.foregroundColor:NSColor.white])
        NSGraphicsContext.current = nil
    }
    try FileHandle.standardOutput.write(contentsOf:Data(bytesNoCopy:pixels.contents(),count:w*h*4,deallocator:.none))
}
for f in 0..<720 { try autoreleasepool { try draw(f) } }
