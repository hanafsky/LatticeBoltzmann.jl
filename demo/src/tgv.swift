import Foundation
import Metal

// Run from demo/. Stream RGBA frames to FFmpeg.
let drop = CommandLine.arguments.contains("--drop")
let strideBytes = drop ? 2 : 4
let gpu = MTLCreateSystemDefaultDevice()!
let source = try String(contentsOfFile: drop ? "src/drop.metal" : "src/tgv.metal", encoding: .utf8)
let lib = try gpu.makeLibrary(source: source, options: nil)
let pipeline = try gpu.makeComputePipelineState(function: lib.makeFunction(name: "film")!)
let queue = gpu.makeCommandQueue()!
let n = 96, bytes = strideBytes*n*n*n
let data = try Data(contentsOf: URL(fileURLWithPath:drop ? "output/data/drop.r16" : "output/data/tgv.rg16"), options:.mappedIfSafe)
precondition(data.count == 121*bytes)
let desc = MTLTextureDescriptor()
desc.textureType = .type3D
desc.width = n
desc.height = n
desc.depth = n
desc.storageMode = .shared
desc.pixelFormat = drop ? .r16Float : .rg16Float
let fields = [gpu.makeTexture(descriptor:desc)!,gpu.makeTexture(descriptor:desc)!]
let test = CommandLine.arguments.contains("--test")
let w = test ? 480 : (drop ? 3840 : 1920), h = w*9/16
let pixels = gpu.makeBuffer(length:w*h*4,options:.storageModeShared)!
var loaded = [-1,-1]
for frame in stride(from:0,through:360,by:test ? 45 : 1) {
    let i = min(frame/3,119)
    for k in i...i+1 where loaded[k%2] != k {
        data.withUnsafeBytes { raw in
            fields[k%2].replace(region:MTLRegionMake3D(0,0,0,n,n,n),mipmapLevel:0,slice:0,
                withBytes:raw.baseAddress!+k*bytes,bytesPerRow:strideBytes*n,bytesPerImage:strideBytes*n*n)
        }
        loaded[k%2] = k
    }
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    enc.setTexture(fields[i%2],index:0)
    enc.setTexture(fields[(i+1)%2],index:1)
    enc.setBuffer(pixels,offset:0,index:0)
    var param = SIMD2<Float>(Float(frame)/360,Float(frame-3*i)/3)
    enc.setBytes(&param,length:8,index:1)
    enc.dispatchThreads(MTLSize(width:w,height:h,depth:1),threadsPerThreadgroup:MTLSize(width:16,height:8,depth:1))
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    if let error = cmd.error { throw error }
    try FileHandle.standardOutput.write(contentsOf:Data(bytesNoCopy:pixels.contents(),count:w*h*4,deallocator:.none))
}
