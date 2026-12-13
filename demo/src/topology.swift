import AppKit

let input = try Data(contentsOf: URL(fileURLWithPath:"output/data/pipe.f32"))
precondition(input.count == 81*90*60*3*4)
let data = input.withUnsafeBytes { Array($0.bindMemory(to:Float.self)) }
let space = CGColorSpaceCreateDeviceRGB()
func canvas(_ w:Int,_ h:Int) -> CGContext {
    CGContext(data:nil,width:w,height:h,bitsPerComponent:8,bytesPerRow:4*w,space:space,
              bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue)!
}
let promo = CommandLine.arguments.contains("--promo")
let factor = promo ? 2 : 1
let ctx = canvas(1920*factor,1080*factor), field = canvas(90,60)
let white = NSColor.white
let ice = NSColor(srgbRed:0.37,green:0.88,blue:1,alpha:1)
let muted = NSColor(srgbRed:0.59,green:0.7,blue:0.8,alpha:1)
let gold = NSColor(srgbRed:1,green:0.72,blue:0.35,alpha:1)
func label(_ s:String,_ x:Double,_ y:Double,_ size:Double,_ color:NSColor,_ mono:Bool=false) {
    let font = mono ? NSFont.monospacedSystemFont(ofSize:size,weight:.medium) : NSFont.systemFont(ofSize:size,weight:.semibold)
    (s as NSString).draw(at:NSPoint(x:x,y:y),withAttributes:[.font:font,.foregroundColor:color])
}
func box(_ x:Double,_ y:Double,_ w:Double,_ h:Double,_ c:NSColor) {
    ctx.setFillColor(c.cgColor)
    ctx.fill(CGRect(x:x,y:y,width:w,height:h))
}
func draw(_ frame:Double) throws {
    NSGraphicsContext.current = NSGraphicsContext(cgContext:ctx,flipped:false)
    let t = min(1,max(0,(Double(frame)-18)/366))
    let k = 80*(0.20*t+0.80*t*t)
    let index = min(79,Int(k)), blend = Float(k-Double(index))
    let offset = index*16200
    let v = (0..<16200).map { i -> Double in
        let a = data[offset+i], b = data[offset+16200+i]
        return Double(a+(b-a)*blend)
    }
    box(0,0,1920,1080,NSColor(srgbRed:0.018,green:0.038,blue:0.075,alpha:1))
    let pixels = field.data!.assumingMemoryBound(to:UInt8.self)
    for i in 0..<5400 {
        let d = max(0,min(1,v[i]))
        let j = 4*((59-i/90)*90+i%90)
        pixels[j] = UInt8(13+8*d)
        pixels[j+1] = UInt8(28+114*d)
        pixels[j+2] = UInt8(47+144*d)
    }
    ctx.interpolationQuality = .high
    ctx.draw(field.makeImage()!,in:CGRect(x:90,y:120,width:1260,height:840))
    for i in 0...9 {
        for j in 0...6 { box(89+140*Double(i),119+140*Double(j),2,2,muted) }
    }
    // Instantaneous streamlines. Dash phase is decorative, not a particle clock.
    func sample(_ p:CGPoint,_ base:Int)->Double {
        let x = min(88.999,max(0,p.x-0.5)), y = min(58.999,max(0,p.y-0.5))
        let i = base+Int(x)+90*Int(y)
        let a = x-floor(x), b = y-floor(y)
        return (v[i]*(1-a)+v[i+1]*a)*(1-b)+(v[i+90]*(1-a)+v[i+91]*a)*b
    }
    for center in [15.0,45.0] {
        box(80,120+14*(center-5),6,140,gold)
        box(1354,120+14*(center-5),6,140,ice)
        for line in -6...6 {
            var p = CGPoint(x:0,y:center+Double(line)*0.69)
            let path = CGMutablePath()
            path.move(to:CGPoint(x:90,y:120+p.y*14))
            for _ in 0..<400 {
                let u = sample(p,5400), w = sample(p,10800)
                let speed = hypot(u,w)
                if speed<0.0001 || p.x>=90 || p.x<0 || p.y<0 || p.y>60 { break }
                p.x += 0.35*u/speed
                p.y += 0.35*w/speed
                path.addLine(to:CGPoint(x:min(1350,90+p.x*14),y:120+p.y*14))
            }
            ctx.saveGState()
            ctx.addPath(path)
            ctx.setLineWidth(1.4)
            ctx.setStrokeColor(white.withAlphaComponent(0.22).cgColor)
            ctx.strokePath()
            ctx.addPath(path)
            ctx.setLineCap(.round)
            ctx.setLineWidth(2.8)
            ctx.setLineDash(phase:Double(line*31)-frame*5,lengths:[17,89])
            ctx.setStrokeColor((center>30 ? white : gold).cgColor)
            ctx.strokePath()
            ctx.restoreGState()
        }
    }
    label("LatticeBoltzmann.jl",90,993,30,white)
    label((promo ? "04" : "05")+"   /   TOPOLOGY OPTIMIZATION",1430,998,21,ice,true)
    label("Double pipe",1430,835,57,white)
    label("Minimize pressure loss",1432,786,30,muted)
    label("ITERATION",1432,631,23,ice,true)
    label(String(format:"%02d",Int(k)),1425,482,116,white,true)
    label("/ 80",1620,510,38,muted,true)
    box(1432,466,380,5,muted.withAlphaComponent(0.25))
    box(1432,466,380*k/80,5,ice)
    label("FLUID FRACTION LIMIT",1432,325,23,muted,true)
    label("1 / 3",1432,248,54,white)
    label("D2Q9    /    90 × 60",1432,120,25,muted,true)
    label("INLET",90,57,23,gold,true)
    label("OUTLET",1265,57,23,ice,true)
    try FileHandle.standardOutput.write(contentsOf:Data(bytesNoCopy:ctx.data!,count:1920*1080*4*factor*factor,deallocator:.none))
}
let preview = CommandLine.arguments.contains("--test")
ctx.scaleBy(x:CGFloat(factor),y:CGFloat(factor))
for i in stride(from:0,through:promo ? 839 : 449,by:preview ? 55 : 1) {
    try autoreleasepool { try draw(Double(i)*(promo ? 449.0/839 : 1)) }
}
