import AppKit

let cs = CGColorSpaceCreateDeviceRGB()
let c = CGContext(data:nil,width:3840,height:2160,bitsPerComponent:8,bytesPerRow:15360,
                  space:cs,bitmapInfo:CGImageAlphaInfo.noneSkipLast.rawValue)!
c.scaleBy(x:2,y:2)
func ease(_ x:Double)->Double {
    let u = max(0,min(x,1))
    return u*u*(3-2*u)
}
func color(_ hex:Int)->NSColor {
    NSColor(srgbRed:Double(hex>>16)/255,green:Double((hex>>8)&255)/255,blue:Double(hex&255)/255,alpha:1)
}
let back = CGGradient(colorsSpace:cs,colors:[color(0x102945).cgColor,color(0x050d1d).cgColor,color(0x020712).cgColor] as CFArray,locations:[0,0.65,1])!
func dot(_ x:Double,_ y:Double,_ r:Double) {
    c.fillEllipse(in:CGRect(x:x-r,y:y-r,width:2*r,height:2*r))
}
func lattice(_ t:Double) {
    let warp = ease((t-0.45)/1.6)
    for j in -11...11 {
        let ink = colors[j>0 ? 0 : (j<0 ? 2:1)]
        let path = CGMutablePath()
        for i in -22...22 {
            let x = Double(i)*48
            let y = Double(j)*48
            let r = hypot(x,y)
            let wave = sin(x/143-t*3+y/230)
            let a = ease((t-r/1650)/0.45)*(1-ease((t-1.32+r/2100)/1.25))
            let px = 960+x*(1-0.82*warp)
            let py = 540+warp*96+y*(1-0.92*warp)+warp*wave*62
            if i == -22 { path.move(to:CGPoint(x:px,y:py)) }
            else { path.addLine(to:CGPoint(x:px,y:py)) }
            c.setFillColor(ink.withAlphaComponent(a*(0.98-0.42*r/1200)).cgColor)
            dot(px,py,2.1+3.4*pow(max(0,cos(r/92-5*t)),6))
        }
        c.setStrokeColor(ink.withAlphaComponent(0.38*warp*(1-ease((t-1.47)/0.76))).cgColor)
        c.setLineWidth(1.1)
        c.addPath(path)
        c.strokePath()
    }
}
let colors = [color(0x43daf4),color(0xf4faff),color(0xffa858)]
func mark(_ t:Double) {
    for i in 0...2 {
        let age = t-1.5-Double(i)*0.145
        if age<=0 { continue }
        let x = 760.0 + (i==1 ? 68 : 36)
        let y = 680.0-Double(i)*56
        let ink = colors[i]
        c.saveGState()
        c.setShadow(offset:.zero,blur:32,color:ink.withAlphaComponent(0.65*(1-ease((age-0.6)/1.2))).cgColor)
        c.setFillColor(ink.cgColor)
        dot(x,y,15*ease(age/0.33))
        let u = ease((age-0.18)/1.12)
        if u>0 {
            let v = 1-u
            c.move(to:CGPoint(x:x+36,y:y))
            let a = CGPoint(x:x+36*v+122*u,y:y)
            let b = CGPoint(x:x+36*v*v+244*u*v+137*u*u,y:y+92*u*u)
            let endX = 36*v*v*v+366*v*v*u+411*v*u*u+282*u*u*u
            let endY = 276*v*u*u+32*u*u*u
            c.addCurve(to:CGPoint(x:x+endX,y:y+endY),control1:a,control2:b)
            c.setStrokeColor(ink.cgColor)
            c.setLineWidth(18*ease(u*12))
            c.setLineCap(.round)
            c.strokePath()
        }
        c.restoreGState()
    }
}
func title(_ t:Double) {
    let text = NSMutableAttributedString(string:"LatticeBoltzmann.jl",attributes:[
        .font:NSFont.systemFont(ofSize:114,weight:.semibold),.kern:-3.0,.foregroundColor:colors[1]])
    text.addAttribute(.foregroundColor,value:colors[0],range:NSRange(location:text.length-3,length:3))
    let width = text.size().width
    let phase = ease((t-2.47)/1.36)
    c.saveGState()
    c.clip(to:CGRect(x:940-width/2,y:325,width:phase*(width+52),height:179))
    text.draw(at:CGPoint(x:960-width/2,y:347-44*(1-phase)))
    c.restoreGState()
}
let test = CommandLine.arguments.contains("--test")
let promo = CommandLine.arguments.contains("--promo")
let outro = CommandLine.arguments.contains("--outro")
let count = outro ? 240 : (promo ? 360 : 180)
for f in stride(from:0,to:count,by:test ? 20 : 1) {
    try autoreleasepool {
        NSGraphicsContext.current = NSGraphicsContext(cgContext:c,flipped:false)
        let t = outro ? 5.0 : Double(f)/(promo ? 60 : 30)
        c.drawRadialGradient(back,startCenter:CGPoint(x:960,y:620),startRadius:0,endCenter:CGPoint(x:960,y:620),endRadius:1150,options:.drawsAfterEndLocation)
        if t<2.6 { lattice(t) }
        mark(t)
        title(t)
        if promo || outro {
            let line = (outro ? "github.com/hanafsky/LatticeBoltzmann.jl" : "Fluid dynamics in Julia") as NSString
            let alpha = ease(outro ? Double(f)/42 : (t-3.55)/0.65)
            let attrs: [NSAttributedString.Key:Any] = [.font:NSFont.monospacedSystemFont(ofSize:32,weight:.medium),.foregroundColor:colors[1].withAlphaComponent(0.82*alpha)]
            line.draw(at:NSPoint(x:960-line.size(withAttributes:attrs).width/2,y:267+15*alpha),withAttributes:attrs)
        }
        try FileHandle.standardOutput.write(contentsOf:Data(bytesNoCopy:c.data!,count:15360*2160,deallocator:.none))
    }
}
