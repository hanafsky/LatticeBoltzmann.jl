#include <metal_stdlib>
using namespace metal;
kernel void film(texture3d<float> a [[texture(0)]],texture3d<float> b [[texture(1)]],
    device uchar4 *out [[buffer(0)]],constant float2 &param [[buffer(1)]],
    uint2 id [[thread_position_in_grid]],uint2 size [[threads_per_grid]]) {
    constexpr sampler s(filter::linear,address::clamp_to_edge);
    float w=168+120*smoothstep(.07,.93,param.x);
    float2 p=(float2(id)+.5)/float2(size);
    float2 xy=float2(80,82)+(p-float2(.20,.5))*float2(w,-w*9/16);
    float3 uv=float3((xy-float2(.5,0))/float2(879,164),.5);
    float v=mix(a.sample(s,uv).x,b.sample(s,uv).x,param.y);
    float3 hue=v>0?float3(255,105,42):float3(22,195,248);
    float k=tanh(abs(v)/.004);
    float3 c=mix(float3(4,10,23),hue,k);
    c=mix(c,float3(255),.55*pow(k,6.));
    c=mix(c,float3(244),saturate(.5+(20-distance(xy,float2(80)))*size.x/w));
    out[id.x+size.x*id.y]=uchar4(uchar3(c),255);
}
