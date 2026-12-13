#include <metal_stdlib>
using namespace metal;
constexpr sampler linear3(filter::linear, address::repeat);
#define SAMPLE(x) mix(a.sample(linear3,x).xy,b.sample(linear3,x).xy,param.y)
kernel void film(texture3d<float> a [[texture(0)]], texture3d<float> b [[texture(1)]],
                 device uchar4 *out [[buffer(0)]], constant float2 &param [[buffer(1)]],
                 uint2 id [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    float t=param.x;
    float2 uv=(float2(id)+0.5-0.5*float2(size))/size.y;
    float angle=0.48+1.45*t;
    float3 eye=float3(cos(angle),sin(angle),0.37-0.27*t)*(1.98-1.76*smoothstep(0.12,1.,t));
    float3 front=normalize(-eye+float3(0.05,-0.04,0.24)*t);
    float3 side=normalize(cross(front,float3(0,0,1)));
    float3 ray=normalize(front+0.93*(uv.x*side-uv.y*cross(side,front)));
    float3 lo=(-0.5-eye)/ray, hi=(0.5-eye)/ray;
    float start=max(0.012f,max3(min(lo,hi).x,min(lo,hi).y,min(lo,hi).z));
    float stop=min3(max(lo,hi).x,max(lo,hi).y,max(lo,hi).z);
    float3 bg=float3(.012,.023,.053)+float3(.018,.043,.065)*exp(-3.*dot(uv,uv));
    float3 col=0;
    float trans=1;
    float threshold=.21+.27*(1.-smoothstep(0.,.14,t))+3.4*smoothstep(.29,.64,t);
    float jitter=fract(52.982*fract(dot(float2(id),float2(.06711056,.00583715))));
    for(float s=start+.004*jitter;s<stop && trans>.008;s+=.004){
        float3 p=eye+ray*s+.5;
        float2 v=SAMPLE(p);
        float q=v.x/threshold;
        if(q<.32) continue;
        float3 dx=float3(.008,0,0),dy=dx.yxz,dz=dx.yzx;
        float3 grad=float3(SAMPLE(p-dx).x-SAMPLE(p+dx).x,SAMPLE(p-dy).x-SAMPLE(p+dy).x,SAMPLE(p-dz).x-SAMPLE(p+dz).x);
        float3 n=grad*rsqrt(dot(grad,grad)+1e-10);
        float rim=pow(1.-saturate(abs(dot(n,ray))),3.);
        float3 light=normalize(float3(-.5,-.4,1));
        float3 hue=mix(float3(.025,.55,1.),float3(1.,.26,.055),smoothstep(-.8,.8,v.y));
        float3 lit=hue*(.46+.63*saturate(dot(n,light)))+(.45*rim+.6*pow(saturate(dot(n,normalize(light-ray))),26.));
        float depth=s-start;
        float alpha=(.014*smoothstep(.32,.85,q)+.43*smoothstep(.8,1.35,q))*smoothstep(.03,.18,s);
        col+=trans*alpha*mix(bg,lit,exp(-1.15*depth));
        trans*=1.-alpha;
    }
    out[id.x+size.x*id.y]=uchar4(uchar3(255.*saturate(col+trans*bg)),255);
}
