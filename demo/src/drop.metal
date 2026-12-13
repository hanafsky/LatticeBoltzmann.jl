#include <metal_stdlib>
using namespace metal;
constexpr sampler lin(filter::linear,address::clamp_to_edge);
#define PHI(p) mix(a.sample(lin,p).x,b.sample(lin,p).x,param.y)
float3 studio(float3 d) {
    float3 sky=mix(float3(.015,.045,.095),float3(.14,.46,.68),smoothstep(-.5,.65,d.y));
    sky+=float3(.95,.31,.08)*smoothstep(-.18,.8,d.x);
    sky+=float3(1.2,2.7,3.5)*exp(-65.*abs(d.y+.26));
    sky+=float3(18,28,36)*smoothstep(.92,.97,dot(d,normalize(float3(-.6,.8,.3))));
    sky+=float3(48,22,9)*smoothstep(.95,.99,dot(d,normalize(float3(.8,.45,-.2))));
    sky+=float3(2,3,4)*smoothstep(.91,.98,-d.x)*exp(-15.*abs(d.z+.15));
    return sky;
}
kernel void film(texture3d<float> a [[texture(0)]],texture3d<float> b [[texture(1)]],
    device uchar4 *out [[buffer(0)]],constant float2 &param [[buffer(1)]],
    uint2 id [[thread_position_in_grid]],uint2 size [[threads_per_grid]]) {
    float t=param.x, angle=-.24+1.35*t;
    float2 uv=(float2(id)+.5)/float2(size)-.5;
    uv.x*=float(size.x)/size.y;
    float3 eye=float3(sin(angle),.12*cos(5.*t),cos(angle))*(1.17-.21*smoothstep(0.,1.,t));
    float3 dir=normalize(-eye), side=normalize(cross(dir,float3(0,1,0)));
    float3 ray=normalize(dir+.65*(side*uv.x-cross(side,dir)*uv.y));
    float3 col=float3(.001,.003,.011)+float3(.012,.052,.105)*exp(-4.*dot(uv+.18,uv+.18))
         +float3(.115,.032,.009)*exp(-7.*dot(uv-float2(.57,.2),uv-float2(.57,.2)));
    float3 p=eye+.5+ray*(length(eye)-.44);
    float3 dx=float3(.009,0,0),dy=dx.yxz,dz=dx.yzx;
    float3 through=1, sum=0;
    for(int hit=0;hit<4;hit++){
        float sign=hit==0 ? 1. : -1.;
        float step=.007;
        float3 start=p;
        bool found=false;
        for(int j=0;j<145;j++){
            if((PHI(p)-.5)*sign>0){found=true;break;}
            p+=ray*step;
        }
        if(!found) break;
        for(int j=0;j<6;j++){
            step*=.5;
            p+=ray*((PHI(p)-.5)*sign>0 ? -step : step);
        }
        float3 normal=sign*normalize(float3(PHI(p-dx)-PHI(p+dx),PHI(p-dy)-PHI(p+dy),PHI(p-dz)-PHI(p+dz)));
        float fresnel=.021+.979*pow(1.-saturate(-dot(normal,ray)),5.);
        float3 bounce=reflect(ray,normal);
        float3 bent=refract(ray,normal,hit==0 ? 1./1.333 : 1.333);
        if(hit==0){
            sum=studio(bounce)*fresnel;
            through*=1.-fresnel;
            ray=bent;
        } else {
            through*=exp(-float3(2.9,.88,.46)*distance(start,p));
            if(dot(bent,bent)>.1){
                sum+=through*(1.-fresnel)*studio(bent);
                through*=fresnel;
            }
            ray=bounce;
        }
        col=sum;
        if(max3(through.x,through.y,through.z)<.03) break;
        p+=ray*.001;
    }
    col=pow(col/(1.+col),float3(.48));
    out[id.x+size.x*id.y]=uchar4(uchar3(255.*saturate(col)),255);
}
