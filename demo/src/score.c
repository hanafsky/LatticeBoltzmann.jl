// Original stereo score. One 4/4 bar lasts two seconds at 120 BPM.
#include <stdio.h>
#include <math.h>
#include <stdint.h>
#define SR 48000
#define N (60*SR)
#define PI 3.141592653589793
static float track[N][2];
static uint32_t seed=831;
double noise(void){seed=1664525*seed+1013904223;return seed/2147483648.-1;}
double pitch(int note){return 440*exp2((note-69)/12.);}
enum {PAD,BELL,BASS,KICK,HAT,AIR};
void play(int mode,double start,int note,double len,double gain,double pan){
    double f=pitch(note), low=0,prev=0;
    int first=lround(start*SR);
    for(int j=0;j<len*SR && j+first<N;j++){
        double t=j/(double)SR,x=t/len,p=2*PI*f*t,s=0;
        switch(mode){
            case PAD:
                s=(sin(p)+.65*sin(p*1.003)+.23*sin(2*p+.5*sin(3*t)))*pow(sin(PI*x),1.3);
                break;
            case BELL:
                s=(sin(p+1.9*exp(-7*t)*sin(2*p))+.21*sin(3.002*p)*exp(-6*t))*(1-exp(-200*t))*exp(-6*x);
                break;
            case BASS:
                s=(sin(p)+.29*sin(2*p)+.11*sin(3*p))*(1-exp(-34*t))*exp(-2*x);
                break;
            case KICK:
                s=sin(2*PI*(49*t+1.8*(1-exp(-55*t))))*exp(-10*t);
                break;
            case HAT:{
                double n=noise();s=(n-prev)*exp(-55*t);prev=n;break;}
            case AIR:
                low+=(noise()-low)*(.025+.27*x*x);
                s=low*pow(sin(PI*x),3);break;
        }
        s*=gain*fmin(1,(len-t)*40);
#ifdef STEM
        // Keep the noise generator in sync even when another instrument is soloed.
        if(mode!=STEM) continue;
#endif
        track[first+j][0]+=s*sqrt(1-pan);
        track[first+j][1]+=s*sqrt(1+pan);
    }
}
int main(void){
    const int chords[][5]={{38,57,60,64,69},{34,53,57,62,65},{41,57,60,65,67},{36,55,60,62,64}};
    const int seq[]={0,1,3,0,1,2,3,1,3,0,1,2,3,0,3,1,2,3,0,1,3,0,1,2,3,0,1,3,0,0};
    int pattern[]={1,3,2,4,3,2,4,2};
    for(int b=0;b<30;b++){
        const int *c=chords[seq[b]];
        double t=2*b;
        int soft=b<3 || (b>=15 && b<21) || b>=28;
        for(int i=1;i<5;i++) play(PAD,t,c[i],3.7,.049,(i-2.5)*.46);
        play(BASS,t,c[0],soft?1.95:1.42,.17,0);
        if(b>=28) continue;
        for(int i=0;i<8;i++){
            if(soft && i%3) continue;
            if(b<9 && i%2) continue;
            play(BELL,t+.25*i,c[pattern[i]]+(i==3||i==6?12:0),soft?2.3:1.1,
                i%4==0?.093:.045,.54*sin(i*2.3+b));
        }
        if(!soft){
            play(KICK,t,0,.48,.30,0);
            play(KICK,t+1,0,.48,.22,0);
            play(BASS,t+1.5,c[0]+12,.46,.12,0);
            for(int i=0;i<4;i++) play(HAT,t+.25+.5*i,0,.16,.035,i%2?.35:-.35);
            if(b>=9)play(KICK,t+1.75,0,.23,.12,0);
        }
    }
    int cuts[]={6,18,30,42,56};
    for(int i=0;i<5;i++){
        int t=cuts[i];
        play(AIR,t-1.45,0,2.25,.19,.22);
        play(BELL,t,74,3.9,.12,-.15);
        play(BELL,t+.25,81,3.5,.05,.35);
    }
    play(BELL,3.75,76,2.5,.11,0);
    play(BELL,56.5,86,3.5,.077,0);
#ifndef STEM
    for(int i=0;i<N;i++){
        for(int k=0;k<2;k++){
            int delay=k?18000:27000;
            if(i>delay)track[i][k]+=.24*track[i-delay][1-k];
            track[i][k]=.88*tanh(1.55*track[i][k])*fmin(1,(N-i)/(2.5*SR));
        }
    }
#endif
    return fwrite(track,sizeof(track),1,stdout)!=1;
}
