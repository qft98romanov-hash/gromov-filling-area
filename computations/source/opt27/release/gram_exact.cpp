// Verify H*2^shift - Z Z* by strict Hermitian diagonal dominance.
// Every product is performed in signed 128-bit arithmetic after input checks.
#include <cstdint>
#include <vector>
using I=std::int64_t;
using W=__int128_t;
static W abswide(W t){return t<0?-t:t;}
extern "C" int check(int n,int shift,const I *edges,const I *diag,const I *x,const I *y){
    if(n<2||n>120||shift<0||shift>100)return 0;
    const W factor=W(1)<<shift;
    for(int t=0;t<n*n;t++)if(abswide(x[t])>= (W(1)<<49)||abswide(y[t])>=(W(1)<<49))return 0;
    for(int i=0;i<n;i++)if(abswide(diag[i])>=(W(1)<<120)/factor)return 0;
    for(int k=0;k<n*(n-1)/2;k++)if(abswide(edges[k])>=(W(1)<<120)/factor)return 0;
    std::vector<W> dd(n),off(n);
    int k=0;
    for(int i=0;i<n;i++){
        W z=0;for(int t=0;t<=i;t++)z+=W(x[i*n+t])*x[i*n+t]+W(y[i*n+t])*y[i*n+t];
        dd[i]=W(diag[i])*factor-z;
        if(dd[i]<=0)return 0;
        for(int j=i+1;j<n;j++){
            W r=0,s=0;for(int t=0;t<=i;t++){
                r+=W(x[i*n+t])*x[j*n+t]+W(y[i*n+t])*y[j*n+t];
                s+=W(y[i*n+t])*x[j*n+t]-W(x[i*n+t])*y[j*n+t];
            }
            W a=abswide(r)+abswide(W(edges[k++])*factor-s);
            // Stop early at the exact cumulative diagonal-dominance threshold.
            off[i]+=a;off[j]+=a;
            if(off[i]>=dd[i])return 0;
        }
    }
    for(int i=0;i<n;i++)if(off[i]>=dd[i])return 0;
    return 1;
}
