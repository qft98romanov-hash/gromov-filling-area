// Exact lower rounded Hermitian Schur complements, using bounded 128-bit products.
#include <cstdint>
#include <vector>
using Integer=std::int64_t;
using Wide=__int128_t;
static Wide floor_div(Wide x, Integer y) {Wide a=x/y;return a-(x%y<0);}
extern "C" int verify_general(int n,const Integer *real,const Integer *imag){
    constexpr Wide limit=Wide(1)<<59;
    std::vector<Integer> re(n*n),im(n*n);
    if(n<2||n>112)return 0;
    for(int i=0;i<n*n;i++){
        if(real[i]>=limit||real[i]<=-limit||imag[i]>=limit||imag[i]<=-limit)return 0;
        re[i]=real[i];im[i]=imag[i];
    }
    for(int i=0;i<n;i++)re[i*n+i]-=2*n;
    for(int i=0;i<n;i++){
        const Integer p=re[i*n+i];
        if(p<=0)return 0;
        for(int j=i+1;j<n;j++){
            Integer a=re[i*n+j],b=im[i*n+j];
            if(a||b)for(int k=j;k<n;k++){
                Integer c=re[i*n+k],d=im[i*n+k];
                const Wide x=Wide(re[j*n+k])-floor_div(Wide(a)*c+Wide(b)*d,p);
                const Wide y=Wide(im[j*n+k])-floor_div(Wide(a)*d-Wide(b)*c,p);
                if(x>=limit||x<=-limit||y>=limit||y<=-limit)return 0;
                re[j*n+k]=Integer(x);im[j*n+k]=Integer(y);
            }
            re[j*n+j]-=2*n;
        }
    }
    return 1;
}
