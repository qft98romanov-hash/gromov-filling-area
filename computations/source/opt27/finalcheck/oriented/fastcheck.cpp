// Exact lower rounded Hermitian Schur complements, using bounded 128-bit products.
#include <cstdint>
#include <vector>
using Integer=std::int64_t;
using Wide=__int128_t;
static Wide floor_div(Wide x, Integer y) {Wide a=x/y;return a-(x%y<0);}
extern "C" int verify_hermitian(int n,const Integer *weights,const Integer *diag){
    constexpr Wide limit=Wide(1)<<59;
    std::vector<Integer> re(n*n),im(n*n);
    int k=0;for(int i=0;i<n;i++){
        re[i*n+i]=diag[i]-2*n;
        for(int j=i+1;j<n;j++)im[i*n+j]=weights[k++];
    }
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
