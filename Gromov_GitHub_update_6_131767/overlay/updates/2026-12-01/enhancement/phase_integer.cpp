// Exact arbitrary-precision conservative Hermitian Schur test for a phase leaf.
// GMP integers cannot overflow; an additional 100-bit entry guard rejects
// unexpectedly large intermediates conservatively.
#include <gmpxx.h>
#include <cstdint>
#include <algorithm>
#include <omp.h>
using I=mpz_class;
constexpr int M=97;
static I rn(const I&a,const I&p){
  I z=2*a+p,den=2*p;
  if(z>=0)return z/den;
  return -((-z+den-1)/den);
}
static bool good(const I&a){static const I lim=I(1)<<100;return a>-lim&&a<lim;}
static bool check(const int64_t*w,const int64_t*c,const int64_t*d,const int64_t*t,
                  const int32_t*cells,int depth,int64_t q,int64_t den){
  I x[M][M]={},y[M][M]={};
  for(int i=0;i<M;i++)x[i][i]=I(2)*den*d[i];
  int pos=0;
  for(int i=0;i<M-1;i++){
    for(int j=i+1;j<M-1;j++)y[j][i]=-I(q)*w[pos++];
    y[M-1][i]=I(den)*c[i];
  }
  const int ax[8]={1,1,0,-1,-1,-1,0,1};
  const int ay[8]={0,1,1,1,0,-1,-1,-1};
  for(int s=0;s<depth;s++){
    int i=cells[3*s],j=cells[3*s+1],a=cells[3*s+2];
    if(i<0||j<=i||j>=M||a<0||a>7||t[s]<0)return false;
    x[j][i]-=I(den)*t[s]*ax[a];y[j][i]+=I(den)*t[s]*ay[a];
  }
  for(int i=0;i<M;i++)for(int j=0;j<=i;j++)if(!good(x[i][j])||!good(y[i][j]))return false;
  for(int k=0;k<M;k++){
    I p=x[k][k];if(p<=0||!good(p))return false;
    const int r=M-k-1;
    for(int i=k+1;i<M;i++){
      const I a=x[i][k],b=y[i][k];
      for(int j=k+1;j<=i;j++){
        const I cc=x[j][k],e=y[j][k];
        x[i][j]-=rn(a*cc+b*e,p);y[i][j]-=rn(b*cc-a*e,p);
        if(!good(x[i][j])||!good(y[i][j]))return false;
      }
      x[i][i]-=r;if(!good(x[i][i]))return false;
    }
  }
  return true;
}
extern "C" void verify_phase_batch(const int64_t*w,const int64_t*c,const int64_t*d,
 const int64_t*t,const int32_t*cells,const int32_t*depths,int count,int stride,
 int64_t q,int64_t den,int workers,uint8_t*out){
  #pragma omp parallel for num_threads(workers) schedule(dynamic,4)
  for(int h=0;h<count;h++)out[h]=check(w,c,d+M*h,t+stride*h,cells+3*stride*h,depths[h],q,den);
}
