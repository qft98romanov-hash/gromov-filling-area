// Exact conservative Hermitian Schur test with guarded signed __int128.
// Common denominator q is a multiple of den.  We test 2*q*H directly.
// All entries are restricted to 58 bits: products, sums, and doubled
// rounding numerators therefore fit within signed 128-bit arithmetic.
#include <cstdint>
#include <omp.h>
using I=__int128_t;
constexpr int M=97;
static I rn(I a,I p){I z=2*a+p,d=2*p;return z>=0?z/d:-((-z+d-1)/d);}
static bool good(I a){const I lim=I(1)<<58;return a>-lim&&a<lim;}
static bool check(const int64_t*w,const int64_t*c,const int64_t*d,const int64_t*t,
 const int32_t*cells,int depth,int64_t q,int64_t den){
 if(q<=0||den<=0||q%den)return false;
 I x[M][M]={},y[M][M]={};
 for(int i=0;i<M;i++)x[i][i]=I(2)*d[i];
 int pos=0;
 for(int i=0;i<M-1;i++){
  for(int j=i+1;j<M-1;j++)y[j][i]=-I(q/den)*w[pos++];
  y[M-1][i]=c[i];
 }
 const int ax[8]={1,1,0,-1,-1,-1,0,1},ay[8]={0,1,1,1,0,-1,-1,-1};
 for(int s=0;s<depth;s++){
  int i=cells[3*s],j=cells[3*s+1],a=cells[3*s+2];
  if(i<0||j<=i||j>=M||a<0||a>7||t[s]<0)return false;
  x[j][i]-=I(t[s])*ax[a];y[j][i]+=I(t[s])*ay[a];
 }
 for(int i=0;i<M;i++)for(int j=0;j<=i;j++)if(!good(x[i][j])||!good(y[i][j]))return false;
 for(int k=0;k<M;k++){
  I p=x[k][k];if(p<=0||!good(p))return false;
  int r=M-k-1;
  for(int i=k+1;i<M;i++){
   I a=x[i][k],b=y[i][k];
   for(int j=k+1;j<=i;j++){
    I cc=x[j][k],e=y[j][k];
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
