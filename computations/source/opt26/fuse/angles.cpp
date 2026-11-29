#include <cmath>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <cstring>
extern "C" void angles(int m, int n, const short* pat, const double* w, const double* init, int tries, int iters, long long seed, int* ans){
 std::mt19937_64 rng(seed); std::uniform_real_distribution<double> rand(-3.141592653589793,3.141592653589793);
 for(int l=0;l<m;l++){
  std::vector<double>x(n),y(n),B(n*n,0),fx(n),fy(n);
  int k=0;for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){double a=w[pat[l*n*(n-1)/2+k++]];B[i*n+j]=a;B[j*n+i]=-a;}
  double best=-1e30;
  for(int q=0;q<tries;q++){
   for(int i=0;i<n;i++){
    double t=(q==0&&init)?std::atan2(init[(l*n+i)*2+1],init[(l*n+i)*2]):(q==1?3.141592653589793*i/n:rand(rng));
    x[i]=cos(t);y[i]=sin(t);
   }
   for(int j=0;j<n;j++){double a=0,b=0;for(int i=0;i<n;i++){a+=B[j*n+i]*y[i];b-=B[j*n+i]*x[i];}fx[j]=a;fy[j]=b;}
   for(int ir=0;ir<iters;ir++){
    double gain=0;
    for(int ord=0;ord<n;ord++){
     int i=(ir%2?ord:n-1-ord); double h=hypot(fx[i],fy[i]); if(h<1e-15)continue;
     double xx=fx[i]/h,yy=fy[i]/h;gain+=h-fx[i]*x[i]-fy[i]*y[i];
     double dx=xx-x[i],dy=yy-y[i];x[i]=xx;y[i]=yy;
     for(int j=0;j<n;j++){fx[j]+=B[j*n+i]*dy;fy[j]-=B[j*n+i]*dx;}
    }
    if(gain<1e-11)break;
   }
   double val=0;for(int i=0;i<n;i++)val+=x[i]*fx[i]+y[i]*fy[i];
   if(val>best){best=val;for(int i=0;i<n;i++){ans[(l*n+i)*2]=int(x[i]*100000);ans[(l*n+i)*2+1]=int(y[i]*100000);}}
  }
 }
}
