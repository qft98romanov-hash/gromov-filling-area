#include <cstdint>
extern "C" void scanscores(int n,int m,const uint16_t* id,const int32_t* p,const double* w,double* out){
 const int pairs=n*(n-1)/2;
 for(int c=0;c<m;c++,p+=2*n,id+=pairs){
   double v=0;int k=0;
   for(int i=0;i<n;i++) for(int j=i+1;j<n;j++,k++){
     v+=w[id[k]]*double(int64_t(p[2*i])*p[2*j+1]-int64_t(p[2*i+1])*p[2*j]);
   }
   out[c]=v*1.e-10;
 }
}
