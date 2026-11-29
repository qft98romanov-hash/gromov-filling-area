#include <algorithm>
extern "C" void normal(int n,int m,const int *ptr,const int *col,const double *v,const double *weight,double *b){
  std::fill(b,b+n*n,0.);
  for(int t=0;t<m;t++){
    const double y=weight[t];const int beg=ptr[t],end=ptr[t+1];
    for(int k=beg;k<end;k++){
      double* wrow=b+col[k]*n;double z=y*v[k];
      for(int j=beg;j<=k;j++) wrow[col[j]]+=z*v[j];
    }
  }
  for(int i=0;i<n;i++)for(int j=0;j<i;j++)b[j*n+i]=b[i*n+j];
}
