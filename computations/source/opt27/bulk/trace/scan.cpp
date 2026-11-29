#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <vector>
using namespace std;
int n,m,N,B;long long T; vector<int> grid,bin;using Vec=vector<long long>;using Mat=vector<Vec>;vector<Mat> w,init;
__int128 action(const vector<int>& d){int sum=0;for(int a:d) sum+=a; vector<int>x(2*N+1);x[0]=-sum/2;for(int t=0;t<N;t++) x[t+1]=x[t]+d[t];for(int t=0;t<=N;t++) x[t+N]=-x[t];vector<int> mid(2*N),idx(2*N),dy(2*N);for(int t=0;t<2*N;t++){mid[t]=x[t]+x[t+1];idx[t]=bin[mid[t]+2*B];dy[t]=x[t+1]-x[t];}__int128 result=0;for(int k=1;k<n;k++){long long a=0;int b=2*N-8*k;for(int i=0;i<2*N;i++){const int u=idx[i],v=idx[b];a+=(init[k][u][v]+(mid[i]-2*grid[u])*w[k][u][v])*dy[b];if(++b==2*N)b=0;}result+=(__int128)(n-k)*a;}return result;}
int main(){ifstream f("tab.dat");f>>n>>m>>T;N=8*n;B=N/2;grid.resize(m+1);for(int&v:grid)f>>v;bin.resize(4*B+1);for(int i=0;i<=4*B;i++)bin[i]=min(m-1,int(upper_bound(grid.begin(),grid.end(),(i-2*B)*.5)-grid.begin())-1);w.assign(n,Mat(m,Vec(m)));init=w;for(int k=0;k<n;k++)for(int i=0;i<m;i++)for(int j=0;j<m;j++){f>>w[k][i][j];if(i)init[k][i][j]=init[k][i-1][j]+2*(grid[i]-grid[i-1])*w[k][i-1][j];}vector<int>d(N,-1);__int128 cur=action(d);double factor=acos(-1)*acos(-1)/(128.*n*n*T);cout<<setprecision(14)<<"original "<<cur*factor<<endl;for(int step=0;step<20;step++){__int128 best=-(static_cast<__int128>(1)<<100),worst=(static_cast<__int128>(1)<<100);int arg=-1;for(int i=0;i<N;i++){d[i]*=-1;__int128 a=action(d);d[i]*=-1;if(a>best){best=a;arg=i;}worst=min(worst,a);}cout<<"flip "<<arg<<" best "<<best*factor<<" worst "<<worst*factor<<endl;if(best<=cur)break;cur=best;d[arg]*=-1;}}
