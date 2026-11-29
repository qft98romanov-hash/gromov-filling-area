#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <chrono>
#include <array>
using namespace std;
const int MAX=120;using U=__uint128_t;
int g[MAX+1],n,m,b,labels[MAX];U dom[MAX][MAX],mask[MAX][MAX];long long counts=0,hits=0;ofstream out;
bool canonical(){for(int r=0;r<2*n;r++)for(int s:{1,-1}){int t=r;for(int j=0;j<n;j++){int v=t<n?labels[t]:m-1-labels[t-n]; if(v<labels[j])return false;if(v>labels[j])break;t+=s;if(t<0)t+=2*n;if(t>=2*n)t-=2*n;}}return true;}
void go(int i){U opt=mask[i][i];while(opt){int v=(uint64_t(opt)?__builtin_ctzll(uint64_t(opt)):64+__builtin_ctzll(uint64_t(opt>>64)));opt&=opt-1;labels[i]=v;if(i+1==n){hits++;if(canonical()){counts++;if(counts>3000000){std::cerr<<"exceeded three million";exit(0);}if(counts%1000==1)for(int k=0;k<n;k++){unsigned char x=labels[k];out.write((char*)&x,1);}}continue;}bool ok=true;for(int j=i+1;j<n;j++)if(!(mask[i+1][j]=mask[i][j]&dom[j-i][v])){ok=false;break;}if(ok)go(i+1);}}
int main(int argc,char**argv){n=atoi(argv[1]);b=atoi(argv[2]);out.open(argv[3],ios::binary);m=argc-5;for(int j=0;j<=m;j++)g[j]=atoi(argv[4+j]);for(int k=1;k<n;k++)for(int u=0;u<m;u++)for(int v=0;v<m;v++)if(g[u]-g[v+1]<8*k&&g[v]-g[u+1]<8*k&&g[u]+g[v]<8*(n-k)&&-g[u+1]-g[v+1]<8*(n-k))dom[k][u]|=(U(1)<<v);
for(int i=0;2*i<m;i++){if(b&&g[i+1]>-4*n+8*b)continue;labels[0]=i;U allowed=((U(1)<<(m-i))-1) & ~((U(1)<<i)-1);
for(int j=1;j<n;j++)mask[1][j]=dom[j][i]&allowed;go(1);std::cerr<<n<<' '<<i<<' '<<counts<<'/'<<hits<<'\n';} }
