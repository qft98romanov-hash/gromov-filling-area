// Exhaustive exact verification of a nonnegative two-coordinate calibration.
// Input is the table prepared from exact rational polygon areas by verify.py.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

using Integer = std::int64_t;
using Mask = unsigned __int128;

class Verifier {
public:
    Verifier(int anchors, int cells, int firstChoices, Integer denominator, int mode)
        : n(anchors), cellCount(cells), firstCount(firstChoices), denom(denominator), useCut(mode==1),useTriangles(mode==2),useCliques(mode==3),
          weight(n * cells * cells), compatible(n * cells),
          domains((n + 1) * n), prefix(n) {
        if (n < 2 || cellCount < 2 || cellCount > 127 || firstCount < 1
            || firstCount > (cellCount + 1)/2 || denom<1 || denom>10000000000LL
            || n > 240 || (useCut && n>14)) throw std::runtime_error("Input exceeds checked limits");
        for (int k = 1; k < n; ++k) {
            for (int a = 0; a < cellCount; ++a) {
                for (int b = 0; b < cellCount; ++b) {
                    Integer value;
                    if (!(std::cin >> value) || value < -1 || value > denom)
                        throw std::runtime_error("Invalid input weight");
                    weight[index(k,a,b)] = value;
                    if (value>=0) compatible[k * cellCount + a] |= Mask{1} << b;
                }
            }
        }
        int count=0;
        if (!(std::cin>>count) || count<0) throw std::runtime_error("Invalid list of packings");
        for(int t=0;t<count;++t){
            std::vector<int> labels(n);
            for(int& a:labels) if(!(std::cin>>a)) throw std::runtime_error("Missing label");
            Integer packed;
            if(!(std::cin>>packed)||packed<0) throw std::runtime_error("Missing packing");
            extraPacking[labels]=packed;
        }
    }
    void run() {
        for (int a = 0; a < firstCount; ++a) {
            prefix[0]=a;
            // The orbit of a box under signed cyclic shifts has a representative
            // whose first label is minimal among the labels and their reflections.
            Mask above = ~Mask{0} << a;
            Mask below = (Mask{1} << (cellCount-a)) - 1;
            for(int j=1; j<n; ++j)
                domains[n+j] = above & below & compatible[j*cellCount+a];
            visit(1,0);
        }
        if (!boxes) throw std::runtime_error("No valid boxes checked");
        std::cout << "rooted boxes checked=" << boxes
                  << ", largest numerator=" << maximum
                  << ", denominator=" << denom << "\n";
    }
private:
    int n,cellCount,firstCount;
    Integer denom;
    bool useCut, useTriangles, useCliques;
    std::vector<Integer> weight;
    std::vector<Mask> compatible,domains;
    std::vector<int> prefix;
    std::map<std::vector<int>,Integer> extraPacking;
    Integer boxes=0,maximum=0;
    int index(int k,int a,int b) const {return (k*cellCount+a)*cellCount+b;}
    bool canonical() const {
        auto label=[&](int i) {
            i=(i+4*n)%(2*n);
            return i<n ? prefix[i] : cellCount-1-prefix[i-n];
        };
        for(int start=0;start<2*n;++start) {
            if(label(start)!=prefix[0]) continue;
            for(int step: {-1,1}) for(int i=1;i<n;++i) {
                int c=label(start+step*i);
                if(c<prefix[i]) return false;
                if(c>prefix[i]) break;
            }
        }
        return true;
    }
    Integer packedWeight() const {
        auto pair=[&](int i,int j){return i*(2*n-i-1)/2+j-i-1;};
        std::vector<Integer> remaining(n*(n-1)/2);
        for(int i=0;i<n;++i) for(int j=i+1;j<n;++j)
            remaining[pair(i,j)]=weight[index(j-i,prefix[i],prefix[j])];
        Integer packed=0;
        while(true) {
            Integer best=0;
            int u=0,v=0,w=0;
            for(int i=0;i<n;++i) for(int j=i+1;j<n;++j) for(int k=j+1;k<n;++k) {
                int x=pair(i,j),y=pair(j,k),z=pair(i,k);
                Integer candidate=std::min({remaining[x],remaining[y],remaining[z]});
                if(candidate>best) {best=candidate;u=x;v=y;w=z;}
            }
            if(best==0) return packed;
            remaining[u]-=best;remaining[v]-=best;remaining[w]-=best;
            packed+=best;
        }
    }
    Integer cliqueSavings30() const {
        auto pair=[&](int i,int j){return i*(2*n-i-1)/2+j-i-1;};
        std::vector<Integer> rem(n*(n-1)/2);
        for(int i=0;i<n;++i) for(int j=i+1;j<n;++j)
            rem[pair(i,j)]=weight[index(j-i,prefix[i],prefix[j])];
        Integer savings=0;
        while(true) {
            Integer bestScore=0, bestAmount=0;
            int best[6]={}, length=0;
            auto improve=[&](const int* edges,int size,int discount) {
                Integer available=rem[edges[0]];
                for(int r=1;r<size;++r) available=std::min(available,rem[edges[r]]);
                if(available*discount>bestScore){
                    bestScore=available*discount;bestAmount=available;length=size;
                    std::copy(edges,edges+size,best);
                }
            };
            for(int i=0;i<n;++i) for(int j=i+1;j<n;++j) for(int k=j+1;k<n;++k) {
                int edges[]={pair(i,j),pair(j,k),pair(i,k),0,0,0};
                improve(edges,3,12);
                if(!std::min({rem[edges[0]],rem[edges[1]],rem[edges[2]]}))continue;
                for(int l=k+1;l<n;++l){
                    edges[3]=pair(i,l);edges[4]=pair(j,l);edges[5]=pair(k,l);
                    improve(edges,6,35);
                }
            }
            if(!bestScore)return savings;
            for(int r=0;r<length;++r)rem[best[r]]-=bestAmount;
            savings+=bestScore;
        }
    }
    void visit(int depth, Integer sum) {
        for(Mask choices=domains[depth*n+depth];choices;choices&=choices-1) {
            std::uint64_t lo=static_cast<std::uint64_t>(choices);
            int a=lo ? __builtin_ctzll(lo) : 64+__builtin_ctzll(static_cast<std::uint64_t>(choices>>64));
            Integer updated=sum;
            for(int i=0;i<depth;++i) updated+=weight[index(depth-i,prefix[i],a)];
            // n <= 240 and each numerator is at most 10^10, hence no overflow.
            if(depth+1==n) {
                prefix[depth]=a;
                // Simultaneous relabelling preserves geometric feasibility. The greedy
                // triangle packing uses canonical order to make its tie rules unique.
                if((useTriangles || useCliques) && !canonical()) continue;
                ++boxes;
                maximum=std::max(maximum,updated);
                if(updated>denom) {
                    if(useCliques){
                        if(30*updated-cliqueSavings30()>30*denom)
                            throw std::runtime_error("Clique bound violated");
                        continue;
                    }
                    if(useTriangles) {
                        Integer packed=packedWeight();
                        auto it=extraPacking.find(prefix);
                        if(it!=extraPacking.end())packed=std::max(packed,it->second);
                        if(5*updated-2*packed>5*denom)
                            throw std::runtime_error("Triangle bound violated");
                        continue;
                    }
                    if(!useCut) throw std::runtime_error("Bound violated");
                    prefix[depth]=a;
                    // The maximum cut can be computed over cuts with last vertex on side 0.
                    Integer largest=0;
                    for (int sides=1; sides<(1<<(n-1)); ++sides) {
                        Integer crossing=0;
                        for(int i=0;i<n;++i) for(int j=i+1;j<n;++j)
                            if(((sides>>i)^(sides>>j))&1)
                                crossing+=weight[index(j-i,prefix[i],prefix[j])];
                        largest=std::max(largest,crossing);
                    }
                    __int128 total=updated, cut=largest;
                    if(6*total*total-7*(total-cut)*(total-cut)>6*total*denom)
                        throw std::runtime_error("Cut bound violated");
                }
                continue;
            }
            bool feasible=true;
            for(int j=depth+1;j<n;++j) {
                Mask available=domains[depth*n+j] & compatible[(j-depth)*cellCount+a];
                if (!available) {feasible=false;break;}
                domains[(depth+1)*n+j]=available;
            }
            if(feasible) {prefix[depth]=a;visit(depth+1,updated);}
        }
    }
};

int main() {
    int n, cells, first, mode;
    Integer denominator;
    if (!(std::cin >> n >> cells >> first >> denominator >> mode)) return 1;
    Verifier(n,cells,first,denominator,mode).run();
}
