#include "forge.hpp"
#include <iostream>
#include <iomanip>
using namespace forge;

#include "loss.hpp"

void check(){
    auto z=tensor(2,3,{1000,999,998,-4,2,3});
    auto loss=[&](){return cross_entropy(z,{2,1});};
    backward(loss());
    for(int i=0;i<6;i++){
        double x=z->data[i];
        z->data[i]=x+1e-5; double hi=loss()->data[0];
        z->data[i]=x-1e-5; double lo=loss()->data[0];
        z->data[i]=x;
        require(std::abs((hi-lo)/2e-5-z->grad[i])<1e-6,"gradient mismatch");
    }
}

int main(){
    check();
    int n,m,d,k;
    if(!(std::cin>>n>>m>>d>>k)||n<1||m<1||k<2||d<1||k>256||d>4096||
       n>50000||m>50000||1LL*(n+m)*d>20000000) return 2;
    Vec train(n*d),test(m*d);
    std::vector<int> labels(n);
    for(int& y:labels) if(!(std::cin>>y)||y<0||y>=k)return 3;
    for(auto p:{&train,&test})for(double& v:*p)
        if(!(std::cin>>v)||!std::isfinite(v))return 4;
    auto x=tensor(n,d,train);
    std::mt19937 rng(17);
    Dense hidden(d,24,rng), output(24,k,rng);
    Adam opt({hidden.w,hidden.b,output.w,output.b});
    auto run=[&](Tensor batch){return output(activate(hidden(batch)));};
    for(int epoch=0;epoch<100;epoch++){
        auto loss=cross_entropy(run(x),labels);
        require(std::isfinite(loss->data[0]),"nonfinite loss");
        backward(loss);
        opt.step(.01);
    }
    auto pred=run(tensor(m,d,test));
    for(int i=0;i<m;i++){
        auto row=pred->data.begin()+i*k;
        std::cout<<std::max_element(row,row+k)-row<<' ';
    }
}
