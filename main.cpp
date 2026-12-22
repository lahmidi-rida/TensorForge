#include "forge.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
using namespace forge;

void checks(){
    auto a=tensor(2,2,{.2,.5,-.6,.2}),w=tensor(2,3,{.1,.2,.3,.5,.4,.8});
    auto b=tensor(1,3,{.3,.1,.2}),goal=tensor(2,3,Vec(6,.1));
    auto loss=[&](){auto h=activate(add(matmul(a,w),b));return mse(add(h,h),goal);};
    auto l=loss();
    backward(l);backward(l);
    double worst=0;
    for(auto p:{a,w,b,goal})for(size_t i=0;i<p->data.size();i++){
        double& x=p->data[i];double old=x;
        x=old+1e-6;double high=loss()->data[0];
        x=old-1e-6;double low=loss()->data[0];x=old;
        worst=std::max(worst,std::abs((high-low)/2e-6-p->grad[i]));
    }
    require(worst<1e-6,"gradient mismatch");
    require(activate(a,true)->data[2]==0,"ReLU failed");
    bool rejected=false;
    try{matmul(w,a);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"invalid shape accepted");
    std::cout<<"19 gradient checks, max absolute error "<<worst<<"\n";
}
int main(){
    checks();
    std::mt19937 rng(47);
    std::uniform_real_distribution<double> sample(-1,1);
    auto generate=[&](int n){
        Vec x,y;
        for(int i=0;i<n;i++){
            double a=sample(rng),b=sample(rng);
            x.push_back(a);x.push_back(b);y.push_back(a*a+b*b<.52?1:-1);
        }
        return std::make_pair(tensor(n,2,x),tensor(n,1,y));
    };
    auto train=generate(512),test=generate(256);
    Dense h(2,16,rng),out(16,1,rng);
    Adam opt({h.w,h.b,out.w,out.b});
    auto predict=[&](Tensor x){return activate(out(activate(h(x))));};
    std::ofstream log("curve.csv"),grid("surface.csv");
    log<<"epoch,train_mse,test_mse,test_correct\n";
    for(int epoch=0;epoch<=400;epoch++){
        auto loss=mse(predict(train.first),train.second);
        if(epoch%10==0){
            auto pred=predict(test.first);
            int correct=0;
            for(int i=0;i<256;i++)correct+=pred->data[i]*test.second->data[i]>0;
            log<<epoch<<","<<loss->data[0]<<","<<mse(pred,test.second)->data[0]<<","<<correct<<"\n";
            if(epoch==400){
                std::cout<<"Held out: "<<correct<<"/256\n";
                require(correct>230,"training regression");break;
            }
        }
        backward(loss);opt.step(.025);
    }
    Vec x;
    for(int j=0;j<64;j++)for(int i=0;i<64;i++){
        x.push_back(i/31.5-1);x.push_back(j/31.5-1);
    }
    // Keep the output node alive while iterating its vector in C++17.
    auto surface=predict(tensor(4096,2,x));
    for(double v:surface->data)grid<<v<<"\n";
    return log&&grid?0:1;
}
