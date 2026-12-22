#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace forge {
using Vec = std::vector<double>;
inline void require(bool condition, const char* error) {
    if (!condition) throw std::invalid_argument(error);
}
#ifdef FORGE_CUDA
void gpu_product(const double*,const double*,double*,int,int,int);
#endif
inline Vec product(const Vec& a,const Vec& b,int m,int k,int n) {
    Vec result(m*n);
#ifdef FORGE_CUDA
    gpu_product(a.data(),b.data(),result.data(),m,k,n);
#else
    for(int i=0;i<m;++i)
        for(int j=0;j<k;++j)
            for(int l=0;l<n;++l)
                result[i*n+l]+=a[i*k+j]*b[j*n+l];
#endif
    return result;
}
inline Vec transpose(const Vec& x,int m,int n){
    Vec y(x.size());
    for(int i=0;i<m;i++)for(int j=0;j<n;j++)y[j*m+i]=x[i*n+j];
    return y;
}
struct Node;
using Tensor=std::shared_ptr<Node>;
struct Node {
    int rows,cols;
    Vec data,grad;
    std::vector<Tensor> parents;
    std::function<void(const Node&)> pullback;
    Node(int m,int n,Vec x):rows(m),cols(n),data(std::move(x)),grad(data.size()){
        require(m>0 && n>0 && size_t(m)*n==data.size(),"bad shape");
    }
    void accumulate(const Vec& dx){
        require(dx.size()==grad.size(),"gradient size mismatch");
        for(size_t i=0;i<dx.size();++i)grad[i]+=dx[i];
    }
};
inline Tensor tensor(int m,int n,Vec x){
    return std::make_shared<Node>(m,n,std::move(x));
}
inline Tensor matmul(Tensor a,Tensor b){
    require(a->cols==b->rows,"matmul dimension mismatch");
    int m=a->rows,k=a->cols,n=b->cols;
    auto y=tensor(m,n,product(a->data,b->data,m,k,n));
    y->parents={a,b};
    y->pullback=[=](const Node& out){
        a->accumulate(product(out.grad,transpose(b->data,k,n),m,n,k));
        b->accumulate(product(transpose(a->data,m,k),out.grad,k,m,n));
    };
    return y;
}
inline Tensor add(Tensor a,Tensor b){
    require(a->cols==b->cols && (b->rows==1||b->rows==a->rows),"invalid broadcast");
    Vec x=a->data;
    for(size_t i=0;i<x.size();i++)x[i]+=b->data[i%b->data.size()];
    auto y=tensor(a->rows,a->cols,std::move(x));
    y->parents={a,b};
    y->pullback=[=](const Node& out){
        a->accumulate(out.grad);
        for(size_t i=0;i<out.grad.size();i++)b->grad[i%b->grad.size()]+=out.grad[i];
    };
    return y;
}
inline Tensor activate(Tensor a,bool relu=false){
    Vec x=a->data;
    for(auto& v:x)v=relu?std::max(0.,v):std::tanh(v);
    auto y=tensor(a->rows,a->cols,std::move(x));
    y->parents={a};
    y->pullback=[=](const Node& out){
        for(size_t i=0;i<out.grad.size();i++){
            double v=out.data[i];
            a->grad[i]+=out.grad[i]*(relu?double(v>0):1-v*v);
        }
    };
    return y;
}
inline Tensor mse(Tensor a,Tensor b){
    require(a->rows==b->rows&&a->cols==b->cols,"target dimension mismatch");
    double loss=0;
    for(size_t i=0;i<a->data.size();i++){
        double d=a->data[i]-b->data[i];
        loss+=d*d;
    }
    auto y=tensor(1,1,{loss/a->data.size()});
    y->parents={a,b};
    y->pullback=[=](const Node& out){
        for(size_t i=0;i<a->data.size();i++){
            double g=2*(a->data[i]-b->data[i])*out.grad[0]/a->data.size();
            a->grad[i]+=g;
            b->grad[i]-=g;
        }
    };
    return y;
}
inline void backward(Tensor root){
    require(root->data.size()==1,"expected scalar loss");
    std::unordered_set<Node*> seen;
    std::vector<Tensor> order;
    std::function<void(Tensor)> visit=[&](Tensor p){
        if(!seen.insert(p.get()).second)return;
        for(auto& a:p->parents)visit(a);
        std::fill(p->grad.begin(),p->grad.end(),0);
        order.push_back(p);
    };
    visit(root);
    root->grad[0]=1;
    for(auto it=order.rbegin();it!=order.rend();++it)
        if((*it)->pullback)(*it)->pullback(**it);
}
struct Dense {
    Tensor w,b;
    Dense(int in,int out,std::mt19937& rng){
        std::uniform_real_distribution<double> dist(-1,1);
        Vec x(in*out);
        for(double& v:x)v=dist(rng)*std::sqrt(6./(in+out));
        w=tensor(in,out,x);
        b=tensor(1,out,Vec(out));
    }
    Tensor operator()(Tensor x)const{return add(matmul(x,w),b);}
};
struct Adam {
    std::vector<Tensor> params;
    std::vector<Vec> first,second;
    int t=0;
    explicit Adam(std::vector<Tensor> p):params(std::move(p)){
        for(const auto& x:params){
            first.emplace_back(x->data.size());
            second.emplace_back(x->data.size());
        }
    }
    void step(double rate){
        ++t;
        double scale1=1-std::pow(.9,t),scale2=1-std::pow(.999,t);
        for(size_t j=0;j<params.size();j++){
            auto& p=*params[j];
            for(size_t i=0;i<p.data.size();i++){
                double g=p.grad[i],&m=first[j][i],&v=second[j][i];
                m=.9*m+.1*g;
                v=.999*v+.001*g*g;
                p.data[i]-=rate*(m/scale1)/(std::sqrt(v/scale2)+1e-8);
            }
        }
    }
};
} // namespace forge
