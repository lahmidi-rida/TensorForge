#include "loss.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
using namespace forge;

struct Batch {
    Vec x;
    std::vector<int> y;
    void append(const Batch &source,int i){
        auto first=source.x.begin()+64*i;
        x.insert(x.end(),first,first+64);
        y.push_back(source.y[i]);
    }
};

Batch read_batch(){
    int n;
    require(bool(std::cin>>n)&&n>0&&n<=60000,"bad count");
    Batch b;
    for(int i=0;i<n;i++){
        int y;
        require(bool(std::cin>>y)&&y>=0&&y<10,"bad label");
        b.y.push_back(y);
        for(int j=0;j<64;j++){
            double v;
            require(bool(std::cin>>v)&&v>=0&&v<=1,"bad image");
            b.x.push_back(v);
        }
    }
    return b;
}

// Each row is one receptive field. Dense shares the same 16 kernels across positions.
Tensor patches(const Batch &b){
    Vec x;
    x.reserve(b.y.size()*324);
    for(size_t offset=0;offset<b.x.size();offset+=64)
        for(int y=0;y<6;y++)for(int x0=0;x0<6;x0++)
            for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++)
                x.push_back(b.x[offset+(y+ky)*8+x0+kx]);
    return tensor(int(b.y.size())*36,9,std::move(x));
}

Tensor maxpool(Tensor a){
    require(a->rows%36==0,"expected 6 x 6 spatial maps");
    int channels=a->cols;
    Vec values;
    std::vector<size_t> indices;
    for(int b=0;b<a->rows;b+=36)
        for(int y=0;y<6;y+=2)for(int x=0;x<6;x+=2)
            for(int c=0;c<channels;c++){
                size_t i=(b+y*6+x)*channels+c, best=i;
                for(int d:{1,6,7})if(a->data[i+d*channels]>a->data[best])best=i+d*channels;
                values.push_back(a->data[best]);
                indices.push_back(best);
            }
    auto out=tensor(a->rows/36,9*channels,std::move(values));
    out->parents={a};
    out->pullback=[a,indices](const Node &node){
        for(size_t j=0;j<indices.size();j++)a->grad[indices[j]]+=node.grad[j];
    };
    return out;
}

struct CNN {
    Dense conv,hidden,head;
    std::vector<Tensor> params;
    CNN(std::mt19937 &rng):conv(9,16,rng),hidden(144,48,rng),head(48,10,rng),
        params{conv.w,conv.b,hidden.w,hidden.b,head.w,head.b}{}
    Tensor run(const Batch &b){
        auto pool=maxpool(activate(conv(patches(b)),true));
        return head(activate(hidden(pool),true));
    }
    void save(const char* file){
        std::ofstream out(file);
        out<<std::setprecision(17);
        for(auto &p:params){
            for(double x:p->data)out<<x<<" ";
            out<<"\n";
        }
        require(bool(out.flush()),"save failed");
    }
    void load(const char* file){
        std::ifstream in(file);
        for(auto &p:params)for(double &x:p->data)
            require(bool(in>>x)&&std::isfinite(x),"invalid checkpoint");
        std::string extra;
        require(!(in>>extra),"extra weights");
    }
};

void checks(){
    Vec v(36);
    std::iota(v.begin(),v.end(),0.);
    auto a=tensor(36,1,v);
    auto pool=maxpool(a);
    require(pool->data==Vec{7,9,11,19,21,23,31,33,35},"pool mismatch");
    backward(mse(pool,tensor(1,9,Vec(9))));
    for(int i=0;i<36;i++){
        double expected=(i/6%2&&i%2)?2.*i/9:0.;
        require(std::abs(a->grad[i]-expected)<1e-10,"pool gradient");
    }
    std::mt19937 rng(71);
    CNN m(rng);
    Batch b;
    b.y={1,3};
    for(int i=0;i<128;i++)b.x.push_back(std::generate_canonical<double,32>(rng));
    auto loss=[&](){return cross_entropy(m.run(b),b.y);};
    backward(loss());
    for(auto p:m.params){
        size_t i=std::max_element(p->grad.begin(),p->grad.end(),
            [](double a,double b){return std::abs(a)<std::abs(b);})-p->grad.begin();
        double old=p->data[i];
        p->data[i]=old+1e-6;double high=loss()->data[0];
        p->data[i]=old-1e-6;double low=loss()->data[0];
        p->data[i]=old;
        require(std::abs((high-low)/2e-6-p->grad[i])<1e-5,"gradient check");
    }
}

double score(CNN &m,const Batch &b,bool emit=false){
    double total=0;
    for(size_t i=0;i<b.y.size();i+=128){
        Batch chunk;
        for(size_t j=i;j<std::min(i+128,b.y.size());j++)chunk.append(b,j);
        auto z=m.run(chunk);
        total+=cross_entropy(z,chunk.y)->data[0]*chunk.y.size();
        if(emit)for(double x:z->data)std::cout<<x<<' ';
    }
    return total/b.y.size();
}

int main(int argc,char** argv){
    checks();
    if(argc==1)return 0;
    std::mt19937 rng(42);
    CNN m(rng);
    std::cout<<std::setprecision(17);
    if(argc==3&&std::string(argv[1])=="predict"){
        m.load(argv[2]); score(m,read_batch(),true); return 0;
    }
    require(argc==4&&std::string(argv[1])=="train","train weights epochs or predict weights");
    auto train=read_batch(),valid=read_batch();
    std::vector<int> order(train.y.size());
    std::iota(order.begin(),order.end(),0);
    Adam opt(m.params);
    double best=1e99;
    for(int e=1;e<=std::stoi(argv[3]);e++){
        std::shuffle(order.begin(),order.end(),rng);
        double cost=0;
        for(size_t i=0;i<order.size();i+=64){
            Batch b;
            for(size_t j=i;j<std::min(i+64,order.size());j++)b.append(train,order[j]);
            auto loss=cross_entropy(m.run(b),b.y);
            cost+=loss->data[0]*b.y.size();
            backward(loss);
            opt.step(.003);
        }
        double val=score(m,valid);
        if(val<best){m.save(argv[2]);best=val;}
        std::cout<<e<<' '<<cost/train.y.size()<<' '<<val<<std::endl;
    }
}
