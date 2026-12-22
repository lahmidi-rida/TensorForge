#pragma once
#include "forge.hpp"
namespace forge {
// Mean cross entropy on raw logits. Subtract row maxima before exponentiation.
inline Tensor cross_entropy(Tensor logits, const std::vector<int>& labels){
    const int n=logits->rows, k=logits->cols;
    require(int(labels.size())==n,"batch mismatch");
    Vec dx=logits->data;
    double total=0;
    for(int i=0;i<n;i++){
        require(labels[i]>=0 && labels[i]<k,"bad label");
        auto row=dx.begin()+i*k;
        double peak=*std::max_element(row,row+k), sum=0;
        total+=peak-row[labels[i]];
        for(int j=0;j<k;j++) sum+=(row[j]=std::exp(row[j]-peak));
        total+=std::log(sum);
        for(int j=0;j<k;j++) row[j]=(row[j]/sum-(j==labels[i]))/n;
    }
    auto loss=tensor(1,1,{total/n});
    loss->parents={logits};
    loss->pullback=[logits,dx](const Node& out){
        for(size_t j=0;j<dx.size();j++) logits->grad[j]+=out.grad[0]*dx[j];
    };
    return loss;
}

}
