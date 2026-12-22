#include <cuda_runtime.h>
#include <stdexcept>
namespace forge {
static void check(cudaError_t e){
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
}
struct Buffer{
    double *p;
    explicit Buffer(size_t n){check(cudaMalloc(&p,n*sizeof(double)));}
    ~Buffer(){cudaFree(p);}
};
__global__ void multiply(const double* a,const double* b,double* c,int m,int k,int n){
    int row=blockIdx.y*blockDim.y+threadIdx.y,col=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=m||col>=n)return;
    double sum=0;
    for(int i=0;i<k;i++)sum+=a[row*k+i]*b[i*n+col];
    c[row*n+col]=sum;
}
void gpu_product(const double* a,const double* b,double* c,int m,int k,int n){
    Buffer x(m*k),y(k*n),z(m*n);
    check(cudaMemcpy(x.p,a,m*k*sizeof(double),cudaMemcpyHostToDevice));
    check(cudaMemcpy(y.p,b,k*n*sizeof(double),cudaMemcpyHostToDevice));
    multiply<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(x.p,y.p,z.p,m,k,n);
    check(cudaGetLastError());
    check(cudaMemcpy(c,z.p,m*n*sizeof(double),cudaMemcpyDeviceToHost));
}
}
