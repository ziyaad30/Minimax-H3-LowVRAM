#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>

#define CHECK_CUBLAS(expr) do { cublasStatus_t s=(expr); TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS, "cuBLASLt error ", (int)s, " at ", #expr); } while(0)
#define CHECK_CUDA(expr) do { cudaError_t e=(expr); TORCH_CHECK(e==cudaSuccess, "CUDA error: ", cudaGetErrorString(e)); } while(0)

namespace {
struct CacheEntry { cublasLtMatmulAlgo_t algo; };
cublasLtHandle_t handle = nullptr;
std::mutex mutex;
std::unordered_map<std::string, CacheEntry> cache;
constexpr size_t WORKSPACE_BYTES = 32ull * 1024ull * 1024ull;

void ensure_handle() {
    if (!handle) CHECK_CUBLAS(cublasLtCreate(&handle));
}
std::string key_for(int64_t m, int64_t n, int64_t k, int device) {
    return std::to_string(m)+":"+std::to_string(n)+":"+std::to_string(k)+":"+std::to_string(device);
}
}

torch::Tensor matmul(torch::Tensor x, torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type()==at::kFloat && weight.scalar_type()==at::kFloat, "inputs must be FP32");
    TORCH_CHECK(x.dim()==2 && weight.dim()==2, "expected X[M,K] and weight[N,K]");
    TORCH_CHECK(x.size(1)==weight.size(1), "input feature dimensions do not match");
    TORCH_CHECK(x.device()==weight.device(), "inputs must be on the same CUDA device");
    x=x.contiguous(); weight=weight.contiguous();

    const int64_t m=x.size(0), k=x.size(1), n=weight.size(0);
    TORCH_CHECK(m>0 && n>0 && k>0, "matrix dimensions must be positive");
    TORCH_CHECK(m<=INT_MAX && n<=INT_MAX && k<=INT_MAX, "matrix dimensions exceed cuBLASLt limits");

    auto output=torch::empty({m,n}, x.options());
    auto workspace=torch::empty({(int64_t)WORKSPACE_BYTES}, x.options().dtype(at::kByte));

    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
    cublasLtMatmulPreference_t pref=nullptr;

    std::lock_guard<std::mutex> guard(mutex);
    ensure_handle();
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans_a=CUBLAS_OP_N, trans_b=CUBLAS_OP_T;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans_a,sizeof(trans_a)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&trans_b,sizeof(trans_b)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&a,CUDA_R_32F,m,k,k));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&b,CUDA_R_32F,n,k,k));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&c,CUDA_R_32F,m,n,n));
    CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(a,CUBLASLT_MATRIX_LAYOUT_ORDER,
        &(cublasLtOrder_t){CUBLASLT_ORDER_ROW},sizeof(cublasLtOrder_t)));
    cublasLtOrder_t row=CUBLASLT_ORDER_ROW;
    CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(b,CUBLASLT_MATRIX_LAYOUT_ORDER,&row,sizeof(row)));
    CHECK_CUBLAS(cublasLtMatrixLayoutSetAttribute(c,CUBLASLT_MATRIX_LAYOUT_ORDER,&row,sizeof(row)));
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &WORKSPACE_BYTES,sizeof(WORKSPACE_BYTES)));

    const auto key=key_for(m,n,k,x.get_device());
    cublasLtMatmulAlgo_t algo{};
    auto found=cache.find(key);
    if(found!=cache.end()) {
        algo=found->second.algo;
    } else {
        cublasLtMatmulHeuristicResult_t candidates[16];
        int returned=0;
        CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(handle,op,a,b,c,c,pref,16,candidates,&returned));
        TORCH_CHECK(returned>0,"cuBLASLt found no FP32 algorithm for shape ",m,"x",k," * ",k,"x",n);
        algo=candidates[0].algo;
        cache.emplace(key,CacheEntry{algo});
    }

    const float alpha=1.0f,beta=0.0f;
    auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    cublasStatus_t status=cublasLtMatmul(handle,op,&alpha,x.data_ptr<float>(),a,
        weight.data_ptr<float>(),b,&beta,output.data_ptr<float>(),c,
        output.data_ptr<float>(),c,&algo,workspace.data_ptr(),WORKSPACE_BYTES,stream.stream());

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c);
    cublasLtMatmulDescDestroy(op);
    CHECK_CUBLAS(status);
    CHECK_CUDA(cudaGetLastError());
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("matmul",&matmul,"FP32 row-major X @ weight.T via cuBLASLt");
}