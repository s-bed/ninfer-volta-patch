// Measurement-only interposer for the single-sequence SM70 DFlash2 graph crossing test.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {
struct Proposal {
    const char* kernel = nullptr;
    CUdeviceptr frontier = 0;
    int width = 0;
};

struct Graphs {
    std::mutex mutex;
    std::unordered_map<cudaGraphExec_t, Proposal> proposals;
};

Graphs& graphs() {
    static Graphs data;
    return data;
}

void masked_block_arguments(const CUDA_KERNEL_NODE_PARAMS& params, Proposal& result) {
    // prepare_masked_block_kernel(anchors, lengths, valid, mask_id, ids, positions, block_size).
    if (params.kernelParams) {
        std::memcpy(&result.frontier, params.kernelParams[1], sizeof(result.frontier));
        std::memcpy(&result.width, params.kernelParams[6], sizeof(result.width));
    } else if (params.extra) {
        struct Arguments {
            CUdeviceptr anchors, lengths, valid;
            int mask_id;
            CUdeviceptr ids, positions;
            int block_size;
        };
        for (auto** arg = params.extra; *arg != CU_LAUNCH_PARAM_END; arg += 2) {
            if (*arg == CU_LAUNCH_PARAM_BUFFER_POINTER) {
                const auto* packed = static_cast<const char*>(arg[1]);
                std::memcpy(&result.frontier, packed + offsetof(Arguments, lengths), sizeof(result.frontier));
                std::memcpy(&result.width, packed + offsetof(Arguments, block_size), sizeof(result.width));
                break;
            }
        }
    }
}

Proposal classify(cudaGraph_t graph) {
    auto g = reinterpret_cast<CUgraph>(graph);
    std::size_t size = 0;
    if (cuGraphGetNodes(g, nullptr, &size) != CUDA_SUCCESS) return {};
    std::vector<CUgraphNode> nodes(size);
    if (cuGraphGetNodes(g, nodes.data(), &size) != CUDA_SUCCESS) return {};
    Proposal result;
    for (auto node : nodes) {
        CUgraphNodeType type;
        if (cuGraphNodeGetType(node, &type) != CUDA_SUCCESS || type != CU_GRAPH_NODE_TYPE_KERNEL)
            continue;
        CUDA_KERNEL_NODE_PARAMS params{};
        if (cuGraphKernelNodeGetParams(node, &params) != CUDA_SUCCESS) continue;
        const char* name = nullptr;
        const CUresult named = params.func ? cuFuncGetName(&name, params.func)
                                          : cuKernelGetName(&name, params.kern);
        if (named != CUDA_SUCCESS || !name) continue;
        if (std::strstr(name, "sm70_causal_window_partial")) result.kernel = "full";
        if (std::strstr(name, "sliding_window_attention_split_partial_kernel")) result.kernel = "short";
        // D1: one tensor-core kernel serves both ring states (the ring length is read on device).
        if (std::strstr(name, "sm70_swa_hmma_partial")) result.kernel = "hmma";
        if (std::strstr(name, "prepare_masked_block_kernel")) masked_block_arguments(params, result);
    }
    return result;
}
} // namespace

extern "C" cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph,
                                            unsigned long long flags) {
    static auto next = reinterpret_cast<decltype(&cudaGraphInstantiate)>(
        dlsym(RTLD_NEXT, "cudaGraphInstantiate"));
    const auto status = next(exec, graph, flags);
    if (status == cudaSuccess) {
        const auto proposal = classify(graph);
        auto& registry = graphs();
        std::lock_guard lock(registry.mutex);
        if (proposal.kernel) registry.proposals[*exec] = proposal;
        else registry.proposals.erase(*exec);
    }
    return status;
}

extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
    static auto next = reinterpret_cast<decltype(&cudaGraphLaunch)>(dlsym(RTLD_NEXT, "cudaGraphLaunch"));
    Proposal proposal;
    auto& registry = graphs();
    {
        std::lock_guard lock(registry.mutex);
        const auto it = registry.proposals.find(exec);
        if (it != registry.proposals.end()) proposal = it->second;
    }
    if (proposal.kernel) {
        // Read the actual frontier uploaded on this stream before the proposal. This diagnostic
        // synchronizes to check the boundary and runs separately from throughput measurements.
        int frontier = -1;
        if (proposal.frontier && cuStreamSynchronize(stream) == CUDA_SUCCESS &&
            cuMemcpyDtoH(&frontier, proposal.frontier, sizeof(frontier)) != CUDA_SUCCESS) {
            frontier = -1;
        }
        std::fprintf(stderr, "SWA_PROPOSAL_GRAPH %s %p frontier=%d width=%d\n", proposal.kernel,
                     static_cast<void*>(exec), frontier, proposal.width);
    }
    return next(exec, stream);
}
