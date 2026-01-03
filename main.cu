#include <iostream>
#include <vector>
#include <queue>
#include <chrono>
#include <cuda_runtime.h>
#include <stdio.h>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

// --- KERNEL ---
__global__ void bfs_kernel(const int* row_ptr, const int* col_indices, int* dist, int level, int num_v, bool* changed) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < num_v && dist[u] == level) {
        int start = row_ptr[u];
        int end = row_ptr[u + 1];
        for (int i = start; i < end; i++) {
            int v = col_indices[i];
            if (atomicCAS(&dist[v], -1, level + 1) == -1) {
                *changed = true;
            }
        }
    }
}

// --- CPU REFERENCE ---
std::vector<int> cpu_bfs(int num_v, const std::vector<int>& row_ptr, const std::vector<int>& col_indices, int source) {
    std::vector<int> dist(num_v, -1);
    std::queue<int> q;
    dist[source] = 0;
    q.push(source);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        for (int i = row_ptr[u]; i < row_ptr[u + 1]; i++) {
            int v = col_indices[i];
            if (dist[v] == -1) {
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
    }
    return dist;
}

// --- SNAP PARSER ---
void load_snap_graph(const std::string& filename, int& num_v, std::vector<int>& row_ptr, std::vector<int>& col_indices) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening file: " << filename << std::endl;
        exit(1);
    }

    std::vector<std::vector<int>> adj;
    std::string line;
    int max_id = 0;

    // Pre-allocate decent size to avoid reallocations
    adj.reserve(4000000); 

    std::cout << "Parsing " << filename << " (this may take a moment)..." << std::endl;

    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        int u, v;
        if (ss >> u >> v) {
            max_id = std::max(max_id, std::max(u, v));
            if (adj.size() <= max_id) adj.resize(max_id + 1);
            adj[u].push_back(v);
            if (adj.size() <= v) adj.resize(v + 1);
            adj[v].push_back(u); 
        }
    }
    
    num_v = adj.size();
    row_ptr.assign(num_v + 1, 0);
    for (int i = 0; i < num_v; i++) {
        row_ptr[i+1] = row_ptr[i] + adj[i].size();
        for (int neighbor : adj[i]) col_indices.push_back(neighbor);
    }
}

void run_benchmark(const std::string& name, const std::string& filename) {
    int num_v;
    std::vector<int> h_row_ptr, h_col_indices;
    
    std::cout << "\n------------------------------------------------\n";
    std::cout << "Benchmarking Dataset: " << name << std::endl;
    load_snap_graph(filename, num_v, h_row_ptr, h_col_indices);
    std::cout << "Nodes: " << num_v << " | Edges: " << h_col_indices.size() << std::endl;

    int source = 0; 

    // CPU RUN
    std::cout << "Running CPU BFS..." << std::endl;
    auto start_cpu = std::chrono::high_resolution_clock::now();
    std::vector<int> h_cpu_dist = cpu_bfs(num_v, h_row_ptr, h_col_indices, source);
    auto end_cpu = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(end_cpu - start_cpu).count();

    // GPU SETUP
    std::cout << "Running GPU BFS..." << std::endl;
    int *d_row_ptr, *d_col_indices, *d_dist;
    bool *d_changed, h_changed;
    
    gpuErrchk(cudaMalloc(&d_row_ptr, h_row_ptr.size() * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_col_indices, h_col_indices.size() * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_dist, num_v * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_changed, sizeof(bool)));

    std::vector<int> h_init_dist(num_v, -1);
    h_init_dist[source] = 0;

    gpuErrchk(cudaMemcpy(d_row_ptr, h_row_ptr.data(), h_row_ptr.size() * sizeof(int), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_col_indices, h_col_indices.data(), h_col_indices.size() * sizeof(int), cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_dist, h_init_dist.data(), num_v * sizeof(int), cudaMemcpyHostToDevice));

    // GPU RUN
    auto start_gpu = std::chrono::high_resolution_clock::now();
    int level = 0;
    int threads = 256;
    int blocks = (num_v + threads - 1) / threads;

    do {
        h_changed = false;
        gpuErrchk(cudaMemcpy(d_changed, &h_changed, sizeof(bool), cudaMemcpyHostToDevice));
        bfs_kernel<<<blocks, threads>>>(d_row_ptr, d_col_indices, d_dist, level, num_v, d_changed);
        gpuErrchk(cudaDeviceSynchronize());
        gpuErrchk(cudaMemcpy(&h_changed, d_changed, sizeof(bool), cudaMemcpyDeviceToHost));
        level++;
    } while (h_changed);
    auto end_gpu = std::chrono::high_resolution_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(end_gpu - start_gpu).count();

    // VERIFICATION
    std::vector<int> h_gpu_dist(num_v);
    gpuErrchk(cudaMemcpy(h_gpu_dist.data(), d_dist, num_v * sizeof(int), cudaMemcpyDeviceToHost));
    
    int errors = 0;
    for(int i = 0; i < num_v; i++) if(h_cpu_dist[i] != h_gpu_dist[i]) errors++;

    std::cout << "Verification: " << (errors == 0 ? "PASSED" : "FAILED") << "\n";
    std::cout << "CPU Time:     " << cpu_ms << " ms\n";
    std::cout << "GPU Time:     " << gpu_ms << " ms\n";
    std::cout << "Speedup:      " << cpu_ms / gpu_ms << "x\n";

    gpuErrchk(cudaFree(d_row_ptr)); gpuErrchk(cudaFree(d_col_indices));
    gpuErrchk(cudaFree(d_dist)); gpuErrchk(cudaFree(d_changed));
}

int main() {
    // We now test the heavy hitters
    std::vector<std::pair<std::string, std::string>> datasets = {
        {"RoadNet CA", "roadNet-CA.txt"},  // Keep for comparison
        {"LiveJournal", "LiveJournal.txt"}, // 69 Million Edges
        {"Orkut", "Orkut.txt"}              // 117 Million Edges
    };

    for (auto& ds : datasets) {
        run_benchmark(ds.first, ds.second);
    }
    return 0;
}
