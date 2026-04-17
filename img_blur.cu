#include <iostream>
#include <cmath>

#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory.h>
#include <cuda/cmath>
#include <time.h>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"

#include "gputimer.h"
#include "getfilter.h"
#include "helper.h"
#define BLOCK_SIZE 16
#define KERNEL_SIZE 67
#define RADIUS ((KERNEL_SIZE - 1) / 2)

__constant__ int d_width, d_height, d_channels, d_padding, d_radius, d_block_size, d_kernel_size;
__constant__ float d_kernel[KERNEL_SIZE*KERNEL_SIZE];

__global__ void imgProcessGPU(uchar4 *d_img, uchar4 *d_imgProcessed) {
    
    extern __shared__ uchar4 d_localPixels[]; 

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = tx + blockIdx.x * blockDim.x;
    int y = ty + blockIdx.y * blockDim.y;
    
    
    int sharedW = d_block_size + 2 * d_radius;

    for (int i = ty; i < sharedW; i += d_block_size) {
        for (int j = tx; j < sharedW; j += d_block_size) {
            int gx = blockIdx.x * blockDim.x + j - d_radius;
            int gy = blockIdx.y * blockDim.y + i - d_radius;
            int sIdx = (i * sharedW + j); 

            if (gx >= 0 && gx < d_width && gy >= 0 && gy < d_height) {
                d_localPixels[sIdx] = d_img[gy * d_width + gx];
            } else {
                d_localPixels[sIdx].x = 0;
                d_localPixels[sIdx].y = 0;
                d_localPixels[sIdx].z = 0;
                d_localPixels[sIdx].w = 0;
            }
        }
    }

    __syncthreads();

    if (x < d_width && y < d_height) {
        int stx = tx + d_radius;
        int sty = ty + d_radius;

        float sumR = 0, sumG = 0, sumB = 0;

        uchar4* sRowPtr = &d_localPixels[(sty - d_radius) * sharedW + (stx - d_radius)];
        float* kPtr = &d_kernel[0];

        // Magic constants for I2F bypass
        const uint32_t magic = 0x4B000000; // 2^23 + 2^22
        const float offset = 8388608.0f;
        #pragma unroll
        for (int i = 0; i < d_kernel_size; i++) {
            for (int j = 0; j < d_kernel_size; j++) {
                float kVal = *kPtr++; 
                
                uint32_t p = *((uint32_t*)&sRowPtr[j]);

                float fx = __uint_as_float(magic | __byte_perm(p, 0, 0x4440)) - offset;
                float fy = __uint_as_float(magic | __byte_perm(p, 0, 0x4441)) - offset;
                float fz = __uint_as_float(magic | __byte_perm(p, 0, 0x4442)) - offset;

                sumR += kVal * fx;
                sumG += kVal * fy;
                sumB += kVal * fz;
            }
            sRowPtr += sharedW; 
        }

        // Final clamping and storage
        uchar4 result;
        result.x = (unsigned char)fminf(fmaxf(sumR, 0.0f), 255.0f);
        result.y = (unsigned char)fminf(fmaxf(sumG, 0.0f), 255.0f);
        result.z = (unsigned char)fminf(fmaxf(sumB, 0.0f), 255.0f);
        result.w = d_localPixels[(sty * sharedW + stx)].w;

        d_imgProcessed[y * d_width + x] = result;
    }

}

//////////////////////////////////////////////////////////////////////////
// WITHOUT CHAR4 uncoalesced PROBLEM
//////////////////////////////////////////////////////////////////////////

// __global__ void imgProcessGPU(unsigned char* d_img, unsigned char* d_imgProcessed) {

//     __shared__ unsigned char d_localPixels[(BLOCK_SIZE + 2*RADIUS) * (BLOCK_SIZE + 2*RADIUS) * 3];

//     int x = threadIdx.x + blockIdx.x * blockDim.x;
//     int y = threadIdx.y + blockIdx.y * blockDim.y;
//     int pad = RADIUS;
//     int id = x + (y * BLOCK_SIZE);

//     // Stride of BLOCK_SIZE x BLOCK_SIZE threads over the global image to load it into shared memory
//         // Padded region of image in share memory
//     int sharedW = BLOCK_SIZE + 2 * RADIUS;

//     // We use threadIdx to determine which part of the shared tile this thread is loading
//     for (int i = threadIdx.y; i < sharedW; i += BLOCK_SIZE) {
//         for (int j = threadIdx.x; j < sharedW; j += BLOCK_SIZE) {
            
//             int gx = blockIdx.x * blockDim.x + j - RADIUS;
//             int gy = blockIdx.y * blockDim.y + i - RADIUS;
            
//             int sIdx = (i * sharedW + j) * d_channels;

//             for (int c = 0; c < d_channels; c++) {
//                 if (gx >= 0 && gx < d_width && gy >= 0 && gy < d_height) {
//                     d_localPixels[sIdx + c] = d_img[(gy * d_width + gx) * d_channels + c];
//                 } else {
//                     d_localPixels[sIdx + c] = 0; // Padding
//                 }
//             }
//         }
//     }

//     __syncthreads();

//     int tx = threadIdx.x + RADIUS;
//     int ty = threadIdx.y + RADIUS;

//     if (x < d_width && y < d_height) {
//         for (int c = 0; c < d_channels; c++) {
//             float sum = 0.0f;
//             for (int ky = -RADIUS; ky <= RADIUS; ky++)
//                 for (int kx = -RADIUS; kx <= RADIUS; kx++) {
//                     int sIdx = ((ty + ky) * sharedW + (tx + kx)) * d_channels + c;
//                     int kIdx = (ky + RADIUS) * KERNEL_SIZE + (kx + RADIUS);
//                     sum += d_kernel[kIdx] * d_localPixels[sIdx];
//                 }
//             sum = fminf(fmaxf(sum, 0.0f), 255.0f);
//             d_imgProcessed[(y * d_width + x) * d_channels + c] = (unsigned char)sum;
//         }
//     }
// }

void imgProcessCPU(unsigned char* h_img, unsigned char* h_imgProcessed, 
                   int width, int height, int channels, 
                   float* kernel, int kernelSize) {
    
    int radius = (kernelSize - 1) / 2;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            for (int c = 0; c < channels-1; c++) {
                float sum = 0.0f;

                // Iterate over the kernel
                for (int ky = -radius; ky <= radius; ky++) {
                    for (int kx = -radius; kx <= radius; kx++) {
                        
                        int ix = x + kx;
                        int iy = y + ky;

                        // Boundary check (Zero Padding)
                        if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                            int pixelIdx = (iy * width + ix) * channels + c;
                            int kernelIdx = (ky + radius) * kernelSize + (kx + radius);
                            sum += h_img[pixelIdx] * kernel[kernelIdx];
                        }
                    }
                }

                // Clamp and write to output
                int outIdx = (y * width + x) * channels + c;
                h_imgProcessed[outIdx] = (unsigned char)fminf(fmaxf(sum, 0.0f), 255.0f);
            }
        }
    }
}


int main (int argc, char** argv)
{
    const char* input_filename = "vishnu.jpg";
    if(argc >=2)
    {
        input_filename = argv[1];
    }
    int h_width, h_height, h_channels;
    int h_padding = RADIUS;
    unsigned char* h_img = stbi_load(input_filename, &h_width, &h_height, &h_channels, 4);

    h_channels = 4;

    

    printf("\n Image Properties \n Width: %d Hight: %d Channels:%d \n", h_width, h_height, h_channels);

    
    cudaMemcpyToSymbol(d_width, &h_width, sizeof(int));
    cudaMemcpyToSymbol(d_height, &h_height, sizeof(int));
    cudaMemcpyToSymbol(d_channels, &h_channels, sizeof(int));
    cudaMemcpyToSymbol(d_padding, &h_padding, sizeof(int));

    int h_imgSize = h_width * h_height * h_channels *sizeof(char);
    unsigned char* h_imgProcessed = nullptr;
    
    cudaMallocHost(&h_imgProcessed, h_imgSize);

    uchar4 *d_img = nullptr;
    uchar4 *d_imgProcessed = nullptr;
    cudaMalloc(&d_img, h_imgSize);
    cudaMalloc(&d_imgProcessed, h_imgSize);

    cudaMemcpy(d_img, h_img, h_imgSize, cudaMemcpyHostToDevice);
    cudaMemset(d_imgProcessed, 0, h_imgSize);

    unsigned char* cpu_out = (unsigned char*)malloc(h_imgSize);
    
    int h_BLOCK_SIZE = 16;
    cudaMemcpyToSymbol(d_block_size, &h_BLOCK_SIZE, sizeof(int));
    int h_KERNEL_SIZE = 1;
    int h_RADIUS = ((h_KERNEL_SIZE - 1) / 2);
    int sharedW = h_BLOCK_SIZE + 2 * h_RADIUS;
    size_t sMemSize = sharedW * sharedW * sizeof(float4);
    float h_kernel[h_KERNEL_SIZE * h_KERNEL_SIZE]; // Flat array

    // We are gone run 10 test to see the time;
    struct perf_matric
    {   
        GpuTimer g_timer;
        clock_t start_cpu;
        clock_t stop_cpu;
        double cpu_sec;
        double speedup;
        float gpu_tops;
        float cpu_tops;
    };

    
    int err;

        // 1. Ensure the array size matches your loop count
    perf_matric run[10]; 

    for(int i = 0; i < 10; i++)
    {
        h_KERNEL_SIZE = 3 + (i * 2); // Start at 3, then 5, 7, 9...
        h_RADIUS = ((h_KERNEL_SIZE - 1) / 2);

        int sharedW = h_BLOCK_SIZE + 2 * h_RADIUS;
        size_t sMemSize = sharedW * sharedW * sizeof(float4);

        // Corrected Malloc
        float* h_kernel = (float*)malloc(h_KERNEL_SIZE * h_KERNEL_SIZE * sizeof(float));
        GaussianKernel(h_KERNEL_SIZE, 6.0f, h_kernel);

        // Update GPU Constants
        cudaMemcpyToSymbol(d_kernel, h_kernel, h_KERNEL_SIZE * h_KERNEL_SIZE * sizeof(float));
        cudaMemcpyToSymbol(d_kernel_size, &h_KERNEL_SIZE, sizeof(int));
        cudaMemcpyToSymbol(d_radius, &h_RADIUS, sizeof(int));

        dim3 threads(h_BLOCK_SIZE, h_BLOCK_SIZE);
        dim3 blocks(cuda::ceil_div(h_width, threads.x), cuda::ceil_div(h_height, threads.y));
        
        // --- GPU TEST ---
        run[i].g_timer.Start();
        imgProcessGPU<<<blocks, threads, sMemSize>>>(d_img, d_imgProcessed);
        run[i].g_timer.Stop();

        // --- CPU TEST ---
        run[i].start_cpu = clock();
        imgProcessCPU(h_img, cpu_out, h_width, h_height, h_channels, h_kernel, h_KERNEL_SIZE);
        run[i].stop_cpu = clock();

        // --- CALCULATIONS ---
        run[i].cpu_sec = (double)(run[i].stop_cpu - run[i].start_cpu) * 1000.0 / CLOCKS_PER_SEC;
        run[i].speedup = run[i].cpu_sec / run[i].g_timer.Elapsed();
        
        // Use h_KERNEL_SIZE here, NOT the old KERNEL_SIZE define!
        run[i].gpu_tops = getTeraMACS(run[i].g_timer.Elapsed(), h_height, h_width, h_channels, h_KERNEL_SIZE);
        run[i].cpu_tops = getTeraMACS(run[i].cpu_sec, h_height, h_width, h_channels, h_KERNEL_SIZE);

        printf("Iter %d | Kernel %d | GPU: %.2f ms | CPU: %.2f ms | Speedup: %.1fx | GPU-TOPS: %f | CPU-TOPS:: %f\n", 
                i, h_KERNEL_SIZE, run[i].g_timer.Elapsed(), run[i].cpu_sec, run[i].speedup, run[i].gpu_tops, run[i].cpu_tops);

        free(h_kernel);
    }
        
    
    cudaMemcpy(h_imgProcessed, d_imgProcessed, h_imgSize, cudaMemcpyDeviceToHost);


    free(cpu_out);

    stbi_write_jpg("output_gpu.jpg", h_width, h_height, h_channels, h_imgProcessed, 95);
    cudaFreeHost(h_imgProcessed);
    cudaFree(d_img);
    cudaFree(d_imgProcessed);
    stbi_image_free(h_img);

    return 0;

}