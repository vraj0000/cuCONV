# CUDA Image Convolution Optimization

2D Gaussian convolution on a 1920x1200 RGBA image. Benchmarked GPU vs CPU across kernel sizes 3x3 to 21x21 and profiled each version in Nsight to understand what was actually limiting performance.

---

## Files

```
cuda-convolution-optimization/
├── img_blur.cu        - main kernel, all versions
├── getfilter.h    - Gaussian and LoG kernel generators
|── helper.h       - TOPS calculation, correctness check
│
└── img/
    ├── v2_uchar4_pipes.bmp
    ├── v3_float4_pipes.bmp
    └── v4_magic_cast_pipes.bmp
```

TOPS in helper.h measures achieved compute for the given kernel size. It does not account for shared memory load overhead, halo region, or syncthreads cost so treat it as a compute rate during the FMA phase not total kernel efficiency.

---

## Results

```
Kernel 3  | GPU: 0.55 ms | CPU: 238 ms  | Speedup:  436x | 0.114 TOPS
Kernel 7  | GPU: 1.08 ms | CPU: 1056 ms | Speedup:  976x | 0.313 TOPS
Kernel 13 | GPU: 3.02 ms | CPU: 3452 ms | Speedup: 1141x | 0.386 TOPS
Kernel 21 | GPU: 7.50 ms | CPU: 9413 ms | Speedup: 1255x | 0.407 TOPS
```

---

## Versions

### V2 - uchar4 shared memory

Pixels packed as uchar4 for coalesced loads. Padded tile loaded into shared memory including the halo for the convolution radius.

The problem was XU units. Converting unsigned char to float inside the inner loop on every multiply saturated the conversion pipeline at 100% while FMA sat at 30%. SM throughput was 98% but it was the wrong kind of compute bound.

```
SM:  98%   FMA: 30%   XU: 100%   L1: 69%
```

![v2 pipes](img/v2_uchar4_pipes.bmp)

**What I learned:** being compute bound in XU is not the same as being compute bound in FMA. The profiler SM number looked good but the math units were starved.

---

### V3 - float4 shared memory

Convert uchar4 to float4 at load time so the inner loop is all float with no conversions. XU pressure gone.

The tile is now 4x larger in shared memory. float4 is 16 bytes vs uchar4 4 bytes. L1 saturated at 99.88% and SM dropped to 30%. L1 is a lower ceiling than XU.

```
SM:  30%   FMA: 20%   XU: ~0%   L1: 99%
```

![v3 pipes](img/v3_float4_pipes.bmp)

**What I learned:** converting at load time just moves the bottleneck. A smaller tile that fits in L1 is worth more than eliminating conversions if the cost is blowing the cache.

---

### V4 - uchar4 + integer to float bypass

Keep the small uchar4 tile for L1 reuse but bypass XU entirely using bit manipulation. Place the byte value directly into the mantissa of a float set to `2^23`, then subtract `2^23`. No conversion unit touched, pure ALU.

```cpp
uint32_t p = *((uint32_t*)&sRowPtr[j]);

const uint32_t magic  = 0x4B000000;
const float    offset = 8388608.0f;

float fx = __uint_as_float(magic | __byte_perm(p, 0, 0x4440)) - offset;
float fy = __uint_as_float(magic | __byte_perm(p, 0, 0x4441)) - offset;
float fz = __uint_as_float(magic | __byte_perm(p, 0, 0x4442)) - offset;
```

XU dropped from 100% to ~5%. FMA went from 30% to 70%.

```
SM:  95%   FMA: 70%   XU: ~5%   L1: 90%
```

![v4 pipes](img/v4_magic_cast_pipes.bmp)

**What I learned:** FMA is at 70% not 100%. The gap is still there in counters and all.

---

## Build

```bash
nvcc -O3 img_blur.cu -o img_blur
./img_blur input.jpg
```
