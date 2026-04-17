#ifndef __FILTER_GEN_H__
#define __FILTER_GEN_H__


constexpr float PI = 3.14159265358979323846f;

void LoG(int size, float sigma, float* filter)
{
    float s2 = sigma * sigma;
    float s4 = s2 * s2;
    float c1 = -(1.0f / (PI * s4));
    float c2 = -(1.0f / (2.0f * s2));
    int half = size / 2;

    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            float x = (float)(i - half);
            float y = (float)(j - half);
            float r2 = x*x + y*y;
            filter[i * size + j] = ( c1 * (1.0f + r2 * c2) * std::exp(r2 * c2));
        }
    }
}

void GaussianKernel(int size, float sigma, float* filter) {
    float s2 = sigma * sigma;
    float c1 = 1.0f / (2.0f * PI * s2);
    float c2 = -1.0f / (2.0f * s2);
    int half = size / 2;
    float sum = 0.0f;

    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            float x = (float)(i - half);
            float y = (float)(j - half);
            float val = c1 * expf((x*x + y*y) * c2);
            filter[i * size + j] = val;
            sum += val;
        }
    }

    // Normalization: Ensure the total kernel sum is 1.0
    // This keeps the image brightness the same.
    for (int i = 0; i < size * size; i++) {
        filter[i] /= sum;
    }
}

#endif /* __FILTER_GEN_H__ */