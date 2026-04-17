#ifndef __HELPER_H__
#define __HELPER_H__

float getTeraMACS(float time_ms, int img_height, int img_width, int img_channel, int kernel_size) {
    long long num_mac = (long long)kernel_size * kernel_size * (img_channel-1);
    long long total_mac = num_mac * img_height * img_width;
    float time_sec = time_ms / 1000.0f;
    return (float)total_mac / time_sec / 1e12f; // TMACS
}

bool compare(unsigned char* h_imgProcessed, unsigned char* cpu_out, int h_height, int h_width, int h_channels)
{
    for (int i = 0; i < h_height; i++)
    {
        for (int j = 0; j < h_width; j++)
        {
            for (int k = 0; k < h_channels; k++)
            {
                int idx = (i * h_width + j) * h_channels + k;
                
                if (abs((int)h_imgProcessed[idx] - (int)cpu_out[idx]) > 1)
                {
                    printf("Mismatch at Row:%d Col:%d Channel:%d | GPU:%u CPU:%u\n", i, j, k, h_imgProcessed[idx], cpu_out[idx]);
                    return false;
                }
            }
        }
    }
    return true;
}

#endif /*__HELPER_H__ */