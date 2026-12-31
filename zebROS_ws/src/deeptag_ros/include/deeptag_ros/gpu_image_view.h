#ifndef GPU_IMAGE_VIEW_INC__
#define GPU_IMAGE_VIEW_INC__

#include <cstddef>

// An image already in GPU memory, 8 bits per channel with no padding between rows. Doesn't own the memory.
struct GpuImageView
{
    const void *data{nullptr};
    size_t rows{0};
    size_t cols{0};
    size_t channels{0};
};

#endif
