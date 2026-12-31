#ifndef DECODER_PREPROCESS_H__
#define DECODER_PREPROCESS_H__

#include <cstddef>

#include "cuda_runtime.h"  // for cudaError

#include "deeptag_ros/image_format.h"

// Homographies which map crop pixels to image pixels, 1 per tag, by row.
// Passed to the kernel by value, so there's nothing to copy to the GPU first.
struct DecoderCrops
{
    static constexpr size_t MAX_CROPS = 8;
    float m_H[MAX_CROPS][9];
};

// Extract a square image of each tag from the full camera image, as input for the decoder network.
// 1 kernel call does all count crops. Mono images give 1 channel per crop, color ones 3 (R, G, B planes).
// output - room for count crops
// range - values 0 and 255 in the input map to in the output
cudaError_t decoderPreprocess(const DecoderCrops &crops, size_t count,
                              const void *input, imageFormat format, size_t inputWidth, size_t inputHeight,
                              float *output, size_t outputWidth, size_t outputHeight,
                              const float2 &range, cudaStream_t stream);

#endif
