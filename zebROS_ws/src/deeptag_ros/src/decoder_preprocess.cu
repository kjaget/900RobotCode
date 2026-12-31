#ifndef __global__
#define __global__
#endif

#include "deeptag_ros/decoder_preprocess.h"
#include "deeptag_ros/cuda_utils.h"
#include "cuda_runtime.h"

// Kernel to extract stage 2 tag images from full camera image into B,CH,256,256 tensors. The grid's z is the tag

template <typename T, bool isBGR, bool isGray>
__global__ void gpuDecoderPreprocess(const DecoderCrops crops,
									 const T *input, uint32_t iWidth, uint32_t iHeight,
									 float *output, uint32_t oWidth, uint32_t oHeight,
									 float multiplier, float min_value)
{
	const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;

	if ((x >= oWidth) || (y >= oHeight))
		return;

	const float *H = crops.m_H[blockIdx.z];

	// Perspective warp
	const float denom = H[6] * x + H[7] * y + H[8];
	const float inputX = (H[0] * x + H[1] * y + H[2]) / denom;
	const float inputY = (H[3] * x + H[4] * y + H[5]) / denom;

	// Bilinear interpolation
	const float cx = max(0.f, min(static_cast<float>(iWidth - 1), inputX));
	const float cy = max(0.f, min(static_cast<float>(iHeight - 1), inputY));

	const int x1 = int(cx);
	const int y1 = int(cy);

	const int x2 = max(0, min(x1 + 1, iWidth - 1));    // bounds check
	const int y2 = max(0, min(y1 + 1, iHeight - 1));

	// compute bilinear weights
	const float x1d = cx - float(x1);
	const float y1d = cy - float(y1);

	const float x1f = 1.0f - x1d;
	const float y1f = 1.0f - y1d;

	const float x2f = 1.0f - x1f;
	const float y2f = 1.0f - y1f;

	const float x1y1f = x1f * y1f;
	const float x1y2f = x1f * y2f;
	const float x2y1f = x2f * y1f;
	const float x2y2f = x2f * y2f;

	const T samples[4] = {
		input[y1 * iWidth + x1],
		input[y1 * iWidth + x2],
		input[y2 * iWidth + x1],
		input[y2 * iWidth + x2]};

	const uint32_t n = oWidth * oHeight; // size of one color channel
	const uint32_t m = blockIdx.z * n * (isGray ? 1 : 3) + y * oWidth + x;	 // offset of this pixel in its crop's first channel

	if constexpr (!isGray)
	{
		float3 px{
			samples[0].x * x1y1f + samples[1].x * x2y1f + samples[2].x * x1y2f + samples[3].x * x2y2f,
			samples[0].y * x1y1f + samples[1].y * x2y1f + samples[2].y * x1y2f + samples[3].y * x2y2f,
			samples[0].z * x1y1f + samples[1].z * x2y1f + samples[2].z * x1y2f + samples[3].z * x2y2f
		};

		const float3 rgb = isBGR ? make_float3(px.z, px.y, px.x)
								 : make_float3(px.x, px.y, px.z);

		output[n * 0 + m] = rgb.x * multiplier + min_value;
		output[n * 1 + m] = rgb.y * multiplier + min_value;
		output[n * 2 + m] = rgb.z * multiplier + min_value;
	}
	else
	{
		const float gray = samples[0] * x1y1f + samples[1] * x2y1f + samples[2] * x1y2f + samples[3] * x2y2f;
		output[m] = gray * multiplier + min_value;
	}
}

template <typename T, bool isBGR, bool isGray>
static cudaError_t launchKernel(const DecoderCrops &crops, const size_t count,
								const void *input, const size_t inputWidth, const size_t inputHeight,
								float *output, const size_t outputWidth, const size_t outputHeight,
								const float2 &range, cudaStream_t stream)
{
	const float multiplier = (range.y - range.x) / 255.0f;
	const dim3 blockDim(16, 16);
	const dim3 gridDim(iDivUp(outputWidth, blockDim.x), iDivUp(outputHeight, blockDim.y), count);
	gpuDecoderPreprocess<T, isBGR, isGray><<<gridDim, blockDim, 0, stream>>>(crops, static_cast<const T *>(input), inputWidth, inputHeight,
																				  output, outputWidth, outputHeight, multiplier, range.x);
	return cudaGetLastError();
}

cudaError_t decoderPreprocess(const DecoderCrops &crops, const size_t count,
							  const void *input, const imageFormat format, const size_t inputWidth, const size_t inputHeight,
							  float *output, const size_t outputWidth, const size_t outputHeight,
							  const float2 &range, cudaStream_t stream)
{
	if (!input || !output)
	{
		return cudaErrorInvalidDevicePointer;
	}
	if ((count == 0) || (count > DecoderCrops::MAX_CROPS) || (inputWidth == 0) || (outputWidth == 0) || (inputHeight == 0) || (outputHeight == 0))
	{
		return cudaErrorInvalidValue;
	}
	switch (format)
	{
	case imageFormat::IMAGE_MONO8:
		return launchKernel<uint8_t, false, true>(crops, count, input, inputWidth, inputHeight, output, outputWidth, outputHeight, range, stream);
	case imageFormat::IMAGE_RGB8:
		return launchKernel<uchar3, false, false>(crops, count, input, inputWidth, inputHeight, output, outputWidth, outputHeight, range, stream);
	case imageFormat::IMAGE_BGR8:
		return launchKernel<uchar3, true, false>(crops, count, input, inputWidth, inputHeight, output, outputWidth, outputHeight, range, stream);
	default:
		return cudaErrorInvalidValue;
	}
}
