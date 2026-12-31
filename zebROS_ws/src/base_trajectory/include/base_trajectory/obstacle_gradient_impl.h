#ifndef INC_OBSTACLE_GRADIENT_IMPL_
#define INC_OBSTACLE_GRADIENT_IMPL_
#include <cstdint>

#ifdef __CUDACC__
#define OBSTACLE_GRADIENT_HOST_DEVICE __host__ __device__
#else
#define OBSTACLE_GRADIENT_HOST_DEVICE
#endif

// Combine the horizontal and vertical distances to the nearest free cell.
// noFree is larger than any real distance (nx + ny) and marks a row or
// column without a free cell. Such an axis says nothing about which way is
// out, so it is ignored. If neither axis has a free cell, return noFree.
OBSTACLE_GRADIENT_HOST_DEVICE
inline unsigned int obstacleDistance(const unsigned int h, const unsigned int v, const unsigned int noFree)
{
	const unsigned int sum = (h < noFree ? h : 0U) + (v < noFree ? v : 0U);
	return (h < noFree || v < noFree) ? sum : noFree;
}

class ObstacleGradientImpl
{
	public:
		ObstacleGradientImpl(int nx, int ny, uint8_t threshold);
		virtual ~ObstacleGradientImpl() = default;
		virtual void calculatePotentials(const unsigned char *costs, unsigned int *potential) = 0;
		virtual void setSize(int nx, int ny);
		virtual void setThreshold(uint8_t threshold);
		virtual uint8_t getThreshold(void) const;
	protected:
		virtual int toIndex(int nx, int ny) const;
		int nx_;
		int ny_;
		int ns_;
		uint8_t threshold_;
};

#endif

