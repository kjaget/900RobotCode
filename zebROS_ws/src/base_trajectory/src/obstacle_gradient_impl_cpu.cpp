#include <algorithm>
#include "base_trajectory/obstacle_gradient_impl_cpu.h"

ObstacleGradientImplCpu::ObstacleGradientImplCpu(int nx, int ny, uint8_t threshold)
	: ObstacleGradientImpl(nx, ny, threshold)
{
	ObstacleGradientImplCpu::setSize(nx, ny);
}

// Given the grid map of size nx_, ny_ containing costs costs, create a potential
// map of the same space. Each grid potential is defined to be 0 if there is no
// obstacle at the grid location.  If there is an obstacle, the potential is the
// sum of the shortest horizontal and vertical distances to a grid location with
// no obstacle. This will tend to produce potential fields which look like pyramids,
// with a hopefully easy to follow gradient from obstacles into cells which are
// not obstructed.
void ObstacleGradientImplCpu::calculatePotentials(const unsigned char* costs, unsigned int* potentials)
{
	// Initialize the grid - 0s for unoccupied map locations, noFree (more than
	// any real distance, and small enough that adding 1 can't wrap) for areas
	// with obstacles
	// Keep sizes and pointers in locals and index directly (no virtual
	// toIndex() call) so the compiler can optimize and vectorize these loops
	const int nx = nx_;
	const int ny = ny_;
	const int ns = ns_;
	const uint8_t threshold = threshold_;
	const unsigned int noFree = nx + ny;
	unsigned int *const h = h_potentials_.data();
	unsigned int *const v = v_potentials_.data();
	for (int i = 0; i < ns; i++)
	{
		h[i] = v[i] = (costs[i] <= threshold) ? 0U : noFree;
	}

	// For each row iteratively propagate potentials from left and right of each cell
	for (int y = 0; y < ny; y++)
	{
		unsigned int *const row = h + y * nx;
		for (int x = 1; x < nx; x++)
		{
			row[x] = std::min(row[x-1] + 1, row[x]);
		}
		for (int x = nx - 2; x >= 0; x--)
		{
			row[x] = std::min(row[x+1] + 1, row[x]);
		}
	}

	// Same process, this time propagating potentials along each column from
	// tops and bottom. Step a whole row at a time so that memory access is
	// contiguous and the inner loop can be vectorized
	for (int y = 1; y < ny; y++)
	{
		unsigned int *const row = v + y * nx;
		const unsigned int *const above = row - nx;
		for (int x = 0; x < nx; x++)
		{
			row[x] = std::min(above[x] + 1, row[x]);
		}
	}
	for (int y = ny - 2; y >= 0; y--)
	{
		unsigned int *const row = v + y * nx;
		const unsigned int *const below = row + nx;
		for (int x = 0; x < nx; x++)
		{
			row[x] = std::min(below[x] + 1, row[x]);
		}
	}

	// And then sum things up to get the overall potential map
	for (int i = 0; i < ns; i++)
	{
		potentials[i] = obstacleDistance(h[i], v[i], noFree) * costs[i];
	}
}

void ObstacleGradientImplCpu::setSize(int nx, int ny)
{
	ObstacleGradientImpl::setSize(nx, ny);

	// These should be no-ops in the most common case where the map is static
	h_potentials_.resize(ns_);
	v_potentials_.resize(ns_);
}
