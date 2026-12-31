#include <algorithm>

#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

#include "base_trajectory/cuda_mem_utils.cuh"
#include "base_trajectory/cuda_utils.h"
#include "base_trajectory/obstacle_cost_impl_cuda.h"

// From https://raw.githubusercontent.com/ros-planning/navigation/noetic-devel/base_local_planner/include/base_local_planner/line_iterator.h
// Added __device__ to everything for GPU work
/*
 * Copyright (c) 2012, Willow Garage, Inc.
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the Willow Garage, Inc. nor the names of its
 *       contributors may be used to endorse or promote products derived from
 *       this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */
/** An iterator implementing Bresenham Ray-Tracing. */

class LineIterator
{
public:
  __device__
  LineIterator( int x0, int y0, int x1, int y1 )
    : x0_( x0 )
    , y0_( y0 )
    , x1_( x1 )
    , y1_( y1 )
    , x_( x0 ) // X and Y start of at first endpoint.
    , y_( y0 )
    , deltax_( abs( x1 - x0 ))
    , deltay_( abs( y1 - y0 ))
    , curpixel_( 0 )
  {
    if( x1_ >= x0_ )                 // The x-values are increasing
    {
      xinc1_ = 1;
      xinc2_ = 1;
    }
    else                          // The x-values are decreasing
    {
      xinc1_ = -1;
      xinc2_ = -1;
    }

    if( y1_ >= y0_)                 // The y-values are increasing
    {
      yinc1_ = 1;
      yinc2_ = 1;
    }
    else                          // The y-values are decreasing
    {
      yinc1_ = -1;
      yinc2_ = -1;
    }

    if( deltax_ >= deltay_ )         // There is at least one x-value for every y-value
    {
      xinc1_ = 0;                  // Don't change the x when numerator >= denominator
      yinc2_ = 0;                  // Don't change the y for every iteration
      den_ = deltax_;
      num_ = deltax_ / 2;
      numadd_ = deltay_;
      numpixels_ = deltax_;         // There are more x-values than y-values
    }
    else                          // There is at least one y-value for every x-value
    {
      xinc2_ = 0;                  // Don't change the x for every iteration
      yinc1_ = 0;                  // Don't change the y when numerator >= denominator
      den_ = deltay_;
      num_ = deltay_ / 2;
      numadd_ = deltax_;
      numpixels_ = deltay_;         // There are more y-values than x-values
    }
  }

  __device__ bool isValid() const
  {
    return curpixel_ <= numpixels_;
  }

  __device__ void advance()
  {
    num_ += numadd_;              // Increase the numerator by the top of the fraction
    if( num_ >= den_ )            // Check if numerator >= denominator
    {
      num_ -= den_;               // Calculate the new numerator value
      x_ += xinc1_;               // Change the x as appropriate
      y_ += yinc1_;               // Change the y as appropriate
    }
    x_ += xinc2_;                 // Change the x as appropriate
    y_ += yinc2_;                 // Change the y as appropriate

    curpixel_++;
  }

  __device__ int getX() const { return x_; }
  __device__ int getY() const { return y_; }

  __device__ int getX0() const { return x0_; }
  __device__ int getY0() const { return y0_; }

  __device__ int getX1() const { return x1_; }
  __device__ int getY1() const { return y1_; }

private:
  int x0_; ///< X coordinate of first end point.
  int y0_; ///< Y coordinate of first end point.
  int x1_; ///< X coordinate of second end point.
  int y1_; ///< Y coordinate of second end point.

  int x_; ///< X coordinate of current point.
  int y_; ///< Y coordinate of current point.

  int deltax_; ///< Difference between Xs of endpoints.
  int deltay_; ///< Difference between Ys of endpoints.

  int curpixel_; ///< index of current point in line loop.

  int xinc1_, xinc2_, yinc1_, yinc2_;
  int den_, num_, numadd_, numpixels_;
};

// Walk the grid cells between each pair of consecutive path samples and
// average the potential found there. This has to give the same results as
// ObstacleCostImplCpu
template <class T>
__global__
void calculateKernel(T *arcSegCosts,
		const CellCoord *cells,
		const unsigned int *potentials,
		const unsigned int cmSizeInCellsX,
		const size_t N)
{
	const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= N)
		return;
	arcSegCosts[tid] = 0;
	if (tid == 0)
		return;

	const CellCoord start = cells[tid - 1];
	const CellCoord end = cells[tid];
	if ((start.x < 0) || (end.x < 0))
	{
		// Large penalty for going off-map, seems to be caused by extra-curvy paths
		arcSegCosts[tid] = 1e5;
		return;
	}

	unsigned long long segCosts = 0;
	size_t mapSquaresHit = 0;

	// An iterator which moves along the line, hitting each
	// integer x,y coordinate exactly once
	LineIterator lineIt(start.x, start.y, end.x, end.y);

	// Start of this segment will be the same coord
	// as the end of the last one. Avoid double-counting the
	// cost in those cases. Don't skip it for the very first coord
	// because there's no previous coord to double count if none
	// have been counted yet
	if (tid != 1)
		lineIt.advance();
	while (lineIt.isValid())
	{
		segCosts += potentials[lineIt.getY() * cmSizeInCellsX + lineIt.getX()];
		mapSquaresHit += 1;
		lineIt.advance();
	}
	if (mapSquaresHit)
	{
		arcSegCosts[tid] = segCosts / (static_cast<T>(mapSquaresHit) * static_cast<T>(4.0));
	}
}

template <class T>
ObstacleCostImplCuda<T>::ObstacleCostImplCuda()
{
	cudaSafeCall(cudaStreamCreateWithFlags(&cudaStream_, cudaStreamNonBlocking));
}

template <class T>
ObstacleCostImplCuda<T>::~ObstacleCostImplCuda()
{
	cudaSafeCall(cudaStreamDestroy(cudaStream_));
	if (dArcSegCosts_) cudaSafeCall(cudaFree(dArcSegCosts_));
	if (hArcSegCosts_) cudaSafeCall(cudaFreeHost(hArcSegCosts_));
	if (dCells_) cudaSafeCall(cudaFree(dCells_));
	if (hCells_) cudaSafeCall(cudaFreeHost(hCells_));
	if (dPotentials_) cudaSafeCall(cudaFree(dPotentials_));
}

template <class T>
bool ObstacleCostImplCuda<T>::calculate(std::vector<T> &arcSegCosts,
								std::shared_ptr<costmap_2d::Costmap2DROS> costmap,
								const geometry_msgs::TransformStamped &pathToMapTransformMsg,
								const std::vector<unsigned int> &potentials,
								const std::vector<SegmentState<T>> &xStates,
								const std::vector<SegmentState<T>> &yStates)
{
	const size_t N = xStates.size();
	arcSegCosts.assign(N, static_cast<T>(0));
	if (!costmap || (N == 0))
	{
		return true;
	}
	const auto cm = costmap->getCostmap();

	reallocDeviceMemory(dPotentials_, dPotentialsCapacity_, sizeof(potentials[0]) * potentials.size());
	cudaSafeCall(cudaMemcpyAsync(dPotentials_,
				potentials.data(),
				sizeof(potentials[0]) * potentials.size(),
				cudaMemcpyHostToDevice,
				cudaStream_));

	// Convert from path coordinates to map cells on the host. It's cheap, and
	// keeps the math (and its handling of bad values) the same as the CPU
	// version. Coordinates are converted to the map frame, then to a grid
	// cell
	tf2::Transform pathToMapTransform;
	tf2::fromMsg(pathToMapTransformMsg.transform, pathToMapTransform);
	// Costmap2D::worldToMap only rejects coordinates below the origin before
	// casting to an integer, so NaN and huge values have to be caught here.
	// NaN fails every comparison
	const double minX = cm->getOriginX();
	const double minY = cm->getOriginY();
	const double maxX = minX + cm->getSizeInCellsX() * cm->getResolution();
	const double maxY = minY + cm->getSizeInCellsY() * cm->getResolution();

	reallocHostPinnedMemory(hCells_, hCellsCapacity_, sizeof(hCells_[0]) * N);
	reallocDeviceMemory(dCells_, dCellsCapacity_, sizeof(dCells_[0]) * N);
	for (size_t i = 0; i < N; i++)
	{
		const tf2::Vector3 point = pathToMapTransform * tf2::Vector3(xStates[i].position, yStates[i].position, 0);
		const double x = point.getX();
		const double y = point.getY();
		unsigned int mx;
		unsigned int my;
		if (x >= minX && x < maxX && y >= minY && y < maxY && cm->worldToMap(x, y, mx, my))
		{
			hCells_[i] = {static_cast<int>(mx), static_cast<int>(my)};
		}
		else
		{
			hCells_[i] = {-1, -1};
		}
	}
	cudaSafeCall(cudaMemcpyAsync(dCells_,
				hCells_,
				sizeof(hCells_[0]) * N,
				cudaMemcpyHostToDevice,
				cudaStream_));

	// Call kernel
	reallocDeviceMemory(dArcSegCosts_, dArcSegCostsCapacity_, sizeof(T) * N);
	constexpr size_t THREADS_PER_BLOCK = 128;
	calculateKernel<T><<<numBlocks(THREADS_PER_BLOCK, N), THREADS_PER_BLOCK, 0, cudaStream_>>>
		(dArcSegCosts_,
		 dCells_,
		 dPotentials_,
		 cm->getSizeInCellsX(),
		 N);

	reallocHostPinnedMemory(hArcSegCosts_, hArcSegCostsCapacity_, sizeof(T) * N);
	cudaSafeCall(cudaMemcpyAsync(hArcSegCosts_,
				dArcSegCosts_,
				sizeof(T) * N,
				cudaMemcpyDeviceToHost,
				cudaStream_));

	cudaSafeCall(cudaStreamSynchronize(cudaStream_));
	std::copy(hArcSegCosts_, hArcSegCosts_ + N, arcSegCosts.begin());

	return true;
}

template class ObstacleCostImplCuda<double>;
//template class ObstacleCostImplCuda<float>;
