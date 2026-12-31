#ifndef INC_OBSTACLE_COST_IMPL_CUDA_
#define INC_OBSTACLE_COST_IMPL_CUDA_

#include "cuda_runtime.h"
#include "base_trajectory/obstacle_cost_impl.h"

// Grid cell of a path sample. Negative values mark a point outside the map
struct CellCoord
{
	int x;
	int y;
};

template <class T>
class ObstacleCostImplCuda : public ObstacleCostImpl<T>
{
	public:
		ObstacleCostImplCuda();
		~ObstacleCostImplCuda();
		bool calculate(
					std::vector<T> &arcSegCosts,
					std::shared_ptr<costmap_2d::Costmap2DROS> costmap,
					const geometry_msgs::TransformStamped &pathToMapTransform,
					const std::vector<unsigned int> &potentials,
					const std::vector<SegmentState<T>> &xStates,
					const std::vector<SegmentState<T>> &yStates) override;
	private:
		T *hArcSegCosts_{nullptr};
		size_t hArcSegCostsCapacity_{0};
		T *dArcSegCosts_{nullptr};
		size_t dArcSegCostsCapacity_{0};

		CellCoord *hCells_{nullptr};
		size_t     hCellsCapacity_{0};
		CellCoord *dCells_{nullptr};
		size_t     dCellsCapacity_{0};

		unsigned int *dPotentials_{nullptr};
		size_t        dPotentialsCapacity_{0};

		cudaStream_t cudaStream_;
};

#endif
