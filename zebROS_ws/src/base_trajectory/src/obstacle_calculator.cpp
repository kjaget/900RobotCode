#include "base_trajectory/obstacle_calculator.h"
#include "base_trajectory/obstacle_cost_impl_cpu.h"
#include "base_trajectory/obstacle_gradient_impl_cpu.h"
#include "base_trajectory/obstacle_gradient_impl_cuda.h"

template <class T>
ObstacleCalculator<T>::ObstacleCalculator(const std::shared_ptr<costmap_2d::Costmap2DROS> &costmap, uint8_t threshold, const bool useCuda)
	: costmap_{costmap}
{
	if (!costmap_)
		return;
	const auto &cm = costmap_->getCostmap();
	if (useCuda)
		obstacleGradientImpl_ = std::make_unique<ObstacleGradientImplCuda>(cm->getSizeInCellsX(),cm->getSizeInCellsY(), threshold);
	else
		obstacleGradientImpl_ = std::make_unique<ObstacleGradientImplCpu>(cm->getSizeInCellsX(),cm->getSizeInCellsY(), threshold);
}

template <class T>
void ObstacleCalculator<T>::calculatePotentials()
{
	if (!costmap_)
		return;
	//costmap_->stop();
	const auto &cm = costmap_->getCostmap();
	const auto xSize = cm->getSizeInCellsX();
	const auto ySize = cm->getSizeInCellsY();
	potentials_.resize(xSize * ySize);
	obstacleGradientImpl_->setSize((int)xSize, (int)ySize);
	obstacleGradientImpl_->calculatePotentials(cm->getCharMap(), potentials_.data());
	//costmap_->start();
}

template <class T>
void ObstacleCalculator<T>::calculateCosts(std::vector<T> &arcSegCosts,
		const geometry_msgs::TransformStamped &pathToMapTransform,
		const std::vector<SegmentState<T>> &xStates,
		const std::vector<SegmentState<T>> &yStates)
{
	if (!costmap_)
	{
		arcSegCosts = std::vector<T>(xStates.size(), static_cast<T>(0));
		return;
	}
	obstacleCostImpl_.calculate(arcSegCosts, costmap_, pathToMapTransform, potentials_, xStates, yStates);
}

template <class T>
int ObstacleCalculator<T>::getThreshold(void) const
{
	if (!costmap_)
		return 0;
	return obstacleGradientImpl_->getThreshold();
}

template <class T>
void ObstacleCalculator<T>::setThreshold(int threshold)
{
	if (!costmap_)
		return;
	obstacleGradientImpl_->setThreshold(threshold);
}

template class ObstacleCalculator<double>;
//template class ObstacleCalculator<float>;
