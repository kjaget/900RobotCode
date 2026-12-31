#include "base_trajectory/arclengthtime_to_segtime.h"
#include "base_trajectory/sample_trajectory_impl_cpu.h"

template <class T>
SampleTrajectoryImplCpu<T>::SampleTrajectoryImplCpu(double distBetweenArcLength,
													double distBetweenArcLengthEpsilon)
	: SampleTrajectoryImpl<T>(distBetweenArcLength, distBetweenArcLengthEpsilon)
{
}

template <class T>
bool SampleTrajectoryImplCpu<T>::sample(std::vector<T> &equalArcLengthTimes,
										std::vector<T> &equalArcLengthPositions,
										std::vector<SegmentState<T>> &xStates,
										std::vector<SegmentState<T>> &yStates,
										std::vector<SegmentState<T>> &tStates,
										const XYTTrajectory<T> &trajectory,
										const ArcLengthTrajectory<T> &arcLengthTrajectory)
{
	return subdivideLength(equalArcLengthTimes, equalArcLengthPositions, arcLengthTrajectory) &&
		sampleEqualArcLengths(xStates, yStates, tStates, equalArcLengthTimes, trajectory);
}

template <class T>
bool SampleTrajectoryImplCpu<T>::subdivideLength(std::vector<T> &equalArcLengthTimes,
												 std::vector<T> &equalArcLengthPositions,
												 const ArcLengthTrajectory<T> &trajectory)
{
	T endTime;
	T totalLength;
	size_t intervals;
	T step;
	T tolerance;
	if (!this->getSampleSpacing(trajectory, endTime, totalLength, intervals, step, tolerance))
	{
		return false;
	}

	equalArcLengthTimes.resize(intervals + 1);
	equalArcLengthPositions.resize(intervals + 1);
	equalArcLengthTimes[0] = 0; // start at t==0
	equalArcLengthPositions[0] = 0; // start at distace==0
	equalArcLengthTimes[intervals] = endTime;
	equalArcLengthPositions[intervals] = totalLength;

	return this->subdivideRange(equalArcLengthTimes, equalArcLengthPositions, trajectory,
								1, intervals, endTime, intervals, step, tolerance);
}

template <class T>
bool SampleTrajectoryImplCpu<T>::sampleEqualArcLengths(std::vector<SegmentState<T>> &xStates,
													   std::vector<SegmentState<T>> &yStates,
													   std::vector<SegmentState<T>> &tStates, // thetaState == rotation state
													   const std::vector<T> &equalArcLengthTimes,
													   const XYTTrajectory<T> &trajectory)
{
	xStates.resize(equalArcLengthTimes.size());
	yStates.resize(equalArcLengthTimes.size());
	tStates.resize(equalArcLengthTimes.size());
	for (size_t i = 0; i < equalArcLengthTimes.size(); i++)
	{
		const auto t   = equalArcLengthTimes[i];
		const auto seg = arcLengthTimeToSegTime(equalArcLengthTimes, i);

		// Since seg is set to the current spline segment, use this to
		// index into each trajectory. This saves time compared to searching
		// through the range of times in each trajectory array
		auto xIt = trajectory[0].cbegin() + seg;
		if (xIt >= trajectory[0].cend())
		{
			ROS_ERROR_STREAM("base_trajectory : evaluateTrajectory could not sample xState at time " << t << ", seg = " << seg << ", trajectory[0].size() = " << trajectory[0].size());
			return false;
		}
		xIt->sample(t, xStates[i]);

		auto yIt = trajectory[1].cbegin() + seg;
		if (yIt >= trajectory[1].cend())
		{
			ROS_ERROR_STREAM("base_trajectory : evaluateTrajectory could not sample yState at time " << t << ", seg = " << seg << ", trajectory[1].size() = " << trajectory[1].size());
			return false;
		}
		yIt->sample(t, yStates[i]);

		auto tIt = trajectory[2].cbegin() + seg;
		if (tIt >= trajectory[2].cend())
		{
			ROS_ERROR_STREAM("base_trajectory : evaluateTrajectory could not sample tState at time " << t << ", seg = " << seg << ", trajectory[2].size() = " << trajectory[2].size());
			return false;
		}
		tIt->sample(t, tStates[i]);
	}
	return true;
}

template class SampleTrajectoryImplCpu<double>;
//template class SampleTrajectoryImplCpu<float>;
