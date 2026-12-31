#include <algorithm>
#include <cmath>

#include "base_trajectory/sample_trajectory_impl.h"

template<class T>
SampleTrajectoryImpl<T>::SampleTrajectoryImpl(double distBetweenArcLength, double distBetweenArcLengthEpsilon)
	: distBetweenArcLength_(distBetweenArcLength)
	, distBetweenArcLengthEpsilon_(distBetweenArcLengthEpsilon)
{
}
template<class T>
void SampleTrajectoryImpl<T>::setDistBetweenArcLengths(double distBetweenArcLength)
{
	distBetweenArcLength_ = distBetweenArcLength;
}
template<class T>
void SampleTrajectoryImpl<T>::setDistBetweenArcLengthEpsilon(double distBetweenArcLengthEpsilon)
{
	distBetweenArcLengthEpsilon_ = distBetweenArcLengthEpsilon;
}
template<class T>
double SampleTrajectoryImpl<T>::getDistBetweenArcLengths() const
{
	return distBetweenArcLength_;
}
template<class T>
double SampleTrajectoryImpl<T>::getDistBetweenArcLengthEpsilon() const
{
	return distBetweenArcLengthEpsilon_;
}

template<class T>
bool SampleTrajectoryImpl<T>::getSampleSpacing(const ArcLengthTrajectory<T> &arcLengthTrajectory,
											   T &endTime,
											   T &totalLength,
											   size_t &intervals,
											   T &step,
											   T &tolerance) const
{
	if (arcLengthTrajectory.empty() || arcLengthTrajectory[0].empty())
	{
		ROS_ERROR_STREAM("sample_trajectory : empty arc length trajectory");
		return false;
	}
	endTime = arcLengthTrajectory[0].back().endTime();
	if (trajectory_interface::samplePosition(arcLengthTrajectory[0], endTime, totalLength) == arcLengthTrajectory[0].cend())
	{
		ROS_ERROR_STREAM("sample_trajectory : error sampling endTime (" << endTime << ") of arc length trajectory");
		return false;
	}
	constexpr double MAX_INTERVALS = 1e6; // guard against absurd allocations
	if (!(std::isfinite(endTime) && endTime > 0) ||
		!(std::isfinite(totalLength) && totalLength > 0) ||
		!(std::isfinite(distBetweenArcLength_) && distBetweenArcLength_ > 0) ||
		!(std::isfinite(distBetweenArcLengthEpsilon_) && distBetweenArcLengthEpsilon_ > 0) ||
		!(totalLength / distBetweenArcLength_ <= MAX_INTERVALS))
	{
		ROS_ERROR_STREAM("sample_trajectory : can't sample, endTime = " << endTime
				<< " totalLength = " << totalLength
				<< " distBetweenArcLength = " << distBetweenArcLength_
				<< " epsilon = " << distBetweenArcLengthEpsilon_);
		return false;
	}
	// Spreading the length evenly over the steps avoids a tiny last step.
	// Short paths get a smaller step so there are always at least 5 samples.
	intervals = std::max(static_cast<size_t>(std::ceil(totalLength / distBetweenArcLength_)), static_cast<size_t>(4));
	step = totalLength / intervals;
	// Keeping the tolerance well under half a step means neighboring samples
	// can't end up at the same place
	tolerance = std::min(static_cast<T>(distBetweenArcLengthEpsilon_), step / static_cast<T>(4));
	return true;
}

// Find the time at which the arc length spline reaches each target distance.
// This is Newton's method, using the slope of the spline, kept inside a
// bracket [low, high] with position(low) < target < position(high). A step
// which leaves the bracket (the slope is 0 when starting or ending at rest)
// is replaced with a bisection. Until an upper bound is found, the previous
// time step limits how far ahead to look.
template<class T>
bool SampleTrajectoryImpl<T>::subdivideRange(std::vector<T> &equalArcLengthTimes,
											 std::vector<T> &equalArcLengthPositions,
											 const ArcLengthTrajectory<T> &arcLengthTrajectory,
											 size_t begin,
											 size_t end,
											 T endTime,
											 size_t intervals,
											 T step,
											 T tolerance) const
{
	constexpr size_t MAX_NEWTON_ITERATIONS = 16; // bisect only after this
	constexpr size_t MAX_ITERATIONS = 100;

	T prevTime = 0;
	T timeStep = endTime / intervals;
	SegmentState<T> state;
	state.position = 0;
	state.velocity = 0;
	for (size_t i = begin; i < end; i++)
	{
		const T target = i * step;
		const T prevPosition = state.position;
		T low = prevTime;
		T high = endTime;
		// Guess the same time step as last time
		T time = (i == begin) ? endTime * i / intervals : prevTime + timeStep;
		if (!(time > low && time < high))
		{
			time = (low + high) / static_cast<T>(2);
		}

		for (size_t iter = 0; ; iter++)
		{
			if (trajectory_interface::sample(arcLengthTrajectory[0], time, state) == arcLengthTrajectory[0].cend())
			{
				ROS_ERROR_STREAM("sample_trajectory : could not sample arc length at time " << time);
				return false;
			}
			const T delta = target - state.position;
			if (std::fabs(delta) <= tolerance || iter >= MAX_ITERATIONS)
			{
				break;
			}

			if (delta > 0)
			{
				low = time;
			}
			else
			{
				high = time;
			}
			T next = time + delta / state.velocity;
			T limit = high;
			T fallback = (low + high) / static_cast<T>(2);
			if (high == endTime)
			{
				limit = std::min(high, low + static_cast<T>(2) * timeStep);
				fallback = std::min(fallback, low + timeStep);
			}
			if (iter >= MAX_NEWTON_ITERATIONS)
			{
				next = (low + high) / static_cast<T>(2);
			}
			else if (!(next > low && next < limit))
			{
				next = fallback;
			}
			// Bracket is down to adjacent floating point values
			if (!(next > low && next < high))
			{
				break;
			}
			time = next;
		}

		if (!(time > prevTime && state.position > prevPosition))
		{
			ROS_ERROR_STREAM("sample_trajectory : arc length search failed at distance " << target);
			return false;
		}
		equalArcLengthTimes[i] = time;
		equalArcLengthPositions[i] = state.position;
		timeStep = time - prevTime;
		prevTime = time;
	}
	return true;
}

template class SampleTrajectoryImpl<double>;
//template class SampleTrajectoryImpl<float>;
