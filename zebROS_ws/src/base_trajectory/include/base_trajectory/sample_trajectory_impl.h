#ifndef INC_SAMPLE_TRAJECTORY_IMPL_
#define INC_SAMPLE_TRAJECTORY_IMPL_

#include "spline_util/spline_util.h"

template <class T>
class SampleTrajectoryImpl
{
	public:
		SampleTrajectoryImpl(double distBetweenArcLength, double distBetweenArcLengthEpsilon);
		virtual ~SampleTrajectoryImpl() = default;
		virtual bool sample(std::vector<T> &equalArcLengthTimes,
				std::vector<T> &equalArcLengthPositions,
				std::vector<SegmentState<T>> &xStates,
				std::vector<SegmentState<T>> &yStates,
				std::vector<SegmentState<T>> &thetaStates,
				const XYTTrajectory<T> &trajectory,
				const ArcLengthTrajectory<T> &arcLengthTrajectory) = 0;

		virtual void setDistBetweenArcLengths(double distBetweenArcLength);
		virtual void setDistBetweenArcLengthEpsilon(double distBetweenArcLengthEpsilon);
		virtual double getDistBetweenArcLengths() const;
		virtual double getDistBetweenArcLengthEpsilon() const;

	protected:
		// Split the arc length into equal steps no longer than distBetweenArcLength_,
		// with at least 4 of them. Sample i is at distance i * step, sample
		// intervals is at the end. Returns false for unusable input.
		bool getSampleSpacing(const ArcLengthTrajectory<T> &arcLengthTrajectory,
							  T &endTime,
							  T &totalLength,
							  size_t &intervals,
							  T &step,
							  T &tolerance) const;
		// Fill in times and positions for samples [begin, end), none of which
		// may be the first or last sample of the path
		bool subdivideRange(std::vector<T> &equalArcLengthTimes,
							std::vector<T> &equalArcLengthPositions,
							const ArcLengthTrajectory<T> &arcLengthTrajectory,
							size_t begin,
							size_t end,
							T endTime,
							size_t intervals,
							T step,
							T tolerance) const;

		double distBetweenArcLength_;
		double distBetweenArcLengthEpsilon_;
};

#endif


