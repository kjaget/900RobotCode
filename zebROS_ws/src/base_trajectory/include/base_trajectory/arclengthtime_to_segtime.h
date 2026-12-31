#ifndef INC_ARCHLEGTHTIME_TO_SEGTIME_H_
#define INC_ARCHLEGTHTIME_TO_SEGTIME_H_

#include <algorithm>
#include <cmath>
#include <vector>

// Each spline segment is subdivided into multiple smaller arcs,
// picked such that these smaller arcs can be reasonably approximated
// by straight lines.  This function converts from an arc length
// fractional time into an integer segment time. The conversion is relatively
// simple except for the end condition...
template <class T>
size_t arcLengthTimeToSegTime(const std::vector<T> &equalArcLengthTimes, size_t i)
{
	// trajectory segments are still arbitrary times, each 1 unit long.
	// Thus, times 0 .. 0.99999 will be in segment 0, 1 .. 1.99999 in seg 1, and so on
	// The exception is the end time (the last entry) - it is at the end of the
	// last segment rather than the start of a new one
	if (!(equalArcLengthTimes[i] > 0))
		return 0;
	const size_t seg = std::floor(equalArcLengthTimes[i]);
	const size_t lastSeg = std::ceil(equalArcLengthTimes.back()) - 1;
	return std::min(seg, lastSeg);
}

#endif
