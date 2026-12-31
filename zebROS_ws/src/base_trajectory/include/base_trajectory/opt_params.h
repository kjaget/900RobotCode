// Container for storing and modifying path generation optimization parameters
#pragma once
#include <iostream>

// Optimization parameters - these are deltas added to
// the original guess for the spline generation used
// to improve the overall cost of following the spline
template <class T>
class OptParams
{
public:
	T posX_{initialPosX_}; // offset from requested waypoint in x and y
	T minOffX_{0};
	T maxOffX_{0};

	T posY_{initialPosY_};
	T minOffY_{0};
	T maxOffY_{0};

	// These control the curvature vs. velocity at waypoints.
	// The scales are multiples of the distance (or rotation) to
	// the closest neighboring waypoint, so they work for any waypoint
	// spacing and any direction of rotation.
	T lengthScale_{initialLengthScale_};
	T minLengthScale_{0.02};
	T maxLengthScale_{1.5};

	T rotLengthScale_{initialRotLengthScale_};
	T minRotLengthScale_{0};
	T maxRotLengthScale_{1.5};

	// Last waypoint velocity vector, in m/s and radians. The magnitude is
	// fixed, only the direction is optimized. 0 magnitude means not used
	T deltaVMagnitude_{0};

	T deltaVDirection_{initialDeltaVDirection_};
	T minDeltaVDirection_{0};
	T maxDeltaVDirection_{0};

	OptParams() = default;
	OptParams(T minOffX, T maxOffX, T minOffY, T maxOffY);

	T &operator[] (size_t index);
	const T& operator[] (size_t index) const;

	void setDeltaV(T magnitude, T minDirection, T maxDirection);
	bool optimizeDeltaV(void) const;

	void clearLengthLimits(void);
	void clearRotationLengthLimits(void);

	bool doNotOptimize(size_t index) const;

	T getLowerLimit(size_t index) const;
	T getUpperLimit(size_t index) const;

	// Syntax to let callers use the values in this
	// object as if they were an array. Since the optimizer
	// loops over all member vars, this turns the code
	// in there into a simple for() loop
	size_t size(void) const;

	T regularizationCost(T lambda) const;

private:

	template <class X>
	friend std::ostream& operator<< (std::ostream& stream, const OptParams<X> &optParams);
	static constexpr T initialPosX_{0}; // offset from requested waypoint in x and y
	static constexpr T initialPosY_{0};
	static constexpr T initialLengthScale_{0.5};       // These control the curvature vs. velocity at waypoints
	static constexpr T initialRotLengthScale_{0.5};
	static constexpr T initialDeltaVDirection_{0};
};

template <class T>
std::ostream& operator<< (std::ostream& stream, const OptParams<T> &optParams);

