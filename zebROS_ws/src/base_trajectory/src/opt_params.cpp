#include <limits>
#include "base_trajectory/opt_params.h"

// Optimization parameters - these are deltas added to
// the original guess for the spline generation used
// to improve the overall cost of following the spline
template <class T>
OptParams<T>::OptParams(T minOffX, T maxOffX, T minOffY, T maxOffY)
	: minOffX_(minOffX)
	, maxOffX_(maxOffX)
	, minOffY_(minOffY)
	, maxOffY_(maxOffY)
{
}

// Use to enable optimization of endpoint velocity vector
template <class T>
void OptParams<T>::setDeltaV(T magnitude, T minDirection, T maxDirection)
{
	deltaVMagnitude_ = magnitude;
	minDeltaVDirection_ = minDirection;
	maxDeltaVDirection_ = maxDirection;
}

// True if the endpoint velocity comes from the
// optimizer rather than from the path request
template <class T>
bool OptParams<T>::optimizeDeltaV(void) const
{
	return deltaVMagnitude_ > 0;
}

// Force length var ranges to be +/- 0 from
// the current value. Used to disable optimization
// of these vars for start and end points since they
// don't apply
template <class T>
void OptParams<T>::clearLengthLimits(void)
{
	minLengthScale_ = lengthScale_;
	maxLengthScale_ = lengthScale_;
	clearRotationLengthLimits();
}

template <class T>
void OptParams<T>::clearRotationLengthLimits(void)
{
	minRotLengthScale_ = rotLengthScale_;
	maxRotLengthScale_ = rotLengthScale_;
}

template <class T>
T &OptParams<T>::operator[] (size_t index)
{
	if (index == 0) // posX_
	{
		return posX_;
	}
	if (index == 1) // posX_
	{
		return posY_;
	}
	if (index == 2) // lengthScale_
	{
		return lengthScale_;
	}
	if (index == 3) // deltaVDirection_
	{
		return deltaVDirection_;
	}
	if (index == 4) // rotLengthScale_
	{
		return rotLengthScale_;
	}

	throw std::out_of_range ("out of range in OptParams operator[]");
	return posX_;
}

template <class T>
const T& OptParams<T>::operator[] (size_t index) const
{
	if (index == 0) // posX_
	{
		return posX_;
	}
	if (index == 1) // posX_
	{
		return posY_;
	}
	if (index == 2) // lengthScale_
	{
		return lengthScale_;
	}
	if (index == 3) // deltaVDirection_
	{
		return deltaVDirection_;
	}
	if (index == 4) // rotLengthScale_
	{
		return rotLengthScale_;
	}
	throw std::out_of_range ("out of range in OptParams operator[]");
	return posX_;
}

template <class T>
bool OptParams<T>::doNotOptimize(size_t index) const
{
	if (index == 0) // posX_
	{
		return minOffX_ >= maxOffX_;
	}
	if (index == 1) // posX_
	{
		return minOffY_ >= maxOffY_;
	}
	if (index == 2) // lengthScale_
	{
		return minLengthScale_ >= maxLengthScale_;
	}
	if (index == 3) // deltaVDirection_
	{
		return minDeltaVDirection_ >= maxDeltaVDirection_;
	}
	if (index == 4) // rotLengthScale_
	{
		return minRotLengthScale_ >= maxRotLengthScale_;
	}

	throw std::out_of_range ("out of range in OptParams doNotOptimize");
	return false;
}

template <class T>
T OptParams<T>::getLowerLimit(size_t index) const
{
	if (index == 0) // posX_
	{
		return minOffX_;
	}
	if (index == 1) // posX_
	{
		return minOffY_;
	}
	if (index == 2) // lengthScale_
	{
		return minLengthScale_;
	}
	if (index == 3) // deltaVDirection_
	{
		return minDeltaVDirection_;
	}
	if (index == 4) // rotLengthScale_
	{
		return minRotLengthScale_;
	}

	throw std::out_of_range ("out of range in OptParams getLowerLimit");
	return std::numeric_limits<T>::quiet_NaN();
}

template <class T>
T OptParams<T>::getUpperLimit(size_t index) const
{
	if (index == 0) // posX_
	{
		return maxOffX_;
	}
	if (index == 1) // posX_
	{
		return maxOffY_;
	}
	if (index == 2) // lengthScale_
	{
		return maxLengthScale_;
	}
	if (index == 3) // deltaVDirection_
	{
		return maxDeltaVDirection_;
	}
	if (index == 4) // rotLengthScale_
	{
		return maxRotLengthScale_;
	}

	throw std::out_of_range ("out of range in OptParams getUpperLimit");
	return std::numeric_limits<T>::quiet_NaN();
}


// Syntax to let callers use the values in this
// object as if they were an array. Since the optimizer
// loops over all member vars, this turns the code
// in there into a simple for() loop
template <class T>
size_t OptParams<T>::size(void) const
{
	return 5;
}

template <class T>
T OptParams<T>::regularizationCost(T lambda) const
{
	T cost{0};

	cost += (posX_ - initialPosX_) * (posX_ - initialPosX_);
	cost += (posY_ - initialPosY_) * (posY_ - initialPosY_);
	cost += (lengthScale_ - initialLengthScale_) * (lengthScale_ - initialLengthScale_);
	cost += (rotLengthScale_ - initialRotLengthScale_) * (rotLengthScale_ - initialRotLengthScale_);
	cost += (deltaVDirection_ - initialDeltaVDirection_) * (deltaVDirection_ - initialDeltaVDirection_);
	cost *= static_cast<T>(size()) * lambda;

	return cost;
}

template class OptParams<double>;
template class OptParams<float>;

template <class T>
std::ostream& operator<< (std::ostream& stream, const OptParams<T> &optParams)
{
	stream << "posX_:" << optParams.posX_;
	stream << " (" << optParams.minOffX_;
	stream << ", " << optParams.maxOffX_;
	stream << ") ";
	stream << " posY_:" << optParams.posY_;
	stream << " (" << optParams.minOffY_;
	stream << ", " << optParams.maxOffY_;
	stream << ") ";
	stream << " lengthScale_:" << optParams.lengthScale_;
	stream << " (" << optParams.maxLengthScale_;
	stream << ", " << optParams.minLengthScale_;
	stream << ") ";
	stream << " rotLengthScale_:" << optParams.rotLengthScale_;
	stream << " (" << optParams.maxRotLengthScale_;
	stream << ", " << optParams.minRotLengthScale_;
	stream << ") ";
	stream << " deltaVMagnitude_:" << optParams.deltaVMagnitude_;
	stream << " deltaVDirection_:" << optParams.deltaVDirection_;
	stream << " (" << optParams.maxDeltaVDirection_;
	stream << ", " << optParams.minDeltaVDirection_;
	stream << ") ";
	return stream;
}

template std::ostream& operator<< (std::ostream& stream, const OptParams<double> &optParams);
//template std::ostream& operator<< (std::ostream& stream, const OptParams<float> &optParams);
