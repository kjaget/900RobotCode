// base_trajectory.cpp
// Generates a spline-based path connecting input waypoints
// Implements an algorithm similar to that found in
// http://www2.informatik.uni-freiburg.de/~lau/students/Sprunk2008.pdf
// http://www2.informatik.uni-freiburg.de/~lau/paper/lau09iros.pdf
// http://ais.informatik.uni-freiburg.de/teaching/ws09/robotics2/projects/mr2-p6-paper.pdf
//
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <angles/angles.h>
#include <costmap_2d/costmap_2d_ros.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/transform_listener.h>

#include <nlopt.hpp>

#include "base_trajectory_msgs/GenerateSpline.h"
#include "base_trajectory/arclengthtime_to_segtime.h"
#include "base_trajectory/kinematic_constraints.h"
#include "base_trajectory/matlab_printer.h"
#include "base_trajectory/message_filter.h"
#include "base_trajectory/obstacle_calculator.h"
#include "base_trajectory/opt_params_list.h"
#include "base_trajectory/sample_trajectory_impl_cpu.h"
#include "ddynamic_reconfigure/ddynamic_reconfigure.h"
#include "spline_util/spline_util.h"
#include "nav_msgs/Path.h"

// Uncomment to generate Matlab scripts which create a movie of the
// optimization process - one frame per improved path cost
//#define WRITE_OPTIMIZATION_MOVIE

using TrajectoryPointType = double;

// Various tuning paramters - will be read as params
// and exposed as dynamic reconfigure options
//
// Used for determining arclength vs. time function.  This is the
// maximum allowed error reported from the simpson's rule approximation
// of the segment. Segments with errors greater than this are subdivided
// and each subsegment's length is evaluated separetely, leading to a
// more accurate approximation
double segLengthEpsilon;

// Used to generate equally-spaced points along the entire
// arclength of the x-y spline.  Points are spaced
// distBetweenArcLengths apart, +/- distBetweenArcLengthEpsilon
double distBetweenArcLengths; // 3 cm
double distBetweenArcLengthEpsilon; // 2.5 mm

// Similar to the above vars, but used when publishing the final path
// results rather than for the internal calcs during optimization
double pathDistBetweenArcLengths; // 30 cm
double pathDistBetweenArcLengthsEpsilon; // 1 cm

// NLOPT optimization parameters. Stop once a step changes the cost
// (seconds, plus penalties) or all of the optimization parameters by less
// than the tolerance, or after running for the max time (seconds)
double optimizationTolerance;
double optimizationMaxTime;

// Multipler for param regularization cost - the higher this is,
// the more the optimizer will prefer paths with opt params closer to
// their starting values rather than paths with lower times
double regularizationLambda;

// Robot limits for evaluating path cost
double driveBaseRadius;
KinematicConstraints<TrajectoryPointType> kinematicConstraints;

MessageFilter messageFilter(true);
bool writeMatlabFiles{false};

std::shared_ptr<costmap_2d::Costmap2DROS> costmap{nullptr};
std::string pathFrameID;
std::unique_ptr<tf2_ros::Buffer>            tfBuffer;
std::unique_ptr<tf2_ros::TransformListener> tfListener;

std::unique_ptr<ObstacleCalculator<TrajectoryPointType>> obstacleCalculator;

template <class T, size_t O>
void printTrajectory(const Trajectory<T, O> &trajectory, const std::vector<std::string> &jointNames)
{
	// Prevent spending time generating messages which are never actually printed
	if (!messageFilter.isEnabled())
	{
		return;
	}
	const size_t n_joints = jointNames.size();
	for (size_t seg = 0; seg < trajectory[0].size(); seg++)
	{
		for (size_t joint = 0; joint < n_joints; joint++)
		{
			ROS_INFO_STREAM("joint = " << jointNames[joint] << " seg = " << seg <<
			                " start_time = " << trajectory[joint][seg].startTime() <<
			                " end_time = " << trajectory[joint][seg].endTime());
			const auto &coefs = trajectory[joint][seg].getCoefs();

			std::stringstream s;
			s << "coefs ";
			for (size_t i = 0; i < coefs.size(); ++i)
			{
				s << coefs[i] << " ";
			}
			ROS_INFO_STREAM(s.str());
		}
	}
}

// Figure out how far a wheel has to move linearly
// to produce the requested rotation. This is to
// make sure all 3 dimensions of motion are using
// the same units.
// This also works for velocities
template <class T>
T rotationToLinear(const T radians)
{
	// A wheel facing diagonally will produce 2pi radians of
	// robot rotation after moving linearly in a circle of
	// 2*wheelbase_radius * pi.
	// Canceling out 2 pi :
	// 1 radian rotation = 1 wheelbase_radius linear meters
	return driveBaseRadius * radians;
}

// Path length (or speed) including rotation. The drive wheels have to cover
// the linear motion plus the motion needed to turn the robot, and in the
// worst case both point the same way for one of the wheels. That means
// limiting this to the max speed of a wheel makes rotation use up some of the
// speed available for x-y motion, while leaving full speed in any
// direction if the robot isn't turning. It also gives turning in place a length.
template <class T>
T combinedLength(const T x, const T y, const T radians)
{
	return sqrt(x * x + y * y) + fabs(rotationToLinear(radians));
}

// Transform the x,y, theta values encoded in positions using
// the transformStamped passed in as the second argument
bool transformTrajectoryPoint(std::vector<double> &positions,
                              const geometry_msgs::TransformStamped &transformStamped)
{

	geometry_msgs::Pose pose;

	ROS_INFO_STREAM("From pose " << positions[0] << ", " << positions[1] << ", " << positions[2] << " in source frame");
	pose.position.x = positions[0];
	pose.position.y = positions[1];
	pose.position.z = 0;
	tf2::Quaternion quaternion;
	quaternion.setRPY(0,0,positions[2]);
	pose.orientation = tf2::toMsg(quaternion);

	tf2::doTransform(pose, pose, transformStamped);
	positions[0] = pose.position.x;
	positions[1] = pose.position.y;
	const tf2::Quaternion poseQuat(pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w);
	double roll;
	double pitch;
	tf2::Matrix3x3(poseQuat).getRPY(roll, pitch, positions[2]);

	ROS_INFO_STREAM("  To pose " << positions[0] << ", " << positions[1] << ", " << positions[2] << " in target frame ");
	return true;
}

// Get the transform which takes coordinates in sourceFrame into targetFrame.
// An empty frame name, or matching names, give the identity transform
bool lookupFrameTransform(geometry_msgs::TransformStamped &transformStamped,
                          const std::string &targetFrame,
                          const std::string &sourceFrame,
                          const ros::Time &stamp)
{
	transformStamped = geometry_msgs::TransformStamped();
	transformStamped.header.stamp = stamp;
	transformStamped.header.frame_id = targetFrame;
	transformStamped.child_frame_id = sourceFrame;
	transformStamped.transform.rotation.w = 1;
	if (sourceFrame.empty() || targetFrame.empty() || (sourceFrame == targetFrame))
	{
		return true;
	}

	try
	{
		transformStamped = tfBuffer->lookupTransform(targetFrame, sourceFrame, stamp, ros::Duration(0.25));
	}
	catch(const tf2::TransformException &ex)
	{
		ROS_ERROR_STREAM("base_trajectory : Error getting transform from " << sourceFrame << " to " << targetFrame << " : " << ex.what());
		return false;
	}
	return true;
}

// Rotate the x-y part of a velocity or acceleration by the rotation
// in transformStamped. Theta rates are unchanged
void rotateTrajectoryVector(std::vector<double> &vector,
                            const geometry_msgs::TransformStamped &transformStamped)
{
	if (vector.size() < 2)
	{
		return;
	}
	const double yaw = tf2::getYaw(transformStamped.transform.rotation);
	const double x = vector[0];
	const double y = vector[1];
	vector[0] = x * cos(yaw) - y * sin(yaw);
	vector[1] = x * sin(yaw) + y * cos(yaw);
}


// 2nd derivative at the start and at the end of a cubic bezier
// spline connecting A to B. Names match the notation in the paper
template <class T>
T cubicStartAcceleration(const SegmentState<T> &A, const SegmentState<T> &B)
{
	return -6.0 * A.position - 4.0 * A.velocity - 2.0 * B.velocity + 6.0 * B.position;
}

template <class T>
T cubicEndAcceleration(const SegmentState<T> &A, const SegmentState<T> &B)
{
	return 6.0 * A.position + 2.0 * A.velocity + 4.0 * B.velocity - 6.0 * B.position;
}

// Set the spline tangent for a waypoint with a requested velocity.
// The velocity is in m/s and rad/s, but the tangent is a change in position
// per unit of spline time, and each spline segment is always 1 unit long no
// matter how long it takes to drive. So only use the direction
// of the request (including the ratio between x-y motion and rotation) and get the
// magnitude from distance * lengthScale. The requested speed is applied later on, while
// generating the velocity profile.
// A slow robot can change direction almost immediately, so don't make the tangent any
// longer than needed. The curvature at the waypoint is at most about
// 6 * distance / length^2, so this is the length which keeps speed^2 * curvature
// under the centripetal acceleration limit. Otherwise a few cm/sec of odometry noise
// would bend the path as much as moving at full speed does. Treat anything slower than
// STOPPED_SPEED as not moving for the same reason.
// Points which also have accelerations are used as is
template <class T, size_t Joints>
void setRequestedTangent(const trajectory_msgs::JointTrajectoryPoint &point,
						 const T distance,
						 const T lengthScale,
						 std::array<SegmentState<T>, Joints> &state)
{
	T scale = 1.0;
	if (point.accelerations.empty())
	{
		const T speed = combinedLength<T>(point.velocities[0], point.velocities[1], point.velocities[2]);
		constexpr T STOPPED_SPEED = 0.05; // m/s
		const T maxLength = speed * sqrt(static_cast<T>(6.0) * distance / kinematicConstraints.globalKinematics().getMaxCentAccel());
		scale = (speed > STOPPED_SPEED) ? (std::min(distance * lengthScale, maxLength) / speed) : 0.0;
	}
	for (size_t i = 0; i < Joints; i++)
	{
		state[i].velocity = point.velocities[i] * scale;
	}
}

// Straight line connecting two waypoints
template <class T>
struct WaypointLine
{
	WaypointLine(const std::array<SegmentState<T>, 3> &p1, const std::array<SegmentState<T>, 3> &p2)
		: length(hypot(p2[0].position - p1[0].position, p2[1].position - p1[1].position))
		, rotation(p2[2].position - p1[2].position)
		, combined(length + fabs(rotationToLinear(rotation)))
	{
		// Leave direction at 0,0 if both points are at the same location
		if (length > 0)
		{
			dirX = (p2[0].position - p1[0].position) / length;
			dirY = (p2[1].position - p1[1].position) / length;
		}
	}
	T length;   // x-y distance
	T rotation;
	T combined; // x-y distance plus the wheel motion needed for the rotation
	T dirX{0};  // unit vector from p1 to p2
	T dirY{0};
};

// Generate a spline which hits the positions / velocities / accelerations
// defined in points + optParams, and return the trajectory in
// trajectory
template <class T>
bool generateSpline(const std::vector<trajectory_msgs::JointTrajectoryPoint> &points,
					const OptParamsList<T> &optParams,
					const std::vector<std::string> &jointNames,
					XYTTrajectory<T> &trajectory)
{
	std::vector<InitSplinePoints<T, 3>> initSplinePoints(points.size());

	// x, y, theta position/velocity/acceleration
	const size_t nJoints = jointNames.size();

	// Offset x and y by the amount determined by the optimizer
	// Paper says to make the coord system based off the
	// tangent direction (perp & parallel to tangent)
	// We'll see if that makes a difference
	for (size_t i = 0; i < points.size(); i++)
	{
		initSplinePoints[i].time_from_start = points[i].time_from_start.toSec();
		initSplinePoints[i].state[0].position = points[i].positions[0] + optParams[i].posX_;
		initSplinePoints[i].state[1].position = points[i].positions[1] + optParams[i].posY_;
		initSplinePoints[i].state[2].position = points[i].positions[2];
		//points[i].positions[0] += optParams[i].posX_;
		//points[i].positions[1] += optParams[i].posY_;
	}

	// Auto - generate velocities and accelerations for splines
	// based on a simple heuristic. This is becoming less simple
	// by the moment.
	// Velocities of intermediate points are tangent
	// to the bisection of the angle between the incoming
	// and outgoing line segments.
	// Length of the tangent is a multiple of the min distance to either
	// previous or next waypoint. It gets shorter the sharper the turn is, down
	// to 0 for a path which reverses direction.
	// See http://www2.informatik.uni-freiburg.de/~lau/students/Sprunk2008.pdf
	// sectopm 4.1.1 and
	// http://ais.informatik.uni-freiburg.de/teaching/ws09/robotics2/projects/mr2-p6-paper.pdf
	// section 3.2 (equation 2 & 3) for details
	//
	WaypointLine<T> prevLine(initSplinePoints[0].state, initSplinePoints[1].state);
	setRequestedTangent(points[0], prevLine.combined, optParams[0].lengthScale_, initSplinePoints[0].state);

	for (size_t i = 1; i < (points.size() - 1); i++)
	{
		auto &state = initSplinePoints[i].state;
		const WaypointLine<T> currLine(state, initSplinePoints[i + 1].state);

		// Don't overwrite requested input velocities
		if (points[i].velocities.size() >= nJoints)
		{
			setRequestedTangent(points[i], std::min(prevLine.combined, currLine.combined), optParams[i].lengthScale_, state);
		}
		else
		{
			// Adding a scaling factor here controlling the velocity
			// at the waypoints.  Bigger ==> curvier path with
			// higher speeds.  Smaller ==> tigher turns to stay
			// closer to straight paths.
			const T length = std::min(prevLine.length, currLine.length) * optParams[i].lengthScale_;
			state[0].velocity = length * (prevLine.dirX + currLine.dirX) / 2.0;
			state[1].velocity = length * (prevLine.dirY + currLine.dirY) / 2.0;

			// Same idea in 1-D for rotation. Keep turning through the waypoint only if
			// the rotation continues in the same direction. Otherwise this is the
			// furthest the robot turns, so going past it would be a wobble.
			T rotLength = 0.0;
			if (prevLine.rotation * currLine.rotation > 0)
			{
				rotLength = (fabs(prevLine.rotation) < fabs(currLine.rotation)) ? prevLine.rotation : currLine.rotation;
			}
			state[2].velocity = rotLength * optParams[i].rotLengthScale_;
		}

		// Update for next step
		prevLine = currLine;
	}

	auto &endState = initSplinePoints.back().state;
	const auto &endOptParams = optParams.back();
	if (endOptParams.optimizeDeltaV())
	{
		// Optimizer picks the final velocity. deltaVDirection_ is relative to the
		// direction from the 2nd to last to the last point.  Like any other
		// velocity, only the direction matters here
		const T angle = atan2(prevLine.dirY, prevLine.dirX) + endOptParams.deltaVDirection_;
		const T length = prevLine.length * endOptParams.lengthScale_;
		endState[0].velocity = length * cos(angle);
		endState[1].velocity = length * sin(angle);
		endState[2].velocity = 0;
	}
	else
	{
		setRequestedTangent(points.back(), prevLine.combined, endOptParams.lengthScale_, endState);
	}

	// Guess for acceleration term is explained in
	// http://www2.informatik.uni-freiburg.de/~lau/students/Sprunk2008.pdf
	// section 4.2.1.  Basically, pretend there are cubic splines
	// (bezier splines in this case) between two points.  These are splines
	// which just connect the two points, and use the velocity at
	// those points calculated above.  This gives reasonable curvature along
	// the path between the two points. Taking the
	// weighted average of the 2nd derivatives of the pretend cubic
	// splines at the given point, and using that to generate
	// a quintic spline does a reasonable job of preserving
	// smoothness while also making the curve continuous.
	//
	// First and last point don't have a prev / next point
	// to connect to, so just grab the 2nd derivitave off
	// the point they are adjacent to
	//
	// For interior points, weight the average of the
	// 2nd derivative of each of the pretend cubic
	// splines and use them as the acceleration for
	// the to-be-generated quintic spline.
	const size_t last = points.size() - 1;
	for (size_t i = 0; i <= last; i++)
	{
		auto &state = initSplinePoints[i].state;

		// Don't overwrite requested input accelerations
		if (points[i].accelerations.size() >= nJoints)
		{
			for (size_t j = 0; j < nJoints; j++)
			{
				state[j].acceleration = points[i].accelerations[j];
			}
			continue;
		}
		if (i == 0)
		{
			for (size_t j = 0; j < nJoints; j++)
			{
				state[j].acceleration = cubicStartAcceleration(state[j], initSplinePoints[1].state[j]);
			}
			continue;
		}
		if (i == last)
		{
			for (size_t j = 0; j < nJoints; j++)
			{
				state[j].acceleration = cubicEndAcceleration(initSplinePoints[last - 1].state[j], state[j]);
			}
			continue;
		}

		// Weighting factors. These keep long segments from deforming short ones. Do
		// this separately for x-y and rotation. Otherwise, e.g. a long drive
		// followed by a turn in place would push the robot sideways while it turns.
		const WaypointLine<T> ab(initSplinePoints[i - 1].state, state);
		const WaypointLine<T> bc(state, initSplinePoints[i + 1].state);
		// Everything is 0 if all 3 points are in the same place, so the weight doesn't matter
		const auto weight = [](const T dab, const T dbc) { return ((dab + dbc) > 0) ? (dbc / (dab + dbc)) : 0.5; };
		const T xyAlpha = weight(ab.length, bc.length);
		const T rotAlpha = weight(fabs(ab.rotation), fabs(bc.rotation));

		for (size_t j = 0; j < nJoints; j++)
		{
			const T alpha = (j < 2) ? xyAlpha : rotAlpha;
			state[j].acceleration = alpha * cubicEndAcceleration(initSplinePoints[i - 1].state[j], state[j]) +
									(1.0 - alpha) * cubicStartAcceleration(state[j], initSplinePoints[i + 1].state[j]);
		}
	}

	//ROS_WARN_STREAM("----  trajectory---- ");
	if (!initSpline(trajectory, initSplinePoints))
	{
		return false;
	}

	printTrajectory(trajectory, jointNames);
	//ROS_WARN_STREAM("----  trajectory---- ");
	return true;
}

template <class T>
T distSquared(const std::array<T, 2> &v, const std::array<T, 2> &w)
{
	return ((v[0] - w[0]) * (v[0] - w[0])) + ((v[1] - w[1]) * (v[1] - w[1]));
}

template <class T>
T distSquared(const T px, const T py, const std::array<T, 2> &w)
{
	return ((px - w[0]) * (px - w[0])) + ((py - w[1]) * (py - w[1]));
}

template <class T>
// Minimum distance between segment vw and point (p1, p2)
T pointToLineSegmentDistance(const std::array<T, 2> &v, const std::array<T, 2> &w,
		T px, T py)
{
	const auto l2 = distSquared(v, w);
	if (l2 == static_cast<T>(0.0))
	{
		return sqrt(distSquared(px, py, v));   // v == w case, distance to single point
	}
	// Consider the line extending the segment, parameterized as v + t (w - v).
	// We find projection of point p onto the line.
	// It falls where t = [(p-v) . (w-v)] / |w-v|^2
	// We clamp t from [0,1] to handle points outside the segment vw.
	const auto t = std::max(static_cast<T>(0.0),
			std::min(static_cast<T>(1.0), ((px - v[0]) * (w[0] - v[0]) + (py - v[1]) * (w[1] - v[1])) / static_cast<T>(l2)));
	const auto projectionX = v[0] + t * (w[0] - v[0]);
	const auto projectionY = v[1] + t * (w[1] - v[1]);
	return hypot(px - projectionX, py - projectionY);
}

// Rate of change of path length vs. spline time, for a time inside segment seg.
// This is the function which is integrated to get the length of the path.
template <class T, size_t O>
T sampleLengthDot(const Trajectory<T, O> &trajectory, const size_t seg, const T time)
{
	T xDot;
	T yDot;
	T oDot;
	trajectory[0][seg].sampleVelocity(time, xDot);
	trajectory[1][seg].sampleVelocity(time, yDot);
	trajectory[2][seg].sampleVelocity(time, oDot);
	return combinedLength(xDot, yDot, oDot);
}

// Use Simpson's rule to estimate arc length over a period of
// time given the rate of change of the length at the start, middle and end
template <class T>
T simpsonsRule(const T periodT, const T startDot, const T midDot, const T endDot)
{
	return periodT / 6.0 * (startDot + 4.0 * midDot + endDot);
}

// Recursive function to get arc length of x/y/rotation path using
// subdivision.
// Basic algorithm breaks the time period into two halves. If the
// estimated length of the two halves is close enough to the length
// estimated for the full period, assume the algorithm
// has converged and keep that result (use the two halves since they're
// likely more accurate).
// If the halves are too far off from the total length
// recursively call the function on the first and second halves.
// All of the times have to be inside spline segment seg.
// Adds to points, a vector of points defining the
// arclength curve
template <class T, size_t O>
bool getPathSegLength(std::vector<InitSplinePoints<T, 1>> &points,
		const Trajectory<T, O> &trajectory,
		T &totalLength,
		const size_t seg,
		const T startTime,
		const T endTime,
		const T startDot,
		const T midDot,
		const T endDot,
		const size_t depth)
{
	const T midTime = (startTime + endTime) / 2.0;
	const T halfPeriod = midTime - startTime;
	// Midpoint of each of the halves
	const T firstMidDot = sampleLengthDot(trajectory, seg, (startTime + midTime) / static_cast<T>(2.0));
	const T secondMidDot = sampleLengthDot(trajectory, seg, (midTime + endTime) / static_cast<T>(2.0));

	const T firstHalf = simpsonsRule(halfPeriod, startDot, firstMidDot, midDot);
	const T secondHalf = simpsonsRule(halfPeriod, midDot, secondMidDot, endDot);
	// Simpson's rule approximates the curve with a parabola. Without the fabs() this
	// is the length of the two halves minus the length estimated from only the start,
	// middle and end, as a sum of how far off that parabola is in the middle of each half.
	// Rotation reversing direction makes a sharp corner in the curve. There, the
	// errors of the two halves can hide each other, so add up the magnitudes instead.
	const T error = (endTime - startTime) / 3.0 *
					(fabs(firstMidDot - (3.0 * startDot + 6.0 * midDot - endDot) / 8.0) +
					 fabs(secondMidDot - (3.0 * endDot + 6.0 * midDot - startDot) / 8.0));
	if (!std::isfinite(error))
	{
		ROS_ERROR_STREAM("base_trajectory : path length is not finite between times " << startTime << " and " << endTime);
		return false;
	}

	// Always split a few times. Rotation reversing direction between two of the points
	// checked wouldn't show up in the error at all. The max depth is just a limit for unreasonable epsilon values
	constexpr size_t MIN_DEPTH = 2;
	constexpr size_t MAX_DEPTH = 10;
	if ((depth >= MAX_DEPTH) || ((depth >= MIN_DEPTH) && (error < static_cast<T>(segLengthEpsilon))))
	{
		const auto addPoint = [&](const T length, const T time, const T lengthDot)
		{
			totalLength += length;
			points.push_back(InitSplinePoints<T,1>());
			points.back().state[0].position = totalLength;
			points.back().state[0].velocity = lengthDot;
			points.back().time_from_start = time;
		};
		addPoint(firstHalf, midTime, midDot);
		addPoint(secondHalf, endTime, endDot);
		return true;
	}

	// Otherwise, split segment in half
	// and recursively calculate the length of each half.
	return getPathSegLength(points, trajectory, totalLength, seg,
							startTime, midTime,
							startDot, firstMidDot, midDot, depth + 1) &&
		   getPathSegLength(points, trajectory, totalLength, seg,
							midTime, endTime,
							midDot, secondMidDot, endDot, depth + 1);
}

template <class T>
bool getPathLength(ArcLengthTrajectory<T> &arcLengthTrajectory,
				   const XYTTrajectory<T> &trajectory)
{
	T totalLength = 0.0;

	// Start with initial position 0 at time 0
	static std::vector<InitSplinePoints<T, 1>> points;
	points.clear();
	points.push_back(InitSplinePoints<T,1>());
	points[0].state[0].position = 0.;
	points[0].state[0].velocity = sampleLengthDot(trajectory, 0, trajectory[0][0].startTime());
	points[0].time_from_start = 0.;

	// Each spline segment is a different polynomial, so handle them one at a time
	for (size_t seg = 0; seg < trajectory[0].size(); seg++)
	{
		const T startTime = trajectory[0][seg].startTime();
		const T endTime = trajectory[0][seg].endTime();
		if (!getPathSegLength(points, trajectory, totalLength, seg,
							  startTime, endTime,
							  sampleLengthDot(trajectory, seg, startTime),
							  sampleLengthDot(trajectory, seg, (startTime + endTime) / static_cast<T>(2.0)),
							  sampleLengthDot(trajectory, seg, endTime), 0))
		{
			return false;
		}
	}

	// Roundoff error leaves a tiny length even if all of the points are at the same place
	constexpr T MIN_PATH_LENGTH = 1.0e-9;
	if (totalLength < MIN_PATH_LENGTH)
	{
		ROS_ERROR_STREAM("base_trajectory : path has no length, all points are at the same position and orientation");
		return false;
	}

	// Create a path between each of these length/time
	// coordinates using cubic splines to interpolate
	// between each point. The velocities are the real slopes of the
	// arc length curve. Limiting them to 3x the average slope of the intervals on
	// either side guarantees that the curve never goes backwards.
	if constexpr (ARCLENGTH_TRAJECTORY_ORDER > 1)
	{
		for (size_t i = 1; i < points.size(); i++)
		{
			const T maxSlope = 3.0 * (points[i].state[0].position - points[i - 1].state[0].position) /
							   (points[i].time_from_start - points[i - 1].time_from_start);
			points[i - 1].state[0].velocity = std::min(points[i - 1].state[0].velocity, maxSlope);
			points[i].state[0].velocity = std::min(points[i].state[0].velocity, maxSlope);
		}
	}

	//ROS_WARN_STREAM("----  arcLengthTrajectory ---- ");
	if (!initSpline(arcLengthTrajectory, points))
	{
		return false;
	}

	static const std::vector<std::string> jointNames = { "arcLength" };
	printTrajectory(arcLengthTrajectory, jointNames);
	//ROS_WARN_STREAM("----  arcLengthTrajectory ---- ");

	return true;
}

template <class T>
void pathDistanceWorker(std::vector<T> &arcSegCostsPathDistance,
						const std::vector<Kinematics<T>> &kinematics,
						const std::vector<T> &equalArcLengthTimes,
						const std::vector<T> &deltaS,
						const XYTTrajectory<T> &trajectory,
						const std::vector<SegmentState<T>> &xStates,
						const std::vector<SegmentState<T>> &yStates)
{
	// Grab positions from each of the control points on the trajectory
	// Since the trajectory is still in arbitrary-time that means every integer
	//   value of time from 0 to the last time in equalArcLengthTimes
	static std::vector<std::array<T, 2>> controlPointPositions;
	controlPointPositions.clear();
	for (size_t i = 0; i <= static_cast<size_t>(equalArcLengthTimes.back()); i++)
	{
		controlPointPositions.emplace_back(std::array<T, 2>());
		for (size_t j = 0; j <= 1; j++)
		{
			const auto it = samplePosition(trajectory[j], i, controlPointPositions[i][j]);
			if (it >= trajectory[j].cend())
			{
				ROS_ERROR_STREAM("base_trajectory : evaluateTrajectory could not sample control point state " << i);
			}
		}
	}
	arcSegCostsPathDistance.resize(equalArcLengthTimes.size());
	arcSegCostsPathDistance[0] = 0;
	for (size_t i = 1; i < equalArcLengthTimes.size(); i++)
	{
		const auto seg = arcLengthTimeToSegTime(equalArcLengthTimes, i);
		const auto xPos = xStates[i].position;
		const auto yPos = yStates[i].position;
		// Get orthogonal distance between spline position and
		// line segment connecting the corresponding waypoints
		const auto distanceToPathMidpoint =
			pointToLineSegmentDistance(controlPointPositions[seg], controlPointPositions[seg + 1], xPos, yPos);
		//ROS_INFO_STREAM_FILTER(&messageFilter, "pointToLineSegmentDistance() = " << distanceToPathMidpoint <<
		//		" p1: " << controlPointPositions[seg][0] << "," << controlPointPositions[seg][1] <<
		//		" p2: " << controlPointPositions[seg+1][0] << "," << controlPointPositions[seg+1][1] <<
		//		" x: " << xPos << " y: " << yPos);
		//
		// Add a large penalty for exceeding the distance allowed
		// for this particular part of the path. It starts at 90% of the limit and
		// increases smoothly from there, so the optimizer has a slope to follow
		// no matter how far past the limit the path is. Weighting by distance
		// travelled makes it independent of the number of samples - at the limit
		// it is 1 second per meter driven.
		constexpr T PATH_DISTANCE_COST_WEIGHT = 100.0;
		const auto excess = std::max(static_cast<T>(0.0), (distanceToPathMidpoint / kinematics[i].getPathLimitDistance()) - static_cast<T>(0.9));
		arcSegCostsPathDistance[i] = PATH_DISTANCE_COST_WEIGHT * excess * excess * deltaS[i];
	}
}

// Get the direction the robot is moving, as the rate of change of x, y and rotation (converted
// to linear distance) vs. path length. Multiplying this by the speed along
// the path gives the velocity of the robot.
// directions[i] is the average between samples i - 1 and i. The first and last
// entries are the directions at the very start and end of the path.
template <class T>
void getDirections(std::vector<std::array<T, 3>> &directions,
				   const std::vector<SegmentState<T>> &xStates,
				   const std::vector<SegmentState<T>> &yStates,
				   const std::vector<SegmentState<T>> &tStates)
{
	const size_t last = xStates.size();
	directions.resize(last + 1);
	// Returns false if there's no movement, and so no direction
	const auto setDirection = [&](const size_t i, const T dx, const T dy, const T dTheta)
	{
		constexpr T MIN_LENGTH = 1.0e-9;
		const T length = combinedLength(dx, dy, dTheta);
		if (length > MIN_LENGTH)
		{
			directions[i] = {dx / length, dy / length, rotationToLinear(dTheta) / length};
			return true;
		}
		return false;
	};
	for (size_t i = 1; i < last; i++)
	{
		if (!setDirection(i, xStates[i].position - xStates[i - 1].position,
							 yStates[i].position - yStates[i - 1].position,
							 tStates[i].position - tStates[i - 1].position))
		{
			directions[i] = (i > 1) ? directions[i - 1] : std::array<T, 3>{0, 0, 0};
		}
	}
	// The spline velocity is 0 for a path which starts or ends at rest. In
	// that case the robot can start off in any direction
	if (!setDirection(0, xStates[0].velocity, yStates[0].velocity, tStates[0].velocity))
	{
		directions[0] = directions[1];
	}
	if (!setDirection(last, xStates.back().velocity, yStates.back().velocity, tStates.back().velocity))
	{
		directions[last] = directions[last - 1];
	}
}

template <class T>
struct SegCosts
{
	std::vector<T> time;
	std::vector<T> obstacles;
	std::vector<T> pathDistance;
	std::vector<T> regularization;
};

// evaluate trajectory - inputs are spline coeffs (Trajectory), plus various kinematic constraints
//                   Creates a velocity profile bound by those constraints
//                   returns cost for the path in cost, true if the evaluation succeeds and false
//                   if it fails
//
// equalArcLengthTimes is a vector of times. Each entry is the time
// of an equally-spaced sample from arcLengthTrajectory. That is
// sample i is arclength d away from both samples i-1 and i+1 for all i.
//
// All of the arc lengths and also vTrans include rotation - see combinedLength().
// To get the actual motion of the robot at a sample from vTrans, multiply it by the
// spline velocity of x, y and theta divided by combinedLength() of those 3.
//
// points are the waypoints requested for the path. The requested velocities at the
// first and last ones are the speed at the start and end of the velocity profile.
//#define VERBOSE_EVALUATE_TRAJECTORY
template <class T>
bool evaluateTrajectory(T &cost,
						SegCosts<T> &segCosts,
						std::vector<T> &equalArcLengthTimes,
						std::vector<T> &remappedTimes,
						std::vector<T> &vTrans,
						const XYTTrajectory<T> &trajectory,
						const geometry_msgs::TransformStamped &pathToMapTransform,
						SampleTrajectoryImplCpu<T> &sampleTrajectory,
						const OptParamsList<T> &optParams,
						const std::vector<trajectory_msgs::JointTrajectoryPoint> &points)
{
	// arcLengthTrajectory takes in a time and returns the x-y-theta distance
	// traveled up to that time.
	static ArcLengthTrajectory<T> arcLengthTrajectory;
	if (!getPathLength(arcLengthTrajectory, trajectory))
	{
		ROS_ERROR_STREAM("base_trajectory_node : evaluateTrajectory -> getPathLength() failed");
		return false;
	}
	// equalArcLengthTimes will contain times that are
	// spaced equidistant along the arc length passed in
	static std::vector<T> equalArcLengthPositions;
	static std::vector<SegmentState<T>> xStates;
	static std::vector<SegmentState<T>> yStates;
	static std::vector<SegmentState<T>> tStates;
	if (!sampleTrajectory.sample(equalArcLengthTimes, equalArcLengthPositions,
								 xStates, yStates, tStates,
								 trajectory, arcLengthTrajectory))
	{
		ROS_ERROR_STREAM("evaluateTrajectory :: sample() failed");
		return false;
	}

#ifdef VERBOSE_EVALUATE_TRAJECTORY
	for (size_t i = 0; i < equalArcLengthTimes.size(); i++)
		ROS_INFO_STREAM("equalArcLength[" << i << "] : time = " << equalArcLengthTimes[i]
				<< ", position = " << equalArcLengthPositions[i]);
#endif

	// Add 0th entry so indices line up with equalArcLengthTimes
	// Starting at arclength 0
	static std::vector<T> deltaS;   // change in position along spline for each step
	deltaS.resize(equalArcLengthTimes.size());
	deltaS[0] = 0;
	for (size_t i = 1; i < equalArcLengthTimes.size(); i++)
	{
		// Save distance between prev and current position for this timestep
		// This should be nearly constant between points, but
		// get the exact value for each to be more precise
		deltaS[i] = equalArcLengthPositions[i] - equalArcLengthPositions[i-1];
#ifdef VERBOSE_EVALUATE_TRAJECTORY
		//ROS_INFO_STREAM("deltaS[" << i << "]=" << deltaS[i]);
#endif
	}

	static std::vector<std::array<T, 3>> directions;
	getDirections(directions, xStates, yStates, tStates);

	static std::vector<T> arcSegCostsObstacles;
	obstacleCalculator->calculateCosts(arcSegCostsObstacles, pathToMapTransform, xStates, yStates);

	// There's lots of sqrt(vel) followed by equations which use vel^2
	// so use an optimization where, until then end of the process,
	// vTrans is actually vTrans^2.
	vTrans.clear();
	std::vector<Kinematics<T>> kinematics;
	T prevMaxVelSquared = std::numeric_limits<T>::max();
	for (size_t i = 0; i < equalArcLengthTimes.size(); i++)
	{
		const auto xPos = xStates[i].position;
		const auto yPos = yStates[i].position;
#ifdef VERBOSE_EVALUATE_TRAJECTORY
		ROS_INFO_STREAM("[" << i << "] = x: " << xPos << " y: " << yPos);
#endif
		kinematics.emplace_back(kinematicConstraints.getKinematics(xPos, yPos));

		// First pass of vTrans limits by absolute max velocity
		// and also velocity limited by max centripetal acceleration
		// The path length includes the motion needed to rotate the robot, so
		// limiting vTrans to max velocity leaves less speed for
		// x-y motion while the robot is rotating.
		const auto &k = kinematics.back();
		vTrans.push_back(k.getMaxVel() * k.getMaxVel());

		// With s = path length and v = ds/dt, x-y velocity is dp/ds * v and
		// x-y acceleration is d2p/ds2 * v^2 + dp/ds * dv/dt.  The second part is limited
		// by max acceleration and deceleration in the passes below. The first is
		// the acceleration needed to stay on the path at a constant v.
		// For a robot which isn't rotating, |d2p/ds2| is the curvature
		// of the path and this is centripetal acceleration. It also
		// covers x-y speed changing because the share of v used by rotation does.
		// The same goes for rotation, where the acceleration to limit is that of the
		// wheels.
		// Use the change of direction from before to after the sample as the 2nd derivative.
		// Unlike evaluating it at just the sample, this can't miss a tight turn between two
		// samples, and works where the spline stops and turns a corner.
		const T dx = directions[i + 1][0] - directions[i][0];
		const T dy = directions[i + 1][1] - directions[i][1];
		const T xyChange  = sqrt(dx * dx + dy * dy);
		const T rotChange = fabs(directions[i + 1][2] - directions[i][2]);
		// Directions are the average for each interval, so this is the distance between the
		// middle of the two. For the start and end point it's just half of the one interval
		const T distance = (deltaS[i] + ((i + 1 < deltaS.size()) ? deltaS[i + 1] : 0)) / static_cast<T>(2.0);
		T maxVelSquared = std::numeric_limits<T>::max();
		if (xyChange > 0) // avoid divide by zero
		{
			maxVelSquared = k.getMaxCentAccel() * distance / xyChange;
		}
		if (rotChange > 0)
		{
			maxVelSquared = std::min(maxVelSquared, k.getMaxAccel() * distance / rotChange);
		}
		// The change happens somewhere between the previous and next sample, so
		// the speed has to be below the limit for all 3
		vTrans[i] = std::min({vTrans[i], maxVelSquared, prevMaxVelSquared});
		if (i > 0)
		{
			vTrans[i - 1] = std::min(vTrans[i - 1], maxVelSquared);
		}
		prevMaxVelSquared = maxVelSquared;
#ifdef VERBOSE_EVALUATE_TRAJECTORY
		ROS_INFO_STREAM_FILTER(&messageFilter, "vTrans0[" << i << "]=" << equalArcLengthTimes[i] << "," << vTrans[i] << " maxCentAccel = " << k.getMaxCentAccel() << " xyChange = " << xyChange << " rotChange = " << rotChange);
#endif
	}

	static std::vector<T> arcSegCostsPathDistance;
	pathDistanceWorker(arcSegCostsPathDistance, kinematics, equalArcLengthTimes, deltaS, trajectory, xStates, yStates);

	// Forward pass
	// Start with initial velocity at point 0. Make sure subsequent points'
	// velocities don't exceed the acceleration limit defined by the kinematic constraints
	// Both this and the end velocity have to come from the request rather than the spline,
	// since the spline is in arbitrary time units
	const auto &startVel = points[0].velocities;
	const T startSpeed = combinedLength<T>(startVel[0], startVel[1], startVel[2]);
	vTrans[0] = std::min(vTrans[0], startSpeed * startSpeed);
	for (size_t i = 1; i < vTrans.size(); i++)
	{
		vTrans[i] = std::min(vTrans[i], vTrans[i - 1] + static_cast<T>(2.0) * kinematics[i].getMaxAccel() * deltaS[i]);
#ifdef VERBOSE_EVALUATE_TRAJECTORY
		ROS_INFO_STREAM_FILTER(&messageFilter, "vTrans1[" << i << "]=" << equalArcLengthTimes[i] << "," << vTrans[i]);
#endif
	}

	// Backwards pass
	// Grab requested velocity at the end point as starting condition for backwards iteration.
	// Keep the result of the forward pass if the robot can't get up to that speed.
	// Then iterate backwards through the velocities, limiting them to ones which can
	// don't exceed the deceleration limit imposed by the kinematic constraints
	const auto &endVel = points.back().velocities;
	const T endSpeed = optParams.back().optimizeDeltaV() ? optParams.back().deltaVMagnitude_
														 : combinedLength<T>(endVel[0], endVel[1], endVel[2]);
	vTrans.back() = std::min(vTrans.back(), endSpeed * endSpeed);

#ifdef VERBOSE_EVALUATE_TRAJECTORY
	ROS_INFO_STREAM_FILTER(&messageFilter, "vTrans2[" << vTrans.size()-1 << "]=" << equalArcLengthTimes[vTrans.size()-1] << "," << vTrans[vTrans.size()-1]);
#endif
	for (size_t i = vTrans.size() - 1; i-- > 0; ) // up to and including index 0
	{
		vTrans[i] = std::min(vTrans[i], vTrans[i + 1] + static_cast<T>(2.0) * kinematics[i].getMaxDecel() * deltaS[i + 1]);
#ifdef VERBOSE_EVALUATE_TRAJECTORY
		ROS_INFO_STREAM_FILTER(&messageFilter, "vTrans2[" << i << "]=" << equalArcLengthTimes[i] << "," << vTrans[i]);
#endif
	}
	// The robot is moving at the requested starting speed no matter what, so
	// go back to that even if it is too fast.  The rest of the profile is what
	// the robot should be doing to stay on the path and stop in time.
	const T maxStartSpeed = sqrt(vTrans[0]);
	if (startSpeed > (maxStartSpeed + static_cast<T>(0.01)))
	{
		ROS_WARN_STREAM_FILTER(&messageFilter, "base_trajectory : starting speed of " << startSpeed <<
				" is too fast to stay on the path, max is " << maxStartSpeed);
	}
	vTrans[0] = startSpeed * startSpeed;
	const T maxEndSpeed = sqrt(vTrans.back());
	if (!optParams.back().optimizeDeltaV() && (endSpeed > (maxEndSpeed + static_cast<T>(0.01))))
	{
		ROS_WARN_STREAM_FILTER(&messageFilter, "base_trajectory : can't reach requested final speed of " << endSpeed <<
				", max is " << maxEndSpeed);
	}

	// After all the passes over vTrans are finished, convert from vTrans^2 to vTrans
	for (auto &v : vTrans)
		v = sqrt(v);

	// Initialze cost function vars
	std::vector<T> arcSegCostsTime(equalArcLengthTimes.size());

	// Calculate arrival time at each of the equalLengthArcTimes distances
	remappedTimes.clear();
	remappedTimes.push_back(0);
	for (size_t i = 1; i < vTrans.size(); i++)
	{
		T deltaT = 0;
		if ((vTrans[i - 1] + vTrans[i]) > 0)
		{
			deltaT = (static_cast<T>(2.0) * deltaS[i]) / (vTrans[i - 1] + vTrans[i]);
		}
		else if (deltaS[i] > 0)
		{
			// Stopped at both ends. Speed up for the first half of the distance, slow down for the rest
			deltaT = static_cast<T>(2.0) * sqrt(deltaS[i] / std::min(kinematics[i].getMaxAccel(), kinematics[i].getMaxDecel()));
		}
		remappedTimes.push_back(remappedTimes.back() + deltaT);
		arcSegCostsTime[i] = remappedTimes[i] - remappedTimes[i-1];
#ifdef VERBOSE_EVALUATE_TRAJECTORY
		ROS_INFO_STREAM_FILTER(&messageFilter, "deltaS[i] = " << deltaS[i] << " vTrans[i-1] = " << vTrans[i-1] << " vTrans[i] = " << vTrans[i]);
		ROS_INFO_STREAM_FILTER(&messageFilter, "remappedTimes[" << i << "]=" << remappedTimes[i]);
		ROS_INFO_STREAM_FILTER(&messageFilter, "arcSegCostsTime[" << i << "]=" << arcSegCostsTime.back());
#endif
	}

	//ROS_INFO_STREAM_FILTER(&messageFilter, " total obstacle cost = " << cost);

	// Cost is total time to traverse the path plus a large
	// penalty for moving more than distMax away from the midpoint of the
	// straight line segment connecting each waypoint. The latter
	// imposes a constraint that the path can't be too curvy - and
	// keeping close to the straight-line path should prevent it from running
	// into obstacles too far off that path.

	// Generate a cost-per-spline-segment vector
	cost = remappedTimes.back();

	// Arriving slower than requested can take less time overall, by turning to the
	// requested direction in a tiny, slow curve right at the end of the path. Add
	// a cost for that, in seconds per m/s missing, so the optimizer makes room for the turn instead.
	constexpr T FINAL_SPEED_COST_WEIGHT = 10.0;
	if (!optParams.back().optimizeDeltaV() && (endSpeed > maxEndSpeed))
	{
		cost += FINAL_SPEED_COST_WEIGHT * (endSpeed - maxEndSpeed);
	}

	segCosts.regularization.clear();
	for (const auto &op : optParams)
	{
		segCosts.regularization.push_back(op.regularizationCost(regularizationLambda));
		cost += segCosts.regularization.back();
	}

	const size_t segCostsLength = std::floor(equalArcLengthTimes.back());
	segCosts.time           = std::vector<T>(segCostsLength, 0.0);
	segCosts.obstacles      = std::vector<T>(segCostsLength, 0.0);
	segCosts.pathDistance   = std::vector<T>(segCostsLength, 0.0);
	for (size_t i = 0; i < equalArcLengthTimes.size(); i++)
	{
		// Cost already has time - it was added up to get the final
		// remappedTime value
		cost += arcSegCostsObstacles[i] + arcSegCostsPathDistance[i];
		const auto seg = arcLengthTimeToSegTime(equalArcLengthTimes, i);
		if (i < (equalArcLengthTimes.size() - 1))
		{
			const auto segp1 = arcLengthTimeToSegTime(equalArcLengthTimes, i+1);
			if (seg != segp1)
			{
				// split this arcSegCost proportionally between two segments
				const auto deltaT = equalArcLengthTimes[i+1] - equalArcLengthTimes[i];
				const auto segPercent = (static_cast<T>(segp1) - equalArcLengthTimes[i]) / deltaT;
				segCosts.time[seg]           += arcSegCostsTime[i] * segPercent;
				segCosts.time[seg+1]         += arcSegCostsTime[i] * (static_cast<T>(1.0) - segPercent);
				segCosts.obstacles[seg]      += arcSegCostsObstacles[i] * segPercent;
				segCosts.obstacles[seg+1]    += arcSegCostsObstacles[i] * (static_cast<T>(1.0) - segPercent);
				segCosts.pathDistance[seg]   += arcSegCostsPathDistance[i] * segPercent;
				segCosts.pathDistance[seg+1] += arcSegCostsPathDistance[i] * (static_cast<T>(1.0) - segPercent);
				continue;
			}
		}
		segCosts.time[seg] += arcSegCostsTime[i];
		segCosts.obstacles[seg] += arcSegCostsObstacles[i];
		segCosts.pathDistance[seg] += arcSegCostsPathDistance[i];
	}
	if (messageFilter.isEnabled())
	{
		ROS_INFO_STREAM("time = " << remappedTimes.back() << " cost = " << cost);
	}
	if (!std::isfinite(cost))
	{
		ROS_ERROR_STREAM("base_trajectory_node : evaluateTrajectory path cost is not finite, time = " << remappedTimes.back());
		return false;
	}

#ifdef VERBOSE_EVALUATE_TRAJECTORY
	for (size_t i = 0; i < optParams.size(); i++)
	{
		ROS_INFO_STREAM("segCosts.regularization[" << i << "] = " <<  segCosts.regularization[i]);
	}
	for (size_t i = 0; i < equalArcLengthTimes.size(); i++)
	{
		ROS_INFO_STREAM("arcSegCostsObstacles[" << i << "] = " << arcSegCostsObstacles[i]);
	}
	for (size_t i = 0; i < equalArcLengthTimes.size(); i++)
	{
		ROS_INFO_STREAM("arcSegCostsPathDistance[" << i << "] = " << arcSegCostsPathDistance[i]);
	}
#endif

	return true;
}


// Convert from Trajectory type into the correct output
// message type
ros::Publisher local_plan_pub;
template <class T>
bool trajectoryToSplineResponseMsg(base_trajectory_msgs::GenerateSpline::Response &out_msg,
								   const XYTTrajectory<T> &trajectory,
								   const std::vector<std::string> &jointNames,
								   const geometry_msgs::TransformStamped &pathToMapTransform,
								   const OptParamsList<T> &optParams,
								   const std::vector<trajectory_msgs::JointTrajectoryPoint> &points)
{
	SampleTrajectoryImplCpu<TrajectoryPointType> sampleTrajectory(pathDistBetweenArcLengths, pathDistBetweenArcLengthsEpsilon);
	out_msg.orient_coefs.resize(trajectory[0].size());
	out_msg.x_coefs.resize(trajectory[0].size());
	out_msg.y_coefs.resize(trajectory[0].size());
	out_msg.end_points.clear();
	out_msg.path.poses.clear();
	out_msg.path_velocity.poses.clear();
	out_msg.path_acceleration.poses.clear();
	out_msg.waypointsIdx.clear();

	if (trajectory[0].empty())
	{
		ROS_ERROR_STREAM("base_trajectory trajectoryToSplineResponseMsg : empty trajectory");
		return false;
	}

	printTrajectory(trajectory, jointNames);
	const size_t n_joints = jointNames.size();
	for (size_t seg = 0; seg < trajectory[0].size(); seg++)
	{
		for (size_t joint = 0; joint < n_joints; joint++)
		{
			const auto &coefs = trajectory[joint][seg].getCoefs();
			std::vector<double> *m;

			if (joint == 0)
			{
				m = &out_msg.x_coefs[seg].spline;
			}
			else if (joint == 1)
			{
				m = &out_msg.y_coefs[seg].spline;
			}
			else if (joint == 2)
			{
				m = &out_msg.orient_coefs[seg].spline;
			}
			else
			{
				ROS_WARN_STREAM("Unexpected joint number constructing out_msg in base_trajectory");
				continue;
			}

			// Push in reverse order to match expectations
			// of point_gen code?
			m->clear();
			for (int i = coefs.size() - 1; i >= 0; i--)
			{
				m->push_back(coefs[i]);
			}
		}

		// All splines in a waypoint end at the same time?
		out_msg.end_points.push_back(trajectory[0][seg].endTime());
	}
	// Grab velocity profile, use that to construct a set of position
	// waypoints for the robot in wall-clock time
	T cost;
	SegCosts<T> segCosts;
	std::vector<T> equalArcLengthTimes;
	std::vector<T> remappedTimes;
	std::vector<T> vTrans;
	if (!evaluateTrajectory(cost, segCosts, equalArcLengthTimes, remappedTimes, vTrans, trajectory, pathToMapTransform, sampleTrajectory, optParams, points))
	{
		ROS_ERROR_STREAM("base_trajectory_node trajectoryToSplineResponseMsg : evaluateTrajectory() returned false");
		return false;
	}
	const size_t sampleCount = equalArcLengthTimes.size();
	if ((sampleCount == 0) || (remappedTimes.size() != sampleCount) || (vTrans.size() != sampleCount))
	{
		ROS_ERROR_STREAM("base_trajectory trajectoryToSplineResponseMsg : empty or inconsistent path, " <<
		                 sampleCount << " samples, " << remappedTimes.size() << " times, " << vTrans.size() << " velocities");
		return false;
	}
	for (size_t i = 0; i < sampleCount; i++)
	{
		if (!std::isfinite(equalArcLengthTimes[i]) || !std::isfinite(remappedTimes[i]) || !std::isfinite(vTrans[i]))
		{
			ROS_ERROR_STREAM("base_trajectory trajectoryToSplineResponseMsg : non-finite value at sample " << i <<
			                 " : spline time " << equalArcLengthTimes[i] << " time " << remappedTimes[i] << " velocity " << vTrans[i]);
			return false;
		}
	}
	out_msg.path.header.stamp = ros::Time::now();
	out_msg.path.header.frame_id = pathFrameID;
	out_msg.path_velocity.header = out_msg.path.header;
	out_msg.path_acceleration.header = out_msg.path.header;

	// x, y, theta positions and velocities for each sample
	std::vector<std::array<T, 3>> positions(sampleCount);
	std::vector<std::array<T, 3>> velocities(sampleCount);
	std::vector<size_t> finiteDifferenceSamples;

	SegmentState<T> xState;
	SegmentState<T> yState;
	SegmentState<T> rotState;
	for (size_t i = 0; i < sampleCount; i++)
	{
		geometry_msgs::PoseStamped pose;
		pose.header.frame_id = pathFrameID;
		// Remapped times is wall-clock time
		pose.header.stamp = out_msg.path.header.stamp + ros::Duration(remappedTimes[i]);
		pose.header.seq = i;

		// Finds the index of the inital point that the current segment corresponds to
		auto xIt = sample(trajectory[0], equalArcLengthTimes[i], xState);
		if (xIt == trajectory[0].cend())
		{
			ROS_ERROR_STREAM("base_trajectory trajectoryToSplineResponseMsg : could not sample xState at time " << equalArcLengthTimes[i]);
			return false;
		}

		auto yIt = sample(trajectory[1], equalArcLengthTimes[i], yState);
		if (yIt == trajectory[1].cend())
		{
			ROS_ERROR_STREAM("base_trajectory trajectoryToSplineResponseMsg : could not sample yState at time " << equalArcLengthTimes[i]);
			return false;
		}

		auto rotIt = sample(trajectory[2], equalArcLengthTimes[i], rotState);
		if (rotIt == trajectory[2].cend())
		{
			ROS_ERROR_STREAM("base_trajectory trajectoryToSplineResponseMsg : could not sample rotState at time " << equalArcLengthTimes[i]);
			return false;
		}

		int waypointIndex = xIt - trajectory[0].cbegin();
		out_msg.waypointsIdx.push_back(waypointIndex);

		positions[i] = {xState.position, yState.position, rotState.position};
		pose.pose.position.x = xState.position;
		pose.pose.position.y = yState.position;
		pose.pose.position.z = 0;
		tf2::Quaternion tfOrientation;
		tfOrientation.setRPY(0, 0, angles::normalize_angle(rotState.position));
		pose.pose.orientation = tf2::toMsg(tfOrientation);
		out_msg.path.poses.emplace_back(pose);

		// vTrans is the speed along the path length metric, which includes
		// rotation. Scale the spline derivatives to get real velocities
		const T sigmaDot = hypot(xState.velocity, yState.velocity) + rotationToLinear(fabs(rotState.velocity));
		if (vTrans[i] == 0)
		{
			velocities[i] = {0, 0, 0};
		}
		else if (sigmaDot > 1e-6)
		{
			const T scale = vTrans[i] / sigmaDot;
			velocities[i] = {xState.velocity * scale, yState.velocity * scale, rotState.velocity * scale};
		}
		else
		{
			finiteDifferenceSamples.push_back(i);
		}
	}

	// The spline derivative gives no direction at these samples, so
	// use the change in position around them instead
	for (const auto i : finiteDifferenceSamples)
	{
		const size_t lo = (i > 0) ? i - 1 : i;
		const size_t hi = (i < (sampleCount - 1)) ? i + 1 : i;
		const T dt = remappedTimes[hi] - remappedTimes[lo];
		for (size_t j = 0; j < 3; j++)
		{
			velocities[i][j] = (dt > 0) ? (positions[hi][j] - positions[lo][j]) / dt : 0;
		}
	}

	// Velocity and acceleration poses hold x, y in position.x, position.y
	// and the theta rate in position.z. Orientation is unused (identity)
	for (size_t i = 0; i < sampleCount; i++)
	{
		geometry_msgs::PoseStamped pose;
		pose.header = out_msg.path.poses[i].header;
		pose.pose.orientation.w = 1;
		pose.pose.position.x = velocities[i][0];
		pose.pose.position.y = velocities[i][1];
		pose.pose.position.z = velocities[i][2];
		out_msg.path_velocity.poses.emplace_back(pose);

		// Backwards difference, except forwards for the first sample
		std::array<T, 3> acceleration{0, 0, 0};
		const size_t hi = (i > 0) ? i : std::min<size_t>(1, sampleCount - 1);
		const size_t lo = (hi > 0) ? hi - 1 : 0;
		const T dt = remappedTimes[hi] - remappedTimes[lo];
		if (dt > 0)
		{
			for (size_t j = 0; j < 3; j++)
			{
				acceleration[j] = (velocities[hi][j] - velocities[lo][j]) / dt;
			}
		}
		pose.pose.position.x = acceleration[0];
		pose.pose.position.y = acceleration[1];
		pose.pose.position.z = acceleration[2];
		out_msg.path_acceleration.poses.emplace_back(pose);
	}
	if (writeMatlabFiles)
	{
		writeMatlabPath(out_msg.path.poses, 3, "Optimized paths vs real time");
		writeMatlabPathNew(out_msg.path.poses, out_msg.path_velocity.poses, out_msg.path_acceleration.poses, 4, "New optimized paths vs real time");
	}
	local_plan_pub.publish(out_msg.path);
	return true;
}

// Struct holding data needed for an nlopt optimization iteration
template <class T>
struct NLOPTParams
{
	NLOPTParams(XYTTrajectory<T> &trajectory,
			const std::vector<trajectory_msgs::JointTrajectoryPoint> &points,
			OptParamsList<T> &optParams,
			const std::vector<std::string> &jointNames,
			const geometry_msgs::TransformStamped &pathToMapTransform,
			SampleTrajectoryImplCpu<T> &sampleTrajectory,
			SegCosts<T> &segCosts,
			size_t &optimizationAttempts)
		: trajectory_(trajectory)
		, points_(points)
		, optParams_(optParams)
		, jointNames_(jointNames)
		, pathToMapTransform_(pathToMapTransform)
		, sampleTrajectory_(sampleTrajectory)
		, segCosts_(segCosts)
		, optimizationAttempts_(optimizationAttempts)
		, frameCounter_(1)
		, bestCost_(std::numeric_limits<T>::max())
	{
	}

	XYTTrajectory<T> &trajectory_;
	const std::vector<trajectory_msgs::JointTrajectoryPoint> &points_;
	OptParamsList<T> &optParams_;
	const std::vector<std::string> &jointNames_;
	const geometry_msgs::TransformStamped &pathToMapTransform_;
	SampleTrajectoryImplCpu<T> &sampleTrajectory_;
	SegCosts<T> &segCosts_;
	size_t &optimizationAttempts_;
	size_t frameCounter_;
	T bestCost_;
	std::vector<double> bestX_; // optimizer params which gave bestCost_
};


template <class T>
double myfunc(const std::vector<double> &x, std::vector<double> &grad, void *f_data)
{
	if (!grad.empty())
	{
		ROS_ERROR_STREAM("myfunc() : grad not empty");
		return std::numeric_limits<double>::quiet_NaN();
	}
	auto nloptParams = static_cast<NLOPTParams<T>*>(f_data);
	nloptParams->optParams_.fromVector(x);
	// Returned for a path which can't be evaluated. The optimizer
	// can't handle NaN, so make it look like a really bad path instead
	constexpr double FAILED_COST = 1.0e10;

	if (!generateSpline(nloptParams->points_,
						nloptParams->optParams_,
						nloptParams->jointNames_,
						nloptParams->trajectory_))
	{
		ROS_ERROR_STREAM("base_trajectory_node : NLOPT generateSpline() failed");
		return FAILED_COST;
	}

	// Generate initial trajectory, evaluate to get cost
	T cost;
	static std::vector<T> equalArcLengthTimes;
	static std::vector<T> remappedTimes;
	static std::vector<T> vTrans;
	if (!evaluateTrajectory(cost,
							nloptParams->segCosts_,
							equalArcLengthTimes,
							remappedTimes,
							vTrans,
							nloptParams->trajectory_,
							nloptParams->pathToMapTransform_,
							nloptParams->sampleTrajectory_,
							nloptParams->optParams_,
							nloptParams->points_))
	{
		ROS_ERROR_STREAM("base_trajectory_node : NLOPT evaluateTrajectory() failed");
		return FAILED_COST;
	}
	nloptParams->optimizationAttempts_ += 1;
	if (nloptParams->bestCost_ > cost)
	{
		nloptParams->bestCost_ = cost;
		nloptParams->bestX_ = x;
#ifdef WRITE_OPTIMIZATION_MOVIE
		std::stringstream s;
		s << "OptimizationMovie" << nloptParams->frameCounter_;
		writeMatlabSplines(nloptParams->trajectory_, nloptParams->frameCounter_++, s.str());
#endif
	}
	return cost;
}

// Optimize the parameters used to generate the spline to find the path with the
// lowest cost. The parameters are an offset to the X&Y positions
// of each point the spline passes through along with the length of the
// tangent to the path (the velocity) at that point.  Cost
// is time to drive plus a sum of penalties for the path straying too
// far from the straight line between waypoints or hitting obstacles.
// On success, trajectory and optParams are the best ones found.
template <class T>
bool NLOPT(
		XYTTrajectory<T> &trajectory,
		const std::vector<trajectory_msgs::JointTrajectoryPoint> &points,
		OptParamsList<T> &optParams,
		const std::vector<std::string> &jointNames,
		const geometry_msgs::TransformStamped &pathToMapTransform,
		SampleTrajectoryImplCpu<T> &sampleTrajectory)
{
	for (const auto &it: optParams)
	{
		ROS_INFO_STREAM("     " << it);
	}
	std::vector<T> lowerBounds;
	std::vector<T> upperBounds;
	optParams.getLimits(lowerBounds, upperBounds);

	nlopt::opt opt(nlopt::LN_SBPLX, lowerBounds.size());

	opt.set_lower_bounds(lowerBounds);
	opt.set_upper_bounds(upperBounds);

	SegCosts<T> segCosts;
	size_t optimizationAttempts = 0;
	NLOPTParams nloptParams(trajectory,
							points,
							optParams,
							jointNames,
							pathToMapTransform,
							sampleTrajectory,
							segCosts,
							optimizationAttempts);

	opt.set_min_objective(myfunc<T>, &nloptParams);
	opt.set_xtol_abs(optimizationTolerance);
	opt.set_ftol_abs(optimizationTolerance);
	opt.set_maxtime(optimizationMaxTime);
	std::vector<double> x;
	optParams.toVector(x);
	if (!x.size())
	{
		ROS_WARN("base_trajectory : no parameters to optimize");
		return true;
	}
	// The optimizer requires a starting point which is inside the limits
	for (size_t i = 0; i < x.size(); i++)
	{
		x[i] = std::min(std::max(x[i], lowerBounds[i]), upperBounds[i]);
	}

	double cost;
	try
	{
		const auto result = opt.optimize(x, cost);
		ROS_INFO_STREAM("NLOPT result = " << result << (result == nlopt::MAXTIME_REACHED ? " (ran out of time)" : ""));
	}
	catch (const std::exception &e)
	{
		// This includes stopping since roundoff errors limit
		// further progress. The best path found up to then is still valid
		ROS_WARN_STREAM("nlopt stopped early : " << e.what());
	}
	if (nloptParams.bestX_.empty())
	{
		ROS_ERROR_STREAM("base_trajectory_node : NLOPT didn't find a valid path");
		return false;
	}

	// The last path the optimizer tried typically isn't the best
	// one, so go back and recreate that
	std::vector<double> noGradient;
	const std::vector<double> bestX = nloptParams.bestX_; // myfunc can overwrite bestX_
	cost = myfunc<T>(bestX, noGradient, &nloptParams);

	for (size_t i = 0; i < segCosts.time.size(); i++)
	{
		ROS_INFO_STREAM("segCosts[" << i << "] : time = " << segCosts.time[i] << ", obstacles = " << segCosts.obstacles[i] << ", pathDistance = " << segCosts.pathDistance[i] << ", regularization = " << segCosts.regularization[i]);
	}
	ROS_INFO_STREAM("NLOPT optimizationAttempts=" << optimizationAttempts << " cost=" << cost);
	ROS_INFO_STREAM("NLOPT best params: ");
	for (const auto &it: optParams)
	{
		ROS_INFO_STREAM("     " << it);
	}
#ifdef WRITE_OPTIMIZATION_MOVIE
	writeMatlabMovieScript(nloptParams.frameCounter_, "OptimizationMovie");
#endif
	return true;
}

// Pick which params to optimize for each waypoint. The fewer the
// better, so leave out any which don't actually change the path
template <class T>
OptParamsList<T> initOptParams(const std::vector<trajectory_msgs::JointTrajectoryPoint> &points,
							   const std::vector<base_trajectory_msgs::PathOffsetLimit> &pathOffsetLimits,
							   const bool optimizeFinalVelocity)
{
	OptParamsList<T> optParams;
	for (const auto &pol : pathOffsetLimits)
	{
		// The code expects exactly 1 set of params per waypoint
		if (optParams.size() == points.size())
		{
			ROS_WARN_STREAM("base_trajectory : got " << pathOffsetLimits.size() << " path offset limits for "
					<< points.size() << " points, ignoring extra ones");
			break;
		}
		optParams.push_back(OptParams<T>(pol.min_x, pol.max_x, pol.min_y, pol.max_y));
	}
	while (optParams.size() < points.size())
	{
		optParams.push_back(OptParams<T>());
	}

	for (size_t i = 0; i < points.size(); i++)
	{
		const auto &velocities = points[i].velocities;
		// The start and end points always have a velocity by this point, at least a default of 0
		const bool isEndPoint = (i == 0) || (i == (points.size() - 1));
		if (isEndPoint || !velocities.empty())
		{
			// The ratio between x-y and rotational motion comes from the requested velocity
			optParams[i].clearRotationLengthLimits();
			// If moving, length still controls how quickly the path curves away from that direction.
			// If not there's nothing to scale. If accelerations are also set, the
			// velocity is used as is.
			const bool isMoving = std::any_of(velocities.cbegin(), velocities.cend(), [](const double v) { return v != 0; });
			if (!isMoving || !points[i].accelerations.empty())
			{
				optParams[i].clearLengthLimits();
			}
			continue;
		}

		// If the robot doesn't rotate at a given waypoint, don't bother trying
		// to optimize the rotational velocity and accel at each waypoint,
		// everything should be 0. The same is true if the direction of rotation changes
		const auto prevRotation = points[i].positions[2] - points[i - 1].positions[2];
		const auto nextRotation = points[i + 1].positions[2] - points[i].positions[2];
		if ((prevRotation * nextRotation <= 0) ||
			((fabs(prevRotation) < 0.015) && (fabs(nextRotation) < 0.015)))
		{
			optParams[i].clearRotationLengthLimits();
		}
	}
	if (optimizeFinalVelocity)
	{
		optParams.back() = OptParams<T>(optParams.back().minOffX_, optParams.back().maxOffX_,
										optParams.back().minOffY_, optParams.back().maxOffY_);
		optParams.back().clearRotationLengthLimits();
		// A higher final speed always reduces the time it takes to drive the path, so there's no
		// need to optimize that. The velocity profile reduces it to what the robot can reach.
		const auto maxVel = kinematicConstraints.globalKinematics().getMaxVel();
		optParams.back().setDeltaV(maxVel, -M_PI, M_PI);
	}
	return optParams;
}

// input should be JointTrajectory[] custom message
// Output wil be array of spline coefficents base_trajectory/Coefs[] for x, y, orientation,
// along with a path consisting of waypoints evenly spaced along the spline
bool callback(base_trajectory_msgs::GenerateSpline::Request &msg,
			  base_trajectory_msgs::GenerateSpline::Response &out_msg)
{
	using std::chrono::high_resolution_clock;
	using std::chrono::duration_cast;
	using std::chrono::duration;
	using std::chrono::milliseconds;
	const auto t1 = high_resolution_clock::now();
	const std::vector<std::string> jointNames = {"x_linear_joint", "y_linear_joint", "z_rotation_joint"};
	const size_t nJoints = jointNames.size();
	// Hold current position if trajectory is empty
	if (msg.points.empty())
	{
		ROS_ERROR_STREAM("Empty trajectory command, nothing to do.");
		return false;
	}
	if (msg.points.size() < 2)
	{
		ROS_WARN_STREAM("Only one point passed into base_trajectory - adding a starting position of 0,0,0");
		msg.points.push_back(msg.points[0]);
		msg.points[0].positions.clear();
		for (size_t i = 0; i < nJoints; i++)
		{
			msg.points[0].positions.push_back(0);
		}
		msg.points[0].velocities.clear();
		msg.points[0].accelerations.clear();
		// Keep per-point settings with the point which was passed in
		if (!msg.point_frame_id.empty())
		{
			msg.point_frame_id.insert(msg.point_frame_id.begin(), "");
		}
		if (!msg.path_offset_limit.empty())
		{
			msg.path_offset_limit.insert(msg.path_offset_limit.begin(), base_trajectory_msgs::PathOffsetLimit());
		}
	}

	// Splines segments are each 1 arbitrary unit long.
	// This later gets mapped to actual wall-clock times
	for (size_t i = 0; i < msg.points.size(); ++i) 
	{
		msg.points[i].time_from_start = ros::Duration(static_cast<double>(i));
	}

	// Operate in two modes
	// 1 - if velocity and accelerations are empty, run a full optimization
	// 2 - if both are set, just generate a spline based on them, then
	//     convert that into an optimal path to follow
	bool runOptimization = false;
	for (size_t i = 0; i < msg.points.size(); ++i)
	{
		if (msg.points[i].positions.size() != nJoints)
		{
			ROS_ERROR_STREAM("Input point " << i << " must have 3 positions (x, y, orientation)");
			return false;
		}
		if (!msg.points[i].velocities.empty())
		{
			if (msg.points[i].velocities.size() != nJoints)
			{
				ROS_ERROR_STREAM("Input point " << i << " must have 0 or 3 velocities (x, y, orientation)");
				return false;
			}
			if (!msg.points[i].accelerations.empty() && (msg.points[i].accelerations.size() != nJoints))
			{
				ROS_ERROR_STREAM("Input point " << i << " must have 0 or 3 accelerations (x, y, orientation)");
				return false;
			}
		}
		else if (!msg.points[i].accelerations.empty())
		{
			ROS_ERROR_STREAM("Input point " << i << " must have 0 accelerations since there are also 0 velocities for that point)");
			return false;
		}
		const auto isFinite = [](const std::vector<double> &v)
		{
			return std::all_of(v.cbegin(), v.cend(), [](double d) { return std::isfinite(d); });
		};
		if (!isFinite(msg.points[i].positions) || !isFinite(msg.points[i].velocities) || !isFinite(msg.points[i].accelerations))
		{
			ROS_ERROR_STREAM("Input point " << i << " has a non-finite position, velocity or acceleration");
			return false;
		}

		// Optimization will be run to find the best velocity and acceleration
		// values for each intermediate point. This should only happen
		// if the velocities aren't specified for those points.
		if ((i > 0) && (i < msg.points.size() - 1))
		{
			// For intermediate points, if a velocity
			// isn't defined run the optimization
			if (msg.points[i].velocities.empty())
			{
				runOptimization = true;
			}
		}
		else
		{
			// For start and end points, velocities can be set to specify initial
			// conditions.  In that case, if the accelerations are empty
			// run optimization.  This works since due to the check above
			// if the velocities are empty the accelerations will also be.
			if (msg.points[i].accelerations.empty())
			{
				runOptimization = true;
			}
		}
	}
	ROS_WARN_STREAM(__PRETTY_FUNCTION__ << " : runOptimization = " << runOptimization);
	// Give a default starting velocity if not specified
	while (msg.points[0].velocities.size() < msg.points[0].positions.size())
	{
		msg.points[0].velocities.push_back(0.);
	}

	// Same for end velocity
	while (msg.points.back().velocities.size() < msg.points.back().positions.size())
	{
		msg.points.back().velocities.push_back(0.);
	}

	// cases where points are generated relative to other frames, e.g. from camera
	// data or relative to a fixed map
	// All points are converted into the path frame. The exception to "points are
	// in the header frame" is a first point of exactly 0,0,0, which means the
	// robot's current position. If there is no header frame, assume the points
	// are already in the path frame and leave all of them alone
	// pathToMapTransform is needed both for map-relative requests and for
	// looking up obstacle costs
	geometry_msgs::TransformStamped pathToMapTransform;
	pathToMapTransform.transform.rotation.w = 1;
	if (costmap || (msg.header.frame_id == "map"))
	{
		if (!lookupFrameTransform(pathToMapTransform, "map", pathFrameID, msg.header.stamp))
		{
			return false;
		}
	}

#if 0
	// Use this hard-coded transform if path is defined in terms
	// of a fixed map.  This allows for a repeatable test using
	// the exact same starting conditions rather that relying on
	// the output from localization.
	pathToMapTransform.header.stamp = ros::Time(0.795);
	pathToMapTransform.transform.translation.x = 1.08885;
	pathToMapTransform.transform.translation.y = 2.24674;
	pathToMapTransform.transform.translation.z = 0;

	pathToMapTransform.transform.rotation.x = 0;
	pathToMapTransform.transform.rotation.y = 0;
	pathToMapTransform.transform.rotation.z = 6.14337e-05;
	pathToMapTransform.transform.rotation.w = 1;
#endif

	std_msgs::Header header = msg.header;
	header.frame_id = pathFrameID;

	// Calculate inverse of path to map transform to get the map to path frame
	// transform.
	// TODO - this assignment might not be necessary since tf2::convert
	// sets it in the if block below?
	geometry_msgs::TransformStamped inversePathToMapTransform = pathToMapTransform;
	if (msg.header.frame_id == "map")
	{
		tf2::Transform invtf;
		fromMsg(pathToMapTransform.transform, invtf);
		tf2::convert(invtf.inverse(), inversePathToMapTransform.transform);
		ROS_INFO_STREAM("pathToMapTransform = " << pathToMapTransform);
	}
	geometry_msgs::TransformStamped headerToPathTransform;
	if (msg.header.frame_id == "map")
	{
		// Use the transform read above. This is mostly useful for reusing the
		// hard-coded pathToMapTransform when we want to test the code (the #if 0
		// block above)
		headerToPathTransform = inversePathToMapTransform;
	}
	else if (!lookupFrameTransform(headerToPathTransform, pathFrameID, msg.header.frame_id, msg.header.stamp))
	{
		return false;
	}

	for (size_t i = 0; i < msg.points.size(); i++)
	{
		auto &point = msg.points[i];
		const bool currentPose = (i == 0) && (point.positions[0] == 0) && (point.positions[1] == 0) && (point.positions[2] == 0);
		geometry_msgs::TransformStamped toPathTransform = headerToPathTransform;
		if (currentPose && !msg.header.frame_id.empty() && !lookupFrameTransform(toPathTransform, pathFrameID, "base_link", ros::Time(0)))
		{
			return false;
		}
		if (!transformTrajectoryPoint(point.positions, toPathTransform))
		{
			return false;
		}
		rotateTrajectoryVector(point.velocities, toPathTransform);
		rotateTrajectoryVector(point.accelerations, toPathTransform);

		// Apply the offset for each individual waypoint as well. This is useful
		// for e.g. specifying that the intake should be driven through a waypoint
		// to pick up an object as opposed to driving the center of the robot there.
		// The waypoint theta is the robot's heading, so only the position of the
		// frame relative to base_link is used
		if (currentPose || (i >= msg.point_frame_id.size()))
		{
			continue;
		}
		const auto &pointFrameID = msg.point_frame_id[i];
		if (pointFrameID.empty() || (pointFrameID == "base_link") || (pointFrameID == "map") ||
		    (pointFrameID == "odom") || (pointFrameID == pathFrameID))
		{
			continue;
		}
		geometry_msgs::TransformStamped frameToBaseLinkTransform;
		if (!lookupFrameTransform(frameToBaseLinkTransform, "base_link", pointFrameID, msg.header.stamp))
		{
			return false;
		}
		const auto &offset = frameToBaseLinkTransform.transform.translation;
		const double theta = point.positions[2];
		point.positions[0] -= offset.x * cos(theta) - offset.y * sin(theta);
		point.positions[1] -= offset.x * sin(theta) + offset.y * cos(theta);
	}

	// Take the shortest way around between each pair of headings
	for (size_t i = 1; i < msg.points.size(); i++)
	{
		msg.points[i].positions[2] = msg.points[i - 1].positions[2] +
			angles::shortest_angular_distance(msg.points[i - 1].positions[2], msg.points[i].positions[2]);
	}

	// Waypoints in the path frame, returned to the caller. The starting point
	// isn't included, so waypointsIdx[n] is the index of the waypoint being
	// driven towards at path sample n
	nav_msgs::Path input_position_waypoints;
	nav_msgs::Path input_velocity_waypoints;
	// might not need to add header at all
	input_position_waypoints.header = header;
	input_velocity_waypoints.header = header;
	for (size_t i = 1; i < msg.points.size(); i++)
	{
		geometry_msgs::PoseStamped input_position_pose;
		input_position_pose.header = header;
		input_position_pose.pose.position.x = msg.points[i].positions[0];
		input_position_pose.pose.position.y = msg.points[i].positions[1];
		tf2::Quaternion quaternion;
		quaternion.setRPY(0,0,msg.points[i].positions[2]);
		input_position_pose.pose.orientation = tf2::toMsg(quaternion);
		input_position_waypoints.poses.push_back(input_position_pose);

		// x, y velocity in position.x, position.y, theta velocity in position.z
		geometry_msgs::PoseStamped input_velocity_pose;
		input_velocity_pose.header = header;
		input_velocity_pose.pose.orientation.w = 1;
		if (msg.points[i].velocities.size() >= 3)
		{
			input_velocity_pose.pose.position.x = msg.points[i].velocities[0];
			input_velocity_pose.pose.position.y = msg.points[i].velocities[1];
			input_velocity_pose.pose.position.z = msg.points[i].velocities[2];
		}
		input_velocity_waypoints.poses.push_back(input_velocity_pose);
	}

	out_msg.position_waypoints = input_position_waypoints;
	out_msg.velocity_waypoints = input_velocity_waypoints;
	// Need to also transform kinematic constraints from whatever frame they're
	// specified in into the path frame.  The box is left in its own frame, and
	// robot positions are converted to that frame to check against it
	kinematicConstraints.resetConstraints();
	for (const auto &constraint : msg.constraints)
	{
		geometry_msgs::TransformStamped pathToConstraintTransform;
		if ((constraint.header.frame_id == "map") && (msg.header.frame_id == "map"))
		{
			pathToConstraintTransform = pathToMapTransform;
		}
		else if (!lookupFrameTransform(pathToConstraintTransform, constraint.header.frame_id, pathFrameID, msg.header.stamp))
		{
			return false;
		}
		kinematicConstraints.addConstraint(constraint, pathToConstraintTransform.transform);
	}

	auto optParams = initOptParams<TrajectoryPointType>(msg.points, msg.path_offset_limit, msg.optimize_final_velocity);

	XYTTrajectory<TrajectoryPointType> trajectory;
	if (!generateSpline(msg.points, optParams, jointNames, trajectory))
		return false;

	// TODO - do these create enough overhead that we'd need to make them
	// global rather than created for each call?
	SampleTrajectoryImplCpu<TrajectoryPointType> sampleTrajectory(distBetweenArcLengths, distBetweenArcLengthEpsilon);

	obstacleCalculator->calculatePotentials(); // initialze cost map potentials based on current costmap values
	if (runOptimization)
	{
		// Display starting spline cost
		TrajectoryPointType cost;
		SegCosts<TrajectoryPointType> segCosts;
		std::vector<TrajectoryPointType> equalArcLengthTimes;
		std::vector<TrajectoryPointType> remappedTimes;
		std::vector<TrajectoryPointType> vTrans;
		if (!evaluateTrajectory(cost, segCosts, equalArcLengthTimes, remappedTimes, vTrans, trajectory, pathToMapTransform, sampleTrajectory, optParams, msg.points))
		{
			ROS_ERROR_STREAM("base_trajectory_node : evaluateTrajectory() returned false");
			return false;
		}

		if (writeMatlabFiles)
		{
			// Only used to write debugging output, so a failure here isn't fatal
			base_trajectory_msgs::GenerateSpline::Response tmp_msg;
			trajectoryToSplineResponseMsg(tmp_msg, trajectory, jointNames, pathToMapTransform, optParams, msg.points);
			writeMatlabSplines(trajectory, 1, "Initial Splines");
		}
		messageFilter.disable();
		fflush(stdout);

		// Call optimization, get optimizated result in trajectory
		const bool optimized = NLOPT(trajectory, msg.points, optParams, jointNames, pathToMapTransform, sampleTrajectory);
		messageFilter.enable();
		if (!optimized)
		{
			ROS_ERROR_STREAM("base_trajectory_node : NLOPT() returned false");
			return false;
		}
	}

	if (!trajectoryToSplineResponseMsg(out_msg, trajectory, jointNames, pathToMapTransform, optParams, msg.points))
	{
		return false;
	}
	if (writeMatlabFiles)
	{
		writeMatlabSplines(trajectory, 2, "Optimized Splines");
	}
	fflush(stdout);
	const auto t2 = high_resolution_clock::now();
	const duration<double, std::milli> ms_double = t2 - t1;
	ROS_INFO_STREAM("callback() took " << ms_double.count() << " mSec");

	return true;
}


// Callbacks for ddynamic reconfigure code
void pathLimitDistanceSetCB(double pathLimitDistance)
{
	auto k = kinematicConstraints.globalKinematics();
	k.setPathLimitDistance(pathLimitDistance);
	kinematicConstraints.globalKinematics(k);
}
void maxVelSetCB(double maxVel)
{
	auto k = kinematicConstraints.globalKinematics();
	k.setMaxVel(maxVel);
	kinematicConstraints.globalKinematics(k);
}
void maxLinearAccSetCB(double maxLinearAcc)
{
	auto k = kinematicConstraints.globalKinematics();
	k.setMaxAccel(maxLinearAcc);
	kinematicConstraints.globalKinematics(k);
}
void maxLinearDecSetCB(double maxLinearDec)
{
	auto k = kinematicConstraints.globalKinematics();
	k.setMaxDecel(maxLinearDec);
	kinematicConstraints.globalKinematics(k);
}
void maxCentAccSetCB(double maxCentAcc)
{
	auto k = kinematicConstraints.globalKinematics();
	k.setMaxCentAccel(maxCentAcc);
	kinematicConstraints.globalKinematics(k);
}

double pathLimitDistanceGetCB(void)
{
	return kinematicConstraints.globalKinematics().getPathLimitDistance();
}
double maxVelGetCB(void)
{
	return kinematicConstraints.globalKinematics().getMaxVel();
}
double maxLinearAccGetCB(void)
{
	return kinematicConstraints.globalKinematics().getMaxAccel();
}
double maxLinearDecGetCB(void)
{
	return kinematicConstraints.globalKinematics().getMaxDecel();
}
double maxCentAccGetCB(void)
{
	return kinematicConstraints.globalKinematics().getMaxCentAccel();
}

int main(int argc, char **argv)
{
	ros::init(argc, argv, "base_trajectory");
	ros::NodeHandle nh;

	tfBuffer = std::make_unique<tf2_ros::Buffer>(ros::Duration(1000.));
	tfListener = std::make_unique<tf2_ros::TransformListener>(*tfBuffer);;

	ddynamic_reconfigure::DDynamicReconfigure ddr;
	nh.param("seg_length_epsilon", segLengthEpsilon, 1.0e-4);
    ddr.registerVariable<double>("seg_length_epsilon", &segLengthEpsilon, "maximum error for each segment when parameterizing spline arclength", 0, .1);

	nh.param("dist_between_arc_lengths", distBetweenArcLengths, 0.03); // 3 cm
	nh.param("dist_between_arc_lengths_epsilon", distBetweenArcLengthEpsilon, 0.0025); // 2.5 mm
	ddr.registerVariable<double>("dist_between_arc_lengths", &distBetweenArcLengths, "equal-spaced arc length distance", 0, 0.5);
	ddr.registerVariable<double>("dist_between_arc_lengths_epsilon", &distBetweenArcLengthEpsilon, "error tolerance for dist_between_arc_length", 0, 0.5);
	nh.param("path_dist_between_arc_lengths", pathDistBetweenArcLengths, 0.30);
	nh.param("path_dist_between_arc_lengths_epsilon", pathDistBetweenArcLengthsEpsilon, 0.01);
	ddr.registerVariable<double>("path_dist_between_arc_lengths", &pathDistBetweenArcLengths, "spacing of waypoints along final generated path", 0, 2);
	ddr.registerVariable<double>("path_dist_between_arc_lengths_epsilon", &pathDistBetweenArcLengthsEpsilon, "error tolerance for final path waypoint spacing", 0, 2);
	nh.param("optimization_tolerance", optimizationTolerance, 1.0e-3);
	nh.param("optimization_max_time", optimizationMaxTime, 0.25);
	nh.param("regularization_lambda", regularizationLambda, 0.0025);
	ddr.registerVariable<double>("optimization_tolerance", &optimizationTolerance, "stop optimizing when cost or all optimization parameters change by less than this", 0, .1);
	ddr.registerVariable<double>("optimization_max_time", &optimizationMaxTime, "max time to spend optimizing a path (seconds)", 0.01, 5);
	ddr.registerVariable<double>("regularization_lambda", &regularizationLambda, "cost multiplier to optparam changes", 0, 2);
	nh.param("write_matlab_files", writeMatlabFiles, writeMatlabFiles);
	ddr.registerVariable<bool>("write_matlab_files", &writeMatlabFiles, "write matlab files for debugging", false, true);

	double pathLimitDistance;
	double maxVel;
	double maxLinearAcc;
	double maxLinearDec;
	double maxCentAcc;

	nh.param("path_distance_limit", pathLimitDistance, 2.0);
	nh.param("max_vel", maxVel, 4.5);
	nh.param("max_linear_acc", maxLinearAcc, 2.5);
	nh.param("max_linear_dec", maxLinearDec, 2.5);
	nh.param("max_cent_acc", maxCentAcc, 8.0);
	kinematicConstraints.globalKinematics(Kinematics<TrajectoryPointType>(maxLinearAcc, maxLinearDec, maxVel, maxCentAcc, pathLimitDistance));

	ddr.registerVariable<double>("path_distance_limit", pathLimitDistanceGetCB, pathLimitDistanceSetCB, "how far robot can diverge from straight-line path between waypoints", 0, 20);
	ddr.registerVariable<double>("max_vel", maxVelGetCB, maxVelSetCB, "max translational velocity", 0, 20);
	ddr.registerVariable<double>("max_linear_acc", maxLinearAccGetCB, maxLinearAccSetCB, "max linear acceleration", 0, 50);
	ddr.registerVariable<double>("max_linear_dec", maxLinearDecGetCB, maxLinearDecSetCB, "max linear deceleration", 0, 50);
	ddr.registerVariable<double>("max_cent_acc", maxCentAccGetCB, maxCentAccSetCB, "max centrepital acceleration", 0, 20);

	nh.param("drive_base_radius", driveBaseRadius, 0.38615);
	ddr.registerVariable<double>("drive_base_radius", &driveBaseRadius, "robot's drive base radius - half the distance of the diagonal between two opposite wheels", 0, .75);

	nh.param("path_frame_id", pathFrameID, std::string("base_link"));
	ros::ServiceServer service = nh.advertiseService("base_trajectory/spline_gen", callback);

	bool useObstacleCost;
	nh.param("use_obstacle_cost", useObstacleCost, true);
	if (useObstacleCost)
	{
		costmap = std::make_shared<costmap_2d::Costmap2DROS>("/costmap", *tfBuffer);
	}

	int obstacleCostThreshold;
	nh.param("obstacle_cost_threshold", obstacleCostThreshold, 50);

	obstacleCalculator = std::make_unique<ObstacleCalculator<TrajectoryPointType>>(costmap, obstacleCostThreshold);
	ddr.registerVariable<int>("obstacle_cost_threshold",
			boost::bind(&ObstacleCalculator<TrajectoryPointType>::getThreshold, obstacleCalculator.get()),
			boost::bind(&ObstacleCalculator<TrajectoryPointType>::setThreshold, obstacleCalculator.get(), _1),
			"Costs lower than this are ignored in obstacle gradient calculation", 0, 255);

	local_plan_pub = nh.advertise<nav_msgs::Path>("local_plan", 1, true);
	ddr.publishServicesTopics();

	ros::spin();
}
