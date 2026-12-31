#ifndef HOMOGRAPHY_INC__
#define HOMOGRAPHY_INC__

// Small fixed size homography math for the decoder's CPU code. These replace cv::findHomography and cv::Mat products,
// which allocate memory and solve a general eigenvalue problem for every call.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

// 3x3 matrix, row by row
struct Homography
{
    std::array<double, 9> m{1, 0, 0, 0, 1, 0, 0, 0, 1};

    Homography() = default;
    explicit Homography(const std::array<double, 9> &values)
        : m{values}
    {
    }
    // mat has to be a 3x3 CV_64FC1
    explicit Homography(const cv::Mat &mat)
    {
        for (int i = 0; i < 9; i++)
        {
            m[i] = mat.at<double>(i / 3, i % 3);
        }
    }

    static Homography translation(const double x, const double y)
    {
        return Homography{std::array<double, 9>{1, 0, x, 0, 1, y, 0, 0, 1}};
    }

    Homography operator*(const Homography &other) const
    {
        Homography ret;
        for (size_t row = 0; row < 3; row++)
        {
            for (size_t col = 0; col < 3; col++)
            {
                ret.m[row * 3 + col] = m[row * 3] * other.m[col] + m[row * 3 + 1] * other.m[3 + col] + m[row * 3 + 2] * other.m[6 + col];
            }
        }
        return ret;
    }

    // Like cv::Mat::inv(), returns all 0s if there's no inverse
    Homography inv() const
    {
        const double c0 = m[4] * m[8] - m[5] * m[7];
        const double c1 = m[5] * m[6] - m[3] * m[8];
        const double c2 = m[3] * m[7] - m[4] * m[6];
        const double det = m[0] * c0 + m[1] * c1 + m[2] * c2;
        const double s = (det == 0) ? 0 : 1. / det;
        return Homography{std::array<double, 9>{c0 * s, (m[2] * m[7] - m[1] * m[8]) * s, (m[1] * m[5] - m[2] * m[4]) * s,
                           c1 * s, (m[0] * m[8] - m[2] * m[6]) * s, (m[2] * m[3] - m[0] * m[5]) * s,
                           c2 * s, (m[1] * m[6] - m[0] * m[7]) * s, (m[0] * m[4] - m[1] * m[3]) * s}};
    }

    cv::Point2d operator()(const cv::Point2d &p) const
    {
        double w = m[6] * p.x + m[7] * p.y + m[8];
        w = (std::fabs(w) < 1e-20) ? 1e-20 : w;
        return {(m[0] * p.x + m[1] * p.y + m[2]) / w, (m[3] * p.x + m[4] * p.y + m[5]) / w};
    }

    template <size_t N>
    std::array<cv::Point2d, N> operator()(const std::array<cv::Point2d, N> &points) const
    {
        std::array<cv::Point2d, N> ret;
        for (size_t i = 0; i < N; i++)
        {
            ret[i] = (*this)(points[i]);
        }
        return ret;
    }
};

namespace homography_detail
{
// Solve the symmetric positive definite A * x = b with a Cholesky decomposition. Only uses A's lower triangle.
// Returns false if A is singular, or too close to it for the answer to mean anything.
inline bool solve8(std::array<std::array<double, 8>, 8> &A, std::array<double, 8> &b)
{
    for (size_t j = 0; j < 8; j++)
    {
        const double original = A[j][j];
        double d = original;
        for (size_t k = 0; k < j; k++)
        {
            d -= A[j][k] * A[j][k];
        }
        if (!(d > original * 1e-13) || !(d > 0))
        {
            return false;
        }
        d = std::sqrt(d);
        A[j][j] = d;
        for (size_t i = j + 1; i < 8; i++)
        {
            double s = A[i][j];
            for (size_t k = 0; k < j; k++)
            {
                s -= A[i][k] * A[j][k];
            }
            A[i][j] = s / d;
        }
    }
    for (size_t i = 0; i < 8; i++)
    {
        for (size_t k = 0; k < i; k++)
        {
            b[i] -= A[i][k] * b[k];
        }
        b[i] /= A[i][i];
    }
    for (size_t i = 8; i-- > 0;)
    {
        for (size_t k = i + 1; k < 8; k++)
        {
            b[i] -= A[k][i] * b[k];
        }
        b[i] /= A[i][i];
    }
    return true;
}

// Sums for the normal equations of a homography. Each point adds 2 rows to the least squares problem:
//   s * [x y 1 0 0 0 -x*u -y*u] and s * [0 0 0 x y 1 -x*v -y*v], with right hand sides ru and rv.
struct NormalEquations
{
    std::array<std::array<double, 8>, 8> A{};
    std::array<double, 8> b{};

    void add(const double x, const double y, const double u, const double v, const double s, const double ru, const double rv)
    {
        const double X = x * s;
        const double Y = y * s;
        const double xx = X * X;
        const double xy = X * Y;
        const double yy = Y * Y;
        const double x1 = X * s;
        const double y1 = Y * s;
        // The u and v rows have the same upper left 3x3 blocks, so only sum up the first
        A[0][0] += xx;
        A[1][0] += xy;
        A[1][1] += yy;
        A[2][0] += x1;
        A[2][1] += y1;
        A[2][2] += s * s;
        A[6][0] -= xx * u;
        A[6][1] -= xy * u;
        A[6][2] -= x1 * u;
        A[6][3] -= xx * v;
        A[6][4] -= xy * v;
        A[6][5] -= x1 * v;
        A[7][0] -= xy * u;
        A[7][1] -= yy * u;
        A[7][2] -= y1 * u;
        A[7][3] -= xy * v;
        A[7][4] -= yy * v;
        A[7][5] -= y1 * v;
        const double uv = u * u + v * v;
        A[6][6] += xx * uv;
        A[7][6] += xy * uv;
        A[7][7] += yy * uv;
        b[0] += X * ru;
        b[1] += Y * ru;
        b[2] += s * ru;
        b[3] += X * rv;
        b[4] += Y * rv;
        b[5] += s * rv;
        b[6] -= X * (u * ru + v * rv);
        b[7] -= Y * (u * ru + v * rv);
    }

    bool solve()
    {
        for (size_t i = 0; i < 3; i++)
        {
            for (size_t j = 0; j <= i; j++)
            {
                A[i + 3][j + 3] = A[i][j];
            }
        }
        return solve8(A, b);
    }
};

// Move the points' centroid to 0 and scale them to a mean distance of sqrt(2), to keep the equations well conditioned
struct Normalization
{
    double cx{0};
    double cy{0};
    double scale{1};
    bool valid{false};

    Normalization(const cv::Point2d *points, const size_t count)
    {
        for (size_t i = 0; i < count; i++)
        {
            cx += points[i].x;
            cy += points[i].y;
        }
        cx /= count;
        cy /= count;
        double dist = 0;
        for (size_t i = 0; i < count; i++)
        {
            const double dx = points[i].x - cx;
            const double dy = points[i].y - cy;
            dist += std::sqrt(dx * dx + dy * dy);
        }
        valid = dist > 1e-12;
        scale = valid ? (std::sqrt(2.) * count / dist) : 1;
    }
    cv::Point2d operator()(const cv::Point2d &p) const { return {(p.x - cx) * scale, (p.y - cy) * scale}; }
    Homography forward() const { return Homography{std::array<double, 9>{scale, 0, -cx * scale, 0, scale, -cy * scale, 0, 0, 1}}; }
    Homography backward() const { return Homography{std::array<double, 9>{1. / scale, 0, cx, 0, 1. / scale, cy, 0, 0, 1}}; }
};
} // namespace homography_detail

// Find the homography which maps src to dst with the lowest sum of squared distances in dst, the same thing
// cv::findHomography(src, dst) minimizes. Starts from the linear solution, then refines it with Gauss-Newton steps.
// 4 points have an exact solution, so aren't refined.
// Returns nothing if there are too few points or they don't define a homography (e.g. all of them are on 1 line).
inline std::optional<Homography> fitHomography(const cv::Point2d *src, const cv::Point2d *dst, const size_t count)
{
    using namespace homography_detail;
    constexpr size_t maxCount = 128;
    constexpr int maxSteps = 6;
    if ((count < 4) || (count > maxCount))
    {
        return {};
    }
    const Normalization srcNorm(src, count);
    const Normalization dstNorm(dst, count);
    if (!srcNorm.valid || !dstNorm.valid)
    {
        return {};
    }
    std::array<cv::Point2d, maxCount> s;
    std::array<cv::Point2d, maxCount> d;
    NormalEquations linear;
    for (size_t i = 0; i < count; i++)
    {
        s[i] = srcNorm(src[i]);
        d[i] = dstNorm(dst[i]);
        linear.add(s[i].x, s[i].y, d[i].x, d[i].y, 1., d[i].x, d[i].y);
    }
    // The last element is fixed to 1. It can't be 0, since that would put the centroid of the points at infinity
    if (!linear.solve())
    {
        return {};
    }
    std::array<double, 8> h = linear.b;

    if (count > 4)
    {
        std::array<double, 8> best = h;
        double bestError = 1e300;
        for (int step = 0; step <= maxSteps; step++)
        {
            NormalEquations refine;
            double error = 0;
            for (size_t i = 0; i < count; i++)
            {
                const double x = s[i].x;
                const double y = s[i].y;
                const double w = h[6] * x + h[7] * y + 1.;
                const double iw = 1. / ((std::fabs(w) < 1e-20) ? 1e-20 : w);
                const double u = (h[0] * x + h[1] * y + h[2]) * iw;
                const double v = (h[3] * x + h[4] * y + h[5]) * iw;
                const double ru = d[i].x - u;
                const double rv = d[i].y - v;
                error += ru * ru + rv * rv;
                refine.add(x, y, u, v, iw, ru, rv);
            }
            if (!(error < bestError))
            {
                break; // The last step didn't help, so keep the one before
            }
            const bool converged = (bestError - error) <= 1e-12 * bestError;
            best = h;
            bestError = error;
            if (converged || (step == maxSteps) || !refine.solve())
            {
                break;
            }
            double change = 0;
            for (size_t i = 0; i < 8; i++)
            {
                h[i] += refine.b[i];
                change = std::max(change, std::fabs(refine.b[i]));
            }
            if (change < 1e-7) // The next step would be about the square of this one
            {
                best = h;
                break;
            }
        }
        h = best;
    }
    return dstNorm.backward() * Homography{std::array<double, 9>{h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.}} * srcNorm.forward();
}

template <size_t N>
std::optional<Homography> fitHomography(const std::array<cv::Point2d, N> &src, const std::array<cv::Point2d, N> &dst)
{
    return fitHomography(src.data(), dst.data(), N);
}

#endif
