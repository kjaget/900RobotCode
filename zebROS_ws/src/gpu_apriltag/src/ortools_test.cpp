#include <cstddef>
#include <cstdint>
#include <vector>

#include "ortools/graph/min_cost_flow.h"
#include "opencv2/core.hpp"

namespace operations_research {
// MinCostFlow simple interface example.
bool assignmentMinFlow(const std::vector<cv::Point2d> &kptsCandWarp,
                     const std::vector<cv::Point3d> &kptsWithIds,
                    const double maxMatchDist)
{
    const auto numGroundTruths = static_cast<NodeIndex>(kptsCandWarp.size());
    const auto numDetections = static_cast<NodeIndex>(kptsWithIds.size());

    // Create a graph with 1 source, 1 sink, and 1 node per ground truth and detection.
    const NodeIndex source = 0;
    const NodeIndex sink = 1 + numGroundTruths + numDetections;
    const auto firstDetection = numGroundTruths + 1;

    // Instantiate a SimpleMinCostFlow solver.
    SimpleMinCostFlow m_minCostFlow(sink + 2);

    // Add an arc from the source to each GT node
    // The capacity is 1 since at most 1 detection maps to a ground truth
    // Cost is 0 since these are just placeholders to fully connect the graph
    for (NodeIndex groundTruth = 0; groundTruth < numGroundTruths; ++groundTruth)
    {
        m_minCostFlow.AddArcWithCapacityAndUnitCost(source, groundTruth + 1, 1, 0);
    }
    // Create a fully-connected graph between GT nodes and detection nodes
    // Exclude only detections that are not within maxMatchDist of a corresponding GT node
    for (int groundTruth = 0; groundTruth < numGroundTruths; ++groundTruth)
    {
        for (int detection = 0; detection < numDetections; ++detection)
        {
            const auto dist = cv::norm(kptsCandWarp[groundTruth] - cv::Point2d(kptsWithIds[detection].x, kptsWithIds[detection].y));
            if (dist < maxMatchDist)
            {
                // GT nodes are 1 .. numGroundTruths to account for idx 0 source node
                // Detection nodes start after them at firstDetection (right after the end of the source nodes)
                //   and have numDetection entries
                // Capacity is 1 since at most 1 detection maps to a ground truth
                // Cost is an int, so scale by a large factor to avoid truncating losing precision
                m_minCostFlow.AddArcWithCapacityAndUnitCost(groundTruth + 1,
                                                            firstDetection + detection,
                                                            1,
                                                            static_cast<CostValue>(dist * 10000.));
                LOG(INFO) << "GT " << groundTruth << " to detection " << detection
                          << " dist: " << dist
                          << " cost: " << static_cast<CostValue>(dist * 10000.);
            }
        }
    }

    // Add connections from detection nodes to sink
    // Again, these are 0 cost nodes that are just placeholders to fully connect the graph
    for (NodeIndex detection = 0; detection < kptsWithIds.size(); ++detection)
    {
        m_minCostFlow.AddArcWithCapacityAndUnitCost(firstDetection + detection, sink, 1, 0);
    }

    // Add a direct connection between source and sink with enough capacity for
    // all ground truths.  This will only be used if theres no valid detection
    // which can be mapped to a particular ground truth.
    m_minCostFlow.AddArcWithCapacityAndUnitCost(source, sink, numGroundTruths, 10000000.);

    // Set supply for the source node to be the number of ground truths,
    // and the supply for the sink node to be the negative number of detections
    m_minCostFlow.SetNodeSupply(0, static_cast<FlowQuantity>(numGroundTruths));
    for (NodeIndex i = 1; i < sink; ++i)
    {
        m_minCostFlow.SetNodeSupply(i, 0);
    }
    m_minCostFlow.SetNodeSupply(sink, -static_cast<FlowQuantity>(numGroundTruths));

#if 0
        for (ArcIndex arc = 0; arc < m_minCostFlow.NumArcs(); ++arc)
        {
            LOG(INFO) << "Arc " << arc << " from " << m_minCostFlow.Tail(arc)
                      << " to " << m_minCostFlow.Head(arc)
                      << " with capacity " << m_minCostFlow.Capacity(arc)
                      << " and unit cost " << m_minCostFlow.UnitCost(arc);
        }

        for (NodeIndex node = 0; node < m_minCostFlow.NumNodes(); ++node)
        {
            LOG(INFO) << "Node " << node << " supply: " << m_minCostFlow.Supply(node);
        }
#endif

    // Find the min cost flow.
    const int status = m_minCostFlow.Solve();

    if (status == SimpleMinCostFlow::OPTIMAL)
    {
        LOG(INFO) << "Total cost: " << m_minCostFlow.OptimalCost();
        LOG(INFO) << "";
        for (ArcIndex i = 0; i < m_minCostFlow.NumArcs(); ++i)
        {
            // Can ignore arcs leading out of source or into sink.
            if (m_minCostFlow.Tail(i) != source && m_minCostFlow.Head(i) != sink)
            {
                // Arcs in the solution have a flow value of 1. Their start and end
                // nodes give an assignment of worker to task.
                if (m_minCostFlow.Flow(i) > 0)
                {
                    LOG(INFO) << "Ground Truth " << m_minCostFlow.Tail(i) - 1
                              << " assigned to detection " << m_minCostFlow.Head(i) - firstDetection
                              << " Cost: " << m_minCostFlow.UnitCost(i);
                }
            }
        }
        return true;
    }
    else
    {
        LOG(INFO) << "Solving the min cost flow problem failed.";
        LOG(INFO) << "Solver status: " << status;
        return false;
    }
}

}  // namespace operations_research

int main()
{
    // const std::vector<cv::Point2d> kptsCandWarp{
    //     {2., 2.},
    //     {4., 4.},
    //     {6., 6.},
    //     {8., 8.},
    //     {10., 10.},
    //     {12., 12.},
    // };

    // const std::vector<cv::Point3d> kptsWithIds{
    //     {1.9, 1.9, 0},
    //     {2.3, 2.3, 0},
    //     {3.75, 3.75, 1},
    //     {4.5, 4.5, 1}
    //     };
    const std::vector<cv::Point2d> kptsCandWarp{
        {29.3863, 33.9631},
        {54.919, 32.2398},
        {81.0241, 30.4797},
        {107.721, 28.6818},
        {135.031, 26.8449},
        {162.976, 24.968},
        {191.577, 23.0497},
        {220.859, 21.089},
        {28.336, 59.3213},
        {54.0478, 57.8679},
        {80.3404, 56.3837},
        {107.234, 54.8677},
        {134.749, 53.319},
        {162.909, 51.7366},
        {191.736, 50.1197},
        {221.255, 48.4673},
        {27.2698, 85.0585},
        {53.1634, 83.8834},
        {79.6463, 82.6837},
        {106.739, 81.4585},
        {134.463, 80.2071},
        {162.842, 78.929},
        {191.898, 77.6233},
        {221.657, 76.2894},
        {26.1875, 111.183},
        {52.2655, 110.295},
        {78.9415, 109.389},
        {106.237, 108.464},
        {134.173, 107.519},
        {162.773, 106.555},
        {192.062, 105.571},
        {222.065, 104.566},
        {25.0887, 137.705},
        {51.3537, 137.113},
        {78.2257, 136.509},
        {105.726, 135.893},
        {133.878, 135.266},
        {162.704, 134.626},
        {192.23, 133.974},
        {222.481, 133.309},
        {23.9729, 164.632},
        {50.4277, 164.345},
        {77.4986, 164.053},
        {105.208, 163.757},
        {133.578, 163.457},
        {162.633, 163.152},
        {192.4, 162.843},
        {222.904, 162.53},
        {22.8398, 191.974},
        {49.4872, 192.002},
        {76.76, 192.032},
        {104.681, 192.066},
        {133.273, 192.103},
        {162.562, 192.145},
        {192.573, 192.19},
        {223.334, 192.241},
        {21.689, 219.741},
        {48.5318, 220.093},
        {76.0096, 220.456},
        {104.145, 220.83},
        {132.964, 221.217},
        {162.489, 221.615},
        {192.749, 222.027},
        {223.772, 222.454}};

    const std::vector<cv::Point3d> kptsWithIds{
        {83.1093, 27.1542, 0},
        {108.709, 29.4281, 0},
        {140.223, 26.9589, 0},
        {146.786, 26.6086, 0},
        {173.945, 28.1193, 0},
        {194.894, 27.8411, 0},
        {196.335, 28.4317, 0},
        {217.108, 25.4562, 0},
        {235.423, 24.1044, 0},
        {21.9411, 36.8293, 0},
        {33.9749, 36.6363, 1},
        {54.7371, 35.118, 0},
        {81.3477, 35.155, 1},
        {255.211, 32.2854, 0},
        {109.66, 33.8192, 1},
        {218.101, 41.8713, 0},
        {233.398, 44.2178, 0},
        {141.195, 53.6407, 1},
        {153.345, 54.1612, 1},
        {176.296, 54.9083, 1},
        {198.484, 47.0102, 0},
        {215.999, 46.9407, 1},
        {22.1121, 57.1866, 0},
        {30.9553, 56.9521, 1},
        {50.58, 61.753, 1},
        {79.5578, 62.6409, 1},
        {107.99, 51.4573, 0},
        {111.754, 47.6992, 1},
        {180.863, 54.9426, 1},
        {111.371, 65.1768, 0},
        {201.808, 54.332, 1},
        {229.175, 72.8407, 1},
        {233.4, 66.2649, 0},
        {23.4424, 73.1855, 0},
        {79.604, 74.6795, 1},
        {112.539, 74.0406, 1},
        {141.926, 78.1297, 1},
        {153.164, 79.288, 1},
        {182.979, 79.6473, 1},
        {200.781, 79.5012, 1},
        {24.5567, 81.5504, 0},
        {50.4929, 80.41, 1},
        {226.336, 81.7484, 1},
        {229.849, 80.2616, 0},
        {78.0904, 86.1984, 1},
        {25.7248, 107.805, 0},
        {50.8874, 108.222, 1},
        {79.1136, 107.752, 1},
        {113.453, 109.836, 0},
        {128.813, 111.73, 0},
        {155.667, 114.246, 0},
        {191.387, 116.919, 0},
        {230.616, 118.606, 0},
        {203.294, 117.166, 0},
        {26.8686, 134.132, 0},
        {51.2368, 139.063, 1},
        {27.9648, 140.635, 0},
        {78.1994, 141.625, 1},
        {120.414, 148.892, 0},
        {155.832, 149.959, 1},
        {190.308, 151.251, 1},
        {225.495, 154.938, 0},
        {28.6309, 166.906, 0},
        {52.1884, 162.455, 1},
        {78.9626, 164.705, 1},
        {51.8933, 167.828, 1},
        {225.864, 168.092, 0},
        {28.9956, 175.156, 0},
        {49.299, 186.689, 1},
        {81.2417, 191.937, 1},
        {123.815, 189.701, 0},
        {156.613, 187.666, 0},
        {192.684, 188.606, 1},
        {227.801, 191.704, 0},
        {28.7473, 197.154, 0},
        {50.1176, 194.335, 1},
        {84.5647, 199.032, 1},
        {48.2209, 201.244, 1},
        {28.1921, 216.292, 0},
        {122.846, 225.326, 0},
        {157.316, 220.971, 1},
        {193.494, 225.896, 0},
        {44.141, 225.624, 1},
        {48.1451, 226.413, 1},
        {80.8887, 227.426, 1},
        {230.83, 226.735, 0},
        {25.6151, 232.319, 0},
        {85.2405, 227.646, 0},
        {116.741, 235.894, 0},
        {125.763, 235.919, 0},
        {159.057, 237.576, 0},
        {190.391, 234.835, 0},
        {205.126, 234.814, 0},
        {255.421, 243.19, 0}};
    constexpr double maxMatchDist = 12.5;

    operations_research::assignmentMinFlow(kptsCandWarp,
                                           kptsWithIds,
                                           maxMatchDist);
    return EXIT_SUCCESS;
}
