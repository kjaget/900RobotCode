  #include "deeptag_ros/stage2_keypoint_group.h"
  #include "deeptag_ros/stage2_keypoint.h"

  #include <cstdio>

__host__ Stage2KeypointGroup::Stage2KeypointGroup(void)
{
}

__host__ Stage2KeypointGroup::~Stage2KeypointGroup(void) = default;

__host__ void Stage2KeypointGroup::append(const Stage2Keypoint &stage2Keypoint)
{
    append(stage2Keypoint.m_keypointCand.x, stage2Keypoint.m_keypointCand.y, stage2Keypoint.m_scoreCand, stage2Keypoint.m_label);
}

__host__ void Stage2KeypointGroup::append(const float x, const float y, const float score, const int label)
{
    // Score is max confidence of all group member's scores. Use the label from that same
    // member, since the network sometimes finds both labels in 1 square
    if (score > m_score)
    {
        m_score = score;
        m_label = label;
    }
    m_score_sum += score;

    // Keypoints is weighted sum of input keypoints.
    // Weight is normalized confidence of each input
    m_keypoint.x += x * score;
    m_keypoint.y += y * score;
}

__host__ void Stage2KeypointGroup::end()
{
    m_keypoint.x /= m_score_sum;
    m_keypoint.y /= m_score_sum;
}