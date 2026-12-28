#include <auboi5_collision_batch/srv/check_batch.hpp>
#include <moveit/moveit_cpp/moveit_cpp.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/move_group/move_group_capability.h>
#include <moveit/planning_scene_monitor/planning_scene_monitor.h>
#include <pluginlib/class_list_macros.hpp>
#include <algorithm>
#include <cmath>
#include <future>
#include <set>
#include <stdexcept>
#include <thread>

namespace auboi5_collision_batch
{
using Batch = srv::CheckBatch;

class CollisionBatch final : public move_group::MoveGroupCapability
{
public:
  CollisionBatch() : MoveGroupCapability("AuboCollisionBatch") {}

  void initialize() override
  {
    service_ = context_->moveit_cpp_->getNode()->create_service<Batch>(
        "/auboi5/check_batch", [this](std::shared_ptr<Batch::Request> req, std::shared_ptr<Batch::Response> out) {
          try
          {
            evaluate(*req, *out);
          }
          catch (const std::exception& e)
          {
            out->valid.clear();
            out->error = e.what();
          }
          catch (...)
          {
            out->valid.clear();
            out->error = "Unknown MoveIt batch failure";
          }
        });
  }

private:
  rclcpp::Service<Batch>::SharedPtr service_;

  void evaluate(const Batch::Request& in, Batch::Response& out)
  {
    const size_t n = in.positions.size() / 6;
    if (!n || n > 256 || in.positions.size() != 6*n || in.offsets.size() != 3*n ||
        in.product_id.rfind("auboi5_atx_", 0) != 0 || in.joints.size() != 6 ||
        std::set<std::string>(in.joints.begin(), in.joints.end()).size() != 6)
      throw std::runtime_error("Invalid batch dimensions or product");
    for (const auto& field : { &in.positions, &in.offsets })
      for (double x : *field)
        if (!std::isfinite(x))
          throw std::runtime_error("Non-finite sample");

    planning_scene_monitor::LockedPlanningSceneRO live(context_->planning_scene_monitor_);
    const auto& names = live->getRobotModel()->getVariableNames();
    if (names.size() != 6 || !std::is_permutation(names.begin(), names.end(), in.joints.begin()))
      throw std::runtime_error("Unexpected MoveIt joint set");
    moveit_msgs::msg::PlanningSceneComponents components;
    components.components = in.components;
    live->getPlanningSceneMsg(out.snapshot, components);
    const auto object = live->getWorld()->getObject(in.product_id);
    if (!object || object->shapes_.size() != 1 || object->global_shape_poses_.size() != 1)
      throw std::runtime_error("Expected one live product mesh");
    const auto initial = object->pose_;
    const auto shape = object->global_shape_poses_.front();
    const size_t workers = std::min<size_t>({n, 4, std::max(1u, std::thread::hardware_concurrency())});
    out.workers = workers;
    // Detach serially while holding the monitor read lock. No worker writes
    // to the monitored world, another worker's broadphase, or the live arm.
    std::vector<planning_scene::PlanningScenePtr> scenes;
    for (size_t k = 0; k < workers; ++k)
    {
      auto copy = live->diff();
      copy->decoupleParent();
      scenes.push_back(copy);
    }
    std::vector<uint8_t> result(n, 255);
    std::vector<std::future<void>> jobs;
    for (size_t k = 0; k < workers; ++k)
      jobs.push_back(std::async(std::launch::async, [&, k]() {
        auto& scene = *scenes[k];
        auto world = scene.getWorldNonConst();
        moveit::core::RobotState state(scene.getCurrentState());
        collision_detection::CollisionRequest request;
        request.group_name = "";
        request.contacts = request.cost = true;
        request.max_cost_sources = world->size() + scene.getRobotModel()->getLinkModelsWithCollisionGeometry().size();
        request.max_contacts = request.max_cost_sources * request.max_cost_sources;
        for (size_t i = k; i < n; i += workers)
        {
          const Eigen::Vector3d delta(in.offsets[3*i], in.offsets[3*i+1], in.offsets[3*i+2]);
          auto pose = initial;
          pose.translation() += delta;
          if (!delta.isZero(0.) && !world->setObjectPose(in.product_id, pose))
            throw std::runtime_error("MoveIt could not move the private product");
          auto expected = shape;
          expected.translation() += delta;
          const auto moved = world->getObject(in.product_id);
          if (!moved || moved->global_shape_poses_.size()!=1 || moved->shapes_.size()!=1 ||
              moved->shapes_[0] != object->shapes_[0] ||
              !(moved->global_shape_poses_[0].matrix()-expected.matrix()).isZero(1e-10))
            throw std::runtime_error("Product geometry or placement mismatch");
          for (size_t j = 0; j < 6; ++j)
            state.setVariablePosition(in.joints[j], in.positions[6*i+j]);
          state.update();
          collision_detection::CollisionResult collision;
          scene.checkCollision(request, collision, state);
          result[i] = !collision.collision && state.satisfiesBounds() && scene.isStateFeasible(state);
        }
      }));
    for (auto& job : jobs)
      job.get();
    out.valid = std::move(result);
  }
};
}  // namespace auboi5_collision_batch

PLUGINLIB_EXPORT_CLASS(auboi5_collision_batch::CollisionBatch, move_group::MoveGroupCapability)
