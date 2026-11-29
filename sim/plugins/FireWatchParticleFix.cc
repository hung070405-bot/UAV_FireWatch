#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_set>

#include <gz/common/Event.hh>
#include <gz/plugin/Register.hh>
#include <gz/rendering/Material.hh>
#include <gz/rendering/ParticleEmitter.hh>
#include <gz/rendering/RenderEngine.hh>
#include <gz/rendering/RenderingIface.hh>
#include <gz/rendering/Scene.hh>
#include <gz/sim/System.hh>
#include <gz/sim/rendering/Events.hh>

namespace firewatch
{
/// Disables OGRE2 depth writes on particle emitter billboards on PreRender so
/// smoke and flame quads blend smoothly without rectangular depth-buffer cutouts.
class ParticleFix : public gz::sim::System, public gz::sim::ISystemConfigure
{
public:
  void Configure(const gz::sim::Entity &,
                 const std::shared_ptr<const sdf::Element> &,
                 gz::sim::EntityComponentManager &,
                 gz::sim::EventManager &_eventMgr) override
  {
    this->conn = _eventMgr.Connect<gz::sim::events::PreRender>(
        std::bind(&ParticleFix::OnPreRender, this));
  }

private:
  void OnPreRender()
  {
    for (const auto &engName : gz::rendering::loadedEngines())
    {
      auto *engine = gz::rendering::engine(engName);
      if (!engine)
        continue;
      for (unsigned int s = 0; s < engine->SceneCount(); ++s)
      {
        auto scene = engine->SceneByIndex(s);
        if (!scene || !scene->IsInitialized())
          continue;
        unsigned int count = scene->VisualCount();
        for (unsigned int i = 0; i < count; ++i)
        {
          auto vis = scene->VisualByIndex(i);
          auto emitter = std::dynamic_pointer_cast<gz::rendering::ParticleEmitter>(vis);
          if (!emitter)
            continue;
          const auto key = reinterpret_cast<std::uintptr_t>(emitter.get());
          if (this->patched.count(key))
            continue;
          auto mat = emitter->Material();
          if (!mat)
            continue;
          try
          {
            mat->SetDepthWriteEnabled(false);
            mat->SetDepthCheckEnabled(true);
            mat->SetAlphaFromTexture(true, 0.0, false);
            emitter->SetMaterial(mat);
            this->patched.insert(key);
          }
          catch (...)
          {
          }
        }
      }
    }
  }

  gz::common::ConnectionPtr conn;
  std::unordered_set<std::uintptr_t> patched;
};
}  // namespace firewatch

GZ_ADD_PLUGIN(
    firewatch::ParticleFix,
    gz::sim::System,
    firewatch::ParticleFix::ISystemConfigure)
GZ_ADD_PLUGIN_ALIAS(firewatch::ParticleFix, "firewatch::ParticleFix")
