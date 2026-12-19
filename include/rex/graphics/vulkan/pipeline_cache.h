#pragma once
/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <rex/graphics/fh1_shader_pack.h>
#include <rex/graphics/pipeline/shader/spirv_translator.h>
#include <rex/hash.h>
#include <rex/platform.h>
#include <rex/thread.h>
#include <rex/graphics/primitive_processor.h>
#include <rex/graphics/register_file.h>
#include <rex/graphics/registers.h>
#include <rex/graphics/vulkan/render_target_cache.h>
#include <rex/graphics/vulkan/shader.h>
#include <rex/graphics/xenos.h>
#include <rex/ui/vulkan/api.h>

namespace rex::graphics::vulkan {

class VulkanCommandProcessor;

// TODO(Triang3l): Create a common base for both the Vulkan and the Direct3D
// implementations.
// Shader translations kept across live renderer rebuilds, by draw resolution
// scale (baked into the SPIR-V): a rebuild back to a scale used before loads
// them as precompiled binaries instead of translating them again. Filled
// from the outgoing pipeline cache at a rebuild only, so it costs nothing
// until the scale changes.
class VulkanRetainedTranslations {
 public:
  struct Entry {
    std::vector<uint8_t> binary;
    std::vector<SpirvShader::TextureBinding> texture_bindings;
    std::vector<SpirvShader::SamplerBinding> sampler_bindings;
    uint32_t used_texture_mask = 0;
  };
  // Scale x, scale y, shader type, ucode hash, modification.
  using Key = std::tuple<uint32_t, uint32_t, uint32_t, uint64_t, uint64_t>;
  std::mutex mutex;
  std::map<Key, Entry> entries;
  size_t bytes = 0;
};

class VulkanPipelineCache {
 public:
  static constexpr size_t kLayoutUIDEmpty = 0;

  class PipelineLayoutProvider {
   public:
    virtual ~PipelineLayoutProvider() {}
    virtual VkPipelineLayout GetPipelineLayout() const = 0;

   protected:
    PipelineLayoutProvider() = default;
  };

  VulkanPipelineCache(VulkanCommandProcessor& command_processor, const RegisterFile& register_file,
                      VulkanRenderTargetCache& render_target_cache,
                      VkShaderStageFlags guest_shader_vertex_stages);
  ~VulkanPipelineCache();

  bool Initialize();
  void Shutdown();
  void InitializeShaderStorage(const std::filesystem::path& cache_root, uint32_t title_id,
                               bool blocking);
  uint64_t WaitForBackgroundPrewarm();
  void ShutdownShaderStorage();
  void EndSubmission();

  VulkanShader* LoadShader(xenos::ShaderType shader_type, const uint32_t* host_address,
                           uint32_t dword_count);
  // With the microcode hash already computed (XXH3 of the microcode).
  VulkanShader* LoadShader(xenos::ShaderType shader_type, const uint32_t* host_address,
                           uint32_t dword_count, uint64_t data_hash);
  // Analyze shader microcode on the translator thread.
  void AnalyzeShaderUcode(Shader& shader) { shader.AnalyzeUcode(ucode_disasm_buffer_); }

  // Retrieves the shader modification for the current state. The shader must
  // have microcode analyzed.
  SpirvShaderTranslator::Modification GetCurrentVertexShaderModification(
      const Shader& shader, Shader::HostVertexShaderType host_vertex_shader_type,
      uint32_t interpolator_mask, bool ps_param_gen_used) const;
  SpirvShaderTranslator::Modification GetCurrentPixelShaderModification(
      const Shader& shader, uint32_t interpolator_mask, uint32_t param_gen_pos,
      reg::RB_DEPTHCONTROL normalized_depth_control) const;

  bool EnsureShadersTranslated(VulkanShader::VulkanTranslation* vertex_shader,
                               VulkanShader::VulkanTranslation* pixel_shader);
  enum class TranslationRequest { kReady, kPending, kFailed };
  // EnsureShadersTranslated, but with vulkan_async_shader_translation a
  // shader not translated yet goes to a worker and the draw is skipped
  // (kPending) until it is ready, as for a pipeline still being built.
  TranslationRequest RequestShadersTranslated(VulkanShader::VulkanTranslation* vertex_shader,
                                              VulkanShader::VulkanTranslation* pixel_shader);
  // TODO(Triang3l): Return a deferred creation handle.
  // The persistent driver pipeline cache (vulkan_pipeline_cache_persist), for
  // pipelines other subsystems create, or null. Each use counts a creation so
  // the cache is saved again.
  VkPipelineCache UsePersistentVkPipelineCache() {
    vk_pipeline_cache_creations_.fetch_add(1, std::memory_order_relaxed);
    return vk_pipeline_cache_;
  }
  // A live rebuild (draw resolution scale) hands the driver's pipeline cache
  // from the old pipeline cache to the new one, so tens of megabytes are not
  // saved and read back between frames. Release closes the shader storage and
  // returns the cache (or null) and whether it holds unsaved pipelines; Adopt,
  // before InitializeShaderStorage, makes the next load take it instead of
  // the file.
  VkPipelineCache ReleasePersistentVkPipelineCache(bool& unsaved);
  // Adds this cache's translations to the store (for its draw resolution
  // scale); the next caches take theirs from it (UseRetainedTranslations).
  void RetainTranslations(VulkanRetainedTranslations& store);
  void UseRetainedTranslations(VulkanRetainedTranslations* store) { retained_translations_ = store; }
  void AdoptPersistentVkPipelineCache(VkPipelineCache cache, bool unsaved) {
    adopted_vk_pipeline_cache_ = cache;
    adopted_vk_pipeline_cache_unsaved_ = unsaved;
  }

  bool ConfigurePipeline(
      VulkanShader::VulkanTranslation* vertex_shader, VulkanShader::VulkanTranslation* pixel_shader,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      reg::RB_DEPTHCONTROL normalized_depth_control, uint32_t normalized_color_mask,
      VulkanRenderTargetCache::RenderPassKey render_pass_key, VkPipeline& pipeline_out,
      const PipelineLayoutProvider*& pipeline_layout_out, void** pipeline_handle_out = nullptr);
  bool IsCreatingPipelines() const;
  // vulkan_async_pipeline_bind_on_replay: draws record a pipeline that is
  // still being built, bound by AwaitPipeline when the submission replays.
  bool binds_on_replay() const { return bind_on_replay_; }
  // Waits up to wait_ms for the pipeline behind a ConfigurePipeline handle;
  // VK_NULL_HANDLE when it is still not built or failed.
  VkPipeline AwaitPipeline(void* handle, int32_t wait_ms, double* waited_ms_out = nullptr) const;
  void GetPipelineAndLayoutByHandle(void* handle, VkPipeline& pipeline_out,
                                    const PipelineLayoutProvider*& pipeline_layout_out,
                                    bool* is_placeholder_out = nullptr) const;

 private:
  REXPACKEDSTRUCT(ShaderStoredHeader, {
    uint64_t ucode_data_hash;

    uint32_t ucode_dword_count : 31;
    xenos::ShaderType type : 1;

    static constexpr uint32_t kVersion = 0x20201219;
  });

  enum class PipelineGeometryShader : uint32_t {
    kNone,
    kPointList,
    kRectangleList,
    kQuadList,
  };

  enum class PipelinePrimitiveTopology : uint32_t {
    kPointList,
    kLineList,
    kLineStrip,
    kTriangleList,
    kTriangleStrip,
    kTriangleFan,
    kLineListWithAdjacency,
    kPatchList,
  };

  enum class PipelinePolygonMode : uint32_t {
    kFill,
    kLine,
    kPoint,
  };

  enum class PipelineBlendFactor : uint32_t {
    kZero,
    kOne,
    kSrcColor,
    kOneMinusSrcColor,
    kDstColor,
    kOneMinusDstColor,
    kSrcAlpha,
    kOneMinusSrcAlpha,
    kDstAlpha,
    kOneMinusDstAlpha,
    kConstantColor,
    kOneMinusConstantColor,
    kConstantAlpha,
    kOneMinusConstantAlpha,
    kSrcAlphaSaturate,
  };

  // Update PipelineDescription::kVersion if anything is changed!
  REXPACKEDSTRUCT(PipelineRenderTarget, {
    PipelineBlendFactor src_color_blend_factor : 4;  // 4
    PipelineBlendFactor dst_color_blend_factor : 4;  // 8
    xenos::BlendOp color_blend_op : 3;               // 11
    PipelineBlendFactor src_alpha_blend_factor : 4;  // 15
    PipelineBlendFactor dst_alpha_blend_factor : 4;  // 19
    xenos::BlendOp alpha_blend_op : 3;               // 22
    uint32_t color_write_mask : 4;                   // 26
  });

  REXPACKEDSTRUCT(PipelineDescription, {
    uint64_t vertex_shader_hash;
    uint64_t vertex_shader_modification;
    // 0 if no pixel shader.
    uint64_t pixel_shader_hash;
    uint64_t pixel_shader_modification;
    VulkanRenderTargetCache::RenderPassKey render_pass_key;

    // Shader stages.
    PipelineGeometryShader geometry_shader : 2;  // 2
    // Input assembly.
    PipelinePrimitiveTopology primitive_topology : 3;  // 5
    uint32_t primitive_restart : 1;                    // 6
    xenos::TessellationMode tessellation_mode : 2;     // 8
    // Rasterization.
    uint32_t depth_clamp_enable : 1;       // 9
    PipelinePolygonMode polygon_mode : 2;  // 11
    uint32_t cull_front : 1;               // 12
    uint32_t cull_back : 1;                // 13
    uint32_t front_face_clockwise : 1;     // 14
    uint32_t rasterizer_discard : 1;       // 15
    // Depth / stencil.
    uint32_t depth_write_enable : 1;                      // 16
    xenos::CompareFunction depth_compare_op : 3;          // 19
    uint32_t stencil_test_enable : 1;                     // 20
    xenos::StencilOp stencil_front_fail_op : 3;           // 23
    xenos::StencilOp stencil_front_pass_op : 3;           // 26
    xenos::StencilOp stencil_front_depth_fail_op : 3;     // 29
    xenos::CompareFunction stencil_front_compare_op : 3;  // 32
    xenos::StencilOp stencil_back_fail_op : 3;            // 35

    xenos::StencilOp stencil_back_pass_op : 3;           // 3
    xenos::StencilOp stencil_back_depth_fail_op : 3;     // 6
    xenos::CompareFunction stencil_back_compare_op : 3;  // 9
    uint32_t sample_rate_shading : 1;                    // 10
    uint32_t inspection_view : 2;

    // Filled only for the attachments present in the render pass object.
    PipelineRenderTarget render_targets[xenos::kMaxColorRenderTargets];

    // Including all the padding, for a stable hash.
    static constexpr uint32_t kVersion = 0x20261018;
    PipelineDescription() {
      Reset();
    }
    PipelineDescription(const PipelineDescription& description) {
      std::memcpy(this, &description, sizeof(*this));
    }
    PipelineDescription& operator=(const PipelineDescription& description) {
      std::memcpy(this, &description, sizeof(*this));
      return *this;
    }
    bool operator==(const PipelineDescription& description) const {
      return std::memcmp(this, &description, sizeof(*this)) == 0;
    }
    void Reset() {
      std::memset(this, 0, sizeof(*this));
    }
    uint64_t GetHash() const {
      return XXH3_64bits(this, sizeof(*this));
    }
    struct Hasher {
      size_t operator()(const PipelineDescription& description) const {
        return size_t(description.GetHash());
      }
    };
  });
  REXPACKEDSTRUCT(PipelineStoredDescription, {
    uint64_t description_hash;
    PipelineDescription description;
  });
  // spirv_specialize_texture_signs: a pipeline with the texture signs its
  // shaders were specialized for. The hash covers the description and signs.
  REXPACKEDSTRUCT(SpecializedStoredDescription, {
    uint64_t hash;
    PipelineDescription description;
    uint32_t texture_signs[8];
  });

  struct Pipeline {
    std::atomic<VkPipeline> pipeline{VK_NULL_HANDLE};
    // The layouts are owned by the VulkanCommandProcessor, and must not be
    // destroyed by it while the pipeline cache is active.
    std::atomic<const PipelineLayoutProvider*> pipeline_layout{nullptr};
    std::atomic<bool> is_placeholder{false};
    // A texture-sign variant's pipeline without the specialization, drawn
    // with while the variant is built (vulkan_signs_generic_fallback).
    const Pipeline* generic = nullptr;
    Pipeline() = default;
    Pipeline(const PipelineLayoutProvider* pipeline_layout_provider)
        : pipeline_layout(pipeline_layout_provider) {}
    Pipeline(const Pipeline& other)
        : pipeline(other.pipeline.load(std::memory_order_acquire)),
          pipeline_layout(other.pipeline_layout.load(std::memory_order_acquire)),
          is_placeholder(other.is_placeholder.load(std::memory_order_acquire)),
          generic(other.generic) {}
    Pipeline& operator=(const Pipeline& other) {
      if (this == &other) {
        return *this;
      }
      pipeline.store(other.pipeline.load(std::memory_order_acquire), std::memory_order_release);
      pipeline_layout.store(other.pipeline_layout.load(std::memory_order_acquire),
                            std::memory_order_release);
      is_placeholder.store(other.is_placeholder.load(std::memory_order_acquire),
                           std::memory_order_release);
      generic = other.generic;
      return *this;
    }
  };

  static bool IsBuilt(const Pipeline* pipeline);
  void LoadAotPipelines(const std::filesystem::path& path,
                        std::vector<PipelineStoredDescription>& descriptions,
                        std::set<std::pair<uint64_t, uint64_t>>& translations_needed);
  const Pipeline* FindSignsGenericFallback(const PipelineDescription& description) const;

  // Description that can be passed from the command processor thread to the
  // creation threads, with everything needed from caches pre-looked-up.
  struct PipelineCreationArguments {
    uint8_t priority = 0;
    std::pair<const PipelineDescription, Pipeline>* pipeline = nullptr;
    const PipelineLayoutProvider* pipeline_layout = nullptr;
    // Guest shader translation (VS or TES depending on host vertex type).
    const VulkanShader::VulkanTranslation* vertex_shader = nullptr;
    const VulkanShader::VulkanTranslation* pixel_shader = nullptr;
    // Non-guest stages for tessellation.
    VkShaderModule tessellation_vertex_shader = VK_NULL_HANDLE;
    VkShaderModule tessellation_control_shader = VK_NULL_HANDLE;
    uint32_t tessellation_patch_control_points = 0;
    VkShaderModule geometry_shader = VK_NULL_HANDLE;
    // VK_NULL_HANDLE when dynamic rendering is used.
    VkRenderPass render_pass = VK_NULL_HANDLE;
    // spirv_specialize_texture_signs: the signs words given to the shaders.
    bool specialize_texture_signs = false;
    std::array<uint32_t, 8> texture_signs{};
  };
  struct PipelineCreationArgumentsPriorityComparator {
    bool operator()(const PipelineCreationArguments& a, const PipelineCreationArguments& b) const {
      return a.priority < b.priority;
    }
  };

  union TessellationControlShaderKey {
    uint32_t key;
    struct {
      Shader::HostVertexShaderType host_vertex_shader_type : Shader::kHostVertexShaderTypeBitCount;
      xenos::TessellationMode tessellation_mode : 2;
    };

    TessellationControlShaderKey() : key(0) { static_assert_size(*this, sizeof(key)); }

    struct Hasher {
      size_t operator()(const TessellationControlShaderKey& key) const {
        return std::hash<uint32_t>{}(key.key);
      }
    };
    bool operator==(const TessellationControlShaderKey& other_key) const {
      return key == other_key.key;
    }
  };

  union GeometryShaderKey {
    uint32_t key;
    struct {
      PipelineGeometryShader type : 2;
      uint32_t interpolator_count : 5;
      uint32_t user_clip_plane_count : 3;
      uint32_t user_clip_plane_cull : 1;
      uint32_t has_vertex_kill_and : 1;
      uint32_t has_point_size : 1;
      uint32_t has_point_coordinates : 1;
      // PA_CL_CLIP_CNTL::ps_ucp_mode for point primitives.
      uint32_t point_ps_ucp_mode : 2;
    };

    GeometryShaderKey() : key(0) { static_assert_size(*this, sizeof(key)); }

    struct Hasher {
      size_t operator()(const GeometryShaderKey& key) const {
        return std::hash<uint32_t>{}(key.key);
      }
    };
    bool operator==(const GeometryShaderKey& other_key) const { return key == other_key.key; }
    bool operator!=(const GeometryShaderKey& other_key) const { return !(*this == other_key); }
  };


  bool TranslateAnalyzedShader(SpirvShaderTranslator& translator,
                               VulkanShader::VulkanTranslation& translation);
  // The two halves of TranslateAnalyzedShader: the binary and the module,
  // which a worker may make, then the binding layouts and the observer, on
  // the command processor thread.
  bool TranslateShaderBinary(SpirvShaderTranslator& translator,
                             VulkanShader::VulkanTranslation& translation, bool& observe);
  void FinishShaderTranslation(VulkanShader::VulkanTranslation& translation, bool observe);
  struct TranslationJob {
    VulkanShader::VulkanTranslation* translation;
    bool translated;
    bool observe;
  };
  void TranslationThread();
  void CollectTranslations();
  // Waits for the queued translations and finishes them.
  void StopTranslationThread();

  void WritePipelineRenderTargetDescription(reg::RB_BLENDCONTROL blend_control, uint32_t write_mask,
                                            PipelineRenderTarget& render_target_out) const;
  bool GetCurrentStateDescription(
      const VulkanShader::VulkanTranslation* vertex_shader,
      const VulkanShader::VulkanTranslation* pixel_shader,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      reg::RB_DEPTHCONTROL normalized_depth_control, uint32_t normalized_color_mask,
      VulkanRenderTargetCache::RenderPassKey render_pass_key,
      PipelineDescription& description_out) const;

  // Whether the pipeline for the given description is supported by the device.
  bool ArePipelineRequirementsMet(const PipelineDescription& description) const;

  static bool GetGeometryShaderKey(PipelineGeometryShader geometry_shader_type,
                                   SpirvShaderTranslator::Modification vertex_shader_modification,
                                   SpirvShaderTranslator::Modification pixel_shader_modification,
                                   GeometryShaderKey& key_out);
  static uint32_t GetTessellationPatchControlPointCount(
      Shader::HostVertexShaderType host_vertex_shader_type,
      xenos::TessellationMode tessellation_mode);
  VkShaderModule GetTessellationVertexShader(bool adaptive);
  VkShaderModule GetTessellationControlShader(Shader::HostVertexShaderType host_vertex_shader_type,
                                              xenos::TessellationMode tessellation_mode);
  VkShaderModule GetGeometryShader(GeometryShaderKey key);
  bool TryGetPipelineCreationArgumentsForDescription(
      const PipelineDescription& description,
      std::pair<const PipelineDescription, Pipeline>* pipeline,
      PipelineCreationArguments& creation_arguments, bool for_placeholder = false);

  // Can be called from creation threads - all needed data must be fully set up
  // at the point of the call: shaders must be translated, and the pipeline
  // layout and render pass object (unless dynamic rendering is used) must be
  // available.
  // vulkan_pipeline_statistics: logs the driver's statistics for a pipeline.
  void LogPipelineStatistics(VkPipeline pipeline,
                             const PipelineCreationArguments& creation_arguments);
  bool EnsurePipelineCreated(const PipelineCreationArguments& creation_arguments,
                             VkShaderModule fragment_shader_override = VK_NULL_HANDLE);
  void CreationThread(size_t thread_index);
  void StartBackgroundPrewarm(std::vector<PipelineCreationArguments> creations,
                              int32_t threads);
  // Creates the stored pipeline at the index, or waits for the thread that
  // already is.
  void RunBackgroundPrewarmEntry(size_t index);
  // For a pipeline the background prewarm has not built yet.
  void AwaitBackgroundPrewarm(const Pipeline& pipeline);
  void StopBackgroundPrewarm();
  void CreateQueuedPipelinesOnProcessorThread();
  void ProcessDeferredPipelineDestructions(bool force_all);

  VulkanCommandProcessor& command_processor_;
  const RegisterFile& register_file_;
  VulkanRenderTargetCache& render_target_cache_;
  VkShaderStageFlags guest_shader_vertex_stages_;

  // Temporary storage for AnalyzeUcode calls on the processor thread.
  string::StringBuffer ucode_disasm_buffer_;
  // Reusable shader translator on the command processor thread.
  std::unique_ptr<SpirvShaderTranslator> shader_translator_;
  // vulkan_async_shader_translation: one worker, so that a shader's first
  // translation, which sets its bindings, is never racing another one.
  bool async_translation_ = false;
  bool bind_on_replay_ = false;
  // vulkan_async_pipeline_no_placeholder, or implied by bind_on_replay_.
  bool no_placeholder_ = false;
  std::unique_ptr<SpirvShaderTranslator> async_shader_translator_;
  std::unique_ptr<rex::thread::Thread> translation_thread_;
  std::mutex translation_mutex_;
  std::condition_variable translation_cond_;
  std::deque<VulkanShader::VulkanTranslation*> translation_queue_;
  std::vector<TranslationJob> translation_done_;
  std::atomic<bool> translation_has_done_{false};
  bool translation_stop_ = false;
  // Queued or on the worker; only the command processor thread reads it.
  std::unordered_set<const VulkanShader::VulkanTranslation*> translations_pending_;
  // FH1 precompiled SPIR-V (NP-12.6): translations looked up before the
  // translator runs; misses are translated as before.
  Fh1ShaderPack fh1_shader_pack_;
  // The pack identity of this device and configuration (see
  // Fh1ShaderPackConfig).
  Fh1ShaderPack::Config Fh1ShaderPackConfig() const;
  std::atomic<uint64_t> fh1_shader_pack_hits_{0};
  std::atomic<uint64_t> fh1_shader_pack_misses_{0};
  // vulkan_shader_overrides: swaps a valid translation's bytecode for its
  // hand-edited form (or a vulkan_shader_override_dir file), keeping the
  // original for captures.
  void ApplyShaderOverride(VulkanShader::VulkanTranslation& translation);
  std::atomic<uint32_t> shader_override_hits_{0};
  void ObserveTranslation(const VulkanShader& shader,
                          const VulkanShader::VulkanTranslation& translation);

  struct LayoutUID {
    size_t uid;
    size_t vector_span_offset;
    size_t vector_span_length;
  };
  std::mutex layouts_mutex_;
  // Texture binding layouts of different shaders, for obtaining layout UIDs.
  std::vector<VulkanShader::TextureBinding> texture_binding_layouts_;
  // Map of texture binding layouts used by shaders, for obtaining UIDs. Keys
  // are XXH3 hashes of layouts, values need manual collision resolution using
  // layout_vector_offset:layout_length of texture_binding_layouts_.
  std::unordered_multimap<uint64_t, LayoutUID, rex::IdentityHasher<uint64_t>>
      texture_binding_layout_map_;

  // Ucode hash -> shader.
  std::unordered_map<uint64_t, VulkanShader*, rex::IdentityHasher<uint64_t>> shaders_;
  // A direct-mapped front for shaders_: the title reloads the same few
  // shaders every draw.
  std::array<std::pair<uint64_t, VulkanShader*>, 64> shader_lookup_memo_ = {};

  // Geometry shaders for Xenos primitive types not supported by Vulkan.
  // Stores VK_NULL_HANDLE if failed to create.
  std::unordered_map<GeometryShaderKey, VkShaderModule, GeometryShaderKey::Hasher>
      geometry_shaders_;

  // Fixed-function emulation shaders for tessellation.
  bool tessellation_indexed_vertex_shader_attempted_ = false;
  VkShaderModule tessellation_indexed_vertex_shader_ = VK_NULL_HANDLE;
  bool tessellation_adaptive_vertex_shader_attempted_ = false;
  VkShaderModule tessellation_adaptive_vertex_shader_ = VK_NULL_HANDLE;
  std::unordered_map<TessellationControlShaderKey, VkShaderModule,
                     TessellationControlShaderKey::Hasher>
      tessellation_control_shaders_;

  // Empty depth-only pixel shader for writing to depth buffer using fragment
  // shader interlock when no Xenos pixel shader provided.
  VkShaderModule depth_only_fragment_shader_ = VK_NULL_HANDLE;
  VkShaderModule placeholder_pixel_shader_ = VK_NULL_HANDLE;
  VkShaderModule inspection_overdraw_shader_ = VK_NULL_HANDLE;
  std::mutex inspection_shader_mutex_;
  // Depth-only shaders for float24 emulation when no Xenos pixel shader is
  // provided in host render target mode.
  VkShaderModule depth_float24_truncate_fragment_shader_ = VK_NULL_HANDLE;
  VkShaderModule depth_float24_round_fragment_shader_ = VK_NULL_HANDLE;

  std::unordered_map<PipelineDescription, Pipeline, PipelineDescription::Hasher> pipelines_;
  // Pipelines with their texture signs specialized, by the description and
  // the signs of the textures their shaders use; never stored.
  struct SpecializedKey {
    PipelineDescription description;
    std::array<uint32_t, 8> texture_signs;
    bool operator==(const SpecializedKey& other) const {
      return description == other.description && texture_signs == other.texture_signs;
    }
  };
  struct SpecializedKeyHasher {
    size_t operator()(const SpecializedKey& key) const {
      return size_t(key.description.GetHash() ^
                    XXH3_64bits(key.texture_signs.data(), sizeof(key.texture_signs)));
    }
  };
  std::unordered_map<SpecializedKey,
                     std::unique_ptr<std::pair<const PipelineDescription, Pipeline>>,
                     SpecializedKeyHasher>
      specialized_pipelines_;

  // Previously used pipeline, to avoid lookups if the state wasn't changed.
  const std::pair<const PipelineDescription, Pipeline>* last_pipeline_ = nullptr;
  // <Submission index, pipeline>.
  std::deque<std::pair<uint64_t, VkPipeline>> deferred_destroy_pipelines_;
  std::mutex deferred_destroy_lock_;

  // Currently open shader storage path.
  std::filesystem::path shader_storage_cache_root_;
  uint32_t shader_storage_title_id_ = 0;
  // The driver's own pipeline cache (AP-2.6): kept beside the shader
  // storage, so a restart does not compile the title's pipelines again.
  VkPipelineCache vk_pipeline_cache_ = VK_NULL_HANDLE;
  std::filesystem::path vk_pipeline_cache_path_;
  std::atomic<uint64_t> vk_pipeline_cache_creations_{0};
  uint64_t vk_pipeline_cache_saved_creations_ = 0;
  uint64_t vk_pipeline_cache_saved_time_ms_ = 0;
  // The GPU commands thread's view: the creation count of the last save it
  // requested (the save itself runs on the storage write thread).
  uint64_t vk_pipeline_cache_requested_creations_ = 0;
  // Release/Adopt: set while ShutdownShaderStorage keeps the cache.
  bool release_vk_pipeline_cache_ = false;
  VulkanRetainedTranslations* retained_translations_ = nullptr;
  std::atomic<uint64_t> retained_translation_hits_{0};
  VkPipelineCache adopted_vk_pipeline_cache_ = VK_NULL_HANDLE;
  bool adopted_vk_pipeline_cache_unsaved_ = false;
  void LoadVkPipelineCache();
  void SaveVkPipelineCache();

  // Shader storage output stream, for preload in the next emulator runs.
  FILE* shader_storage_file_ = nullptr;
  // For only writing shaders to the currently open storage once, incremented
  // when switching the storage.
  uint32_t shader_storage_index_ = 0;
  bool shader_storage_file_flush_needed_ = false;

  // Pipeline storage output stream, for preload in the next emulator runs.
  FILE* pipeline_storage_file_ = nullptr;
  bool pipeline_storage_file_flush_needed_ = false;
  // Specialized pipelines (SpecializedStoredDescription), flushed with the
  // pipeline storage.
  FILE* specialized_storage_file_ = nullptr;

  // Thread for asynchronous writing to the storage streams.
  void StorageWriteThread();
  std::mutex storage_write_request_lock_;
  std::condition_variable storage_write_request_cond_;
  // Storage thread input is protected with storage_write_request_lock_, and the
  // thread is notified about its change via storage_write_request_cond_.
  std::deque<const Shader*> storage_write_shader_queue_;
  std::deque<PipelineStoredDescription> storage_write_pipeline_queue_;
  std::deque<SpecializedStoredDescription> storage_write_specialized_queue_;
  bool storage_write_flush_shaders_ = false;
  bool storage_write_flush_pipelines_ = false;
  bool storage_write_save_vk_pipeline_cache_ = false;
  bool storage_write_thread_shutdown_ = false;
  std::unique_ptr<rex::thread::Thread> storage_write_thread_;

  mutable std::mutex creation_request_lock_;
  std::condition_variable creation_request_cond_;
  std::priority_queue<PipelineCreationArguments, std::vector<PipelineCreationArguments>,
                      PipelineCreationArgumentsPriorityComparator>
      creation_queue_;
  size_t creation_threads_busy_ = 0;
  bool startup_loading_ = false;
  std::unique_ptr<rex::thread::Event> creation_completion_event_;
  bool creation_completion_set_event_ = false;
  size_t creation_threads_shutdown_from_ = SIZE_MAX;
  std::vector<std::unique_ptr<rex::thread::Thread>> creation_threads_;

  // Stored pipelines created behind the running title
  // (vulkan_pipeline_prewarm_background). Everything but the atomics is
  // fixed once the threads start.
  struct BackgroundPrewarm {
    std::vector<PipelineCreationArguments> creations;
    // 0 queued, 1 being created, 2 done.
    std::unique_ptr<std::atomic<uint8_t>[]> states;
    std::unordered_map<const Pipeline*, size_t> index;
    std::atomic<size_t> next{0};
    std::atomic<size_t> remaining{0};
    std::atomic<bool> stop{false};
    std::chrono::steady_clock::time_point start;
    std::vector<std::unique_ptr<rex::thread::Thread>> threads;
  };
  std::unique_ptr<BackgroundPrewarm> background_prewarm_;
};

}  // namespace rex::graphics::vulkan
