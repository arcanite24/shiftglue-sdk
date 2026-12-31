#pragma once
/**
 * Clean-room Qualcomm AI Engine Direct (QNN) v2.x C ABI definitions for
 * dynamic dlopen() loading of libQnnHtp.so and libQnnSystem.so without
 * compile-time proprietary SDK headers.
 *
 * All struct layouts, enum values, and vtable slot offsets are verified
 * against the QNN v2.x binary interface (tested on qnn-runtime 2.53.0).
 */

#include <cstddef>
#include <cstdint>

namespace rex {
namespace ui {
namespace vulkan {
namespace qnn_abi {

using ErrorHandle = uint64_t;
using BackendHandle = void*;
using ContextHandle = void*;
using DeviceHandle = void*;
using GraphHandle = void*;
using LogHandle = void*;
using MemHandle = void*;
using ProfileHandle = void*;
using SignalHandle = void*;
using SystemContextHandle = void*;

constexpr ErrorHandle kSuccess = 0u;
constexpr uint32_t kCoreApiMajorV2 = 2u;
constexpr int32_t kMemInvalidFd = -1;

// Qnn_DataType_t values (QNN v2.x).
constexpr uint32_t kDataTypeInt8 = 0x0008u;
constexpr uint32_t kDataTypeInt16 = 0x0016u;
constexpr uint32_t kDataTypeInt32 = 0x0032u;
constexpr uint32_t kDataTypeUint8 = 0x0108u;
constexpr uint32_t kDataTypeUint16 = 0x0116u;
constexpr uint32_t kDataTypeUint32 = 0x0132u;
constexpr uint32_t kDataTypeFloat16 = 0x0216u;
constexpr uint32_t kDataTypeFloat32 = 0x0232u;
constexpr uint32_t kDataTypeSfixedPoint8 = 0x0308u;
constexpr uint32_t kDataTypeUfixedPoint8 = 0x0408u;
constexpr uint32_t kDataTypeUfixedPoint16 = 0x0416u;
constexpr uint32_t kDataTypeUndefined = 0x7FFFFFFFu;

// Qnn_TensorType_t values.
constexpr uint32_t kTensorTypeAppWrite = 0u;
constexpr uint32_t kTensorTypeAppRead = 1u;
constexpr uint32_t kTensorTypeUndefined = 0x7FFFFFFFu;

// Qnn_TensorDataFormat_t.
constexpr uint32_t kTensorDataFormatFlatBuffer = 0u;

// Qnn_TensorMemType_t.
constexpr uint32_t kTensorMemTypeRaw = 0u;
constexpr uint32_t kTensorMemTypeMemHandle = 1u;
constexpr uint32_t kTensorMemTypeUndefined = 0x7FFFFFFFu;

// Qnn_TensorVersion_t.
constexpr uint32_t kTensorVersion1 = 1u;
constexpr uint32_t kTensorVersion2 = 2u;

// Qnn_Definition_t / Qnn_QuantizationEncoding_t.
constexpr uint32_t kDefinitionDefined = 1u;
constexpr uint32_t kDefinitionUndefined = 0x7FFFFFFFu;
constexpr uint32_t kQuantEncodingScaleOffset = 0u;
constexpr uint32_t kQuantEncodingUndefined = 0x7FFFFFFFu;

// Qnn_MemType_t.
constexpr uint32_t kMemTypeIon = 1u;
constexpr uint32_t kMemTypeCustom = 2u;
constexpr uint32_t kMemTypeDmaBuf = 3u;
constexpr uint32_t kMemTypeUndefined = 0x7FFFFFFFu;

// QnnSystemContext_BinaryInfoVersion_t & GraphInfoVersion_t.
constexpr uint32_t kBinaryInfoV1 = 1u;
constexpr uint32_t kBinaryInfoV2 = 2u;
constexpr uint32_t kBinaryInfoV3 = 3u;
constexpr uint32_t kGraphInfoV1 = 1u;
constexpr uint32_t kGraphInfoV2 = 2u;
constexpr uint32_t kGraphInfoV3 = 3u;

struct Version {
  uint32_t major;
  uint32_t minor;
  uint32_t patch;
};
static_assert(sizeof(Version) == 12u);

struct ApiVersion {
  Version core_api_version;
  Version backend_api_version;
};
static_assert(sizeof(ApiVersion) == 24u);

struct ClientBuffer {
  void* data;
  uint32_t data_size;
};
static_assert(sizeof(ClientBuffer) == 16u);

struct ScaleOffset {
  float scale;
  int32_t offset;
};
static_assert(sizeof(ScaleOffset) == 8u);

struct BwAxisScaleOffsetLayout {
  uint32_t bitwidth;
  int32_t axis;
  uint32_t num_elements;
  float* scales;
  int32_t* offsets;
};
static_assert(sizeof(BwAxisScaleOffsetLayout) == 32u);

struct QuantizeParams {
  uint32_t encoding_definition;
  uint32_t quantization_encoding;
  union {
    ScaleOffset scale_offset;
    BwAxisScaleOffsetLayout bw_axis_pad;
  };
};
static_assert(sizeof(QuantizeParams) == 40u);

struct SparseLayoutHybridCoo {
  uint32_t num_specified_elements;
  uint32_t num_sparse_dimensions;
};

struct SparseParams {
  uint32_t type;
  SparseLayoutHybridCoo hybrid_coo;
};
static_assert(sizeof(SparseParams) == 12u);

struct TensorV1 {
  uint32_t id;
  const char* name;
  uint32_t type;
  uint32_t data_format;
  uint32_t data_type;
  QuantizeParams quantize_params;
  uint32_t rank;
  uint32_t* dimensions;
  uint32_t mem_type;
  union {
    ClientBuffer client_buf;
    MemHandle mem_handle;
  };
};
static_assert(sizeof(TensorV1) == 112u);
static_assert(offsetof(TensorV1, quantize_params) == 32u);
static_assert(offsetof(TensorV1, rank) == 72u);
static_assert(offsetof(TensorV1, dimensions) == 80u);
static_assert(offsetof(TensorV1, mem_type) == 88u);
static_assert(offsetof(TensorV1, client_buf) == 96u);

struct TensorV2 {
  uint32_t id;
  const char* name;
  uint32_t type;
  uint32_t data_format;
  uint32_t data_type;
  QuantizeParams quantize_params;
  uint32_t rank;
  uint32_t* dimensions;
  uint32_t mem_type;
  union {
    ClientBuffer client_buf;
    MemHandle mem_handle;
    void* retrieve_raw;
  };
  uint8_t* is_dynamic_dimensions;
  SparseParams sparse_params;
  uint8_t is_produced;
};
static_assert(sizeof(TensorV2) == 136u);

struct Tensor {
  uint32_t version;
  union {
    TensorV1 v1;
    TensorV2 v2;
  };
};
static_assert(sizeof(Tensor) == 144u);
static_assert(offsetof(Tensor, v1) == 8u);

struct MemShape {
  uint32_t num_dim;
  uint32_t* dim_size;
  const char* shape_config;
};
static_assert(sizeof(MemShape) == 24u);

struct MemIonInfo {
  int32_t fd;
};

struct MemDmaBufInfo {
  int32_t fd;
  void* data;
};
static_assert(sizeof(MemDmaBufInfo) == 16u);

struct MemDescriptor {
  MemShape mem_shape;
  uint32_t data_type;
  uint32_t mem_type;
  union {
    MemIonInfo ion_info;
    void* custom_info;
    MemDmaBufInfo dma_buf_info;
    void* dx12_handle;
  };
};
static_assert(sizeof(MemDescriptor) == 48u);

// Function pointer signatures for QNN v2.x core interface table.
using PfnBackendCreate = ErrorHandle (*)(LogHandle logger, const void** cfg,
                                         BackendHandle* backend);
using PfnBackendFree = ErrorHandle (*)(BackendHandle backend);
using PfnContextCreateFromBinary = ErrorHandle (*)(BackendHandle backend, DeviceHandle device,
                                                   const void** cfg, const void* bin_buf,
                                                   uint64_t bin_size, ContextHandle* context,
                                                   ProfileHandle profile);
using PfnContextFree = ErrorHandle (*)(ContextHandle context, ProfileHandle profile);
using PfnGraphRetrieve = ErrorHandle (*)(ContextHandle context, const char* graph_name,
                                         GraphHandle* graph);
using PfnGraphExecute = ErrorHandle (*)(GraphHandle graph, const Tensor* inputs,
                                        uint32_t num_inputs, Tensor* outputs, uint32_t num_outputs,
                                        ProfileHandle profile, SignalHandle signal);
using PfnMemRegister = ErrorHandle (*)(ContextHandle context, const MemDescriptor* mem_descs,
                                       uint32_t num_descs, MemHandle* mem_handles);
using PfnMemDeRegister = ErrorHandle (*)(const MemHandle* mem_handles, uint32_t num_handles);
using PfnDeviceCreate = ErrorHandle (*)(LogHandle logger, const void** cfg, DeviceHandle* device);
using PfnDeviceFree = ErrorHandle (*)(DeviceHandle device);
using PfnDeviceGetInfrastructure = ErrorHandle (*)(const void** infra);

// Append-only QNN v2.x core function pointer table (slots 0..43 verified
// against QnnInterface.h v2.x; later slots sit strictly after slot 43).
struct InterfaceV2Table {
  void* property_has_capability;       // 0
  PfnBackendCreate backend_create;     // 1
  void* backend_set_config;            // 2
  void* backend_get_api_version;       // 3
  void* backend_get_build_id;          // 4
  void* backend_register_op_package;   // 5
  void* backend_get_supported_ops;     // 6
  void* backend_validate_op_config;    // 7
  PfnBackendFree backend_free;         // 8

  void* context_create;                // 9
  void* context_set_config;            // 10
  void* context_get_binary_size;       // 11
  void* context_get_binary;            // 12
  PfnContextCreateFromBinary context_create_from_binary;  // 13
  PfnContextFree context_free;         // 14

  void* graph_create;                  // 15
  void* graph_create_subgraph;         // 16
  void* graph_set_config;              // 17
  void* graph_add_node;                // 18
  void* graph_finalize;                // 19
  PfnGraphRetrieve graph_retrieve;     // 20
  PfnGraphExecute graph_execute;       // 21
  void* graph_execute_async;           // 22

  void* tensor_create_context_tensor;  // 23
  void* tensor_create_graph_tensor;    // 24

  void* log_create;                    // 25
  void* log_set_log_level;             // 26
  void* log_free;                      // 27

  void* profile_create;                // 28
  void* profile_set_config;            // 29
  void* profile_get_events;            // 30
  void* profile_get_sub_events;        // 31
  void* profile_get_event_data;        // 32
  void* profile_get_ext_event_data;    // 33
  void* profile_free;                  // 34

  PfnMemRegister mem_register;         // 35
  PfnMemDeRegister mem_deregister;     // 36

  void* device_get_platform_info;      // 37
  void* device_free_platform_info;     // 38
  PfnDeviceGetInfrastructure device_get_infrastructure;  // 39
  PfnDeviceCreate device_create;       // 40
  void* device_set_config;             // 41
  void* device_get_info;               // 42
  PfnDeviceFree device_free;           // 43
};
static_assert(offsetof(InterfaceV2Table, backend_create) == 1u * sizeof(void*));
static_assert(offsetof(InterfaceV2Table, context_create_from_binary) == 13u * sizeof(void*));
static_assert(offsetof(InterfaceV2Table, graph_retrieve) == 20u * sizeof(void*));
static_assert(offsetof(InterfaceV2Table, graph_execute) == 21u * sizeof(void*));
static_assert(offsetof(InterfaceV2Table, mem_register) == 35u * sizeof(void*));
static_assert(offsetof(InterfaceV2Table, device_create) == 40u * sizeof(void*));

struct InterfaceRecord {
  uint32_t backend_id;
  const char* provider_name;
  ApiVersion api_version;
  InterfaceV2Table v2;
};
static_assert(offsetof(InterfaceRecord, provider_name) == 8u);
static_assert(offsetof(InterfaceRecord, api_version) == 16u);
static_assert(offsetof(InterfaceRecord, v2) == 40u);

using PfnInterfaceGetProviders = ErrorHandle (*)(const InterfaceRecord*** provider_list,
                                                 uint32_t* num_providers);

// QnnSystemContext metadata structs (for inspecting graph & tensor metadata).
struct GraphInfoV1 {
  const char* graph_name;
  uint32_t num_graph_inputs;
  Tensor* graph_inputs;
  uint32_t num_graph_outputs;
  Tensor* graph_outputs;
};

struct GraphInfoV2 {
  const char* graph_name;
  uint32_t num_graph_inputs;
  Tensor* graph_inputs;
  uint32_t num_graph_outputs;
  Tensor* graph_outputs;
  uint32_t num_updateable_tensors;
  Tensor* updateable_tensors;
};

struct GraphInfoV3 {
  const char* graph_name;
  uint32_t num_graph_inputs;
  Tensor* graph_inputs;
  uint32_t num_graph_outputs;
  Tensor* graph_outputs;
  uint32_t num_updateable_tensors;
  Tensor* updateable_tensors;
  uint32_t graph_blob_info_size;
  void* graph_blob_info;
  uint32_t start_op_index;
  uint32_t end_op_index;
};

struct GraphInfo {
  uint32_t version;
  union {
    GraphInfoV1 v1;
    GraphInfoV2 v2;
    GraphInfoV3 v3;
  };
};

struct BinaryInfoV1 {
  uint32_t backend_id;
  const char* build_id;
  Version core_api_version;
  Version backend_api_version;
  const char* soc_version;
  Version hw_info_blob_version;
  Version context_blob_version;
  uint32_t hw_info_blob_size;
  void* hw_info_blob;
  uint64_t context_blob_size;
  uint32_t num_context_tensors;
  Tensor* context_tensors;
  uint32_t num_graphs;
  GraphInfo* graphs;
};

struct BinaryInfoV2 {
  uint32_t backend_id;
  const char* build_id;
  Version core_api_version;
  Version backend_api_version;
  const char* soc_version;
  Version hw_info_blob_version;
  Version context_blob_version;
  uint32_t hw_info_blob_size;
  void* hw_info_blob;
  uint64_t context_blob_size;
  uint32_t num_context_tensors;
  Tensor* context_tensors;
  uint32_t num_graphs;
  GraphInfo* graphs;
  void* platform_info;
};

struct BinaryInfoV3 {
  uint32_t backend_id;
  const char* build_id;
  Version core_api_version;
  Version backend_api_version;
  const char* soc_version;
  Version context_blob_version;
  uint64_t context_blob_size;
  uint32_t num_context_tensors;
  Tensor* context_tensors;
  uint32_t num_graphs;
  GraphInfo* graphs;
  void* platform_info;
  uint32_t context_metadata_size;
  void* context_metadata;
  uint32_t soc_model;
};

struct BinaryInfo {
  uint32_t version;
  union {
    BinaryInfoV1 v1;
    BinaryInfoV2 v2;
    BinaryInfoV3 v3;
  };
};

using PfnSystemContextCreate = ErrorHandle (*)(SystemContextHandle* sys_ctx_handle);
using PfnSystemContextGetBinaryInfo = ErrorHandle (*)(SystemContextHandle sys_ctx_handle,
                                                      void* binary_buffer,
                                                      uint64_t binary_buffer_size,
                                                      const BinaryInfo** binary_info,
                                                      uint32_t* binary_info_size);
using PfnSystemContextGetMetadata = ErrorHandle (*)(SystemContextHandle sys_ctx_handle,
                                                    const void* binary_buffer,
                                                    uint64_t binary_buffer_size,
                                                    const BinaryInfo** binary_info);
using PfnSystemContextFree = ErrorHandle (*)(SystemContextHandle sys_ctx_handle);

struct SystemInterfaceV1Table {
  PfnSystemContextCreate system_context_create;
  PfnSystemContextGetBinaryInfo system_context_get_binary_info;
  PfnSystemContextGetMetadata system_context_get_metadata;
  PfnSystemContextFree system_context_free;
};

struct SystemInterfaceRecord {
  uint32_t backend_id;
  const char* provider_name;
  Version system_api_version;
  SystemInterfaceV1Table v1;
};
static_assert(offsetof(SystemInterfaceRecord, provider_name) == 8u);
static_assert(offsetof(SystemInterfaceRecord, system_api_version) == 16u);
static_assert(offsetof(SystemInterfaceRecord, v1) == 32u);

using PfnSystemInterfaceGetProviders = ErrorHandle (*)(const SystemInterfaceRecord*** provider_list,
                                                       uint32_t* num_providers);

}  // namespace qnn_abi
}  // namespace vulkan
}  // namespace ui
}  // namespace rex
