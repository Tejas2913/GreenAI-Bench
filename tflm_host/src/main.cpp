#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "model_data.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/arena_allocator/recording_single_arena_buffer_allocator.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/recording_micro_allocator.h"
#include "tensorflow/lite/micro/recording_micro_interpreter.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "tensorflow/lite/micro/system_setup.h"

namespace {

constexpr int kExpectedFeatures = 561;
constexpr int kExpectedClasses = 6;
constexpr std::size_t kDefaultArenaBytes = 16384;     // 16 KB
constexpr std::size_t kRecordingArenaBytes = 24576;   // 24 KB (includes recording metadata)

const char* kClassNames[kExpectedClasses] = {
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
};

double DurationMs(std::chrono::steady_clock::time_point t0,
                  std::chrono::steady_clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

const char* TfLiteTypeName(TfLiteType type) {
  switch (type) {
    case kTfLiteFloat32:
      return "float32";
    case kTfLiteFloat16:
      return "float16";
    case kTfLiteInt8:
      return "int8";
    case kTfLiteUInt8:
      return "uint8";
    case kTfLiteInt16:
      return "int16";
    case kTfLiteInt32:
      return "int32";
    case kTfLiteInt64:
      return "int64";
    case kTfLiteBool:
      return "bool";
    default:
      return "unknown";
  }
}

void PrintEscapedJsonString(std::ostream& os, const char* s) {
  os << '"';
  if (s != nullptr) {
    for (const char* p = s; *p != '\0'; ++p) {
      if (*p == '"') {
        os << "\\\"";
      } else if (*p == '\\') {
        os << "\\\\";
      } else if (*p == '\n') {
        os << "\\n";
      } else if (*p == '\r') {
        os << "\\r";
      } else {
        os << *p;
      }
    }
  }
  os << '"';
}

void PrintDimsJson(std::ostream& os, const TfLiteIntArray* dims) {
  os << '[';
  if (dims != nullptr) {
    for (int i = 0; i < dims->size; ++i) {
      if (i > 0) os << ',';
      os << dims->data[i];
    }
  }
  os << ']';
}

bool RegisterModelOps(tflite::MicroMutableOpResolver<2>& resolver) {
  if (resolver.AddFullyConnected() != kTfLiteOk) return false;
  if (resolver.AddSoftmax() != kTfLiteOk) return false;
  return true;
}

bool QuantizeAndRun(tflite::MicroInterpreter& interpreter,
                    const float* features,
                    int* out_pred_idx,
                    float* out_scores,
                    int8_t* out_raw_int8,
                    double* out_quant_ms,
                    double* out_invoke_ms,
                    double* out_dequant_ms) {
  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  if (input == nullptr || output == nullptr) return false;
  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8) return false;

  const auto t_q0 = std::chrono::steady_clock::now();
  const float in_scale = input->params.scale;
  const int32_t in_zp = input->params.zero_point;
  if (in_scale <= 0.0f) return false;

  int8_t* in_buf = input->data.int8;
  for (int i = 0; i < kExpectedFeatures; ++i) {
    const float v = features[i];
    if (!std::isfinite(v)) return false;
    int32_t q = static_cast<int32_t>(std::nearbyintf(v / in_scale)) + in_zp;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    in_buf[i] = static_cast<int8_t>(q);
  }
  const auto t_q1 = std::chrono::steady_clock::now();

  if (interpreter.Invoke() != kTfLiteOk) {
    return false;
  }
  const auto t_inv = std::chrono::steady_clock::now();

  const float out_scale = output->params.scale;
  const int32_t out_zp = output->params.zero_point;
  const int8_t* out_buf = output->data.int8;
  int best_idx = 0;
  float best_score = -1e9f;

  for (int c = 0; c < kExpectedClasses; ++c) {
    const int8_t raw_q = out_buf[c];
    const float score = (static_cast<float>(raw_q) - static_cast<float>(out_zp)) * out_scale;
    out_raw_int8[c] = raw_q;
    out_scores[c] = score;
    if (score > best_score) {
      best_score = score;
      best_idx = c;
    }
  }
  const auto t_dq = std::chrono::steady_clock::now();

  *out_pred_idx = best_idx;
  *out_quant_ms = DurationMs(t_q0, t_q1);
  *out_invoke_ms = DurationMs(t_q1, t_inv);
  *out_dequant_ms = DurationMs(t_inv, t_dq);
  return true;
}

bool ParseFloatsFromString(const std::string& text, std::vector<float>& out) {
  out.clear();
  const char* p = text.c_str();
  while (*p != '\0') {
    while (*p != '\0' &&
           (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',' ||
            *p == '[' || *p == ']')) {
      ++p;
    }
    if (*p == '\0') break;
    char* endptr = nullptr;
    float val = std::strtof(p, &endptr);
    if (endptr == p) {
      return false;
    }
    if (!std::isfinite(val)) {
      return false;
    }
    out.push_back(val);
    p = endptr;
  }
  return true;
}

void PrintAllocationBucket(std::ostream& os,
                           const char* key,
                           const tflite::RecordedAllocation& rec,
                           bool comma) {
  os << '"' << key << "\":{"
     << "\"requested_bytes\":" << rec.requested_bytes << ','
     << "\"used_bytes\":" << rec.used_bytes << ','
     << "\"count\":" << rec.count << '}';
  if (comma) os << ',';
}

int RunInfoMode(std::size_t arena_bytes) {
  tflite::InitializeTarget();

  const auto t_init0 = std::chrono::steady_clock::now();
  const tflite::Model* model = tflite::GetModel(g_har_int8_model_data);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    std::cout << "{\"ok\":false,\"error\":\"Invalid flatbuffer schema version\"}\n";
    return 1;
  }

  tflite::MicroMutableOpResolver<2> resolver;
  if (!RegisterModelOps(resolver)) {
    std::cout << "{\"ok\":false,\"error\":\"Failed to register MicroMutableOpResolver ops\"}\n";
    return 1;
  }

  std::vector<uint8_t> arena(arena_bytes, 0);
  tflite::MicroInterpreter interpreter(model, resolver, arena.data(), arena.size());
  const auto t_init1 = std::chrono::steady_clock::now();

  if (interpreter.initialization_status() != kTfLiteOk) {
    std::cout << "{\"ok\":false,\"error\":\"MicroInterpreter initialization failed\"}\n";
    return 1;
  }

  const auto t_alloc0 = std::chrono::steady_clock::now();
  const TfLiteStatus alloc_status = interpreter.AllocateTensors();
  const auto t_alloc1 = std::chrono::steady_clock::now();

  if (alloc_status != kTfLiteOk) {
    std::cout << "{\"ok\":false,\"error\":\"AllocateTensors() failed for arena capacity\"}\n";
    return 1;
  }

  // Run RecordingMicroInterpreter separately to capture exact head/tail/bucket allocations
  const std::size_t rec_capacity = std::max(arena_bytes + 8192, kRecordingArenaBytes);
  std::vector<uint8_t> rec_arena(rec_capacity, 0);
  tflite::RecordingMicroAllocator* rec_allocator =
      tflite::RecordingMicroAllocator::Create(rec_arena.data(), rec_arena.size());
  tflite::RecordingMicroInterpreter rec_interpreter(model, resolver, rec_allocator);
  const TfLiteStatus rec_alloc_status = rec_interpreter.AllocateTensors();
  const bool recording_ok = (rec_alloc_status == kTfLiteOk);

  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  if (input == nullptr || output == nullptr) {
    std::cout << "{\"ok\":false,\"error\":\"Missing input or output tensor\"}\n";
    return 1;
  }

  // Inspect FlatBuffer subgraph operators directly
  std::vector<std::string> subgraph_ops;
  bool all_ops_supported = true;
  if (model->subgraphs() != nullptr && model->subgraphs()->size() > 0 &&
      model->operator_codes() != nullptr) {
    const tflite::SubGraph* sg = model->subgraphs()->Get(0);
    if (sg != nullptr && sg->operators() != nullptr) {
      for (flatbuffers::uoffset_t i = 0; i < sg->operators()->size(); ++i) {
        const auto* op = sg->operators()->Get(i);
        const auto* opcode = model->operator_codes()->Get(op->opcode_index());
        tflite::BuiltinOperator builtin =
            static_cast<tflite::BuiltinOperator>(opcode->builtin_code());
        if (builtin == tflite::BuiltinOperator_ADD &&
            opcode->deprecated_builtin_code() != 0) {
          builtin = static_cast<tflite::BuiltinOperator>(opcode->deprecated_builtin_code());
        }
        const char* op_name = tflite::EnumNameBuiltinOperator(builtin);
        subgraph_ops.emplace_back(op_name != nullptr ? op_name : "UNKNOWN");
        if (builtin != tflite::BuiltinOperator_FULLY_CONNECTED &&
            builtin != tflite::BuiltinOperator_SOFTMAX) {
          all_ops_supported = false;
        }
      }
    }
  }

  std::cout << "{";
  std::cout << "\"ok\":true,";
  std::cout << "\"runtime\":\"TensorFlow Lite Micro C++\",";
  std::cout << "\"tflm_repository\":\"https://github.com/tensorflow/tflite-micro.git\",";
  std::cout << "\"tflm_pinned_commit\":";
  PrintEscapedJsonString(std::cout, g_tflm_pinned_commit);
  std::cout << ",";
  std::cout << "\"schema_version\":" << model->version() << ",";
  std::cout << "\"model_filename\":";
  PrintEscapedJsonString(std::cout, g_har_int8_model_filename);
  std::cout << ",";
  std::cout << "\"model_sha256\":";
  PrintEscapedJsonString(std::cout, g_har_int8_model_sha256);
  std::cout << ",";
  std::cout << "\"model_binary_bytes\":" << g_har_int8_model_data_len << ",";
  std::cout << "\"compiler\":\"MinGW-w64 g++ " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__ << "\",";
  std::cout << "\"init_ms\":" << DurationMs(t_init0, t_init1) << ",";
  std::cout << "\"alloc_ms\":" << DurationMs(t_alloc0, t_alloc1) << ",";
  std::cout << "\"allocate_tensors_status\":\"kTfLiteOk\",";
  std::cout << "\"all_ops_supported\":" << (all_ops_supported ? "true" : "false") << ",";
  std::cout << "\"op_resolver\":\"MicroMutableOpResolver<2>(FULLY_CONNECTED, SOFTMAX)\",";
  std::cout << "\"subgraph_operators\":[";
  for (std::size_t i = 0; i < subgraph_ops.size(); ++i) {
    if (i > 0) std::cout << ",";
    PrintEscapedJsonString(std::cout, subgraph_ops[i].c_str());
  }
  std::cout << "],";

  std::cout << "\"input_tensor\":{"
            << "\"dtype\":\"" << TfLiteTypeName(input->type) << "\","
            << "\"shape\":";
  PrintDimsJson(std::cout, input->dims);
  std::cout << ",\"bytes\":" << input->bytes
            << ",\"scale\":" << input->params.scale
            << ",\"zero_point\":" << input->params.zero_point << "},";

  std::cout << "\"output_tensor\":{"
            << "\"dtype\":\"" << TfLiteTypeName(output->type) << "\","
            << "\"shape\":";
  PrintDimsJson(std::cout, output->dims);
  std::cout << ",\"bytes\":" << output->bytes
            << ",\"scale\":" << output->params.scale
            << ",\"zero_point\":" << output->params.zero_point << "},";

  std::cout << "\"memory\":{"
            << "\"configured_arena_bytes\":" << arena_bytes << ","
            << "\"actual_arena_used_bytes\":" << interpreter.arena_used_bytes() << ","
            << "\"arena_utilization_pct\":"
            << (100.0 * static_cast<double>(interpreter.arena_used_bytes()) /
                static_cast<double>(arena_bytes))
            << ","
            << "\"input_tensor_bytes\":" << input->bytes << ","
            << "\"output_tensor_bytes\":" << output->bytes << ","
            << "\"recording_available\":" << (recording_ok ? "true" : "false");

  if (recording_ok) {
    const auto& r_alloc = rec_interpreter.GetMicroAllocator();
    const auto* simple = r_alloc.GetSimpleMemoryAllocator();
    const std::size_t req_bytes = simple->GetRequestedBytes();
    const std::size_t used_bytes = simple->GetUsedBytes();
    const std::size_t head_bytes = simple->GetNonPersistentUsedBytes();
    const std::size_t tail_bytes = simple->GetPersistentUsedBytes();
    const std::size_t rec_default_tail = tflite::RecordingMicroAllocator::GetDefaultTailUsage();
    const std::size_t align_overhead = (used_bytes >= req_bytes) ? (used_bytes - req_bytes) : 0;

    std::cout << ",\"recording_arena_capacity_bytes\":" << rec_capacity
              << ",\"recording_total_used_bytes\":" << used_bytes
              << ",\"recording_requested_bytes\":" << req_bytes
              << ",\"head_non_persistent_bytes\":" << head_bytes
              << ",\"tail_persistent_bytes\":" << tail_bytes
              << ",\"recording_allocator_overhead_bytes\":" << rec_default_tail
              << ",\"alignment_padding_overhead_bytes\":" << align_overhead
              << ",\"allocation_buckets\":{";
    PrintAllocationBucket(
        std::cout, "eval_tensor_data",
        r_alloc.GetRecordedAllocation(tflite::RecordedAllocationType::kTfLiteEvalTensorData), true);
    PrintAllocationBucket(
        std::cout, "persistent_tflite_tensor_data",
        r_alloc.GetRecordedAllocation(tflite::RecordedAllocationType::kPersistentTfLiteTensorData),
        true);
    PrintAllocationBucket(
        std::cout, "persistent_quantization_data",
        r_alloc.GetRecordedAllocation(
            tflite::RecordedAllocationType::kPersistentTfLiteTensorQuantizationData),
        true);
    PrintAllocationBucket(
        std::cout, "persistent_buffer_data",
        r_alloc.GetRecordedAllocation(tflite::RecordedAllocationType::kPersistentBufferData), true);
    PrintAllocationBucket(
        std::cout, "node_and_registration_array",
        r_alloc.GetRecordedAllocation(tflite::RecordedAllocationType::kNodeAndRegistrationArray),
        true);
    PrintAllocationBucket(
        std::cout, "op_data",
        r_alloc.GetRecordedAllocation(tflite::RecordedAllocationType::kOpData), false);
    std::cout << "}";
  }
  std::cout << "}";
  std::cout << "}\n";
  return 0;
}

void PrintPredictionJson(std::ostream& os,
                         int pred_idx,
                         const float* scores,
                         const int8_t* raw_int8,
                         double quant_ms,
                         double invoke_ms,
                         double dequant_ms,
                         double total_ms,
                         const TfLiteTensor* input,
                         const TfLiteTensor* output,
                         long long req_id = -1) {
  float score_sum = 0.0f;
  for (int c = 0; c < kExpectedClasses; ++c) score_sum += scores[c];

  os << "{";
  if (req_id >= 0) {
    os << "\"id\":" << req_id << ",";
  }
  os << "\"ok\":true,"
     << "\"predicted_index\":" << pred_idx << ","
     << "\"predicted_label\":\"" << kClassNames[pred_idx] << "\","
     << "\"confidence\":" << scores[pred_idx] << ","
     << "\"raw_score_sum\":" << score_sum << ","
     << "\"scores\":[";
  for (int c = 0; c < kExpectedClasses; ++c) {
    if (c > 0) os << ",";
    os << scores[c];
  }
  os << "],\"raw_int8_output\":[";
  for (int c = 0; c < kExpectedClasses; ++c) {
    if (c > 0) os << ",";
    os << static_cast<int>(raw_int8[c]);
  }
  os << "],"
     << "\"quantize_ms\":" << quant_ms << ","
     << "\"invoke_ms\":" << invoke_ms << ","
     << "\"dequantize_ms\":" << dequant_ms << ","
     << "\"end_to_end_ms\":" << total_ms << ","
     << "\"input_dtype\":\"" << TfLiteTypeName(input->type) << "\","
     << "\"output_dtype\":\"" << TfLiteTypeName(output->type) << "\""
     << "}\n";
}

int RunInferMode(std::size_t arena_bytes) {
  tflite::InitializeTarget();
  const tflite::Model* model = tflite::GetModel(g_har_int8_model_data);
  tflite::MicroMutableOpResolver<2> resolver;
  if (!RegisterModelOps(resolver)) return 1;

  std::vector<uint8_t> arena(arena_bytes, 0);
  tflite::MicroInterpreter interpreter(model, resolver, arena.data(), arena.size());
  if (interpreter.AllocateTensors() != kTfLiteOk) return 1;

  std::string line, all_input;
  while (std::getline(std::cin, line)) {
    all_input += line;
    all_input.push_back(' ');
  }

  std::vector<float> features;
  if (!ParseFloatsFromString(all_input, features) ||
      static_cast<int>(features.size()) != kExpectedFeatures) {
    std::cout << "{\"ok\":false,\"error\":\"Expected 561 finite numeric features on stdin\"}\n";
    return 1;
  }

  int pred_idx = 0;
  float scores[kExpectedClasses] = {};
  int8_t raw_int8[kExpectedClasses] = {};
  double quant_ms = 0.0, invoke_ms = 0.0, dequant_ms = 0.0;
  const auto t0 = std::chrono::steady_clock::now();
  if (!QuantizeAndRun(interpreter, features.data(), &pred_idx, scores, raw_int8,
                      &quant_ms, &invoke_ms, &dequant_ms)) {
    std::cout << "{\"ok\":false,\"error\":\"TFLite Micro inference failed\"}\n";
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  PrintPredictionJson(std::cout, pred_idx, scores, raw_int8, quant_ms, invoke_ms,
                      dequant_ms, DurationMs(t0, t1), interpreter.input(0),
                      interpreter.output(0));
  return 0;
}

int RunServeMode(std::size_t arena_bytes) {
  tflite::InitializeTarget();
  const auto t_init0 = std::chrono::steady_clock::now();
  const tflite::Model* model = tflite::GetModel(g_har_int8_model_data);
  tflite::MicroMutableOpResolver<2> resolver;
  if (!RegisterModelOps(resolver)) return 1;

  std::vector<uint8_t> arena(arena_bytes, 0);
  tflite::MicroInterpreter interpreter(model, resolver, arena.data(), arena.size());
  const auto t_init1 = std::chrono::steady_clock::now();

  const auto t_alloc0 = std::chrono::steady_clock::now();
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    std::cout << "{\"ready\":false,\"error\":\"AllocateTensors failed\"}\n" << std::flush;
    return 1;
  }
  const auto t_alloc1 = std::chrono::steady_clock::now();

  std::cout << "{\"ready\":true,\"arena_used_bytes\":" << interpreter.arena_used_bytes()
            << ",\"init_ms\":" << DurationMs(t_init0, t_init1)
            << ",\"alloc_ms\":" << DurationMs(t_alloc0, t_alloc1) << "}\n"
            << std::flush;

  std::string line;
  std::vector<float> values;
  while (std::getline(std::cin, line)) {
    if (line == "QUIT") break;
    if (line.empty()) continue;

    // Line protocol: <req_id>\t<561 space/comma separated floats>
    std::size_t tab_pos = line.find('\t');
    long long req_id = 0;
    std::string feat_str;
    if (tab_pos != std::string::npos) {
      char* endptr = nullptr;
      req_id = std::strtoll(line.substr(0, tab_pos).c_str(), &endptr, 10);
      feat_str = line.substr(tab_pos + 1);
    } else {
      feat_str = line;
    }

    if (!ParseFloatsFromString(feat_str, values) ||
        static_cast<int>(values.size()) != kExpectedFeatures) {
      std::cout << "{\"id\":" << req_id
                << ",\"ok\":false,\"error\":\"Expected 561 finite features\"}\n"
                << std::flush;
      continue;
    }

    int pred_idx = 0;
    float scores[kExpectedClasses] = {};
    int8_t raw_int8[kExpectedClasses] = {};
    double quant_ms = 0.0, invoke_ms = 0.0, dequant_ms = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = QuantizeAndRun(interpreter, values.data(), &pred_idx, scores, raw_int8,
                                   &quant_ms, &invoke_ms, &dequant_ms);
    const auto t1 = std::chrono::steady_clock::now();
    if (!ok) {
      std::cout << "{\"id\":" << req_id << ",\"ok\":false,\"error\":\"Invoke failed\"}\n"
                << std::flush;
      continue;
    }
    PrintPredictionJson(std::cout, pred_idx, scores, raw_int8, quant_ms, invoke_ms,
                        dequant_ms, DurationMs(t0, t1), interpreter.input(0),
                        interpreter.output(0), req_id);
    std::cout << std::flush;
  }
  return 0;
}

int RunValidateBinMode(std::size_t arena_bytes,
                       const std::string& input_bin,
                       int count,
                       const std::string& output_jsonl) {
  if (input_bin.empty() || output_jsonl.empty() || count <= 0) {
    std::cout << "{\"ok\":false,\"error\":\"Invalid validate-bin arguments\"}\n";
    return 1;
  }

  std::ifstream fin(input_bin, std::ios::binary);
  if (!fin) {
    std::cout << "{\"ok\":false,\"error\":\"Unable to open input binary file\"}\n";
    return 1;
  }

  const std::size_t total_floats =
      static_cast<std::size_t>(count) * static_cast<std::size_t>(kExpectedFeatures);
  std::vector<float> buffer(total_floats, 0.0f);
  fin.read(reinterpret_cast<char*>(buffer.data()),
           static_cast<std::streamsize>(total_floats * sizeof(float)));
  if (!fin) {
    std::cout << "{\"ok\":false,\"error\":\"Unexpected EOF reading input binary file\"}\n";
    return 1;
  }

  std::ofstream fout(output_jsonl, std::ios::out | std::ios::trunc);
  if (!fout) {
    std::cout << "{\"ok\":false,\"error\":\"Unable to open output jsonl file\"}\n";
    return 1;
  }

  tflite::InitializeTarget();
  const auto t_init0 = std::chrono::steady_clock::now();
  const tflite::Model* model = tflite::GetModel(g_har_int8_model_data);
  tflite::MicroMutableOpResolver<2> resolver;
  if (!RegisterModelOps(resolver)) return 1;

  std::vector<uint8_t> arena(arena_bytes, 0);
  tflite::MicroInterpreter interpreter(model, resolver, arena.data(), arena.size());
  const auto t_init1 = std::chrono::steady_clock::now();
  const auto t_alloc0 = std::chrono::steady_clock::now();
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    std::cout << "{\"ok\":false,\"error\":\"AllocateTensors failed\"}\n";
    return 1;
  }
  const auto t_alloc1 = std::chrono::steady_clock::now();

  int succeeded = 0;
  int failed = 0;
  for (int i = 0; i < count; ++i) {
    int pred_idx = 0;
    float scores[kExpectedClasses] = {};
    int8_t raw_int8[kExpectedClasses] = {};
    double quant_ms = 0.0, invoke_ms = 0.0, dequant_ms = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = QuantizeAndRun(
        interpreter, &buffer[static_cast<std::size_t>(i) * kExpectedFeatures], &pred_idx,
        scores, raw_int8, &quant_ms, &invoke_ms, &dequant_ms);
    const auto t1 = std::chrono::steady_clock::now();
    if (ok) {
      ++succeeded;
      fout << "{\"sample_id\":" << i << ",\"predicted_index\":" << pred_idx
           << ",\"scores\":[";
      for (int c = 0; c < kExpectedClasses; ++c) {
        if (c > 0) fout << ",";
        fout << scores[c];
      }
      fout << "],\"raw_int8\":[";
      for (int c = 0; c < kExpectedClasses; ++c) {
        if (c > 0) fout << ",";
        fout << static_cast<int>(raw_int8[c]);
      }
      fout << "],\"invoke_ms\":" << invoke_ms
           << ",\"end_to_end_ms\":" << DurationMs(t0, t1) << "}\n";
    } else {
      ++failed;
      fout << "{\"sample_id\":" << i << ",\"ok\":false}\n";
    }
  }

  std::cout << "{\"ok\":true,\"count\":" << count << ",\"succeeded\":" << succeeded
            << ",\"failed\":" << failed
            << ",\"init_ms\":" << DurationMs(t_init0, t_init1)
            << ",\"alloc_ms\":" << DurationMs(t_alloc0, t_alloc1)
            << ",\"arena_used_bytes\":" << interpreter.arena_used_bytes() << "}\n";
  return 0;
}

int RunBenchmarkMode(std::size_t arena_bytes,
                     int warmup,
                     int iterations,
                     const std::string& input_bin,
                     int pool_count) {
  std::vector<float> pool;
  if (!input_bin.empty() && pool_count > 0) {
    std::ifstream fin(input_bin, std::ios::binary);
    if (fin) {
      const std::size_t total_floats =
          static_cast<std::size_t>(pool_count) * static_cast<std::size_t>(kExpectedFeatures);
      pool.resize(total_floats, 0.0f);
      fin.read(reinterpret_cast<char*>(pool.data()),
               static_cast<std::streamsize>(total_floats * sizeof(float)));
      if (!fin) pool.clear();
    }
  }
  if (pool.empty()) {
    pool_count = 1;
    pool.assign(kExpectedFeatures, 0.0f);
    for (int i = 0; i < kExpectedFeatures; ++i) {
      pool[static_cast<std::size_t>(i)] = ((i % 7) - 3) * 0.15f;
    }
  }

  tflite::InitializeTarget();
  const auto t_init0 = std::chrono::steady_clock::now();
  const tflite::Model* model = tflite::GetModel(g_har_int8_model_data);
  tflite::MicroMutableOpResolver<2> resolver;
  if (!RegisterModelOps(resolver)) return 1;

  std::vector<uint8_t> arena(arena_bytes, 0);
  tflite::MicroInterpreter interpreter(model, resolver, arena.data(), arena.size());
  const auto t_init1 = std::chrono::steady_clock::now();

  const auto t_alloc0 = std::chrono::steady_clock::now();
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    std::cout << "{\"ok\":false,\"error\":\"AllocateTensors failed\"}\n";
    return 1;
  }
  const auto t_alloc1 = std::chrono::steady_clock::now();

  int pred_idx = 0;
  float scores[kExpectedClasses] = {};
  int8_t raw_int8[kExpectedClasses] = {};
  double quant_ms = 0.0, invoke_ms = 0.0, dequant_ms = 0.0;

  for (int w = 0; w < warmup; ++w) {
    const float* sample =
        &pool[static_cast<std::size_t>(w % pool_count) * kExpectedFeatures];
    QuantizeAndRun(interpreter, sample, &pred_idx, scores, raw_int8,
                   &quant_ms, &invoke_ms, &dequant_ms);
  }

  std::vector<double> e2e_samples;
  std::vector<double> invoke_samples;
  e2e_samples.reserve(static_cast<std::size_t>(iterations));
  invoke_samples.reserve(static_cast<std::size_t>(iterations));
  int succeeded = 0;
  int failed = 0;

  for (int it = 0; it < iterations; ++it) {
    const float* sample =
        &pool[static_cast<std::size_t>(it % pool_count) * kExpectedFeatures];
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = QuantizeAndRun(interpreter, sample, &pred_idx, scores, raw_int8,
                                   &quant_ms, &invoke_ms, &dequant_ms);
    const auto t1 = std::chrono::steady_clock::now();
    if (ok) {
      ++succeeded;
      e2e_samples.push_back(DurationMs(t0, t1));
      invoke_samples.push_back(invoke_ms);
    } else {
      ++failed;
    }
  }

  auto compute_stats = [](std::vector<double>& vals) {
    struct Stats {
      double mean = 0.0, median = 0.0, min = 0.0, max = 0.0, stddev = 0.0;
    } st;
    if (vals.empty()) return st;
    std::sort(vals.begin(), vals.end());
    st.min = vals.front();
    st.max = vals.back();
    const std::size_t n = vals.size();
    st.median = (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    const double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    st.mean = sum / static_cast<double>(n);
    double sq_sum = 0.0;
    for (double v : vals) {
      const double d = v - st.mean;
      sq_sum += d * d;
    }
    st.stddev = (n > 1) ? std::sqrt(sq_sum / static_cast<double>(n - 1)) : 0.0;
    return st;
  };

  const auto e2e = compute_stats(e2e_samples);
  const auto inv = compute_stats(invoke_samples);

  std::cout << "{"
            << "\"ok\":true,"
            << "\"environment\":\"Host CPU (TensorFlow Lite Micro C++ runtime)\","
            << "\"clock\":\"std::chrono::steady_clock\","
            << "\"init_ms\":" << DurationMs(t_init0, t_init1) << ","
            << "\"alloc_ms\":" << DurationMs(t_alloc0, t_alloc1) << ","
            << "\"arena_used_bytes\":" << interpreter.arena_used_bytes() << ","
            << "\"warmup_runs\":" << warmup << ","
            << "\"iterations\":" << iterations << ","
            << "\"successful_inferences\":" << succeeded << ","
            << "\"failed_inferences\":" << failed << ","
            << "\"end_to_end_latency_ms\":{"
            << "\"mean\":" << e2e.mean << ","
            << "\"median\":" << e2e.median << ","
            << "\"min\":" << e2e.min << ","
            << "\"max\":" << e2e.max << ","
            << "\"std\":" << e2e.stddev << "},"
            << "\"invoke_only_latency_ms\":{"
            << "\"mean\":" << inv.mean << ","
            << "\"median\":" << inv.median << ","
            << "\"min\":" << inv.min << ","
            << "\"max\":" << inv.max << ","
            << "\"std\":" << inv.stddev << "}"
            << "}\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::cout << std::setprecision(9);
  std::string mode = "info";
  std::size_t arena_bytes = kDefaultArenaBytes;
  std::string input_bin;
  std::string output_jsonl;
  int count = 0;
  int warmup = 100;
  int iterations = 2000;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--mode" && i + 1 < argc) {
      mode = argv[++i];
    } else if (arg == "--arena-bytes" && i + 1 < argc) {
      arena_bytes = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (arg == "--input-bin" && i + 1 < argc) {
      input_bin = argv[++i];
    } else if (arg == "--output-jsonl" && i + 1 < argc) {
      output_jsonl = argv[++i];
    } else if (arg == "--count" && i + 1 < argc) {
      count = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    } else if (arg == "--warmup" && i + 1 < argc) {
      warmup = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    } else if (arg == "--iterations" && i + 1 < argc) {
      iterations = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    }
  }

  if (mode == "info") return RunInfoMode(arena_bytes);
  if (mode == "infer") return RunInferMode(arena_bytes);
  if (mode == "serve") return RunServeMode(arena_bytes);
  if (mode == "validate-bin") return RunValidateBinMode(arena_bytes, input_bin, count, output_jsonl);
  if (mode == "benchmark") return RunBenchmarkMode(arena_bytes, warmup, iterations, input_bin, count);

  std::cout << "{\"ok\":false,\"error\":\"Unknown --mode\"}\n";
  return 1;
}
