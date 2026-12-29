// Milestone 1 C++ inference runner. The ONNX Runtime C ABI is loaded at runtime
// so the executable can use the same DLL/shared library as the Python wheel.
#include "onnxruntime_c_api.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fs = std::filesystem;

struct Args {
  fs::path model = "models/squeezenet1.0-12.onnx";
  fs::path tensor = "data/generated/input.bin";
  fs::path output = "results/cpp.json";
  fs::path ort_lib;
  fs::path ready_file;
  fs::path start_file;
  fs::path done_file;
  int warmup = 0;
  int iterations = 1;
  int batch_size = 1;
  int intra_threads = 1;
  int concurrency = 1;
};

int parse_count(const std::string& value, int minimum) {
  const long long parsed = std::stoll(value);
  if (parsed < minimum || parsed > 1000000) throw std::runtime_error("Invalid run count: " + value);
  return static_cast<int>(parsed);
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc) throw std::runtime_error("Each option needs a value");
    const std::string key = argv[i];
    if (key == "--model") args.model = argv[i + 1];
    else if (key == "--tensor") args.tensor = argv[i + 1];
    else if (key == "--output") args.output = argv[i + 1];
    else if (key == "--ort-lib") args.ort_lib = argv[i + 1];
    else if (key == "--ready-file") args.ready_file = argv[i + 1];
    else if (key == "--start-file") args.start_file = argv[i + 1];
    else if (key == "--done-file") args.done_file = argv[i + 1];
    else if (key == "--warmup") args.warmup = parse_count(argv[i + 1], 0);
    else if (key == "--iterations") args.iterations = parse_count(argv[i + 1], 1);
    else if (key == "--batch-size") args.batch_size = parse_count(argv[i + 1], 1);
    else if (key == "--intra-threads") args.intra_threads = parse_count(argv[i + 1], 1);
    else if (key == "--concurrency") args.concurrency = parse_count(argv[i + 1], 1);
    else throw std::runtime_error("Unknown option: " + key);
  }
  if (args.ort_lib.empty()) throw std::runtime_error("--ort-lib must point to the ONNX Runtime library");
  if (args.ready_file.empty() != args.start_file.empty()) {
    throw std::runtime_error("--ready-file and --start-file must be provided together");
  }
  if (args.concurrency > args.iterations) throw std::runtime_error("Concurrency exceeds iteration count");
  return args;
}

void wait_for_start(const Args& args) {
  if (args.ready_file.empty()) return;
  std::ofstream ready(args.ready_file);
  if (!ready) throw std::runtime_error("Cannot write ready file");
  ready.close();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!fs::exists(args.start_file)) {
    if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("Timed out waiting for start signal");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

class OrtLibrary {
 public:
  explicit OrtLibrary(const fs::path& path) {
#ifdef _WIN32
    handle_ = LoadLibraryW(path.wstring().c_str());
    if (!handle_) throw std::runtime_error("Could not load ONNX Runtime DLL: " + path.string());
    auto get_api_base = reinterpret_cast<const OrtApiBase* (ORT_API_CALL*)()>(GetProcAddress(handle_, "OrtGetApiBase"));
#else
    handle_ = dlopen(path.c_str(), RTLD_NOW);
    if (!handle_) throw std::runtime_error(std::string("Could not load ONNX Runtime library: ") + dlerror());
    auto get_api_base = reinterpret_cast<const OrtApiBase* (ORT_API_CALL*)()>(dlsym(handle_, "OrtGetApiBase"));
#endif
    if (!get_api_base) throw std::runtime_error("OrtGetApiBase symbol missing");
    base_ = get_api_base();
    api_ = base_->GetApi(ORT_API_VERSION);
    if (!api_) throw std::runtime_error("ONNX Runtime API version does not match the header");
  }

  ~OrtLibrary() {
#ifdef _WIN32
    if (handle_) FreeLibrary(handle_);
#else
    if (handle_) dlclose(handle_);
#endif
  }

  OrtLibrary(const OrtLibrary&) = delete;
  OrtLibrary& operator=(const OrtLibrary&) = delete;
  const OrtApi* api() const { return api_; }
  const char* version() const { return base_->GetVersionString(); }

 private:
#ifdef _WIN32
  HMODULE handle_ = nullptr;
#else
  void* handle_ = nullptr;
#endif
  const OrtApiBase* base_ = nullptr;
  const OrtApi* api_ = nullptr;
};

void check(const OrtApi* api, OrtStatus* status) {
  if (status) {
    const std::string message = api->GetErrorMessage(status);
    api->ReleaseStatus(status);
    throw std::runtime_error("ONNX Runtime: " + message);
  }
}

std::vector<float> read_tensor(const fs::path& path, int batch_size) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("Cannot open tensor: " + path.string());
  const auto bytes = file.tellg();
  const size_t count = static_cast<size_t>(batch_size) * 3 * 224 * 224;
  if (bytes != static_cast<std::streamoff>(count * sizeof(float))) {
    throw std::runtime_error("Tensor size does not match batch x 3 x 224 x 224 float32");
  }
  std::vector<float> values(count);
  file.seekg(0);
  file.read(reinterpret_cast<char*>(values.data()), bytes);
  if (!file) throw std::runtime_error("Failed reading tensor");
  return values;
}

int run(const Args& args) {
  auto values = read_tensor(args.tensor, args.batch_size);
  OrtLibrary library(args.ort_lib);
  const OrtApi* api = library.api();
  OrtEnv* env = nullptr;
  OrtSessionOptions* options = nullptr;
  OrtSession* session = nullptr;
  OrtMemoryInfo* memory = nullptr;
  OrtValue* input = nullptr;
  OrtValue* output = nullptr;
  OrtTensorTypeAndShapeInfo* output_info = nullptr;
  OrtAllocator* allocator = nullptr;
  char* input_name = nullptr;
  char* output_name = nullptr;

  try {
    check(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "inferencebench", &env));
    check(api, api->CreateSessionOptions(&options));
    check(api, api->SetIntraOpNumThreads(options, args.intra_threads));
    check(api, api->SetInterOpNumThreads(options, 1));
    check(api, api->SetSessionLogSeverityLevel(options, 3));
#ifdef _WIN32
    const auto model_path = args.model.wstring();
#else
    const auto model_path = args.model.string();
#endif
    check(api, api->CreateSession(env, model_path.c_str(), options, &session));
    size_t input_count = 0, output_count = 0;
    check(api, api->SessionGetInputCount(session, &input_count));
    check(api, api->SessionGetOutputCount(session, &output_count));
    if (input_count != 1 || output_count != 1) throw std::runtime_error("Expected one input and one output");
    check(api, api->GetAllocatorWithDefaultOptions(&allocator));
    check(api, api->SessionGetInputName(session, 0, allocator, &input_name));
    check(api, api->SessionGetOutputName(session, 0, allocator, &output_name));
    check(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
    const int64_t shape[] = {args.batch_size, 3, 224, 224};
    check(api, api->CreateTensorWithDataAsOrtValue(memory, values.data(),
        values.size() * sizeof(float), shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input));
    const char* input_names[] = {input_name};
    const char* output_names[] = {output_name};
    const OrtValue* inputs[] = {input};
    wait_for_start(args);
    for (int i = 0; i < args.warmup; ++i) {
      OrtValue* warm_output = nullptr;
      check(api, api->Run(session, nullptr, input_names, inputs, 1, output_names, 1, &warm_output));
      api->ReleaseValue(warm_output);
    }
    std::vector<int64_t> latencies_ns(args.iterations);
    int64_t measured_wall_ns = 0;
    if (args.concurrency == 1) {
      const auto measured_start = std::chrono::steady_clock::now();
      for (int i = 0; i < args.iterations; ++i) {
        OrtValue* next_output = nullptr;
        const auto start = std::chrono::steady_clock::now();
        check(api, api->Run(session, nullptr, input_names, inputs, 1, output_names, 1, &next_output));
        const auto end = std::chrono::steady_clock::now();
        latencies_ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        if (output) api->ReleaseValue(output);
        output = next_output;
      }
      measured_wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - measured_start).count();
    } else {
      std::atomic<int> ready_count{0};
      std::atomic<bool> begin{false};
      std::mutex error_mutex;
      std::exception_ptr worker_error;
      std::vector<std::thread> workers;
      workers.reserve(args.concurrency);
      for (int worker = 0; worker < args.concurrency; ++worker) {
        workers.emplace_back([&, worker]() {
          ready_count.fetch_add(1);
          while (!begin.load()) std::this_thread::yield();
          try {
            for (int index = worker; index < args.iterations; index += args.concurrency) {
              OrtValue* worker_output = nullptr;
              const auto start = std::chrono::steady_clock::now();
              check(api, api->Run(session, nullptr, input_names, inputs, 1, output_names, 1, &worker_output));
              const auto end = std::chrono::steady_clock::now();
              latencies_ns[index] = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
              api->ReleaseValue(worker_output);
            }
          } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!worker_error) worker_error = std::current_exception();
          }
        });
      }
      while (ready_count.load() < args.concurrency) std::this_thread::yield();
      const auto measured_start = std::chrono::steady_clock::now();
      begin.store(true);
      for (auto& worker : workers) worker.join();
      measured_wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - measured_start).count();
      if (worker_error) std::rethrow_exception(worker_error);
    }
    if (!args.done_file.empty()) {
      std::ofstream done(args.done_file);
      if (!done) throw std::runtime_error("Cannot write done file");
    }
    if (!output) check(api, api->Run(session, nullptr, input_names, inputs, 1, output_names, 1, &output));
    check(api, api->GetTensorTypeAndShape(output, &output_info));
    ONNXTensorElementDataType type;
    check(api, api->GetTensorElementType(output_info, &type));
    if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("Output is not float32");
    size_t rank = 0, count = 0;
    check(api, api->GetDimensionsCount(output_info, &rank));
    std::vector<int64_t> dimensions(rank);
    check(api, api->GetDimensions(output_info, dimensions.data(), rank));
    check(api, api->GetTensorShapeElementCount(output_info, &count));
    if (count != static_cast<size_t>(args.batch_size) * 1000) throw std::runtime_error("Expected batch x 1000 output scores");
    float* scores = nullptr;
    check(api, api->GetTensorMutableData(output, reinterpret_cast<void**>(&scores)));
    for (size_t i = 0; i < count; ++i) {
      if (!std::isfinite(scores[i])) throw std::runtime_error("Non-finite output score");
    }
    std::vector<size_t> top1_indices(args.batch_size);
    for (int i = 0; i < args.batch_size; ++i) {
      const float* first = scores + static_cast<size_t>(i) * 1000;
      top1_indices[i] = static_cast<size_t>(std::max_element(first, first + 1000) - first);
    }
    const auto top1 = top1_indices[0];
    if (!args.output.parent_path().empty()) fs::create_directories(args.output.parent_path());
    std::ofstream json(args.output);
    if (!json) throw std::runtime_error("Cannot write output: " + args.output.string());
    json << "{\n  \"schema_version\": 2,\n  \"runner\": \"cpp\",\n"
         << "  \"ort_version\": \"" << library.version() << "\",\n"
         << "  \"input_name\": \"" << input_name << "\",\n"
         << "  \"output_name\": \"" << output_name << "\",\n"
         << "  \"output_shape\": [";
    for (size_t i = 0; i < rank; ++i) json << (i ? ", " : "") << dimensions[i];
    json << "],\n  \"top1_index\": " << top1 << ",\n  \"top1_indices\": [";
    for (size_t i = 0; i < top1_indices.size(); ++i) json << (i ? ", " : "") << top1_indices[i];
    json << "],\n  \"scores\": [";
    json << std::setprecision(9);
    for (size_t i = 0; i < count; ++i) json << (i ? ", " : "") << scores[i];
    json << "],\n  \"batch_size\": " << args.batch_size
         << ",\n  \"concurrency\": " << args.concurrency
         << ",\n  \"intra_threads\": " << args.intra_threads
         << ",\n  \"inter_threads\": 1"
         << ",\n  \"warmup_runs\": " << args.warmup
         << ",\n  \"iterations\": " << args.iterations << ",\n  \"latencies_ns\": [";
    for (size_t i = 0; i < latencies_ns.size(); ++i) json << (i ? ", " : "") << latencies_ns[i];
    json << "],\n  \"measured_wall_ns\": " << measured_wall_ns << "\n}\n";
    std::cout << "C++ top-1 class index: " << top1 << " -> " << args.output << '\n';
  } catch (...) {
    if (output_info) api->ReleaseTensorTypeAndShapeInfo(output_info);
    if (output) api->ReleaseValue(output);
    if (input) api->ReleaseValue(input);
    if (memory) api->ReleaseMemoryInfo(memory);
    if (input_name) api->AllocatorFree(allocator, input_name);
    if (output_name) api->AllocatorFree(allocator, output_name);
    if (session) api->ReleaseSession(session);
    if (options) api->ReleaseSessionOptions(options);
    if (env) api->ReleaseEnv(env);
    throw;
  }
  api->ReleaseTensorTypeAndShapeInfo(output_info);
  api->ReleaseValue(output);
  api->ReleaseValue(input);
  api->ReleaseMemoryInfo(memory);
  api->AllocatorFree(allocator, input_name);
  api->AllocatorFree(allocator, output_name);
  api->ReleaseSession(session);
  api->ReleaseSessionOptions(options);
  api->ReleaseEnv(env);
  return 0;
}

int main(int argc, char** argv) {
  try {
    return run(parse_args(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
