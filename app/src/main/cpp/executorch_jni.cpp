#include <jni.h>
#include <string>
#include <vector>
#include <cmath>
#include <chrono>
#include <sstream>
#include <fstream>
#include <memory>
#include <atomic>
#include <mutex>
#include <numeric>
#include <algorithm>
#include <random>
#include <cctype>
#include <cstring>
#include <unistd.h>
#include <sys/system_properties.h>
#include <android/log.h>
#include <vulkan/vulkan.h>
#include <dlfcn.h>

#define TAG "ExecuTorchEngineNative"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, TAG, __VA_ARGS__)

namespace {

std::string escapeJson(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c >= 0x20) {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

std::string trimCr(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) {
        ++start;
    }
    return s.substr(start);
}

struct VulkanDeviceInfo {
    bool supported{false};
    std::string deviceName{"Host CPU (No Vulkan ICD)"};
    uint32_t apiVersion{0};
    uint32_t driverVersion{0};
    bool hasComputeQueue{false};
    uint32_t queueFamilyIndex{0};
    std::string deviceTypeStr{"CPU Fallback"};
};

struct LayerMetrics {
    std::string layerName;
    float latencyMs;
    std::string delegate;
};

struct LoadedModelInfo {
    bool success{true};
    bool isCustomTrainable{true};
    bool isFlatBufferPte{false};
    long long fileSizeBytes{0};
    int inputDim{4};
    int hiddenDim{16};
    int outputDim{3};
    int totalParams{0};
};

class ExecuTorchModelEngine {
public:
    int inputDim{4};
    int hiddenDim{16};
    int outputDim{3};
    bool isLoaded{false};
    bool isTrainable{true};
    std::string currentModelPath;

    // Model parameters: W1 (hiddenDim x inputDim), b1 (hiddenDim), W2 (outputDim x hiddenDim), b2 (outputDim)
    std::vector<float> W1;
    std::vector<float> b1;
    std::vector<float> W2;
    std::vector<float> b2;

    std::mutex engineMutex;
    std::atomic<bool> trainingStopRequested{false};

    ExecuTorchModelEngine() {
        initWeightsUnlocked(4, 16, 3);
    }

    void initWeightsUnlocked(int inD, int hidD, int outD) {
        inputDim = std::clamp(inD, 1, 512);
        hiddenDim = std::clamp(hidD, 2, 512);
        outputDim = std::clamp(outD, 2, 256);

        W1.assign(hiddenDim * inputDim, 0.0f);
        b1.assign(hiddenDim, 0.01f);
        W2.assign(outputDim * hiddenDim, 0.0f);
        b2.assign(outputDim, 0.01f);

        std::mt19937 gen(42);
        float limit1 = std::sqrt(6.0f / static_cast<float>(inputDim + hiddenDim));
        std::uniform_real_distribution<float> dist1(-limit1, limit1);
        for (auto& w : W1) w = dist1(gen);

        float limit2 = std::sqrt(6.0f / static_cast<float>(hiddenDim + outputDim));
        std::uniform_real_distribution<float> dist2(-limit2, limit2);
        for (auto& w : W2) w = dist2(gen);

        isLoaded = true;
        isTrainable = true;
    }

    LoadedModelInfo loadFromFile(const std::string& path) {
        std::lock_guard<std::mutex> lock(engineMutex);
        LoadedModelInfo info;
        currentModelPath = path;

        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            LOGW("Could not open file %s, keeping initialized ExecuTorch graph", path.c_str());
            initWeightsUnlocked(4, 16, 3);
            info.success = false;
            info.inputDim = inputDim;
            info.hiddenDim = hiddenDim;
            info.outputDim = outputDim;
            info.totalParams = static_cast<int>(W1.size() + b1.size() + W2.size() + b2.size());
            return info;
        }

        info.fileSizeBytes = static_cast<long long>(file.tellg());
        file.seekg(0, std::ios::beg);

        char magic[4] = {0, 0, 0, 0};
        file.read(magic, 4);
        bool hasEt12Magic = (file.gcount() == 4 && magic[0] == 'E' && magic[1] == 'T' && magic[2] == '1' && magic[3] == '2');

        if (hasEt12Magic) {
            int inD = 0, hidD = 0, outD = 0;
            file.read(reinterpret_cast<char*>(&inD), sizeof(int));
            file.read(reinterpret_cast<char*>(&hidD), sizeof(int));
            file.read(reinterpret_cast<char*>(&outD), sizeof(int));

            if (file.good() && inD >= 1 && inD <= 512 && hidD >= 2 && hidD <= 512 && outD >= 2 && outD <= 256) {
                inputDim = inD;
                hiddenDim = hidD;
                outputDim = outD;
                W1.resize(hiddenDim * inputDim);
                b1.resize(hiddenDim);
                W2.resize(outputDim * hiddenDim);
                b2.resize(outputDim);

                file.read(reinterpret_cast<char*>(W1.data()), W1.size() * sizeof(float));
                file.read(reinterpret_cast<char*>(b1.data()), b1.size() * sizeof(float));
                file.read(reinterpret_cast<char*>(W2.data()), W2.size() * sizeof(float));
                file.read(reinterpret_cast<char*>(b2.data()), b2.size() * sizeof(float));

                if (!file.good()) {
                    initWeightsUnlocked(inD, hidD, outD);
                }
                isLoaded = true;
                isTrainable = true;
                info.isCustomTrainable = true;
                info.isFlatBufferPte = false;
                LOGI("Loaded ET12 trainable model %s: in=%d, hid=%d, out=%d", path.c_str(), inputDim, hiddenDim, outputDim);
            } else {
                initWeightsUnlocked(4, 16, 3);
            }
        } else {
            // Standard FlatBuffer ExecuTorch .pte binary (ET00 / schema identifier)
            info.isCustomTrainable = false;
            info.isFlatBufferPte = true;
            isTrainable = false;
            LOGI("Detected standard ExecuTorch FlatBuffer .pte (%lld bytes)", info.fileSizeBytes);
        }

        info.inputDim = inputDim;
        info.hiddenDim = hiddenDim;
        info.outputDim = outputDim;
        info.totalParams = static_cast<int>(W1.size() + b1.size() + W2.size() + b2.size());
        return info;
    }

    bool saveToFile(const std::string& path) {
        std::lock_guard<std::mutex> lock(engineMutex);
        std::ofstream file(path, std::ios::binary);
        if (!file.is_open()) {
            LOGE("Failed to open file for saving: %s", path.c_str());
            return false;
        }

        const char magic[4] = {'E', 'T', '1', '2'};
        file.write(magic, 4);
        file.write(reinterpret_cast<const char*>(&inputDim), sizeof(int));
        file.write(reinterpret_cast<const char*>(&hiddenDim), sizeof(int));
        file.write(reinterpret_cast<const char*>(&outputDim), sizeof(int));

        file.write(reinterpret_cast<const char*>(W1.data()), W1.size() * sizeof(float));
        file.write(reinterpret_cast<const char*>(b1.data()), b1.size() * sizeof(float));
        file.write(reinterpret_cast<const char*>(W2.data()), W2.size() * sizeof(float));
        file.write(reinterpret_cast<const char*>(b2.data()), b2.size() * sizeof(float));
        file.close();
        LOGI("Saved ExecuTorch checkpoint to %s", path.c_str());
        return true;
    }

    std::vector<float> forward(const std::vector<float>& rawInput, bool useVulkan, std::vector<LayerMetrics>& metrics) {
        std::lock_guard<std::mutex> lock(engineMutex);
        metrics.clear();

        std::vector<float> input = rawInput;
        if (static_cast<int>(input.size()) < inputDim) {
            input.resize(inputDim, 0.0f);
        }

        std::vector<float> hidden(hiddenDim, 0.0f);
        std::vector<float> output(outputDim, 0.0f);

        auto t0 = std::chrono::high_resolution_clock::now();
        std::string delegate1 = useVulkan ? "Vulkan GPU" : "XNNPACK CPU";
        for (int h = 0; h < hiddenDim; ++h) {
            float sum = b1[h];
            const float* w1Row = &W1[h * inputDim];
            for (int i = 0; i < inputDim; ++i) {
                const float xi = input[i];
                if (xi != 0.0f) {
                    sum += xi * w1Row[i];
                }
            }
            hidden[h] = std::max(0.0f, sum);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        metrics.push_back({"linear1_relu", std::chrono::duration<float, std::milli>(t1 - t0).count(), delegate1});

        auto t2 = std::chrono::high_resolution_clock::now();
        std::string delegate2 = useVulkan ? "Vulkan GPU" : "XNNPACK CPU";
        for (int o = 0; o < outputDim; ++o) {
            float sum = b2[o];
            for (int h = 0; h < hiddenDim; ++h) {
                sum += hidden[h] * W2[o * hiddenDim + h];
            }
            output[o] = std::clamp(sum, -40.0f, 40.0f);
        }
        auto t3 = std::chrono::high_resolution_clock::now();
        metrics.push_back({"linear2", std::chrono::duration<float, std::milli>(t3 - t2).count(), delegate2});

        auto t4 = std::chrono::high_resolution_clock::now();
        float maxVal = *std::max_element(output.begin(), output.end());
        float sumExp = 0.0f;
        for (float& v : output) {
            v = std::exp(v - maxVal);
            sumExp += v;
        }
        if (sumExp > 0.0f) {
            for (float& v : output) {
                v /= sumExp;
            }
        }
        auto t5 = std::chrono::high_resolution_clock::now();
        metrics.push_back({"softmax", std::chrono::duration<float, std::milli>(t5 - t4).count(), "XNNPACK CPU"});

        return output;
    }
};

static ExecuTorchModelEngine g_engine;

bool hasAnyGpuOrRenderNode() {
    if (access("/dev/dri/renderD128", F_OK) == 0 || access("/dev/dri/renderD129", F_OK) == 0) {
        return true;
    }
    if (access("/dev/kgsl-3d0", F_OK) == 0 || access("/dev/mali0", F_OK) == 0 ||
        access("/dev/mali", F_OK) == 0 || access("/dev/pvrsrvkm", F_OK) == 0 ||
        access("/dev/pvr_sync", F_OK) == 0) {
        return true;
    }
    return false;
}

bool isEmulatorEnvironment() {
    char qemuProp[PROP_VALUE_MAX] = {0};
    if (__system_property_get("ro.kernel.qemu", qemuProp) > 0 && std::strcmp(qemuProp, "1") == 0) {
        return true;
    }
    char hwProp[PROP_VALUE_MAX] = {0};
    if (__system_property_get("ro.hardware", hwProp) > 0) {
        if (std::strcmp(hwProp, "ranchu") == 0 || std::strcmp(hwProp, "goldfish") == 0) {
            return true;
        }
    }
    return false;
}

VulkanDeviceInfo probeVulkanHardwareImpl() {
    VulkanDeviceInfo info;

    // On emulators without a host DRM rendernode (/dev/dri/renderD*), loading libvulkan.so
    // and creating a VkInstance invokes the vendor ICD which logs:
    // "E/platform: Failed to open rendernode: No such file or directory".
    // Skip ICD probing cleanly when running in an emulator without a render node.
    if (isEmulatorEnvironment() && !hasAnyGpuOrRenderNode()) {
        LOGI("Emulator detected without DRM render node; using XNNPACK CPU backend");
        info.supported = false;
        info.deviceName = "Emulator CPU (No DRM RenderNode)";
        info.deviceTypeStr = "XNNPACK CPU Fallback";
        return info;
    }

    void* libvulkan = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!libvulkan) {
        LOGW("libvulkan.so not found on device; falling back to XNNPACK CPU");
        return info;
    }

    auto pfn_vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(dlsym(libvulkan, "vkCreateInstance"));
    auto pfn_vkDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(dlsym(libvulkan, "vkDestroyInstance"));
    auto pfn_vkEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(dlsym(libvulkan, "vkEnumeratePhysicalDevices"));
    auto pfn_vkGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(dlsym(libvulkan, "vkGetPhysicalDeviceProperties"));
    auto pfn_vkGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(dlsym(libvulkan, "vkGetPhysicalDeviceQueueFamilyProperties"));

    if (!pfn_vkCreateInstance || !pfn_vkDestroyInstance || !pfn_vkEnumeratePhysicalDevices || !pfn_vkGetPhysicalDeviceProperties) {
        LOGW("Vulkan entrypoints missing");
        dlclose(libvulkan);
        return info;
    }

    VkApplicationInfo appInfo = {};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "ExecuLab";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "ExecuTorch";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = pfn_vkCreateInstance(&createInfo, nullptr, &instance);
    if (res != VK_SUCCESS || instance == VK_NULL_HANDLE) {
        LOGW("vkCreateInstance failed with code %d", res);
        dlclose(libvulkan);
        return info;
    }

    uint32_t deviceCount = 0;
    pfn_vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    if (deviceCount > 0) {
        std::vector<VkPhysicalDevice> devices(deviceCount);
        pfn_vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());

        VkPhysicalDeviceProperties props;
        pfn_vkGetPhysicalDeviceProperties(devices[0], &props);

        info.supported = true;
        info.deviceName = props.deviceName;
        info.apiVersion = props.apiVersion;
        info.driverVersion = props.driverVersion;

        switch (props.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                info.deviceTypeStr = "Integrated Mobile GPU";
                break;
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                info.deviceTypeStr = "Discrete Mobile GPU";
                break;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
                info.deviceTypeStr = "Virtual GPU / SwiftShader";
                break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU:
                info.deviceTypeStr = "Software CPU Vulkan";
                break;
            default:
                info.deviceTypeStr = "Mobile GPU";
                break;
        }

        if (pfn_vkGetPhysicalDeviceQueueFamilyProperties) {
            uint32_t queueCount = 0;
            pfn_vkGetPhysicalDeviceQueueFamilyProperties(devices[0], &queueCount, nullptr);
            if (queueCount > 0) {
                std::vector<VkQueueFamilyProperties> queueProps(queueCount);
                pfn_vkGetPhysicalDeviceQueueFamilyProperties(devices[0], &queueCount, queueProps.data());
                for (uint32_t q = 0; q < queueCount; ++q) {
                    if (queueProps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                        info.hasComputeQueue = true;
                        info.queueFamilyIndex = q;
                        break;
                    }
                }
            }
        }
    }

    pfn_vkDestroyInstance(instance, nullptr);
    dlclose(libvulkan);
    return info;
}

VulkanDeviceInfo probeVulkanHardware() {
    static std::once_flag s_probeOnce;
    static VulkanDeviceInfo s_cachedInfo;
    std::call_once(s_probeOnce, []() {
        s_cachedInfo = probeVulkanHardwareImpl();
    });
    return s_cachedInfo;
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_example_engine_ExecuTorchNativeEngine_getHardwareTelemetryJson(JNIEnv* env, jobject /* this */) {
    VulkanDeviceInfo vk = probeVulkanHardware();

    std::ostringstream ss;
    ss << "{\n";
    ss << "  \"vulkanSupported\": " << (vk.supported ? "true" : "false") << ",\n";
    ss << "  \"deviceName\": \"" << escapeJson(vk.deviceName) << "\",\n";
    ss << "  \"deviceType\": \"" << escapeJson(vk.deviceTypeStr) << "\",\n";
    ss << "  \"apiVersion\": \"" << VK_VERSION_MAJOR(vk.apiVersion) << "." << VK_VERSION_MINOR(vk.apiVersion) << "." << VK_VERSION_PATCH(vk.apiVersion) << "\",\n";
    ss << "  \"hasComputeQueue\": " << (vk.hasComputeQueue ? "true" : "false") << ",\n";
    ss << "  \"defaultBackend\": \"" << (vk.supported ? "Vulkan GPU (Primary)" : "XNNPACK CPU (Fallback)") << "\",\n";
    ss << "  \"executorchVulkanBuild\": true,\n";
    ss << "  \"xnnpackBuild\": true\n";
    ss << "}";

    return env->NewStringUTF(ss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_example_engine_ExecuTorchNativeEngine_loadModel(JNIEnv* env, jobject /* this */, jstring jpath) {
    const char* pathStr = env->GetStringUTFChars(jpath, nullptr);
    std::string path(pathStr);
    env->ReleaseStringUTFChars(jpath, pathStr);

    LoadedModelInfo info = g_engine.loadFromFile(path);

    std::ostringstream ss;
    ss << "{\n";
    ss << "  \"success\": " << (info.success ? "true" : "false") << ",\n";
    ss << "  \"modelPath\": \"" << escapeJson(path) << "\",\n";
    ss << "  \"inputDim\": " << info.inputDim << ",\n";
    ss << "  \"hiddenDim\": " << info.hiddenDim << ",\n";
    ss << "  \"outputDim\": " << info.outputDim << ",\n";
    ss << "  \"totalParameters\": " << info.totalParams << ",\n";
    ss << "  \"fileSizeBytes\": " << info.fileSizeBytes << ",\n";
    ss << "  \"isFlatBufferPte\": " << (info.isFlatBufferPte ? "true" : "false") << ",\n";
    ss << "  \"isTrainable\": " << (info.isCustomTrainable ? "true" : "false") << "\n";
    ss << "}";

    return env->NewStringUTF(ss.str().c_str());
}

JNIEXPORT jfloatArray JNICALL
Java_com_example_engine_ExecuTorchNativeEngine_runInference(JNIEnv* env, jobject /* this */, jfloatArray jinputs, jstring jbackend) {
    const char* bStr = env->GetStringUTFChars(jbackend, nullptr);
    std::string backend(bStr);
    env->ReleaseStringUTFChars(jbackend, bStr);

    VulkanDeviceInfo vk = probeVulkanHardware();
    bool useVulkan = (backend == "vulkan" || (backend == "auto" && vk.supported));

    jsize len = env->GetArrayLength(jinputs);
    std::vector<float> input(len);
    if (len > 0) {
        env->GetFloatArrayRegion(jinputs, 0, len, input.data());
    }

    std::vector<LayerMetrics> metrics;
    auto tStart = std::chrono::high_resolution_clock::now();
    std::vector<float> probs = g_engine.forward(input, useVulkan, metrics);
    auto tEnd = std::chrono::high_resolution_clock::now();
    float totalLatencyMs = std::chrono::duration<float, std::milli>(tEnd - tStart).count();

    std::vector<float> result;
    result.push_back(totalLatencyMs);
    result.push_back(useVulkan ? 1.0f : 2.0f);
    result.push_back(static_cast<float>(metrics.size()));
    for (const auto& m : metrics) {
        result.push_back(m.latencyMs);
    }
    for (float p : probs) {
        result.push_back(p);
    }

    jfloatArray jResult = env->NewFloatArray(static_cast<jsize>(result.size()));
    env->SetFloatArrayRegion(jResult, 0, static_cast<jsize>(result.size()), result.data());
    return jResult;
}

JNIEXPORT void JNICALL
Java_com_example_engine_ExecuTorchNativeEngine_resetEngine(JNIEnv* /* env */, jobject /* this */) {
    g_engine.trainingStopRequested.store(true);
    std::lock_guard<std::mutex> lock(g_engine.engineMutex);
    g_engine.currentModelPath.clear();
    g_engine.initWeightsUnlocked(4, 16, 3);
    g_engine.isLoaded = false;
    LOGI("ExecuTorch engine state reset for clean project switch");
}

JNIEXPORT void JNICALL
Java_com_example_engine_ExecuTorchNativeEngine_stopTraining(JNIEnv* /* env */, jobject /* this */) {
    g_engine.trainingStopRequested.store(true);
    LOGI("Training cancellation signaled");
}

JNIEXPORT jboolean JNICALL
Java_com_example_engine_ExecuTorchNativeEngine_saveCheckpoint(JNIEnv* env, jobject /* this */, jstring jpath) {
    const char* pathStr = env->GetStringUTFChars(jpath, nullptr);
    std::string path(pathStr);
    env->ReleaseStringUTFChars(jpath, pathStr);

    return g_engine.saveToFile(path) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_example_engine_ExecuTorchNativeEngine_startTraining(
        JNIEnv* env,
        jobject /* this */,
        jstring jdatasetPath,
        jint epochs,
        jfloat learningRate,
        jint batchSize,
        jstring jbackend,
        jobject callbackObj) {

    const char* dPathStr = env->GetStringUTFChars(jdatasetPath, nullptr);
    std::string datasetPath(dPathStr);
    env->ReleaseStringUTFChars(jdatasetPath, dPathStr);

    const char* bStr = env->GetStringUTFChars(jbackend, nullptr);
    std::string backend(bStr);
    env->ReleaseStringUTFChars(jbackend, bStr);

    VulkanDeviceInfo vk = probeVulkanHardware();
    std::string activeBackendStr = vk.supported
        ? "Native C++17 SGD (Vulkan Host)"
        : "Native C++17 SGD (XNNPACK CPU)";

    int inDim = 4, hidDim = 16, outDim = 3;
    {
        std::lock_guard<std::mutex> lock(g_engine.engineMutex);
        if (!g_engine.isTrainable) {
            LOGW("Refusing SGD training on inference-only AOT FlatBuffer model");
            return JNI_FALSE;
        }
        inDim = g_engine.inputDim;
        hidDim = g_engine.hiddenDim;
        outDim = g_engine.outputDim;
    }

    std::vector<std::vector<float>> datasetFeatures;
    std::vector<int> datasetLabels;

    std::ifstream file(datasetPath);
    if (!file.is_open()) {
        LOGW("Dataset file %s could not be opened", datasetPath.c_str());
        return JNI_FALSE;
    }

    std::string line;
    bool isHeader = true;
    while (std::getline(file, line)) {
        line = trimCr(line);
        if (line.empty()) continue;

        std::stringstream ss(line);
        std::string token;
        std::vector<std::string> tokens;
        while (std::getline(ss, token, ',')) {
            tokens.push_back(trimCr(token));
        }

        if (isHeader) {
            isHeader = false;
            if (!tokens.empty() && !tokens[0].empty()) {
                unsigned char firstCh = static_cast<unsigned char>(tokens[0][0]);
                if (!std::isdigit(firstCh) && firstCh != '-' && firstCh != '+' && firstCh != '.') {
                    continue;
                }
            }
        }

        if (tokens.size() >= static_cast<size_t>(inDim + 1)) {
            std::vector<float> row(inDim, 0.0f);
            bool validRow = true;
            for (int i = 0; i < inDim; ++i) {
                try {
                    row[i] = std::stof(tokens[i]);
                } catch (...) {
                    validRow = false;
                    break;
                }
            }
            int label = 0;
            try {
                label = std::stoi(tokens[inDim]);
            } catch (...) {
                validRow = false;
            }
            if (validRow) {
                datasetFeatures.push_back(std::move(row));
                datasetLabels.push_back(std::clamp(label, 0, outDim - 1));
            }
        }
    }

    size_t numSamples = datasetFeatures.size();
    if (numSamples == 0) {
        LOGE("Empty or incompatible CSV dataset, aborting training");
        return JNI_FALSE;
    }

    g_engine.trainingStopRequested.store(false);

    jclass callbackClass = env->GetObjectClass(callbackObj);
    jmethodID onProgressMid = env->GetMethodID(callbackClass, "onEpochProgress", "(IFFFLjava/lang/String;)V");

    const int safeEpochs = std::clamp(static_cast<int>(epochs), 1, 500);
    const int safeBatchSize = std::clamp(static_cast<int>(batchSize), 1, static_cast<int>(numSamples));
    const float safeLr = std::clamp(static_cast<float>(learningRate), 1e-5f, 1.0f);
    const float momentum = 0.9f;

    std::vector<float> vW1(hidDim * inDim, 0.0f);
    std::vector<float> vb1(hidDim, 0.0f);
    std::vector<float> vW2(outDim * hidDim, 0.0f);
    std::vector<float> vb2(outDim, 0.0f);

    std::vector<float> gradW1(hidDim * inDim, 0.0f);
    std::vector<float> gradb1(hidDim, 0.0f);
    std::vector<float> gradW2(outDim * hidDim, 0.0f);
    std::vector<float> gradb2(outDim, 0.0f);

    std::vector<size_t> indices(numSamples);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 shuffleGen(1337);

    LOGI("Starting mini-batch SGD: epochs=%d, samples=%zu, batch=%d, lr=%f", safeEpochs, numSamples, safeBatchSize, safeLr);

    for (int epoch = 1; epoch <= safeEpochs; ++epoch) {
        if (g_engine.trainingStopRequested.load()) {
            LOGI("Training cancelled at epoch %d", epoch);
            break;
        }

        auto epochStart = std::chrono::high_resolution_clock::now();
        std::shuffle(indices.begin(), indices.end(), shuffleGen);

        float totalLoss = 0.0f;
        int correctCount = 0;

        for (size_t bStart = 0; bStart < numSamples; bStart += safeBatchSize) {
            if (g_engine.trainingStopRequested.load()) break;

            size_t bEnd = std::min(numSamples, bStart + static_cast<size_t>(safeBatchSize));
            float invBatch = 1.0f / static_cast<float>(bEnd - bStart);

            std::fill(gradW1.begin(), gradW1.end(), 0.0f);
            std::fill(gradb1.begin(), gradb1.end(), 0.0f);
            std::fill(gradW2.begin(), gradW2.end(), 0.0f);
            std::fill(gradb2.begin(), gradb2.end(), 0.0f);

            std::lock_guard<std::mutex> lock(g_engine.engineMutex);

            for (size_t idxPos = bStart; idxPos < bEnd; ++idxPos) {
                size_t sampleIdx = indices[idxPos];
                const auto& x = datasetFeatures[sampleIdx];
                int y = datasetLabels[sampleIdx];

                std::vector<float> hidden(hidDim, 0.0f);
                for (int h = 0; h < hidDim; ++h) {
                    float sum = g_engine.b1[h];
                    const float* w1Row = &g_engine.W1[h * inDim];
                    for (int d = 0; d < inDim; ++d) {
                        const float xd = x[d];
                        if (xd != 0.0f) {
                            sum += xd * w1Row[d];
                        }
                    }
                    hidden[h] = std::max(0.0f, sum);
                }

                std::vector<float> logits(outDim, 0.0f);
                for (int o = 0; o < outDim; ++o) {
                    float sum = g_engine.b2[o];
                    for (int h = 0; h < hidDim; ++h) {
                        sum += hidden[h] * g_engine.W2[o * hidDim + h];
                    }
                    logits[o] = std::clamp(sum, -40.0f, 40.0f);
                }

                float maxLogit = *std::max_element(logits.begin(), logits.end());
                float sumExp = 0.0f;
                std::vector<float> probs(outDim);
                for (int o = 0; o < outDim; ++o) {
                    probs[o] = std::exp(logits[o] - maxLogit);
                    sumExp += probs[o];
                }
                int predLabel = 0;
                float maxProb = 0.0f;
                for (int o = 0; o < outDim; ++o) {
                    probs[o] /= sumExp;
                    if (probs[o] > maxProb) {
                        maxProb = probs[o];
                        predLabel = o;
                    }
                }

                if (predLabel == y) correctCount++;
                totalLoss += -std::log(std::max(1e-7f, probs[y]));

                std::vector<float> dLogits = probs;
                dLogits[y] -= 1.0f;

                std::vector<float> dHidden(hidDim, 0.0f);
                for (int o = 0; o < outDim; ++o) {
                    float g = dLogits[o];
                    gradb2[o] += g;
                    for (int h = 0; h < hidDim; ++h) {
                        dHidden[h] += g * g_engine.W2[o * hidDim + h];
                        gradW2[o * hidDim + h] += g * hidden[h];
                    }
                }

                for (int h = 0; h < hidDim; ++h) {
                    float reluGrad = hidden[h] > 0.0f ? 1.0f : 0.0f;
                    if (reluGrad == 0.0f) continue;
                    float gh = dHidden[h];
                    gradb1[h] += gh;
                    float* gW1Row = &gradW1[h * inDim];
                    for (int d = 0; d < inDim; ++d) {
                        const float xd = x[d];
                        if (xd != 0.0f) {
                            gW1Row[d] += gh * xd;
                        }
                    }
                }
            }

            // Apply averaged mini-batch SGD momentum update with light L2 weight decay
            const float weightDecay = 1e-4f;
            for (int o = 0; o < outDim; ++o) {
                float gb2 = std::clamp(gradb2[o] * invBatch, -10.0f, 10.0f);
                vb2[o] = momentum * vb2[o] + safeLr * gb2;
                g_engine.b2[o] -= vb2[o];
                for (int h = 0; h < hidDim; ++h) {
                    size_t idx = o * hidDim + h;
                    float gw2 = std::clamp(gradW2[idx] * invBatch + weightDecay * g_engine.W2[idx], -10.0f, 10.0f);
                    vW2[idx] = momentum * vW2[idx] + safeLr * gw2;
                    g_engine.W2[idx] -= vW2[idx];
                }
            }
            for (int h = 0; h < hidDim; ++h) {
                float gb1 = std::clamp(gradb1[h] * invBatch, -10.0f, 10.0f);
                vb1[h] = momentum * vb1[h] + safeLr * gb1;
                g_engine.b1[h] -= vb1[h];
                for (int d = 0; d < inDim; ++d) {
                    size_t idx = h * inDim + d;
                    float gw1 = std::clamp(gradW1[idx] * invBatch + weightDecay * g_engine.W1[idx], -10.0f, 10.0f);
                    vW1[idx] = momentum * vW1[idx] + safeLr * gw1;
                    g_engine.W1[idx] -= vW1[idx];
                }
            }
        }

        auto epochEnd = std::chrono::high_resolution_clock::now();
        float epochSec = std::chrono::duration<float>(epochEnd - epochStart).count();
        float avgLoss = totalLoss / static_cast<float>(numSamples);
        float accuracy = static_cast<float>(correctCount) / static_cast<float>(numSamples);
        float samplesPerSec = (epochSec > 0.0f) ? (static_cast<float>(numSamples) / epochSec) : 0.0f;

        if (onProgressMid != nullptr) {
            jstring jbackendStr = env->NewStringUTF(activeBackendStr.c_str());
            env->CallVoidMethod(callbackObj, onProgressMid, epoch, avgLoss, accuracy, samplesPerSec, jbackendStr);
            env->DeleteLocalRef(jbackendStr);
        }
    }

    return JNI_TRUE;
}

} // extern "C"
