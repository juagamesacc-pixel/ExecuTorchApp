#pragma once

#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/system_properties.h>
#include <android/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifndef VK_LOG_TAG
#define VK_LOG_TAG "ExecuTorchVulkan"
#endif
#define VK_LOGI(...) __android_log_print(ANDROID_LOG_INFO, VK_LOG_TAG, __VA_ARGS__)
#define VK_LOGW(...) __android_log_print(ANDROID_LOG_WARN, VK_LOG_TAG, __VA_ARGS__)
#define VK_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, VK_LOG_TAG, __VA_ARGS__)

namespace execulab_vk {

// Minimal self-contained SPIR-V 1.0 Compute Shader Builder (zero external glslc dependency).
class SpirvComputeBuilder {
public:
    uint32_t nextId = 1;
    std::vector<uint32_t> capabilities;
    std::vector<uint32_t> extImports;
    std::vector<uint32_t> memoryModel;
    std::vector<uint32_t> entryPoints;
    std::vector<uint32_t> executionModes;
    std::vector<uint32_t> annotations;
    std::vector<uint32_t> typesConstsGlobals;
    std::vector<uint32_t> funcPrologue; // OpFunction, OpLabel, and Function-scoped OpVariables ONLY
    std::vector<uint32_t> funcBody;     // Instructions after Function OpVariables

    uint32_t idVoid = 0;
    uint32_t idBool = 0;
    uint32_t idU32 = 0;
    uint32_t idF32 = 0;
    uint32_t idV3U32 = 0;
    uint32_t idPtrInputV3U32 = 0;
    uint32_t idPtrInputU32 = 0;
    uint32_t idPtrFuncU32 = 0;
    uint32_t idPtrFuncF32 = 0;
    uint32_t idPtrUniformF32Buf = 0;
    uint32_t idPtrUniformF32 = 0;
    uint32_t idPtrUniformU32Buf = 0;
    uint32_t idPtrUniformU32 = 0;
    uint32_t idPtrPushStruct = 0;
    uint32_t idPtrPushU32 = 0;
    uint32_t idPtrPushF32 = 0;

    uint32_t idGlslExt = 0;
    uint32_t idMain = 0;
    uint32_t idGlGid = 0;
    uint32_t idPushVar = 0;

    uint32_t idU32_0 = 0;
    uint32_t idU32_1 = 0;
    uint32_t idF32_0 = 0;
    uint32_t idF32_1 = 0;

    uint32_t allocId() { return nextId++; }

    static void emit(std::vector<uint32_t>& dst, uint16_t opcode, const std::vector<uint32_t>& args) {
        uint32_t wordCount = static_cast<uint32_t>(1 + args.size());
        dst.push_back((wordCount << 16) | static_cast<uint32_t>(opcode));
        dst.insert(dst.end(), args.begin(), args.end());
    }

    static void appendStrWords(std::vector<uint32_t>& args, const std::string& s) {
        size_t bytes = s.size() + 1;
        size_t words = (bytes + 3) / 4;
        for (size_t w = 0; w < words; ++w) {
            uint32_t packed = 0;
            for (size_t b = 0; b < 4; ++b) {
                size_t idx = w * 4 + b;
                uint8_t ch = (idx < s.size()) ? static_cast<uint8_t>(s[idx]) : 0;
                packed |= (static_cast<uint32_t>(ch) << (b * 8));
            }
            args.push_back(packed);
        }
    }

    static uint32_t floatBits(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(float));
        return u;
    }

    uint32_t constU32(uint32_t v) {
        uint32_t id = allocId();
        emit(typesConstsGlobals, 43 /* OpConstant */, {idU32, id, v});
        return id;
    }

    uint32_t constF32(float v) {
        uint32_t id = allocId();
        emit(typesConstsGlobals, 43 /* OpConstant */, {idF32, id, floatBits(v)});
        return id;
    }

    void initBase(uint32_t localSizeX = 64) {
        // OpCapability Shader (1)
        emit(capabilities, 17, {1});

        // OpExtInstImport "GLSL.std.450"
        idGlslExt = allocId();
        {
            std::vector<uint32_t> args = {idGlslExt};
            appendStrWords(args, "GLSL.std.450");
            emit(extImports, 11, args);
        }

        // OpMemoryModel Logical GLSL450
        emit(memoryModel, 14, {0, 1});

        // Types
        idVoid = allocId();
        emit(typesConstsGlobals, 19 /* OpTypeVoid */, {idVoid});
        idBool = allocId();
        emit(typesConstsGlobals, 20 /* OpTypeBool */, {idBool});
        idU32 = allocId();
        emit(typesConstsGlobals, 21 /* OpTypeInt */, {idU32, 32, 0});
        idF32 = allocId();
        emit(typesConstsGlobals, 22 /* OpTypeFloat */, {idF32, 32});
        idV3U32 = allocId();
        emit(typesConstsGlobals, 23 /* OpTypeVector */, {idV3U32, idU32, 3});

        // Pointers for Input / Function
        idPtrInputV3U32 = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrInputV3U32, 1 /* Input */, idV3U32});
        idPtrInputU32 = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrInputU32, 1 /* Input */, idU32});
        idPtrFuncU32 = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrFuncU32, 7 /* Function */, idU32});
        idPtrFuncF32 = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrFuncF32, 7 /* Function */, idF32});

        // Storage buffer types (Uniform + BufferBlock works on Vulkan 1.0 & 1.1+ with zero extensions)
        uint32_t idRtArrF32 = allocId();
        emit(typesConstsGlobals, 29 /* OpTypeRuntimeArray */, {idRtArrF32, idF32});
        emit(annotations, 71 /* OpDecorate */, {idRtArrF32, 6 /* ArrayStride */, 4});

        uint32_t idF32BufStruct = allocId();
        emit(typesConstsGlobals, 30 /* OpTypeStruct */, {idF32BufStruct, idRtArrF32});
        emit(annotations, 71 /* OpDecorate */, {idF32BufStruct, 3 /* BufferBlock */});
        emit(annotations, 72 /* OpMemberDecorate */, {idF32BufStruct, 0, 35 /* Offset */, 0});

        idPtrUniformF32Buf = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrUniformF32Buf, 2 /* Uniform */, idF32BufStruct});
        idPtrUniformF32 = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrUniformF32, 2 /* Uniform */, idF32});

        uint32_t idRtArrU32 = allocId();
        emit(typesConstsGlobals, 29 /* OpTypeRuntimeArray */, {idRtArrU32, idU32});
        emit(annotations, 71 /* OpDecorate */, {idRtArrU32, 6 /* ArrayStride */, 4});

        uint32_t idU32BufStruct = allocId();
        emit(typesConstsGlobals, 30 /* OpTypeStruct */, {idU32BufStruct, idRtArrU32});
        emit(annotations, 71 /* OpDecorate */, {idU32BufStruct, 3 /* BufferBlock */});
        emit(annotations, 72 /* OpMemberDecorate */, {idU32BufStruct, 0, 35 /* Offset */, 0});

        idPtrUniformU32Buf = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrUniformU32Buf, 2 /* Uniform */, idU32BufStruct});
        idPtrUniformU32 = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrUniformU32, 2 /* Uniform */, idU32});

        // Push constant struct: 4x uint32 + 4x float32 = 32 bytes
        uint32_t idPushStruct = allocId();
        emit(typesConstsGlobals, 30 /* OpTypeStruct */, {idPushStruct, idU32, idU32, idU32, idU32, idF32, idF32, idF32, idF32});
        emit(annotations, 71 /* OpDecorate */, {idPushStruct, 2 /* Block */});
        for (uint32_t m = 0; m < 8; ++m) {
            emit(annotations, 72 /* OpMemberDecorate */, {idPushStruct, m, 35 /* Offset */, m * 4});
        }
        idPtrPushStruct = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrPushStruct, 9 /* PushConstant */, idPushStruct});
        idPtrPushU32 = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrPushU32, 9 /* PushConstant */, idU32});
        idPtrPushF32 = allocId();
        emit(typesConstsGlobals, 32 /* OpTypePointer */, {idPtrPushF32, 9 /* PushConstant */, idF32});

        idPushVar = allocId();
        emit(typesConstsGlobals, 59 /* OpVariable */, {idPtrPushStruct, idPushVar, 9 /* PushConstant */});

        // Common constants
        idU32_0 = constU32(0);
        idU32_1 = constU32(1);
        idF32_0 = constF32(0.0f);
        idF32_1 = constF32(1.0f);

        // gl_GlobalInvocationID
        idGlGid = allocId();
        emit(typesConstsGlobals, 59 /* OpVariable */, {idPtrInputV3U32, idGlGid, 1 /* Input */});
        emit(annotations, 71 /* OpDecorate */, {idGlGid, 11 /* BuiltIn */, 28 /* GlobalInvocationId */});

        // Function main()
        uint32_t idFuncType = allocId();
        emit(typesConstsGlobals, 33 /* OpTypeFunction */, {idFuncType, idVoid});

        idMain = allocId();
        {
            std::vector<uint32_t> args = {5 /* GLCompute */, idMain};
            appendStrWords(args, "main");
            args.push_back(idGlGid); // SPIR-V 1.0 interface: Input/Output vars only
            emit(entryPoints, 15 /* OpEntryPoint */, args);
        }
        emit(executionModes, 16 /* OpExecutionMode */, {idMain, 17 /* LocalSize */, localSizeX, 1, 1});

        emit(funcPrologue, 54 /* OpFunction */, {idVoid, idMain, 0, idFuncType});
        uint32_t entryLabel = allocId();
        emit(funcPrologue, 248 /* OpLabel */, {entryLabel});
    }

    uint32_t addFloatBuffer(uint32_t binding) {
        uint32_t varId = allocId();
        emit(typesConstsGlobals, 59 /* OpVariable */, {idPtrUniformF32Buf, varId, 2 /* Uniform */});
        emit(annotations, 71 /* OpDecorate */, {varId, 34 /* DescriptorSet */, 0});
        emit(annotations, 71 /* OpDecorate */, {varId, 33 /* Binding */, binding});
        return varId;
    }

    uint32_t addUintBuffer(uint32_t binding) {
        uint32_t varId = allocId();
        emit(typesConstsGlobals, 59 /* OpVariable */, {idPtrUniformU32Buf, varId, 2 /* Uniform */});
        emit(annotations, 71 /* OpDecorate */, {varId, 34 /* DescriptorSet */, 0});
        emit(annotations, 71 /* OpDecorate */, {varId, 33 /* Binding */, binding});
        return varId;
    }

    uint32_t localVarU32() {
        uint32_t id = allocId();
        emit(funcPrologue, 59 /* OpVariable */, {idPtrFuncU32, id, 7 /* Function */});
        return id;
    }

    uint32_t localVarF32() {
        uint32_t id = allocId();
        emit(funcPrologue, 59 /* OpVariable */, {idPtrFuncF32, id, 7 /* Function */});
        return id;
    }

    uint32_t loadGlobalIdX() {
        uint32_t ptr = allocId();
        emit(funcBody, 65 /* OpAccessChain */, {idPtrInputU32, ptr, idGlGid, idU32_0});
        uint32_t val = allocId();
        emit(funcBody, 61 /* OpLoad */, {idU32, val, ptr});
        return val;
    }

    uint32_t loadPushU32(uint32_t memberIdx) {
        uint32_t idxConst = (memberIdx == 0) ? idU32_0 : (memberIdx == 1 ? idU32_1 : constU32(memberIdx));
        uint32_t ptr = allocId();
        emit(funcBody, 65, {idPtrPushU32, ptr, idPushVar, idxConst});
        uint32_t val = allocId();
        emit(funcBody, 61, {idU32, val, ptr});
        return val;
    }

    uint32_t loadPushF32(uint32_t memberIdx) {
        uint32_t idxConst = constU32(memberIdx);
        uint32_t ptr = allocId();
        emit(funcBody, 65, {idPtrPushF32, ptr, idPushVar, idxConst});
        uint32_t val = allocId();
        emit(funcBody, 61, {idF32, val, ptr});
        return val;
    }

    uint32_t loadBufF32(uint32_t bufVar, uint32_t indexId) {
        uint32_t ptr = allocId();
        emit(funcBody, 65, {idPtrUniformF32, ptr, bufVar, idU32_0, indexId});
        uint32_t val = allocId();
        emit(funcBody, 61, {idF32, val, ptr});
        return val;
    }

    void storeBufF32(uint32_t bufVar, uint32_t indexId, uint32_t valId) {
        uint32_t ptr = allocId();
        emit(funcBody, 65, {idPtrUniformF32, ptr, bufVar, idU32_0, indexId});
        emit(funcBody, 62 /* OpStore */, {ptr, valId});
    }

    uint32_t loadBufU32(uint32_t bufVar, uint32_t indexId) {
        uint32_t ptr = allocId();
        emit(funcBody, 65, {idPtrUniformU32, ptr, bufVar, idU32_0, indexId});
        uint32_t val = allocId();
        emit(funcBody, 61, {idU32, val, ptr});
        return val;
    }

    uint32_t loadLocalU32(uint32_t varId) {
        uint32_t val = allocId();
        emit(funcBody, 61, {idU32, val, varId});
        return val;
    }

    void storeLocalU32(uint32_t varId, uint32_t valId) {
        emit(funcBody, 62, {varId, valId});
    }

    uint32_t loadLocalF32(uint32_t varId) {
        uint32_t val = allocId();
        emit(funcBody, 61, {idF32, val, varId});
        return val;
    }

    void storeLocalF32(uint32_t varId, uint32_t valId) {
        emit(funcBody, 62, {varId, valId});
    }

    uint32_t op2(uint16_t opcode, uint32_t resType, uint32_t a, uint32_t b) {
        uint32_t res = allocId();
        emit(funcBody, opcode, {resType, res, a, b});
        return res;
    }

    uint32_t glslFMax(uint32_t a, uint32_t b) {
        uint32_t res = allocId();
        emit(funcBody, 12 /* OpExtInst */, {idF32, res, idGlslExt, 40 /* FMax */, a, b});
        return res;
    }

    uint32_t glslFClamp(uint32_t x, uint32_t minV, uint32_t maxV) {
        uint32_t res = allocId();
        emit(funcBody, 12 /* OpExtInst */, {idF32, res, idGlslExt, 43 /* FClamp */, x, minV, maxV});
        return res;
    }

    uint32_t glslExp(uint32_t x) {
        uint32_t res = allocId();
        emit(funcBody, 12 /* OpExtInst */, {idF32, res, idGlslExt, 27 /* Exp */, x});
        return res;
    }

    uint32_t selectF32(uint32_t cond, uint32_t tVal, uint32_t fVal) {
        uint32_t res = allocId();
        emit(funcBody, 169 /* OpSelect */, {idF32, res, cond, tVal, fVal});
        return res;
    }

    void label(uint32_t lbl) {
        emit(funcBody, 248, {lbl});
    }

    void branch(uint32_t target) {
        emit(funcBody, 249, {target});
    }

    void selectionMerge(uint32_t mergeLbl) {
        emit(funcBody, 247, {mergeLbl, 0});
    }

    void loopMerge(uint32_t mergeLbl, uint32_t contLbl) {
        emit(funcBody, 246, {mergeLbl, contLbl, 0});
    }

    void branchCond(uint32_t cond, uint32_t tLbl, uint32_t fLbl) {
        emit(funcBody, 250, {cond, tLbl, fLbl});
    }

    std::vector<uint32_t> finalize() {
        emit(funcBody, 253 /* OpReturn */, {});
        emit(funcBody, 56 /* OpFunctionEnd */, {});

        std::vector<uint32_t> words;
        words.reserve(512);
        words.push_back(0x07230203); // Magic
        words.push_back(0x00010000); // SPIR-V 1.0
        words.push_back(0x00000000); // Generator
        words.push_back(nextId);     // Bound
        words.push_back(0x00000000); // Schema

        auto appendVec = [&](const std::vector<uint32_t>& v) {
            words.insert(words.end(), v.begin(), v.end());
        };
        appendVec(capabilities);
        appendVec(extImports);
        appendVec(memoryModel);
        appendVec(entryPoints);
        appendVec(executionModes);
        appendVec(annotations);
        appendVec(typesConstsGlobals);
        appendVec(funcPrologue);
        appendVec(funcBody);
        return words;
    }
};

// Shader 1: Batched Linear + optional ReLU / Clamp [-40, 40]
// Bindings: 0=X, 1=W, 2=B, 3=Y
// Push: u0=batchSize, u1=inDim, u2=outDim, u3=actMode (0=none, 1=ReLU, 2=clamp[-40,40])
inline std::vector<uint32_t> buildLinearShaderSpirv() {
    SpirvComputeBuilder spv;
    spv.initBase(64);
    uint32_t bufX = spv.addFloatBuffer(0);
    uint32_t bufW = spv.addFloatBuffer(1);
    uint32_t bufB = spv.addFloatBuffer(2);
    uint32_t bufY = spv.addFloatBuffer(3);

    uint32_t idF32_neg40 = spv.constF32(-40.0f);
    uint32_t idF32_pos40 = spv.constF32(40.0f);
    uint32_t idU32_2 = spv.constU32(2);

    uint32_t iVar = spv.localVarU32();
    uint32_t sumVar = spv.localVarF32();

    uint32_t gid = spv.loadGlobalIdX();
    uint32_t batchSize = spv.loadPushU32(0);
    uint32_t inDim = spv.loadPushU32(1);
    uint32_t outDim = spv.loadPushU32(2);
    uint32_t actMode = spv.loadPushU32(3);

    uint32_t total = spv.op2(132 /* OpIMul */, spv.idU32, batchSize, outDim);
    uint32_t inBounds = spv.op2(176 /* OpULessThan */, spv.idBool, gid, total);

    uint32_t thenLbl = spv.allocId();
    uint32_t exitLbl = spv.allocId();
    spv.selectionMerge(exitLbl);
    spv.branchCond(inBounds, thenLbl, exitLbl);

    spv.label(thenLbl);
    uint32_t b = spv.op2(134 /* OpUDiv */, spv.idU32, gid, outDim);
    uint32_t o = spv.op2(137 /* OpUMod */, spv.idU32, gid, outDim);
    uint32_t xBase = spv.op2(132, spv.idU32, b, inDim);
    uint32_t wBase = spv.op2(132, spv.idU32, o, inDim);

    uint32_t biasVal = spv.loadBufF32(bufB, o);
    spv.storeLocalF32(sumVar, biasVal);
    spv.storeLocalU32(iVar, spv.idU32_0);

    uint32_t loopHdr = spv.allocId();
    uint32_t loopBody = spv.allocId();
    uint32_t loopCont = spv.allocId();
    uint32_t loopMerge = spv.allocId();
    spv.branch(loopHdr);

    spv.label(loopHdr);
    uint32_t iVal = spv.loadLocalU32(iVar);
    uint32_t loopCond = spv.op2(176, spv.idBool, iVal, inDim);
    spv.loopMerge(loopMerge, loopCont);
    spv.branchCond(loopCond, loopBody, loopMerge);

    spv.label(loopBody);
    uint32_t xIdx = spv.op2(128 /* OpIAdd */, spv.idU32, xBase, iVal);
    uint32_t wIdx = spv.op2(128, spv.idU32, wBase, iVal);
    uint32_t xVal = spv.loadBufF32(bufX, xIdx);
    uint32_t wVal = spv.loadBufF32(bufW, wIdx);
    uint32_t prod = spv.op2(133 /* OpFMul */, spv.idF32, xVal, wVal);
    uint32_t curSum = spv.loadLocalF32(sumVar);
    uint32_t nextSum = spv.op2(129 /* OpFAdd */, spv.idF32, curSum, prod);
    spv.storeLocalF32(sumVar, nextSum);
    spv.branch(loopCont);

    spv.label(loopCont);
    uint32_t nextI = spv.op2(128, spv.idU32, iVal, spv.idU32_1);
    spv.storeLocalU32(iVar, nextI);
    spv.branch(loopHdr);

    spv.label(loopMerge);
    uint32_t finalSum = spv.loadLocalF32(sumVar);
    uint32_t isRelu = spv.op2(170 /* OpIEqual */, spv.idBool, actMode, spv.idU32_1);
    uint32_t isClamp = spv.op2(170 /* OpIEqual */, spv.idBool, actMode, idU32_2);
    uint32_t reluVal = spv.glslFMax(finalSum, spv.idF32_0);
    uint32_t clampVal = spv.glslFClamp(finalSum, idF32_neg40, idF32_pos40);
    uint32_t step1 = spv.selectF32(isRelu, reluVal, finalSum);
    uint32_t step2 = spv.selectF32(isClamp, clampVal, step1);
    spv.storeBufF32(bufY, gid, step2);
    spv.branch(exitLbl);

    spv.label(exitLbl);
    return spv.finalize();
}

// Shader 2: Batched Softmax
// Bindings: 0=Logits, 1=Probs
// Push: u0=batchSize, u1=outDim
inline std::vector<uint32_t> buildSoftmaxShaderSpirv() {
    SpirvComputeBuilder spv;
    spv.initBase(64);
    uint32_t bufLogits = spv.addFloatBuffer(0);
    uint32_t bufProbs = spv.addFloatBuffer(1);

    uint32_t oVar = spv.localVarU32();
    uint32_t maxVar = spv.localVarF32();
    uint32_t sumVar = spv.localVarF32();

    uint32_t b = spv.loadGlobalIdX();
    uint32_t batchSize = spv.loadPushU32(0);
    uint32_t outDim = spv.loadPushU32(1);

    uint32_t inBounds = spv.op2(176, spv.idBool, b, batchSize);
    uint32_t thenLbl = spv.allocId();
    uint32_t exitLbl = spv.allocId();
    spv.selectionMerge(exitLbl);
    spv.branchCond(inBounds, thenLbl, exitLbl);

    spv.label(thenLbl);
    uint32_t base = spv.op2(132, spv.idU32, b, outDim);
    uint32_t firstVal = spv.loadBufF32(bufLogits, base);
    spv.storeLocalF32(maxVar, firstVal);
    spv.storeLocalU32(oVar, spv.idU32_1);

    // Loop 1: max
    uint32_t l1Hdr = spv.allocId(), l1Body = spv.allocId(), l1Cont = spv.allocId(), l1Merge = spv.allocId();
    spv.branch(l1Hdr);
    spv.label(l1Hdr);
    uint32_t o1 = spv.loadLocalU32(oVar);
    uint32_t c1 = spv.op2(176, spv.idBool, o1, outDim);
    spv.loopMerge(l1Merge, l1Cont);
    spv.branchCond(c1, l1Body, l1Merge);
    spv.label(l1Body);
    uint32_t v1 = spv.loadBufF32(bufLogits, spv.op2(128, spv.idU32, base, o1));
    uint32_t curMax = spv.loadLocalF32(maxVar);
    spv.storeLocalF32(maxVar, spv.glslFMax(curMax, v1));
    spv.branch(l1Cont);
    spv.label(l1Cont);
    spv.storeLocalU32(oVar, spv.op2(128, spv.idU32, o1, spv.idU32_1));
    spv.branch(l1Hdr);
    spv.label(l1Merge);

    // Loop 2: exp and sum
    uint32_t finalMax = spv.loadLocalF32(maxVar);
    spv.storeLocalF32(sumVar, spv.idF32_0);
    spv.storeLocalU32(oVar, spv.idU32_0);

    uint32_t l2Hdr = spv.allocId(), l2Body = spv.allocId(), l2Cont = spv.allocId(), l2Merge = spv.allocId();
    spv.branch(l2Hdr);
    spv.label(l2Hdr);
    uint32_t o2 = spv.loadLocalU32(oVar);
    uint32_t c2 = spv.op2(176, spv.idBool, o2, outDim);
    spv.loopMerge(l2Merge, l2Cont);
    spv.branchCond(c2, l2Body, l2Merge);
    spv.label(l2Body);
    uint32_t idx2 = spv.op2(128, spv.idU32, base, o2);
    uint32_t logit2 = spv.loadBufF32(bufLogits, idx2);
    uint32_t shifted = spv.op2(131 /* OpFSub */, spv.idF32, logit2, finalMax);
    uint32_t eVal = spv.glslExp(shifted);
    spv.storeBufF32(bufProbs, idx2, eVal);
    spv.storeLocalF32(sumVar, spv.op2(129, spv.idF32, spv.loadLocalF32(sumVar), eVal));
    spv.branch(l2Cont);
    spv.label(l2Cont);
    spv.storeLocalU32(oVar, spv.op2(128, spv.idU32, o2, spv.idU32_1));
    spv.branch(l2Hdr);
    spv.label(l2Merge);

    // Loop 3: normalize if sum > 0
    uint32_t totalSum = spv.loadLocalF32(sumVar);
    uint32_t sumPos = spv.op2(186 /* OpFOrdGreaterThan */, spv.idBool, totalSum, spv.idF32_0);
    uint32_t normLbl = spv.allocId();
    uint32_t innerExitLbl = spv.allocId();
    spv.selectionMerge(innerExitLbl);
    spv.branchCond(sumPos, normLbl, innerExitLbl);

    spv.label(normLbl);
    spv.storeLocalU32(oVar, spv.idU32_0);
    uint32_t l3Hdr = spv.allocId(), l3Body = spv.allocId(), l3Cont = spv.allocId(), l3Merge = spv.allocId();
    spv.branch(l3Hdr);
    spv.label(l3Hdr);
    uint32_t o3 = spv.loadLocalU32(oVar);
    uint32_t c3 = spv.op2(176, spv.idBool, o3, outDim);
    spv.loopMerge(l3Merge, l3Cont);
    spv.branchCond(c3, l3Body, l3Merge);
    spv.label(l3Body);
    uint32_t idx3 = spv.op2(128, spv.idU32, base, o3);
    uint32_t p3 = spv.loadBufF32(bufProbs, idx3);
    spv.storeBufF32(bufProbs, idx3, spv.op2(136 /* OpFDiv */, spv.idF32, p3, totalSum));
    spv.branch(l3Cont);
    spv.label(l3Cont);
    spv.storeLocalU32(oVar, spv.op2(128, spv.idU32, o3, spv.idU32_1));
    spv.branch(l3Hdr);
    spv.label(l3Merge);
    spv.branch(innerExitLbl);

    spv.label(innerExitLbl);
    spv.branch(exitLbl);

    spv.label(exitLbl);
    return spv.finalize();
}

// Shader 3: DLogits = Probs - OneHot(Labels)
// Bindings: 0=Probs (float), 1=Labels (uint), 2=DLogits (float)
// Push: u0=batchSize, u1=outDim
inline std::vector<uint32_t> buildDLogitsShaderSpirv() {
    SpirvComputeBuilder spv;
    spv.initBase(64);
    uint32_t bufProbs = spv.addFloatBuffer(0);
    uint32_t bufLabels = spv.addUintBuffer(1);
    uint32_t bufDLogits = spv.addFloatBuffer(2);

    uint32_t gid = spv.loadGlobalIdX();
    uint32_t batchSize = spv.loadPushU32(0);
    uint32_t outDim = spv.loadPushU32(1);

    uint32_t total = spv.op2(132, spv.idU32, batchSize, outDim);
    uint32_t inBounds = spv.op2(176, spv.idBool, gid, total);
    uint32_t thenLbl = spv.allocId();
    uint32_t exitLbl = spv.allocId();
    spv.selectionMerge(exitLbl);
    spv.branchCond(inBounds, thenLbl, exitLbl);

    spv.label(thenLbl);
    uint32_t b = spv.op2(134, spv.idU32, gid, outDim);
    uint32_t o = spv.op2(137, spv.idU32, gid, outDim);
    uint32_t y = spv.loadBufU32(bufLabels, b);
    uint32_t isMatch = spv.op2(170 /* OpIEqual */, spv.idBool, o, y);
    uint32_t target = spv.selectF32(isMatch, spv.idF32_1, spv.idF32_0);
    uint32_t p = spv.loadBufF32(bufProbs, gid);
    uint32_t diff = spv.op2(131 /* OpFSub */, spv.idF32, p, target);
    spv.storeBufF32(bufDLogits, gid, diff);
    spv.branch(exitLbl);

    spv.label(exitLbl);
    return spv.finalize();
}

// Shader 4: DHidden = (Hidden > 0) ? (DLogits @ W2) : 0
// Bindings: 0=DLogits, 1=W2, 2=Hidden, 3=DHidden
// Push: u0=batchSize, u1=hidDim, u2=outDim
inline std::vector<uint32_t> buildDHiddenShaderSpirv() {
    SpirvComputeBuilder spv;
    spv.initBase(64);
    uint32_t bufDLogits = spv.addFloatBuffer(0);
    uint32_t bufW2 = spv.addFloatBuffer(1);
    uint32_t bufHidden = spv.addFloatBuffer(2);
    uint32_t bufDHidden = spv.addFloatBuffer(3);

    uint32_t oVar = spv.localVarU32();
    uint32_t sumVar = spv.localVarF32();

    uint32_t gid = spv.loadGlobalIdX();
    uint32_t batchSize = spv.loadPushU32(0);
    uint32_t hidDim = spv.loadPushU32(1);
    uint32_t outDim = spv.loadPushU32(2);

    uint32_t total = spv.op2(132, spv.idU32, batchSize, hidDim);
    uint32_t inBounds = spv.op2(176, spv.idBool, gid, total);
    uint32_t thenLbl = spv.allocId();
    uint32_t exitLbl = spv.allocId();
    spv.selectionMerge(exitLbl);
    spv.branchCond(inBounds, thenLbl, exitLbl);

    spv.label(thenLbl);
    uint32_t hVal = spv.loadBufF32(bufHidden, gid);
    uint32_t active = spv.op2(186 /* OpFOrdGreaterThan */, spv.idBool, hVal, spv.idF32_0);
    uint32_t activeLbl = spv.allocId();
    uint32_t zeroLbl = spv.allocId();
    uint32_t innerExitLbl = spv.allocId();
    spv.selectionMerge(innerExitLbl);
    spv.branchCond(active, activeLbl, zeroLbl);

    spv.label(activeLbl);
    uint32_t b = spv.op2(134, spv.idU32, gid, hidDim);
    uint32_t h = spv.op2(137, spv.idU32, gid, hidDim);
    uint32_t dBase = spv.op2(132, spv.idU32, b, outDim);
    spv.storeLocalF32(sumVar, spv.idF32_0);
    spv.storeLocalU32(oVar, spv.idU32_0);

    uint32_t lHdr = spv.allocId(), lBody = spv.allocId(), lCont = spv.allocId(), lMerge = spv.allocId();
    spv.branch(lHdr);
    spv.label(lHdr);
    uint32_t o = spv.loadLocalU32(oVar);
    uint32_t cond = spv.op2(176, spv.idBool, o, outDim);
    spv.loopMerge(lMerge, lCont);
    spv.branchCond(cond, lBody, lMerge);
    spv.label(lBody);
    uint32_t dl = spv.loadBufF32(bufDLogits, spv.op2(128, spv.idU32, dBase, o));
    uint32_t w2Idx = spv.op2(128, spv.idU32, spv.op2(132, spv.idU32, o, hidDim), h);
    uint32_t w2v = spv.loadBufF32(bufW2, w2Idx);
    spv.storeLocalF32(sumVar, spv.op2(129, spv.idF32, spv.loadLocalF32(sumVar), spv.op2(133, spv.idF32, dl, w2v)));
    spv.branch(lCont);
    spv.label(lCont);
    spv.storeLocalU32(oVar, spv.op2(128, spv.idU32, o, spv.idU32_1));
    spv.branch(lHdr);
    spv.label(lMerge);
    spv.storeBufF32(bufDHidden, gid, spv.loadLocalF32(sumVar));
    spv.branch(innerExitLbl);

    spv.label(zeroLbl);
    spv.storeBufF32(bufDHidden, gid, spv.idF32_0);
    spv.branch(innerExitLbl);

    spv.label(innerExitLbl);
    spv.branch(exitLbl);

    spv.label(exitLbl);
    return spv.finalize();
}

// Shader 5: Momentum SGD Weight Update (W, VW)
// Bindings: 0=DOut[B,O], 1=ActIn[B,I], 2=W[O,I], 3=VW[O,I]
// Push: u0=batchSize, u1=inDim, u2=outDim, f0=invBatch, f1=lr, f2=momentum, f3=weightDecay
inline std::vector<uint32_t> buildSgdWeightsShaderSpirv() {
    SpirvComputeBuilder spv;
    spv.initBase(64);
    uint32_t bufDOut = spv.addFloatBuffer(0);
    uint32_t bufActIn = spv.addFloatBuffer(1);
    uint32_t bufW = spv.addFloatBuffer(2);
    uint32_t bufVW = spv.addFloatBuffer(3);

    uint32_t idNeg10 = spv.constF32(-10.0f);
    uint32_t idPos10 = spv.constF32(10.0f);

    uint32_t bVar = spv.localVarU32();
    uint32_t sumVar = spv.localVarF32();

    uint32_t gid = spv.loadGlobalIdX();
    uint32_t batchSize = spv.loadPushU32(0);
    uint32_t inDim = spv.loadPushU32(1);
    uint32_t outDim = spv.loadPushU32(2);
    uint32_t invBatch = spv.loadPushF32(4);
    uint32_t lr = spv.loadPushF32(5);
    uint32_t momentum = spv.loadPushF32(6);
    uint32_t weightDecay = spv.loadPushF32(7);

    uint32_t total = spv.op2(132, spv.idU32, outDim, inDim);
    uint32_t inBounds = spv.op2(176, spv.idBool, gid, total);
    uint32_t thenLbl = spv.allocId();
    uint32_t exitLbl = spv.allocId();
    spv.selectionMerge(exitLbl);
    spv.branchCond(inBounds, thenLbl, exitLbl);

    spv.label(thenLbl);
    uint32_t o = spv.op2(134, spv.idU32, gid, inDim);
    uint32_t i = spv.op2(137, spv.idU32, gid, inDim);
    spv.storeLocalF32(sumVar, spv.idF32_0);
    spv.storeLocalU32(bVar, spv.idU32_0);

    uint32_t lHdr = spv.allocId(), lBody = spv.allocId(), lCont = spv.allocId(), lMerge = spv.allocId();
    spv.branch(lHdr);
    spv.label(lHdr);
    uint32_t b = spv.loadLocalU32(bVar);
    uint32_t cond = spv.op2(176, spv.idBool, b, batchSize);
    spv.loopMerge(lMerge, lCont);
    spv.branchCond(cond, lBody, lMerge);
    spv.label(lBody);
    uint32_t dOutIdx = spv.op2(128, spv.idU32, spv.op2(132, spv.idU32, b, outDim), o);
    uint32_t actIdx = spv.op2(128, spv.idU32, spv.op2(132, spv.idU32, b, inDim), i);
    uint32_t dOutV = spv.loadBufF32(bufDOut, dOutIdx);
    uint32_t actV = spv.loadBufF32(bufActIn, actIdx);
    spv.storeLocalF32(sumVar, spv.op2(129, spv.idF32, spv.loadLocalF32(sumVar), spv.op2(133, spv.idF32, dOutV, actV)));
    spv.branch(lCont);
    spv.label(lCont);
    spv.storeLocalU32(bVar, spv.op2(128, spv.idU32, b, spv.idU32_1));
    spv.branch(lHdr);
    spv.label(lMerge);

    uint32_t wOld = spv.loadBufF32(bufW, gid);
    uint32_t avgGrad = spv.op2(133, spv.idF32, spv.loadLocalF32(sumVar), invBatch);
    uint32_t decayTerm = spv.op2(133, spv.idF32, weightDecay, wOld);
    uint32_t rawGrad = spv.op2(129, spv.idF32, avgGrad, decayTerm);
    uint32_t clampedGrad = spv.glslFClamp(rawGrad, idNeg10, idPos10);
    uint32_t vOld = spv.loadBufF32(bufVW, gid);
    uint32_t vNew = spv.op2(129, spv.idF32, spv.op2(133, spv.idF32, momentum, vOld), spv.op2(133, spv.idF32, lr, clampedGrad));
    spv.storeBufF32(bufVW, gid, vNew);
    spv.storeBufF32(bufW, gid, spv.op2(131, spv.idF32, wOld, vNew));
    spv.branch(exitLbl);

    spv.label(exitLbl);
    return spv.finalize();
}

// Shader 6: Momentum SGD Bias Update (B, VB)
// Bindings: 0=DOut[B,O], 1=Bias[O], 2=VBias[O]
// Push: u0=batchSize, u1=outDim, f0=invBatch, f1=lr, f2=momentum
inline std::vector<uint32_t> buildSgdBiasShaderSpirv() {
    SpirvComputeBuilder spv;
    spv.initBase(64);
    uint32_t bufDOut = spv.addFloatBuffer(0);
    uint32_t bufBias = spv.addFloatBuffer(1);
    uint32_t bufVBias = spv.addFloatBuffer(2);

    uint32_t idNeg10 = spv.constF32(-10.0f);
    uint32_t idPos10 = spv.constF32(10.0f);

    uint32_t bVar = spv.localVarU32();
    uint32_t sumVar = spv.localVarF32();

    uint32_t o = spv.loadGlobalIdX();
    uint32_t batchSize = spv.loadPushU32(0);
    uint32_t outDim = spv.loadPushU32(1);
    uint32_t invBatch = spv.loadPushF32(4);
    uint32_t lr = spv.loadPushF32(5);
    uint32_t momentum = spv.loadPushF32(6);

    uint32_t inBounds = spv.op2(176, spv.idBool, o, outDim);
    uint32_t thenLbl = spv.allocId();
    uint32_t exitLbl = spv.allocId();
    spv.selectionMerge(exitLbl);
    spv.branchCond(inBounds, thenLbl, exitLbl);

    spv.label(thenLbl);
    spv.storeLocalF32(sumVar, spv.idF32_0);
    spv.storeLocalU32(bVar, spv.idU32_0);

    uint32_t lHdr = spv.allocId(), lBody = spv.allocId(), lCont = spv.allocId(), lMerge = spv.allocId();
    spv.branch(lHdr);
    spv.label(lHdr);
    uint32_t b = spv.loadLocalU32(bVar);
    uint32_t cond = spv.op2(176, spv.idBool, b, batchSize);
    spv.loopMerge(lMerge, lCont);
    spv.branchCond(cond, lBody, lMerge);
    spv.label(lBody);
    uint32_t dOutIdx = spv.op2(128, spv.idU32, spv.op2(132, spv.idU32, b, outDim), o);
    uint32_t dOutV = spv.loadBufF32(bufDOut, dOutIdx);
    spv.storeLocalF32(sumVar, spv.op2(129, spv.idF32, spv.loadLocalF32(sumVar), dOutV));
    spv.branch(lCont);
    spv.label(lCont);
    spv.storeLocalU32(bVar, spv.op2(128, spv.idU32, b, spv.idU32_1));
    spv.branch(lHdr);
    spv.label(lMerge);

    uint32_t avgGrad = spv.op2(133, spv.idF32, spv.loadLocalF32(sumVar), invBatch);
    uint32_t clampedGrad = spv.glslFClamp(avgGrad, idNeg10, idPos10);
    uint32_t vOld = spv.loadBufF32(bufVBias, o);
    uint32_t vNew = spv.op2(129, spv.idF32, spv.op2(133, spv.idF32, momentum, vOld), spv.op2(133, spv.idF32, lr, clampedGrad));
    uint32_t bOld = spv.loadBufF32(bufBias, o);
    spv.storeBufF32(bufVBias, o, vNew);
    spv.storeBufF32(bufBias, o, spv.op2(131, spv.idF32, bOld, vNew));
    spv.branch(exitLbl);

    spv.label(exitLbl);
    return spv.finalize();
}

struct PushParams {
    uint32_t u0{0};
    uint32_t u1{0};
    uint32_t u2{0};
    uint32_t u3{0};
    float f0{0.0f};
    float f1{0.0f};
    float f2{0.0f};
    float f3{0.0f};
};

struct VulkanDeviceInfo {
    bool supported{false};
    bool computePipelineReady{false};
    std::string deviceName{"Host CPU (No Vulkan ICD)"};
    uint32_t apiVersion{0};
    uint32_t driverVersion{0};
    bool hasComputeQueue{false};
    uint32_t queueFamilyIndex{0};
    std::string deviceTypeStr{"CPU Fallback"};
    bool supportsTimestampQueries{false};
    float timestampPeriodNs{0.0f};
};

class VulkanComputeEngine {
public:
    struct GpuBuffer {
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkDeviceSize sizeBytes{0};
        void* mapped{nullptr};
        bool coherent{true};
    };

    VulkanDeviceInfo deviceInfo;

    bool ensureInitialized() {
        std::lock_guard<std::mutex> lock(vkMutex);
        if (initAttempted) return computeReady;
        initAttempted = true;
        computeReady = initializeInternal();
        deviceInfo.computePipelineReady = computeReady;
        deviceInfo.supported = computeReady;
        if (!computeReady) {
            cleanupUnlocked();
        }
        return computeReady;
    }

    VulkanDeviceInfo getTelemetry() {
        ensureInitialized();
        std::lock_guard<std::mutex> lock(vkMutex);
        return deviceInfo;
    }

    bool isReady() {
        return ensureInitialized();
    }

    void markWeightsDirty() {
        std::lock_guard<std::mutex> lock(vkMutex);
        weightsUploaded = false;
    }

    bool runForwardGpu(
        int inDim, int hidDim, int outDim,
        const std::vector<float>& W1, const std::vector<float>& b1,
        const std::vector<float>& W2, const std::vector<float>& b2,
        const std::vector<float>& input,
        std::vector<float>& outProbs,
        float& l1Ms, float& l2Ms, float& smMs
    ) {
        std::lock_guard<std::mutex> lock(vkMutex);
        if (!computeReady) return false;

        if (!ensureModelBuffersUnlocked(inDim, hidDim, outDim)) return false;
        if (!ensureActivationBuffersUnlocked(1, inDim, hidDim, outDim)) return false;

        if (!weightsUploaded || cachedInDim != inDim || cachedHidDim != hidDim || cachedOutDim != outDim) {
            uploadToBuffer(bufW1, W1.data(), W1.size() * sizeof(float));
            uploadToBuffer(bufB1, b1.data(), b1.size() * sizeof(float));
            uploadToBuffer(bufW2, W2.data(), W2.size() * sizeof(float));
            uploadToBuffer(bufB2, b2.data(), b2.size() * sizeof(float));
            cachedInDim = inDim;
            cachedHidDim = hidDim;
            cachedOutDim = outDim;
            weightsUploaded = true;
        }

        uploadToBuffer(bufX, input.data(), static_cast<size_t>(inDim) * sizeof(float));

        updateDescriptorSet(dsStep1, {&bufX, &bufW1, &bufB1, &bufHidden});
        updateDescriptorSet(dsStep2, {&bufHidden, &bufW2, &bufB2, &bufLogits});
        updateDescriptorSet(dsStep3, {&bufLogits, &bufProbs});

        pfnResetFences(device, 1, &fence);
        pfnResetCommandBuffer(cmdBuffer, 0);

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (pfnBeginCommandBuffer(cmdBuffer, &beginInfo) != VK_SUCCESS) return false;

        bool useTimestamps = (queryPool != VK_NULL_HANDLE && deviceInfo.supportsTimestampQueries && deviceInfo.timestampPeriodNs > 0.0f);
        if (useTimestamps) {
            pfnCmdResetQueryPool(cmdBuffer, queryPool, 0, 4);
            pfnCmdWriteTimestamp(cmdBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
        }

        // Layer 1: Linear + ReLU
        PushParams p1{1u, static_cast<uint32_t>(inDim), static_cast<uint32_t>(hidDim), 1u, 0, 0, 0, 0};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLinear);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep1, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p1);
        pfnCmdDispatch(cmdBuffer, (static_cast<uint32_t>(hidDim) + 63u) / 64u, 1, 1);

        insertComputeBarrier(cmdBuffer);
        if (useTimestamps) {
            pfnCmdWriteTimestamp(cmdBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool, 1);
        }

        // Layer 2: Linear + clamp[-40, 40]
        PushParams p2{1u, static_cast<uint32_t>(hidDim), static_cast<uint32_t>(outDim), 2u, 0, 0, 0, 0};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLinear);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep2, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p2);
        pfnCmdDispatch(cmdBuffer, (static_cast<uint32_t>(outDim) + 63u) / 64u, 1, 1);

        insertComputeBarrier(cmdBuffer);
        if (useTimestamps) {
            pfnCmdWriteTimestamp(cmdBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool, 2);
        }

        // Layer 3: Softmax
        PushParams p3{1u, static_cast<uint32_t>(outDim), 0u, 0u, 0, 0, 0, 0};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSoftmax);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep3, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p3);
        pfnCmdDispatch(cmdBuffer, 1, 1, 1);

        if (useTimestamps) {
            pfnCmdWriteTimestamp(cmdBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool, 3);
        }
        insertHostReadBarrier(cmdBuffer);

        if (pfnEndCommandBuffer(cmdBuffer) != VK_SUCCESS) return false;

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cmdBuffer;

        auto wallT0 = std::chrono::high_resolution_clock::now();
        if (pfnQueueSubmit(computeQueue, 1, &submitInfo, fence) != VK_SUCCESS) return false;
        if (pfnWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) return false;
        auto wallT1 = std::chrono::high_resolution_clock::now();
        float totalWallMs = std::chrono::duration<float, std::milli>(wallT1 - wallT0).count();

        outProbs.resize(outDim);
        downloadFromBuffer(bufProbs, outProbs.data(), static_cast<size_t>(outDim) * sizeof(float));

        bool gotTs = false;
        if (useTimestamps && pfnGetQueryPoolResults != nullptr) {
            uint64_t ts[4] = {0, 0, 0, 0};
            VkResult qr = pfnGetQueryPoolResults(
                device, queryPool, 0, 4, sizeof(ts), ts, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
            );
            if (qr == VK_SUCCESS && ts[3] >= ts[0] && ts[1] >= ts[0] && ts[2] >= ts[1]) {
                double nsToMs = static_cast<double>(deviceInfo.timestampPeriodNs) / 1e6;
                l1Ms = static_cast<float>((ts[1] - ts[0]) * nsToMs);
                l2Ms = static_cast<float>((ts[2] - ts[1]) * nsToMs);
                smMs = static_cast<float>((ts[3] - ts[2]) * nsToMs);
                gotTs = true;
            }
        }
        if (!gotTs) {
            l1Ms = totalWallMs * 0.48f;
            l2Ms = totalWallMs * 0.36f;
            smMs = totalWallMs * 0.16f;
        }
        return true;
    }

    bool prepareTrainingBuffers(
        int inDim, int hidDim, int outDim, int maxBatchSize,
        const std::vector<float>& W1, const std::vector<float>& b1,
        const std::vector<float>& W2, const std::vector<float>& b2
    ) {
        std::lock_guard<std::mutex> lock(vkMutex);
        if (!computeReady) return false;
        if (!ensureModelBuffersUnlocked(inDim, hidDim, outDim)) return false;
        if (!ensureActivationBuffersUnlocked(maxBatchSize, inDim, hidDim, outDim)) return false;

        uploadToBuffer(bufW1, W1.data(), W1.size() * sizeof(float));
        uploadToBuffer(bufB1, b1.data(), b1.size() * sizeof(float));
        uploadToBuffer(bufW2, W2.data(), W2.size() * sizeof(float));
        uploadToBuffer(bufB2, b2.data(), b2.size() * sizeof(float));

        std::vector<float> zerosW1(W1.size(), 0.0f);
        std::vector<float> zerosB1(b1.size(), 0.0f);
        std::vector<float> zerosW2(W2.size(), 0.0f);
        std::vector<float> zerosB2(b2.size(), 0.0f);
        uploadToBuffer(bufVW1, zerosW1.data(), zerosW1.size() * sizeof(float));
        uploadToBuffer(bufVB1, zerosB1.data(), zerosB1.size() * sizeof(float));
        uploadToBuffer(bufVW2, zerosW2.data(), zerosW2.size() * sizeof(float));
        uploadToBuffer(bufVB2, zerosB2.data(), zerosB2.size() * sizeof(float));

        cachedInDim = inDim;
        cachedHidDim = hidDim;
        cachedOutDim = outDim;
        weightsUploaded = true;
        return true;
    }

    bool runTrainBatchGpu(
        int batchSize, int inDim, int hidDim, int outDim,
        float lr, float momentum, float weightDecay,
        const std::vector<float>& batchX,
        const std::vector<uint32_t>& batchLabels,
        std::vector<float>& outBatchProbs
    ) {
        std::lock_guard<std::mutex> lock(vkMutex);
        if (!computeReady) return false;
        if (!ensureActivationBuffersUnlocked(batchSize, inDim, hidDim, outDim)) return false;

        uploadToBuffer(bufX, batchX.data(), batchX.size() * sizeof(float));
        uploadToBuffer(bufLabels, batchLabels.data(), batchLabels.size() * sizeof(uint32_t));

        updateDescriptorSet(dsStep1, {&bufX, &bufW1, &bufB1, &bufHidden});
        updateDescriptorSet(dsStep2, {&bufHidden, &bufW2, &bufB2, &bufLogits});
        updateDescriptorSet(dsStep3, {&bufLogits, &bufProbs});
        updateDescriptorSet(dsStep4, {&bufProbs, &bufLabels, &bufDLogits});
        updateDescriptorSet(dsStep5, {&bufDLogits, &bufW2, &bufHidden, &bufDHidden});
        updateDescriptorSet(dsStep6, {&bufDLogits, &bufHidden, &bufW2, &bufVW2});
        updateDescriptorSet(dsStep7, {&bufDLogits, &bufB2, &bufVB2});
        updateDescriptorSet(dsStep8, {&bufDHidden, &bufX, &bufW1, &bufVW1});
        updateDescriptorSet(dsStep9, {&bufDHidden, &bufB1, &bufVB1});

        pfnResetFences(device, 1, &fence);
        pfnResetCommandBuffer(cmdBuffer, 0);

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (pfnBeginCommandBuffer(cmdBuffer, &beginInfo) != VK_SUCCESS) return false;

        uint32_t B = static_cast<uint32_t>(batchSize);
        uint32_t I = static_cast<uint32_t>(inDim);
        uint32_t H = static_cast<uint32_t>(hidDim);
        uint32_t O = static_cast<uint32_t>(outDim);
        float invB = 1.0f / static_cast<float>(batchSize);

        // 1. Forward Layer 1 (ReLU)
        PushParams p1{B, I, H, 1u, 0, 0, 0, 0};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLinear);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep1, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p1);
        pfnCmdDispatch(cmdBuffer, (B * H + 63u) / 64u, 1, 1);
        insertComputeBarrier(cmdBuffer);

        // 2. Forward Layer 2 (Clamp)
        PushParams p2{B, H, O, 2u, 0, 0, 0, 0};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLinear);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep2, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p2);
        pfnCmdDispatch(cmdBuffer, (B * O + 63u) / 64u, 1, 1);
        insertComputeBarrier(cmdBuffer);

        // 3. Softmax
        PushParams p3{B, O, 0u, 0u, 0, 0, 0, 0};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSoftmax);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep3, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p3);
        pfnCmdDispatch(cmdBuffer, (B + 63u) / 64u, 1, 1);
        insertComputeBarrier(cmdBuffer);

        // 4. DLogits
        PushParams p4{B, O, 0u, 0u, 0, 0, 0, 0};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDLogits);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep4, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p4);
        pfnCmdDispatch(cmdBuffer, (B * O + 63u) / 64u, 1, 1);
        insertComputeBarrier(cmdBuffer);

        // 5. DHidden (reads W2 BEFORE W2 is updated!)
        PushParams p5{B, H, O, 0u, 0, 0, 0, 0};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeDHidden);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep5, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p5);
        pfnCmdDispatch(cmdBuffer, (B * H + 63u) / 64u, 1, 1);
        insertComputeBarrier(cmdBuffer);

        // 6. Update W2, b2, W1, b1 in parallel on GPU
        PushParams p6{B, H, O, 0u, invB, lr, momentum, weightDecay};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSgdWeights);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep6, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p6);
        pfnCmdDispatch(cmdBuffer, (O * H + 63u) / 64u, 1, 1);

        PushParams p7{B, O, 0u, 0u, invB, lr, momentum, 0.0f};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSgdBias);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep7, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p7);
        pfnCmdDispatch(cmdBuffer, (O + 63u) / 64u, 1, 1);

        PushParams p8{B, I, H, 0u, invB, lr, momentum, weightDecay};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSgdWeights);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep8, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p8);
        pfnCmdDispatch(cmdBuffer, (H * I + 63u) / 64u, 1, 1);

        PushParams p9{B, H, 0u, 0u, invB, lr, momentum, 0.0f};
        pfnCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSgdBias);
        pfnCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dsStep9, 0, nullptr);
        pfnCmdPushConstants(cmdBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &p9);
        pfnCmdDispatch(cmdBuffer, (H + 63u) / 64u, 1, 1);

        insertHostReadBarrier(cmdBuffer);

        if (pfnEndCommandBuffer(cmdBuffer) != VK_SUCCESS) return false;

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cmdBuffer;

        if (pfnQueueSubmit(computeQueue, 1, &submitInfo, fence) != VK_SUCCESS) return false;
        if (pfnWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) return false;

        outBatchProbs.resize(static_cast<size_t>(batchSize) * outDim);
        downloadFromBuffer(bufProbs, outBatchProbs.data(), outBatchProbs.size() * sizeof(float));
        return true;
    }

    bool syncWeightsFromGpu(
        std::vector<float>& W1, std::vector<float>& b1,
        std::vector<float>& W2, std::vector<float>& b2
    ) {
        std::lock_guard<std::mutex> lock(vkMutex);
        if (!computeReady) return false;
        downloadFromBuffer(bufW1, W1.data(), W1.size() * sizeof(float));
        downloadFromBuffer(bufB1, b1.data(), b1.size() * sizeof(float));
        downloadFromBuffer(bufW2, W2.data(), W2.size() * sizeof(float));
        downloadFromBuffer(bufB2, b2.data(), b2.size() * sizeof(float));
        return true;
    }

private:
    std::mutex vkMutex;
    bool initAttempted{false};
    bool computeReady{false};
    bool weightsUploaded{false};
    int cachedInDim{0};
    int cachedHidDim{0};
    int cachedOutDim{0};
    int capActBatch{0};
    int capActIn{0};
    int capActHid{0};
    int capActOut{0};
    int capModelIn{0};
    int capModelHid{0};
    int capModelOut{0};

    void* libvulkan{nullptr};
    VkInstance instance{VK_NULL_HANDLE};
    VkPhysicalDevice physicalDevice{VK_NULL_HANDLE};
    VkDevice device{VK_NULL_HANDLE};
    VkQueue computeQueue{VK_NULL_HANDLE};
    VkPhysicalDeviceMemoryProperties memProps{};

    VkCommandPool cmdPool{VK_NULL_HANDLE};
    VkCommandBuffer cmdBuffer{VK_NULL_HANDLE};
    VkFence fence{VK_NULL_HANDLE};
    VkQueryPool queryPool{VK_NULL_HANDLE};

    VkDescriptorSetLayout dsLayout{VK_NULL_HANDLE};
    VkPipelineLayout pipelineLayout{VK_NULL_HANDLE};
    VkDescriptorPool dsPool{VK_NULL_HANDLE};

    VkDescriptorSet dsStep1{VK_NULL_HANDLE};
    VkDescriptorSet dsStep2{VK_NULL_HANDLE};
    VkDescriptorSet dsStep3{VK_NULL_HANDLE};
    VkDescriptorSet dsStep4{VK_NULL_HANDLE};
    VkDescriptorSet dsStep5{VK_NULL_HANDLE};
    VkDescriptorSet dsStep6{VK_NULL_HANDLE};
    VkDescriptorSet dsStep7{VK_NULL_HANDLE};
    VkDescriptorSet dsStep8{VK_NULL_HANDLE};
    VkDescriptorSet dsStep9{VK_NULL_HANDLE};

    VkPipeline pipeLinear{VK_NULL_HANDLE};
    VkPipeline pipeSoftmax{VK_NULL_HANDLE};
    VkPipeline pipeDLogits{VK_NULL_HANDLE};
    VkPipeline pipeDHidden{VK_NULL_HANDLE};
    VkPipeline pipeSgdWeights{VK_NULL_HANDLE};
    VkPipeline pipeSgdBias{VK_NULL_HANDLE};

    GpuBuffer bufW1, bufB1, bufW2, bufB2;
    GpuBuffer bufVW1, bufVB1, bufVW2, bufVB2;
    GpuBuffer bufX, bufHidden, bufLogits, bufProbs;
    GpuBuffer bufLabels, bufDLogits, bufDHidden;

    // Function pointers
    PFN_vkCreateInstance pfnCreateInstance{nullptr};
    PFN_vkDestroyInstance pfnDestroyInstance{nullptr};
    PFN_vkEnumeratePhysicalDevices pfnEnumPhysicalDevices{nullptr};
    PFN_vkGetPhysicalDeviceProperties pfnGetPhysicalDeviceProperties{nullptr};
    PFN_vkGetPhysicalDeviceMemoryProperties pfnGetPhysicalDeviceMemoryProperties{nullptr};
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pfnGetPhysicalDeviceQueueFamilyProperties{nullptr};
    PFN_vkCreateDevice pfnCreateDevice{nullptr};
    PFN_vkDestroyDevice pfnDestroyDevice{nullptr};
    PFN_vkGetDeviceProcAddr pfnGetDeviceProcAddr{nullptr};

    PFN_vkGetDeviceQueue pfnGetDeviceQueue{nullptr};
    PFN_vkQueueSubmit pfnQueueSubmit{nullptr};
    PFN_vkCreateCommandPool pfnCreateCommandPool{nullptr};
    PFN_vkDestroyCommandPool pfnDestroyCommandPool{nullptr};
    PFN_vkAllocateCommandBuffers pfnAllocateCommandBuffers{nullptr};
    PFN_vkResetCommandBuffer pfnResetCommandBuffer{nullptr};
    PFN_vkBeginCommandBuffer pfnBeginCommandBuffer{nullptr};
    PFN_vkEndCommandBuffer pfnEndCommandBuffer{nullptr};
    PFN_vkCreateFence pfnCreateFence{nullptr};
    PFN_vkDestroyFence pfnDestroyFence{nullptr};
    PFN_vkWaitForFences pfnWaitForFences{nullptr};
    PFN_vkResetFences pfnResetFences{nullptr};
    PFN_vkCreateBuffer pfnCreateBuffer{nullptr};
    PFN_vkDestroyBuffer pfnDestroyBuffer{nullptr};
    PFN_vkGetBufferMemoryRequirements pfnGetBufferMemoryRequirements{nullptr};
    PFN_vkAllocateMemory pfnAllocateMemory{nullptr};
    PFN_vkFreeMemory pfnFreeMemory{nullptr};
    PFN_vkBindBufferMemory pfnBindBufferMemory{nullptr};
    PFN_vkMapMemory pfnMapMemory{nullptr};
    PFN_vkUnmapMemory pfnUnmapMemory{nullptr};
    PFN_vkFlushMappedMemoryRanges pfnFlushMappedMemoryRanges{nullptr};
    PFN_vkInvalidateMappedMemoryRanges pfnInvalidateMappedMemoryRanges{nullptr};
    PFN_vkCreateShaderModule pfnCreateShaderModule{nullptr};
    PFN_vkDestroyShaderModule pfnDestroyShaderModule{nullptr};
    PFN_vkCreateDescriptorSetLayout pfnCreateDescriptorSetLayout{nullptr};
    PFN_vkDestroyDescriptorSetLayout pfnDestroyDescriptorSetLayout{nullptr};
    PFN_vkCreatePipelineLayout pfnCreatePipelineLayout{nullptr};
    PFN_vkDestroyPipelineLayout pfnDestroyPipelineLayout{nullptr};
    PFN_vkCreateComputePipelines pfnCreateComputePipelines{nullptr};
    PFN_vkDestroyPipeline pfnDestroyPipeline{nullptr};
    PFN_vkCreateDescriptorPool pfnCreateDescriptorPool{nullptr};
    PFN_vkDestroyDescriptorPool pfnDestroyDescriptorPool{nullptr};
    PFN_vkAllocateDescriptorSets pfnAllocateDescriptorSets{nullptr};
    PFN_vkUpdateDescriptorSets pfnUpdateDescriptorSets{nullptr};
    PFN_vkCmdBindPipeline pfnCmdBindPipeline{nullptr};
    PFN_vkCmdBindDescriptorSets pfnCmdBindDescriptorSets{nullptr};
    PFN_vkCmdPushConstants pfnCmdPushConstants{nullptr};
    PFN_vkCmdDispatch pfnCmdDispatch{nullptr};
    PFN_vkCmdPipelineBarrier pfnCmdPipelineBarrier{nullptr};
    PFN_vkCreateQueryPool pfnCreateQueryPool{nullptr};
    PFN_vkDestroyQueryPool pfnDestroyQueryPool{nullptr};
    PFN_vkCmdResetQueryPool pfnCmdResetQueryPool{nullptr};
    PFN_vkCmdWriteTimestamp pfnCmdWriteTimestamp{nullptr};
    PFN_vkGetQueryPoolResults pfnGetQueryPoolResults{nullptr};

    static bool hasAnyGpuOrRenderNode() {
        if (access("/dev/dri/renderD128", F_OK) == 0 || access("/dev/dri/renderD129", F_OK) == 0) return true;
        if (access("/dev/kgsl-3d0", F_OK) == 0 || access("/dev/mali0", F_OK) == 0 ||
            access("/dev/mali", F_OK) == 0 || access("/dev/pvrsrvkm", F_OK) == 0 ||
            access("/dev/pvr_sync", F_OK) == 0) return true;
        return false;
    }

    static bool isEmulatorEnvironment() {
        char qemuProp[PROP_VALUE_MAX] = {0};
        if (__system_property_get("ro.kernel.qemu", qemuProp) > 0 && std::strcmp(qemuProp, "1") == 0) return true;
        char hwProp[PROP_VALUE_MAX] = {0};
        if (__system_property_get("ro.hardware", hwProp) > 0) {
            if (std::strcmp(hwProp, "ranchu") == 0 || std::strcmp(hwProp, "goldfish") == 0) return true;
        }
        return false;
    }

    static int scoreDeviceType(VkPhysicalDeviceType t) {
        switch (t) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
            case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
            default: return 1;
        }
    }

    static std::string describeDeviceType(VkPhysicalDeviceType t) {
        switch (t) {
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "Integrated Mobile GPU";
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "Discrete Mobile GPU";
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "Virtual GPU / SwiftShader";
            case VK_PHYSICAL_DEVICE_TYPE_CPU: return "Software CPU Vulkan";
            default: return "Mobile GPU";
        }
    }

    bool initializeInternal() {
        if (isEmulatorEnvironment() && !hasAnyGpuOrRenderNode()) {
            VK_LOGI("Emulator detected without DRM render node; using XNNPACK CPU backend");
            deviceInfo.deviceName = "Emulator CPU (No DRM RenderNode)";
            deviceInfo.deviceTypeStr = "XNNPACK CPU Fallback";
            return false;
        }

        libvulkan = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!libvulkan) {
            VK_LOGW("libvulkan.so unavailable; using XNNPACK CPU");
            return false;
        }

        pfnCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(dlsym(libvulkan, "vkCreateInstance"));
        pfnDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(dlsym(libvulkan, "vkDestroyInstance"));
        pfnEnumPhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(dlsym(libvulkan, "vkEnumeratePhysicalDevices"));
        pfnGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(dlsym(libvulkan, "vkGetPhysicalDeviceProperties"));
        pfnGetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(dlsym(libvulkan, "vkGetPhysicalDeviceMemoryProperties"));
        pfnGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(dlsym(libvulkan, "vkGetPhysicalDeviceQueueFamilyProperties"));
        pfnCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(dlsym(libvulkan, "vkCreateDevice"));
        pfnDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(dlsym(libvulkan, "vkDestroyDevice"));
        pfnGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(dlsym(libvulkan, "vkGetDeviceProcAddr"));

        if (!pfnCreateInstance || !pfnDestroyInstance || !pfnEnumPhysicalDevices ||
            !pfnGetPhysicalDeviceProperties || !pfnGetPhysicalDeviceMemoryProperties ||
            !pfnGetPhysicalDeviceQueueFamilyProperties || !pfnCreateDevice || !pfnDestroyDevice || !pfnGetDeviceProcAddr) {
            VK_LOGW("Missing Vulkan instance entrypoints");
            return false;
        }

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "ExecuLab";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "ExecuTorch-Vulkan";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_1;

        VkInstanceCreateInfo instInfo{};
        instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        instInfo.pApplicationInfo = &appInfo;

        if (pfnCreateInstance(&instInfo, nullptr, &instance) != VK_SUCCESS || instance == VK_NULL_HANDLE) {
            VK_LOGW("vkCreateInstance failed");
            return false;
        }

        uint32_t devCount = 0;
        pfnEnumPhysicalDevices(instance, &devCount, nullptr);
        if (devCount == 0) {
            VK_LOGW("No Vulkan physical devices found");
            return false;
        }
        std::vector<VkPhysicalDevice> devices(devCount);
        pfnEnumPhysicalDevices(instance, &devCount, devices.data());

        int bestScore = -1;
        uint32_t bestQueueFamily = 0;
        VkPhysicalDeviceProperties bestProps{};
        for (VkPhysicalDevice cand : devices) {
            VkPhysicalDeviceProperties props{};
            pfnGetPhysicalDeviceProperties(cand, &props);

            uint32_t qCount = 0;
            pfnGetPhysicalDeviceQueueFamilyProperties(cand, &qCount, nullptr);
            if (qCount == 0) continue;
            std::vector<VkQueueFamilyProperties> qProps(qCount);
            pfnGetPhysicalDeviceQueueFamilyProperties(cand, &qCount, qProps.data());

            bool foundCompute = false;
            uint32_t qIdx = 0;
            for (uint32_t q = 0; q < qCount; ++q) {
                if (qProps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    foundCompute = true;
                    qIdx = q;
                    break;
                }
            }
            if (!foundCompute) continue;
            int sc = scoreDeviceType(props.deviceType);
            if (sc > bestScore) {
                bestScore = sc;
                physicalDevice = cand;
                bestQueueFamily = qIdx;
                bestProps = props;
            }
        }

        if (physicalDevice == VK_NULL_HANDLE) {
            VK_LOGW("No Vulkan compute-capable physical device found");
            return false;
        }

        deviceInfo.deviceName = bestProps.deviceName;
        deviceInfo.apiVersion = bestProps.apiVersion;
        deviceInfo.driverVersion = bestProps.driverVersion;
        deviceInfo.hasComputeQueue = true;
        deviceInfo.queueFamilyIndex = bestQueueFamily;
        deviceInfo.deviceTypeStr = describeDeviceType(bestProps.deviceType);
        deviceInfo.supportsTimestampQueries = (bestProps.limits.timestampComputeAndGraphics == VK_TRUE && bestProps.limits.timestampPeriod > 0.0f);
        deviceInfo.timestampPeriodNs = bestProps.limits.timestampPeriod;

        pfnGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);

        float queuePriority = 1.0f;
        VkDeviceQueueCreateInfo qCreateInfo{};
        qCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qCreateInfo.queueFamilyIndex = bestQueueFamily;
        qCreateInfo.queueCount = 1;
        qCreateInfo.pQueuePriorities = &queuePriority;

        VkDeviceCreateInfo devCreateInfo{};
        devCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        devCreateInfo.queueCreateInfoCount = 1;
        devCreateInfo.pQueueCreateInfos = &qCreateInfo;

        if (pfnCreateDevice(physicalDevice, &devCreateInfo, nullptr, &device) != VK_SUCCESS || device == VK_NULL_HANDLE) {
            VK_LOGW("vkCreateDevice failed");
            return false;
        }

        auto loadDevProc = [&](const char* name) -> void* {
            void* p = reinterpret_cast<void*>(pfnGetDeviceProcAddr(device, name));
            return p ? p : dlsym(libvulkan, name);
        };

        pfnGetDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(loadDevProc("vkGetDeviceQueue"));
        pfnQueueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(loadDevProc("vkQueueSubmit"));
        pfnCreateCommandPool = reinterpret_cast<PFN_vkCreateCommandPool>(loadDevProc("vkCreateCommandPool"));
        pfnDestroyCommandPool = reinterpret_cast<PFN_vkDestroyCommandPool>(loadDevProc("vkDestroyCommandPool"));
        pfnAllocateCommandBuffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(loadDevProc("vkAllocateCommandBuffers"));
        pfnResetCommandBuffer = reinterpret_cast<PFN_vkResetCommandBuffer>(loadDevProc("vkResetCommandBuffer"));
        pfnBeginCommandBuffer = reinterpret_cast<PFN_vkBeginCommandBuffer>(loadDevProc("vkBeginCommandBuffer"));
        pfnEndCommandBuffer = reinterpret_cast<PFN_vkEndCommandBuffer>(loadDevProc("vkEndCommandBuffer"));
        pfnCreateFence = reinterpret_cast<PFN_vkCreateFence>(loadDevProc("vkCreateFence"));
        pfnDestroyFence = reinterpret_cast<PFN_vkDestroyFence>(loadDevProc("vkDestroyFence"));
        pfnWaitForFences = reinterpret_cast<PFN_vkWaitForFences>(loadDevProc("vkWaitForFences"));
        pfnResetFences = reinterpret_cast<PFN_vkResetFences>(loadDevProc("vkResetFences"));
        pfnCreateBuffer = reinterpret_cast<PFN_vkCreateBuffer>(loadDevProc("vkCreateBuffer"));
        pfnDestroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(loadDevProc("vkDestroyBuffer"));
        pfnGetBufferMemoryRequirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(loadDevProc("vkGetBufferMemoryRequirements"));
        pfnAllocateMemory = reinterpret_cast<PFN_vkAllocateMemory>(loadDevProc("vkAllocateMemory"));
        pfnFreeMemory = reinterpret_cast<PFN_vkFreeMemory>(loadDevProc("vkFreeMemory"));
        pfnBindBufferMemory = reinterpret_cast<PFN_vkBindBufferMemory>(loadDevProc("vkBindBufferMemory"));
        pfnMapMemory = reinterpret_cast<PFN_vkMapMemory>(loadDevProc("vkMapMemory"));
        pfnUnmapMemory = reinterpret_cast<PFN_vkUnmapMemory>(loadDevProc("vkUnmapMemory"));
        pfnFlushMappedMemoryRanges = reinterpret_cast<PFN_vkFlushMappedMemoryRanges>(loadDevProc("vkFlushMappedMemoryRanges"));
        pfnInvalidateMappedMemoryRanges = reinterpret_cast<PFN_vkInvalidateMappedMemoryRanges>(loadDevProc("vkInvalidateMappedMemoryRanges"));
        pfnCreateShaderModule = reinterpret_cast<PFN_vkCreateShaderModule>(loadDevProc("vkCreateShaderModule"));
        pfnDestroyShaderModule = reinterpret_cast<PFN_vkDestroyShaderModule>(loadDevProc("vkDestroyShaderModule"));
        pfnCreateDescriptorSetLayout = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(loadDevProc("vkCreateDescriptorSetLayout"));
        pfnDestroyDescriptorSetLayout = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(loadDevProc("vkDestroyDescriptorSetLayout"));
        pfnCreatePipelineLayout = reinterpret_cast<PFN_vkCreatePipelineLayout>(loadDevProc("vkCreatePipelineLayout"));
        pfnDestroyPipelineLayout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(loadDevProc("vkDestroyPipelineLayout"));
        pfnCreateComputePipelines = reinterpret_cast<PFN_vkCreateComputePipelines>(loadDevProc("vkCreateComputePipelines"));
        pfnDestroyPipeline = reinterpret_cast<PFN_vkDestroyPipeline>(loadDevProc("vkDestroyPipeline"));
        pfnCreateDescriptorPool = reinterpret_cast<PFN_vkCreateDescriptorPool>(loadDevProc("vkCreateDescriptorPool"));
        pfnDestroyDescriptorPool = reinterpret_cast<PFN_vkDestroyDescriptorPool>(loadDevProc("vkDestroyDescriptorPool"));
        pfnAllocateDescriptorSets = reinterpret_cast<PFN_vkAllocateDescriptorSets>(loadDevProc("vkAllocateDescriptorSets"));
        pfnUpdateDescriptorSets = reinterpret_cast<PFN_vkUpdateDescriptorSets>(loadDevProc("vkUpdateDescriptorSets"));
        pfnCmdBindPipeline = reinterpret_cast<PFN_vkCmdBindPipeline>(loadDevProc("vkCmdBindPipeline"));
        pfnCmdBindDescriptorSets = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(loadDevProc("vkCmdBindDescriptorSets"));
        pfnCmdPushConstants = reinterpret_cast<PFN_vkCmdPushConstants>(loadDevProc("vkCmdPushConstants"));
        pfnCmdDispatch = reinterpret_cast<PFN_vkCmdDispatch>(loadDevProc("vkCmdDispatch"));
        pfnCmdPipelineBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(loadDevProc("vkCmdPipelineBarrier"));
        pfnCreateQueryPool = reinterpret_cast<PFN_vkCreateQueryPool>(loadDevProc("vkCreateQueryPool"));
        pfnDestroyQueryPool = reinterpret_cast<PFN_vkDestroyQueryPool>(loadDevProc("vkDestroyQueryPool"));
        pfnCmdResetQueryPool = reinterpret_cast<PFN_vkCmdResetQueryPool>(loadDevProc("vkCmdResetQueryPool"));
        pfnCmdWriteTimestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(loadDevProc("vkCmdWriteTimestamp"));
        pfnGetQueryPoolResults = reinterpret_cast<PFN_vkGetQueryPoolResults>(loadDevProc("vkGetQueryPoolResults"));

        if (!pfnGetDeviceQueue || !pfnQueueSubmit || !pfnCreateCommandPool || !pfnAllocateCommandBuffers ||
            !pfnCreateFence || !pfnWaitForFences || !pfnCreateBuffer || !pfnAllocateMemory ||
            !pfnCreateShaderModule || !pfnCreateDescriptorSetLayout || !pfnCreatePipelineLayout ||
            !pfnCreateComputePipelines || !pfnCreateDescriptorPool || !pfnAllocateDescriptorSets ||
            !pfnUpdateDescriptorSets || !pfnCmdBindPipeline || !pfnCmdBindDescriptorSets ||
            !pfnCmdPushConstants || !pfnCmdDispatch || !pfnCmdPipelineBarrier) {
            VK_LOGW("Missing Vulkan device compute entrypoints");
            return false;
        }

        pfnGetDeviceQueue(device, bestQueueFamily, 0, &computeQueue);

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = bestQueueFamily;
        if (pfnCreateCommandPool(device, &poolInfo, nullptr, &cmdPool) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cmdAlloc{};
        cmdAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmdAlloc.commandPool = cmdPool;
        cmdAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmdAlloc.commandBufferCount = 1;
        if (pfnAllocateCommandBuffers(device, &cmdAlloc, &cmdBuffer) != VK_SUCCESS) return false;

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (pfnCreateFence(device, &fenceInfo, nullptr, &fence) != VK_SUCCESS) return false;

        if (deviceInfo.supportsTimestampQueries && pfnCreateQueryPool && pfnCmdResetQueryPool && pfnCmdWriteTimestamp && pfnGetQueryPoolResults) {
            VkQueryPoolCreateInfo qpInfo{};
            qpInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpInfo.queryCount = 4;
            if (pfnCreateQueryPool(device, &qpInfo, nullptr, &queryPool) != VK_SUCCESS) {
                queryPool = VK_NULL_HANDLE;
            }
        }

        // Shared DescriptorSetLayout: 4 storage buffer bindings (0..3)
        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslInfo{};
        dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslInfo.bindingCount = 4;
        dslInfo.pBindings = bindings;
        if (pfnCreateDescriptorSetLayout(device, &dslInfo, nullptr, &dsLayout) != VK_SUCCESS) return false;

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.offset = 0;
        pushRange.size = sizeof(PushParams);

        VkPipelineLayoutCreateInfo plInfo{};
        plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &dsLayout;
        plInfo.pushConstantRangeCount = 1;
        plInfo.pPushConstantRanges = &pushRange;
        if (pfnCreatePipelineLayout(device, &plInfo, nullptr, &pipelineLayout) != VK_SUCCESS) return false;

        // Descriptor pool & 9 descriptor sets (for up to 9 steps in one batch command buffer)
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 9 * 4;
        VkDescriptorPoolCreateInfo dpInfo{};
        dpInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpInfo.maxSets = 9;
        dpInfo.poolSizeCount = 1;
        dpInfo.pPoolSizes = &poolSize;
        if (pfnCreateDescriptorPool(device, &dpInfo, nullptr, &dsPool) != VK_SUCCESS) return false;

        std::vector<VkDescriptorSetLayout> layouts(9, dsLayout);
        VkDescriptorSetAllocateInfo dsAlloc{};
        dsAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsAlloc.descriptorPool = dsPool;
        dsAlloc.descriptorSetCount = 9;
        dsAlloc.pSetLayouts = layouts.data();
        VkDescriptorSet sets[9]{};
        if (pfnAllocateDescriptorSets(device, &dsAlloc, sets) != VK_SUCCESS) return false;
        dsStep1 = sets[0]; dsStep2 = sets[1]; dsStep3 = sets[2];
        dsStep4 = sets[3]; dsStep5 = sets[4]; dsStep6 = sets[5];
        dsStep7 = sets[6]; dsStep8 = sets[7]; dsStep9 = sets[8];

        // Compile SPIR-V compute pipelines
        if (!createComputePipeline(buildLinearShaderSpirv(), pipeLinear)) return false;
        if (!createComputePipeline(buildSoftmaxShaderSpirv(), pipeSoftmax)) return false;
        if (!createComputePipeline(buildDLogitsShaderSpirv(), pipeDLogits)) return false;
        if (!createComputePipeline(buildDHiddenShaderSpirv(), pipeDHidden)) return false;
        if (!createComputePipeline(buildSgdWeightsShaderSpirv(), pipeSgdWeights)) return false;
        if (!createComputePipeline(buildSgdBiasShaderSpirv(), pipeSgdBias)) return false;

        VK_LOGI("Vulkan GPU Compute Engine online on '%s' (%s, API %u.%u.%u)",
                deviceInfo.deviceName.c_str(),
                deviceInfo.deviceTypeStr.c_str(),
                VK_VERSION_MAJOR(deviceInfo.apiVersion),
                VK_VERSION_MINOR(deviceInfo.apiVersion),
                VK_VERSION_PATCH(deviceInfo.apiVersion));
        return true;
    }

    bool createComputePipeline(const std::vector<uint32_t>& spirv, VkPipeline& outPipe) {
        VkShaderModuleCreateInfo smInfo{};
        smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smInfo.codeSize = spirv.size() * sizeof(uint32_t);
        smInfo.pCode = spirv.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (pfnCreateShaderModule(device, &smInfo, nullptr, &mod) != VK_SUCCESS || mod == VK_NULL_HANDLE) {
            VK_LOGE("vkCreateShaderModule failed for SPIR-V compute shader");
            return false;
        }

        VkComputePipelineCreateInfo cpInfo{};
        cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpInfo.stage.module = mod;
        cpInfo.stage.pName = "main";
        cpInfo.layout = pipelineLayout;

        VkResult res = pfnCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &outPipe);
        pfnDestroyShaderModule(device, mod, nullptr);
        if (res != VK_SUCCESS || outPipe == VK_NULL_HANDLE) {
            VK_LOGE("vkCreateComputePipelines failed with code %d", res);
            return false;
        }
        return true;
    }

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags reqFlags, bool& isCoherent) {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & reqFlags) == reqFlags)) {
                isCoherent = (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                return i;
            }
        }
        VkMemoryPropertyFlags fallback = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & fallback) == fallback)) {
                isCoherent = (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool createOrResizeBuffer(GpuBuffer& buf, VkDeviceSize minBytes) {
        VkDeviceSize aligned = std::max<VkDeviceSize>(minBytes, 256);
        if (buf.buffer != VK_NULL_HANDLE && buf.sizeBytes >= aligned) {
            return true;
        }
        destroyBuffer(buf);

        VkBufferCreateInfo bInfo{};
        bInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bInfo.size = aligned;
        bInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (pfnCreateBuffer(device, &bInfo, nullptr, &buf.buffer) != VK_SUCCESS) return false;

        VkMemoryRequirements req{};
        pfnGetBufferMemoryRequirements(device, buf.buffer, &req);

        bool coh = true;
        uint32_t memIdx = findMemoryType(
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            coh
        );
        if (memIdx == UINT32_MAX) {
            destroyBuffer(buf);
            return false;
        }

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = req.size;
        allocInfo.memoryTypeIndex = memIdx;
        if (pfnAllocateMemory(device, &allocInfo, nullptr, &buf.memory) != VK_SUCCESS) {
            destroyBuffer(buf);
            return false;
        }
        if (pfnBindBufferMemory(device, buf.buffer, buf.memory, 0) != VK_SUCCESS) {
            destroyBuffer(buf);
            return false;
        }
        if (pfnMapMemory(device, buf.memory, 0, aligned, 0, &buf.mapped) != VK_SUCCESS) {
            destroyBuffer(buf);
            return false;
        }
        buf.sizeBytes = aligned;
        buf.coherent = coh;
        return true;
    }

    void destroyBuffer(GpuBuffer& buf) {
        if (buf.mapped && buf.memory != VK_NULL_HANDLE && pfnUnmapMemory) {
            pfnUnmapMemory(device, buf.memory);
        }
        buf.mapped = nullptr;
        if (buf.buffer != VK_NULL_HANDLE && pfnDestroyBuffer) {
            pfnDestroyBuffer(device, buf.buffer, nullptr);
        }
        buf.buffer = VK_NULL_HANDLE;
        if (buf.memory != VK_NULL_HANDLE && pfnFreeMemory) {
            pfnFreeMemory(device, buf.memory, nullptr);
        }
        buf.memory = VK_NULL_HANDLE;
        buf.sizeBytes = 0;
    }

    bool ensureModelBuffersUnlocked(int inDim, int hidDim, int outDim) {
        if (capModelIn >= inDim && capModelHid >= hidDim && capModelOut >= outDim && bufW1.buffer != VK_NULL_HANDLE) {
            return true;
        }
        int mIn = std::max(inDim, capModelIn);
        int mHid = std::max(hidDim, capModelHid);
        int mOut = std::max(outDim, capModelOut);
        if (!createOrResizeBuffer(bufW1, static_cast<VkDeviceSize>(mHid) * mIn * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufB1, static_cast<VkDeviceSize>(mHid) * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufW2, static_cast<VkDeviceSize>(mOut) * mHid * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufB2, static_cast<VkDeviceSize>(mOut) * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufVW1, static_cast<VkDeviceSize>(mHid) * mIn * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufVB1, static_cast<VkDeviceSize>(mHid) * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufVW2, static_cast<VkDeviceSize>(mOut) * mHid * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufVB2, static_cast<VkDeviceSize>(mOut) * sizeof(float))) return false;
        capModelIn = mIn;
        capModelHid = mHid;
        capModelOut = mOut;
        return true;
    }

    bool ensureActivationBuffersUnlocked(int batchSize, int inDim, int hidDim, int outDim) {
        if (capActBatch >= batchSize && capActIn >= inDim && capActHid >= hidDim && capActOut >= outDim && bufX.buffer != VK_NULL_HANDLE) {
            return true;
        }
        int aB = std::max(batchSize, capActBatch);
        int aI = std::max(inDim, capActIn);
        int aH = std::max(hidDim, capActHid);
        int aO = std::max(outDim, capActOut);
        if (!createOrResizeBuffer(bufX, static_cast<VkDeviceSize>(aB) * aI * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufHidden, static_cast<VkDeviceSize>(aB) * aH * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufLogits, static_cast<VkDeviceSize>(aB) * aO * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufProbs, static_cast<VkDeviceSize>(aB) * aO * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufLabels, static_cast<VkDeviceSize>(aB) * sizeof(uint32_t))) return false;
        if (!createOrResizeBuffer(bufDLogits, static_cast<VkDeviceSize>(aB) * aO * sizeof(float))) return false;
        if (!createOrResizeBuffer(bufDHidden, static_cast<VkDeviceSize>(aB) * aH * sizeof(float))) return false;
        capActBatch = aB;
        capActIn = aI;
        capActHid = aH;
        capActOut = aO;
        return true;
    }

    void uploadToBuffer(const GpuBuffer& buf, const void* src, size_t bytes) {
        if (!buf.mapped || bytes == 0) return;
        std::memcpy(buf.mapped, src, bytes);
        if (!buf.coherent && pfnFlushMappedMemoryRanges) {
            VkMappedMemoryRange rng{};
            rng.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            rng.memory = buf.memory;
            rng.offset = 0;
            rng.size = VK_WHOLE_SIZE;
            pfnFlushMappedMemoryRanges(device, 1, &rng);
        }
    }

    void downloadFromBuffer(const GpuBuffer& buf, void* dst, size_t bytes) {
        if (!buf.mapped || bytes == 0) return;
        if (!buf.coherent && pfnInvalidateMappedMemoryRanges) {
            VkMappedMemoryRange rng{};
            rng.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            rng.memory = buf.memory;
            rng.offset = 0;
            rng.size = VK_WHOLE_SIZE;
            pfnInvalidateMappedMemoryRanges(device, 1, &rng);
        }
        std::memcpy(dst, buf.mapped, bytes);
    }

    void updateDescriptorSet(VkDescriptorSet set, const std::vector<const GpuBuffer*>& bufs) {
        VkDescriptorBufferInfo infos[4]{};
        VkWriteDescriptorSet writes[4]{};
        uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(bufs.size(), 4));
        for (uint32_t i = 0; i < cnt; ++i) {
            infos[i].buffer = bufs[i]->buffer;
            infos[i].offset = 0;
            infos[i].range = VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        pfnUpdateDescriptorSets(device, cnt, writes, 0, nullptr);
    }

    void insertComputeBarrier(VkCommandBuffer cmd) {
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        pfnCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &barrier, 0, nullptr, 0, nullptr
        );
    }

    void insertHostReadBarrier(VkCommandBuffer cmd) {
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        pfnCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0, 1, &barrier, 0, nullptr, 0, nullptr
        );
    }

    void cleanupUnlocked() {
        if (device != VK_NULL_HANDLE) {
            destroyBuffer(bufW1); destroyBuffer(bufB1); destroyBuffer(bufW2); destroyBuffer(bufB2);
            destroyBuffer(bufVW1); destroyBuffer(bufVB1); destroyBuffer(bufVW2); destroyBuffer(bufVB2);
            destroyBuffer(bufX); destroyBuffer(bufHidden); destroyBuffer(bufLogits); destroyBuffer(bufProbs);
            destroyBuffer(bufLabels); destroyBuffer(bufDLogits); destroyBuffer(bufDHidden);
            if (pipeLinear && pfnDestroyPipeline) pfnDestroyPipeline(device, pipeLinear, nullptr);
            if (pipeSoftmax && pfnDestroyPipeline) pfnDestroyPipeline(device, pipeSoftmax, nullptr);
            if (pipeDLogits && pfnDestroyPipeline) pfnDestroyPipeline(device, pipeDLogits, nullptr);
            if (pipeDHidden && pfnDestroyPipeline) pfnDestroyPipeline(device, pipeDHidden, nullptr);
            if (pipeSgdWeights && pfnDestroyPipeline) pfnDestroyPipeline(device, pipeSgdWeights, nullptr);
            if (pipeSgdBias && pfnDestroyPipeline) pfnDestroyPipeline(device, pipeSgdBias, nullptr);
            if (dsPool && pfnDestroyDescriptorPool) pfnDestroyDescriptorPool(device, dsPool, nullptr);
            if (pipelineLayout && pfnDestroyPipelineLayout) pfnDestroyPipelineLayout(device, pipelineLayout, nullptr);
            if (dsLayout && pfnDestroyDescriptorSetLayout) pfnDestroyDescriptorSetLayout(device, dsLayout, nullptr);
            if (queryPool && pfnDestroyQueryPool) pfnDestroyQueryPool(device, queryPool, nullptr);
            if (fence && pfnDestroyFence) pfnDestroyFence(device, fence, nullptr);
            if (cmdPool && pfnDestroyCommandPool) pfnDestroyCommandPool(device, cmdPool, nullptr);
            if (pfnDestroyDevice) pfnDestroyDevice(device, nullptr);
        }
        device = VK_NULL_HANDLE;
        if (instance != VK_NULL_HANDLE && pfnDestroyInstance) {
            pfnDestroyInstance(instance, nullptr);
        }
        instance = VK_NULL_HANDLE;
        if (libvulkan) {
            dlclose(libvulkan);
            libvulkan = nullptr;
        }
    }
};

} // namespace execulab_vk
