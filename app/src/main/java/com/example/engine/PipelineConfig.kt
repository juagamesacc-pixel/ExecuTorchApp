package com.example.engine

import com.example.ui.InferenceInputMode
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale

enum class ModelTaskType(val key: String, val label: String) {
    TABULAR_CLASSIFICATION("tabular_classification", "Tabular / Vector"),
    TEXT_GENERATION("text_generation", "Text Generation"),
    IMAGE_VISION("image_vision", "Image / Vision"),
    AUDIO_SPECTRUM("audio_spectrum", "Audio / Signal");

    companion object {
        fun fromKey(raw: String?): ModelTaskType? {
            val k = raw?.trim()?.lowercase(Locale.US) ?: return null
            return when {
                k.contains("text") || k.contains("gen") || k.contains("char") ||
                    k.contains("llm") || k.contains("lm") || k.contains("nlp") ||
                    k.contains("seq") -> TEXT_GENERATION
                k.contains("image") || k.contains("vision") || k.contains("cam") ||
                    k.contains("cnn") || k.contains("detect") -> IMAGE_VISION
                k.contains("audio") || k.contains("sound") || k.contains("speech") ||
                    k.contains("mic") || k.contains("wav") || k.contains("signal") -> AUDIO_SPECTRUM
                k.contains("tab") || k.contains("class") || k.contains("mlp") ||
                    k.contains("regress") || k.contains("vector") -> TABULAR_CLASSIFICATION
                else -> null
            }
        }
    }
}

data class PipelineConfig(
    val configFileName: String = "pipeline_config.json",
    val projectName: String = "custom_pipeline",
    val taskType: ModelTaskType = ModelTaskType.TABULAR_CLASSIFICATION,
    val architecture: String = "MLP",
    val inputDim: Int = 16,
    val hiddenDim: Int = 32,
    val outputDim: Int = 4,
    val targetBackend: String = "auto",
    val vocab: String = "",
    val contextChars: Int = 4,
    val classLabels: List<String> = emptyList(),
    val featureNames: List<String> = emptyList(),
    val featureMin: Float = 0.0f,
    val featureMax: Float = 1.0f,
    val epochs: Int = 25,
    val batchSize: Int = 16,
    val learningRate: Float = 0.05f,
    val checkpointInterval: Int = 0,
    val trainDatasetName: String? = null,
    val valDatasetName: String? = null,
    val valTargetAccuracy: Float = 0.80f,
    val maxEvalSamples: Int = 0,
    val defaultInferenceMode: InferenceInputMode? = null,
    val seedPrompt: String = "",
    val quickPrompts: List<String> = emptyList(),
    val temperature: Float = 0.25f,
    val maxTokens: Int = 72,
    val topK: Int = 6,
    val confidenceThreshold: Float = 0.50f,
    val imageScale: Float = 1.0f,
    val imageColorMode: String = "luma_quads",
    val cameraIntervalMs: Int = 260,
    val audioGain: Float = 1.0f,
    val audioSampleRateHz: Int = 16000,
    val audioFrameSize: Int = 1024,
    val remoteHost: String = "http://10.0.2.2:8000"
) {
    val effectiveVocab: String
        get() = vocab.ifEmpty { CharSequenceCodec.DEFAULT_VOCAB }

    fun isGenerativeCapable(meta: ModelMetadata?): Boolean {
        if (taskType == ModelTaskType.TEXT_GENERATION) {
            return meta == null || CharSequenceCodec.isGenerativeCharModel(meta, effectiveVocab)
        }
        if (vocab.isNotEmpty() && meta != null) {
            return CharSequenceCodec.isGenerativeCharModel(meta, vocab)
        }
        return false
    }

    fun availableModes(meta: ModelMetadata?): List<InferenceInputMode> {
        val base = mutableListOf<InferenceInputMode>()
        when (taskType) {
            ModelTaskType.IMAGE_VISION -> {
                base.add(InferenceInputMode.CAMERA)
                base.add(InferenceInputMode.CSV_BATCH)
                base.add(InferenceInputMode.MANUAL)
                base.add(InferenceInputMode.AUDIO)
            }
            ModelTaskType.AUDIO_SPECTRUM -> {
                base.add(InferenceInputMode.AUDIO)
                base.add(InferenceInputMode.CSV_BATCH)
                base.add(InferenceInputMode.MANUAL)
                base.add(InferenceInputMode.CAMERA)
            }
            ModelTaskType.TEXT_GENERATION -> {
                base.add(InferenceInputMode.TEXT_GENERATE)
                base.add(InferenceInputMode.CSV_BATCH)
                base.add(InferenceInputMode.MANUAL)
                base.add(InferenceInputMode.CAMERA)
                base.add(InferenceInputMode.AUDIO)
            }
            ModelTaskType.TABULAR_CLASSIFICATION -> {
                if (isGenerativeCapable(meta)) {
                    base.add(InferenceInputMode.TEXT_GENERATE)
                }
                base.add(InferenceInputMode.MANUAL)
                base.add(InferenceInputMode.CSV_BATCH)
                base.add(InferenceInputMode.CAMERA)
                base.add(InferenceInputMode.AUDIO)
            }
        }
        return base
    }

    fun resolvedDefaultMode(meta: ModelMetadata?): InferenceInputMode {
        defaultInferenceMode?.let { explicit ->
            if (explicit != InferenceInputMode.TEXT_GENERATE || isGenerativeCapable(meta)) {
                return explicit
            }
        }
        return when (taskType) {
            ModelTaskType.TEXT_GENERATION -> InferenceInputMode.TEXT_GENERATE
            ModelTaskType.IMAGE_VISION -> InferenceInputMode.CAMERA
            ModelTaskType.AUDIO_SPECTRUM -> InferenceInputMode.AUDIO
            ModelTaskType.TABULAR_CLASSIFICATION -> InferenceInputMode.MANUAL
        }
    }

    fun toJsonString(existingRawJson: String? = null): String {
        val root = try {
            if (!existingRawJson.isNullOrBlank() && existingRawJson.trimStart().startsWith("{")) {
                JSONObject(existingRawJson)
            } else {
                JSONObject()
            }
        } catch (_: Exception) {
            JSONObject()
        }

        root.put("project_name", projectName)
        root.put("task", taskType.key)

        val modelObj = root.optJSONObject("model") ?: JSONObject()
        modelObj.put("architecture", architecture)
        modelObj.put("input_dim", inputDim)
        modelObj.put("hidden_dim", hiddenDim)
        modelObj.put("output_dim", outputDim)
        modelObj.put("target_backend", targetBackend)
        if (taskType == ModelTaskType.TEXT_GENERATION) {
            modelObj.put("context_chars", contextChars)
            if (vocab.isNotEmpty()) modelObj.put("vocab", vocab)
        }
        if (classLabels.isNotEmpty()) {
            modelObj.put("class_labels", JSONArray(classLabels))
        } else {
            modelObj.remove("class_labels")
        }
        if (featureNames.isNotEmpty()) {
            modelObj.put("feature_names", JSONArray(featureNames))
        }
        modelObj.put("feature_min", featureMin.toDouble())
        modelObj.put("feature_max", featureMax.toDouble())
        root.put("model", modelObj)

        val trainObj = root.optJSONObject("training") ?: JSONObject()
        trainObj.put("epochs", epochs)
        trainObj.put("batch_size", batchSize)
        trainObj.put("learning_rate", learningRate.toDouble())
        if (checkpointInterval > 0) trainObj.put("save_checkpoint_interval", checkpointInterval)
        if (!trainDatasetName.isNullOrBlank()) trainObj.put("dataset", trainDatasetName)
        root.put("training", trainObj)

        val valObj = root.optJSONObject("validation") ?: JSONObject()
        valObj.put("target_accuracy", valTargetAccuracy.toDouble())
        valObj.put("max_eval_samples", maxEvalSamples)
        if (!valDatasetName.isNullOrBlank()) valObj.put("dataset", valDatasetName)
        root.put("validation", valObj)

        val infObj = root.optJSONObject("inference") ?: JSONObject()
        defaultInferenceMode?.let { infObj.put("default_mode", it.name.lowercase(Locale.US)) }
        infObj.put("top_k", topK)
        infObj.put("confidence_threshold", confidenceThreshold.toDouble())
        when (taskType) {
            ModelTaskType.TEXT_GENERATION -> {
                infObj.put("seed_prompt", seedPrompt)
                infObj.put("temperature", temperature.toDouble())
                infObj.put("max_tokens", maxTokens)
                if (quickPrompts.isNotEmpty()) {
                    infObj.put("quick_prompts", JSONArray(quickPrompts))
                }
            }
            ModelTaskType.IMAGE_VISION -> {
                infObj.put("image_scale", imageScale.toDouble())
                infObj.put("color_mode", imageColorMode)
                infObj.put("sample_interval_ms", cameraIntervalMs)
            }
            ModelTaskType.AUDIO_SPECTRUM -> {
                infObj.put("audio_gain", audioGain.toDouble())
                infObj.put("sample_rate_hz", audioSampleRateHz)
                infObj.put("frame_size", audioFrameSize)
            }
            ModelTaskType.TABULAR_CLASSIFICATION -> Unit
        }
        root.put("inference", infObj)

        val exportObj = root.optJSONObject("remote_export") ?: JSONObject()
        exportObj.put("host", remoteHost)
        root.put("remote_export", exportObj)

        return root.toString(2)
    }

    fun toYamlString(): String {
        val sb = StringBuilder()
        sb.appendLine("project_name: $projectName")
        sb.appendLine("task: ${taskType.key}")
        sb.appendLine("model:")
        sb.appendLine("  architecture: $architecture")
        sb.appendLine("  input_dim: $inputDim")
        sb.appendLine("  hidden_dim: $hiddenDim")
        sb.appendLine("  output_dim: $outputDim")
        sb.appendLine("  target_backend: $targetBackend")
        if (taskType == ModelTaskType.TEXT_GENERATION) {
            sb.appendLine("  context_chars: $contextChars")
            if (vocab.isNotEmpty()) {
                val escapedVocab = vocab.replace("\n", "\\n")
                sb.appendLine("  vocab: \"$escapedVocab\"")
            }
        }
        if (classLabels.isNotEmpty()) {
            sb.appendLine("  class_labels: [${classLabels.joinToString(", ") { "\"$it\"" }}]")
        }
        if (featureNames.isNotEmpty()) {
            sb.appendLine("  feature_names: [${featureNames.joinToString(", ") { "\"$it\"" }}]")
        }
        sb.appendLine("  feature_min: $featureMin")
        sb.appendLine("  feature_max: $featureMax")
        sb.appendLine("training:")
        sb.appendLine("  epochs: $epochs")
        sb.appendLine("  batch_size: $batchSize")
        sb.appendLine("  learning_rate: $learningRate")
        if (checkpointInterval > 0) sb.appendLine("  save_checkpoint_interval: $checkpointInterval")
        if (!trainDatasetName.isNullOrBlank()) sb.appendLine("  dataset: $trainDatasetName")
        sb.appendLine("validation:")
        sb.appendLine("  target_accuracy: $valTargetAccuracy")
        sb.appendLine("  max_eval_samples: $maxEvalSamples")
        if (!valDatasetName.isNullOrBlank()) sb.appendLine("  dataset: $valDatasetName")
        sb.appendLine("inference:")
        defaultInferenceMode?.let { sb.appendLine("  default_mode: ${it.name.lowercase(Locale.US)}") }
        sb.appendLine("  top_k: $topK")
        sb.appendLine("  confidence_threshold: $confidenceThreshold")
        when (taskType) {
            ModelTaskType.TEXT_GENERATION -> {
                sb.appendLine("  seed_prompt: \"${seedPrompt.replace("\"", "\\\"")}\"")
                sb.appendLine("  temperature: $temperature")
                sb.appendLine("  max_tokens: $maxTokens")
                if (quickPrompts.isNotEmpty()) {
                    sb.appendLine("  quick_prompts: [${quickPrompts.joinToString(", ") { "\"${it.replace("\"", "\\\"")}\"" }}]")
                }
            }
            ModelTaskType.IMAGE_VISION -> {
                sb.appendLine("  image_scale: $imageScale")
                sb.appendLine("  color_mode: $imageColorMode")
                sb.appendLine("  sample_interval_ms: $cameraIntervalMs")
            }
            ModelTaskType.AUDIO_SPECTRUM -> {
                sb.appendLine("  audio_gain: $audioGain")
                sb.appendLine("  sample_rate_hz: $audioSampleRateHz")
                sb.appendLine("  frame_size: $audioFrameSize")
            }
            ModelTaskType.TABULAR_CLASSIFICATION -> Unit
        }
        sb.appendLine("remote_export:")
        sb.appendLine("  host: $remoteHost")
        return sb.toString()
    }

    companion object {
        fun fromConfigFile(file: File, modelMeta: ModelMetadata? = null): PipelineConfig {
            val raw = try {
                if (file.exists() && file.isFile) file.readText() else ""
            } catch (_: Exception) {
                ""
            }
            return parse(raw, file.name, modelMeta)
        }

        fun parse(rawText: String, fileName: String = "pipeline_config.json", modelMeta: ModelMetadata? = null): PipelineConfig {
            val trimmed = rawText.trim()
            val root = when {
                trimmed.startsWith("{") -> try {
                    JSONObject(trimmed)
                } catch (_: Exception) {
                    JSONObject()
                }
                trimmed.isNotEmpty() -> simpleYamlToJson(trimmed)
                else -> JSONObject()
            }

            val modelObj = root.optJSONObject("model")
            val trainObj = root.optJSONObject("training")
            val valObj = root.optJSONObject("validation")
            val infObj = root.optJSONObject("inference")
            val exportObj = root.optJSONObject("remote_export")

            val arch = modelObj?.optString("architecture", "")?.takeIf { it.isNotBlank() }
                ?: root.optString("architecture", "").takeIf { it.isNotBlank() }
                ?: if (modelMeta != null) "ExecuTorchGraph" else "MLP"

            val inDim = (modelObj?.optInt("input_dim", modelMeta?.inputDim ?: 16)
                ?: modelMeta?.inputDim ?: 16).coerceIn(1, 512)
            val hidDim = (modelObj?.optInt("hidden_dim", modelMeta?.hiddenDim ?: 32)
                ?: modelMeta?.hiddenDim ?: 32).coerceIn(2, 512)
            val outDim = (modelObj?.optInt("output_dim", modelMeta?.outputDim ?: 4)
                ?: modelMeta?.outputDim ?: 4).coerceIn(2, 256)

            val explicitVocab = modelObj?.optString("vocab", "")?.takeIf { it.isNotEmpty() }
                ?: infObj?.optString("vocab", "")?.takeIf { it.isNotEmpty() }
                ?: root.optString("vocab", "").takeIf { it.isNotEmpty() }
                ?: ""

            val explicitTaskRaw = root.optString("task", "")
                .ifBlank { root.optString("task_type", "") }
                .ifBlank { root.optString("modality", "") }
                .ifBlank { modelObj?.optString("task", "") ?: "" }
                .ifBlank { modelObj?.optString("modality", "") ?: "" }

            val inferredTask = ModelTaskType.fromKey(explicitTaskRaw) ?: run {
                val lowerArch = arch.lowercase(Locale.US)
                val hasTextKeys = explicitVocab.isNotEmpty() ||
                    modelObj?.has("vocab_size") == true ||
                    modelObj?.has("context_chars") == true ||
                    infObj?.has("temperature") == true ||
                    infObj?.has("max_tokens") == true ||
                    infObj?.has("seed_prompt") == true
                val hasImageKeys = infObj?.has("image_scale") == true ||
                    infObj?.has("color_mode") == true ||
                    modelObj?.has("image_size") == true ||
                    lowerArch.contains("vision") || lowerArch.contains("cnn") ||
                    lowerArch.contains("image") || lowerArch.contains("mobilenet")
                val hasAudioKeys = infObj?.has("audio_gain") == true ||
                    infObj?.has("sample_rate_hz") == true ||
                    modelObj?.has("sample_rate") == true ||
                    lowerArch.contains("audio") || lowerArch.contains("speech") ||
                    lowerArch.contains("sound") || lowerArch.contains("wav")
                val looksCharLm = (lowerArch.contains("char") || lowerArch.contains("lm") ||
                    lowerArch.contains("gen") || lowerArch.contains("text")) &&
                    (outDim == CharSequenceCodec.DEFAULT_VOCAB.length || hasTextKeys)

                when {
                    hasTextKeys || looksCharLm -> ModelTaskType.TEXT_GENERATION
                    hasImageKeys -> ModelTaskType.IMAGE_VISION
                    hasAudioKeys -> ModelTaskType.AUDIO_SPECTRUM
                    else -> ModelTaskType.TABULAR_CLASSIFICATION
                }
            }

            val effVocab = explicitVocab.ifEmpty {
                if (inferredTask == ModelTaskType.TEXT_GENERATION) CharSequenceCodec.DEFAULT_VOCAB else ""
            }
            val ctxLen = (modelObj?.optInt("context_chars", 0)
                ?: modelObj?.optInt("context_length", 0)
                ?: 0).let { explicit ->
                if (explicit > 0) explicit.coerceIn(1, 32)
                else if (effVocab.isNotEmpty() && inDim >= effVocab.length) (inDim / effVocab.length).coerceIn(1, 16)
                else 4
            }

            val classLabels = parseStringList(modelObj?.opt("class_labels") ?: root.opt("class_labels"))
            val featureNames = parseStringList(modelObj?.opt("feature_names") ?: root.opt("feature_names"))
            val quickPrompts = parseStringList(infObj?.opt("quick_prompts") ?: infObj?.opt("prompts"))

            val fMin = (modelObj?.optDouble("feature_min", 0.0)?.toFloat() ?: 0.0f)
            val fMax = (modelObj?.optDouble("feature_max", 1.0)?.toFloat() ?: 1.0f)
                .let { maxV -> if (maxV <= fMin) fMin + 1.0f else maxV }

            val defaultModeRaw = infObj?.optString("default_mode", "")?.lowercase(Locale.US)
            val explicitInfMode = when {
                defaultModeRaw.isNullOrBlank() -> null
                defaultModeRaw.contains("text") || defaultModeRaw.contains("gen") -> InferenceInputMode.TEXT_GENERATE
                defaultModeRaw.contains("manual") || defaultModeRaw.contains("tensor") -> InferenceInputMode.MANUAL
                defaultModeRaw.contains("csv") || defaultModeRaw.contains("batch") -> InferenceInputMode.CSV_BATCH
                defaultModeRaw.contains("cam") || defaultModeRaw.contains("image") || defaultModeRaw.contains("vision") -> InferenceInputMode.CAMERA
                defaultModeRaw.contains("audio") || defaultModeRaw.contains("mic") -> InferenceInputMode.AUDIO
                else -> null
            }

            return PipelineConfig(
                configFileName = fileName,
                projectName = root.optString("project_name", "custom_pipeline").ifBlank { "custom_pipeline" },
                taskType = inferredTask,
                architecture = arch,
                inputDim = inDim,
                hiddenDim = hidDim,
                outputDim = outDim,
                targetBackend = (modelObj?.optString("target_backend", "auto") ?: "auto").lowercase(Locale.US),
                vocab = explicitVocab,
                contextChars = ctxLen,
                classLabels = classLabels,
                featureNames = featureNames,
                featureMin = fMin,
                featureMax = fMax,
                epochs = (trainObj?.optInt("epochs", 25) ?: 25).coerceIn(1, 500),
                batchSize = (trainObj?.optInt("batch_size", 16) ?: 16).coerceIn(1, 512),
                learningRate = (trainObj?.optDouble("learning_rate", 0.05)?.toFloat() ?: 0.05f).coerceIn(0.00001f, 1.0f),
                checkpointInterval = (trainObj?.optInt("save_checkpoint_interval", 0) ?: 0).coerceIn(0, 500),
                trainDatasetName = trainObj?.optString("dataset", "")?.takeIf { it.isNotBlank() },
                valDatasetName = valObj?.optString("dataset", "")?.takeIf { it.isNotBlank() },
                valTargetAccuracy = (valObj?.optDouble("target_accuracy", 0.80)?.toFloat() ?: 0.80f).coerceIn(0.05f, 1.0f),
                maxEvalSamples = (valObj?.optInt("max_eval_samples", 0) ?: 0).coerceIn(0, 10000),
                defaultInferenceMode = explicitInfMode,
                seedPrompt = infObj?.optString("seed_prompt", "") ?: "",
                quickPrompts = quickPrompts,
                temperature = (infObj?.optDouble("temperature", 0.25)?.toFloat() ?: 0.25f).coerceIn(0.0f, 2.0f),
                maxTokens = (infObj?.optInt("max_tokens", infObj.optInt("max_chars", 72)) ?: 72).coerceIn(1, 512),
                topK = (infObj?.optInt("top_k", 6) ?: 6).coerceIn(1, 32),
                confidenceThreshold = (infObj?.optDouble("confidence_threshold", 0.50)?.toFloat() ?: 0.50f).coerceIn(0.0f, 1.0f),
                imageScale = (infObj?.optDouble("image_scale", 1.0)?.toFloat() ?: 1.0f).coerceIn(0.1f, 20.0f),
                imageColorMode = (infObj?.optString("color_mode", "luma_quads") ?: "luma_quads").lowercase(Locale.US),
                cameraIntervalMs = (infObj?.optInt("sample_interval_ms", 260) ?: 260).coerceIn(80, 2000),
                audioGain = (infObj?.optDouble("audio_gain", 1.0)?.toFloat() ?: 1.0f).coerceIn(0.2f, 10.0f),
                audioSampleRateHz = (infObj?.optInt("sample_rate_hz", 16000) ?: 16000).let { sr ->
                    if (sr in listOf(8000, 16000, 44100)) sr else 16000
                },
                audioFrameSize = (infObj?.optInt("frame_size", 1024) ?: 1024).let { fs ->
                    if (fs in listOf(512, 1024, 2048)) fs else 1024
                },
                remoteHost = exportObj?.optString("host", "http://10.0.2.2:8000")?.ifBlank { "http://10.0.2.2:8000" }
                    ?: "http://10.0.2.2:8000"
            )
        }

        private fun parseStringList(raw: Any?): List<String> {
            return when (raw) {
                is JSONArray -> buildList {
                    for (i in 0 until raw.length()) {
                        val s = raw.optString(i, "").trim()
                        if (s.isNotEmpty()) add(s)
                    }
                }
                is String -> raw.split(",").map { it.trim() }.filter { it.isNotEmpty() }
                else -> emptyList()
            }
        }

        /**
         * Lightweight YAML-to-JSON converter for 2-level nested config files (.yaml/.yml)
         * supporting scalar values and bracketed arrays `[a, b, c]`.
         */
        private fun simpleYamlToJson(yaml: String): JSONObject {
            val root = JSONObject()
            var currentSection: JSONObject? = null

            for (rawLine in yaml.lines()) {
                val noComment = rawLine.substringBefore('#')
                if (noComment.isBlank()) continue
                val indent = noComment.takeWhile { it == ' ' }.length
                val line = noComment.trim()
                val colonIdx = line.indexOf(':')
                if (colonIdx <= 0) continue

                val key = line.substring(0, colonIdx).trim()
                val rawVal = line.substring(colonIdx + 1).trim()

                if (indent == 0 && rawVal.isEmpty()) {
                    val sub = root.optJSONObject(key) ?: JSONObject()
                    root.put(key, sub)
                    currentSection = sub
                    continue
                }

                val target = if (indent > 0 && currentSection != null) currentSection else {
                    currentSection = null
                    root
                }

                if (rawVal.startsWith("[") && rawVal.endsWith("]")) {
                    val inner = rawVal.substring(1, rawVal.length - 1)
                    val arr = JSONArray()
                    inner.split(",").map { it.trim().trim('"', '\'') }.filter { it.isNotEmpty() }.forEach {
                        arr.put(it)
                    }
                    target.put(key, arr)
                } else {
                    val unquoted = rawVal.trim('"', '\'')
                    val intVal = unquoted.toIntOrNull()
                    val doubleVal = unquoted.toDoubleOrNull()
                    when {
                        intVal != null -> target.put(key, intVal)
                        doubleVal != null -> target.put(key, doubleVal)
                        unquoted.equals("true", ignoreCase = true) -> target.put(key, true)
                        unquoted.equals("false", ignoreCase = true) -> target.put(key, false)
                        else -> target.put(key, unquoted)
                    }
                }
            }
            return root
        }
    }
}
