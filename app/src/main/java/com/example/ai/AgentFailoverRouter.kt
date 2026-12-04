package com.example.ai

import android.net.Uri
import android.util.Log
import com.google.firebase.Firebase
import com.google.firebase.ai.GenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.QuotaExceededException
import com.google.firebase.ai.type.RequestTimeoutException
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.ServerException
import com.google.firebase.ai.type.ThinkingLevel
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.generationConfig
import com.google.firebase.ai.type.thinkingConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withTimeout
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject

data class FailoverCompletionResult(
    val rawJson: String,
    val providerLabel: String
)

/**
 * 3-tier failsafe router:
 * 1) Rotates through all API keys for a custom provider
 * 2) Rotates through fallback models within that provider (including Gemini model cascade)
 * 3) Rotates across every other configured provider until last resort
 */
class AgentFailoverRouter(
    private val providerStore: AiProviderStore,
    private val httpClient: OkHttpClient,
    private val agentSystemInstructionText: String,
    private val agentStepSchema: Schema
) {
    companion object {
        private const val TAG = "AgentFailoverRouter"
        private const val GEMINI_TIMEOUT_MS = 30_000L
        private const val CUSTOM_TIMEOUT_MS = 45_000L

        private val GEMINI_FALLBACK_CHAIN = listOf(
            "gemini-4-hydrogen",
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash"
        )

        private val DIRECT_GEMINI_API_FALLBACK_CHAIN = listOf(
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
            "gemini-2.5-pro"
        )
    }

    private val geminiModelCache = mutableMapOf<String, GenerativeModel>()

    private fun buildAgentConfig(level: ThinkingLevel) = generationConfig {
        responseMimeType = "application/json"
        responseSchema = agentStepSchema
        maxOutputTokens = 8192
        thinkingConfig = thinkingConfig {
            thinkingLevel = level
        }
    }

    private fun getOrCreateGeminiModel(modelName: String): GenerativeModel {
        val normalized = modelName.trim().ifBlank { AiProviderStore.DEFAULT_GEMINI_MODEL }
        return synchronized(geminiModelCache) {
            geminiModelCache.getOrPut(normalized) {
                val level = if (normalized == "gemini-3.5-flash-lite") {
                    ThinkingLevel.MINIMAL
                } else {
                    ThinkingLevel.LOW
                }
                Firebase.ai.generativeModel(
                    modelName = normalized,
                    generationConfig = buildAgentConfig(level),
                    systemInstruction = content { text(agentSystemInstructionText) }
                )
            }
        }
    }

    suspend fun executeWithTotalFailover(
        activeProviderId: String,
        activeGeminiModel: String,
        userTurnPrompt: String,
        cachedModelsByProvider: Map<String, List<ProviderModelOption>>,
        onStatusUpdate: (String) -> Unit
    ): FailoverCompletionResult {
        val allCustom = providerStore.listProviders()
        val orderedCustom = buildList {
            allCustom.find { it.id == activeProviderId }?.let { add(it) }
            allCustom.filter { it.id != activeProviderId && it.apiKeys.isNotEmpty() }.forEach { add(it) }
        }

        val tryGeminiFirst = activeProviderId == AiProviderStore.FIREBASE_GEMINI_ID ||
            allCustom.none { it.id == activeProviderId && it.apiKeys.isNotEmpty() }

        val failureSummaries = mutableListOf<String>()

        if (tryGeminiFirst) {
            attemptGeminiChain(
                primaryModel = activeGeminiModel,
                promptText = userTurnPrompt,
                cachedGeminiModels = cachedModelsByProvider[AiProviderStore.FIREBASE_GEMINI_ID].orEmpty(),
                onStatusUpdate = onStatusUpdate,
                failureSummaries = failureSummaries
            )?.let { return it }

            for (provider in orderedCustom) {
                currentCoroutineContext().ensureActive()
                if (provider.apiKeys.isEmpty()) continue
                onStatusUpdate("Failover: switching provider to ${provider.name}...")
                attemptCustomProvider(
                    provider = provider,
                    promptText = userTurnPrompt,
                    cachedModels = cachedModelsByProvider[provider.id].orEmpty(),
                    onStatusUpdate = onStatusUpdate,
                    failureSummaries = failureSummaries
                )?.let { return it }
            }
        } else {
            for ((index, provider) in orderedCustom.withIndex()) {
                currentCoroutineContext().ensureActive()
                if (provider.apiKeys.isEmpty()) {
                    failureSummaries.add("${provider.name}: no API keys configured")
                    continue
                }
                if (index > 0) {
                    onStatusUpdate("Failover: switching provider to ${provider.name}...")
                }
                attemptCustomProvider(
                    provider = provider,
                    promptText = userTurnPrompt,
                    cachedModels = cachedModelsByProvider[provider.id].orEmpty(),
                    onStatusUpdate = onStatusUpdate,
                    failureSummaries = failureSummaries
                )?.let { return it }
            }

            currentCoroutineContext().ensureActive()
            onStatusUpdate("Failover: switching provider to Gemini...")
            attemptGeminiChain(
                primaryModel = activeGeminiModel,
                promptText = userTurnPrompt,
                cachedGeminiModels = cachedModelsByProvider[AiProviderStore.FIREBASE_GEMINI_ID].orEmpty(),
                onStatusUpdate = onStatusUpdate,
                failureSummaries = failureSummaries
            )?.let { return it }
        }

        val detail = failureSummaries.takeLast(6).joinToString(" | ")
        throw IllegalStateException(
            "All configured AI providers, keys, and fallback models failed: $detail"
        )
    }

    private suspend fun attemptGeminiChain(
        primaryModel: String,
        promptText: String,
        cachedGeminiModels: List<ProviderModelOption>,
        onStatusUpdate: (String) -> Unit,
        failureSummaries: MutableList<String>
    ): FailoverCompletionResult? {
        val geminiKeys = providerStore.getGeminiApiKeys()
        if (geminiKeys.isNotEmpty()) {
            attemptDirectGeminiApiChain(
                primaryModel = primaryModel,
                promptText = promptText,
                geminiKeys = geminiKeys,
                cachedGeminiModels = cachedGeminiModels,
                onStatusUpdate = onStatusUpdate,
                failureSummaries = failureSummaries
            )?.let { return it }

            onStatusUpdate("Failover: direct Gemini API failed, trying Firebase Gemini...")
        }

        return attemptFirebaseGeminiChain(
            primaryModel = primaryModel,
            promptText = promptText,
            onStatusUpdate = onStatusUpdate,
            failureSummaries = failureSummaries
        )
    }

    private suspend fun attemptDirectGeminiApiChain(
        primaryModel: String,
        promptText: String,
        geminiKeys: List<String>,
        cachedGeminiModels: List<ProviderModelOption>,
        onStatusUpdate: (String) -> Unit,
        failureSummaries: MutableList<String>
    ): FailoverCompletionResult? {
        val candidates = linkedSetOf<String>()
        val cleanPrimary = primaryModel.trim().removePrefix("models/")
        if (cleanPrimary.isNotBlank() && cleanPrimary !in AiProviderStore.FIREBASE_PREVIEW_GEMINI_MODELS) {
            candidates.add(cleanPrimary)
        }
        cachedGeminiModels
            .map { it.id.trim().removePrefix("models/") }
            .filter { it.isNotBlank() && it !in AiProviderStore.FIREBASE_PREVIEW_GEMINI_MODELS }
            .take(3)
            .forEach { candidates.add(it) }
        DIRECT_GEMINI_API_FALLBACK_CHAIN.forEach { candidates.add(it) }

        val modelList = candidates.take(5)
        val totalKeys = geminiKeys.size
        val schemaHint = buildAgentSchemaHint()
        val fullSystemPrompt = "$agentSystemInstructionText\n\n$schemaHint"

        for ((modelIdx, modelId) in modelList.withIndex()) {
            currentCoroutineContext().ensureActive()
            if (modelIdx > 0) {
                onStatusUpdate("Failover: trying Gemini API model $modelId...")
            }

            var modelRejectedGlobally = false
            for (keyAttempt in 1..totalKeys) {
                currentCoroutineContext().ensureActive()
                val allocated = providerStore.nextRoundRobinGeminiKey() ?: break
                onStatusUpdate(
                    "Calling Gemini API ($modelId • key #${allocated.slotNumber}/${allocated.totalKeys})..."
                )

                var includeJsonMime = true
                try {
                    val textResponse = withTimeout(CUSTOM_TIMEOUT_MS) {
                        var parsedResult: String? = null
                        for (formatTry in 0..1) {
                            val reqJson = buildDirectGeminiRequestJson(
                                systemPrompt = fullSystemPrompt,
                                userPrompt = promptText,
                                includeJsonMimeType = includeJsonMime
                            )
                            val encodedModel = Uri.encode(modelId.removePrefix("models/"))
                            val endpoint = "https://generativelanguage.googleapis.com/v1beta/models/$encodedModel:generateContent"
                            val request = Request.Builder()
                                .url(endpoint)
                                .post(reqJson.toRequestBody("application/json; charset=utf-8".toMediaType()))
                                .header("Content-Type", "application/json")
                                .header("x-goog-api-key", allocated.key)
                                .build()

                            var retryWithoutMime = false
                            httpClient.newCall(request).execute().use { resp ->
                                val respBody = resp.body?.string().orEmpty()
                                if (!resp.isSuccessful) {
                                    val code = resp.code
                                    val snippet = respBody.take(240).ifBlank { resp.message }
                                    if (formatTry == 0 && includeJsonMime && code == 400 &&
                                        (snippet.contains("responseMimeType", ignoreCase = true) ||
                                            snippet.contains("response_mime_type", ignoreCase = true) ||
                                            snippet.contains("json", ignoreCase = true))
                                    ) {
                                        includeJsonMime = false
                                        retryWithoutMime = true
                                    } else {
                                        val isModelErr = (code == 400 || code == 404) &&
                                            (snippet.contains("model", ignoreCase = true) ||
                                                snippet.contains("not found", ignoreCase = true) ||
                                                snippet.contains("not supported", ignoreCase = true))
                                        if (isModelErr) {
                                            throw ModelUnavailableException("HTTP $code ($modelId): $snippet")
                                        }
                                        throw KeyAttemptFailedException("HTTP $code (key #${allocated.slotNumber}): $snippet")
                                    }
                                } else {
                                    parsedResult = extractTextFromDirectGeminiResponse(respBody)
                                }
                            }
                            if (!retryWithoutMime) break
                        }
                        parsedResult
                    }

                    if (!textResponse.isNullOrBlank() && looksLikeStructuredJson(textResponse)) {
                        return FailoverCompletionResult(
                            rawJson = textResponse,
                            providerLabel = "Gemini API ($modelId)"
                        )
                    } else {
                        failureSummaries.add("GeminiAPI/$modelId key#${allocated.slotNumber}: invalid/empty JSON")
                    }
                } catch (e: TimeoutCancellationException) {
                    currentCoroutineContext().ensureActive()
                    failureSummaries.add("GeminiAPI/$modelId key#${allocated.slotNumber}: timeout")
                } catch (e: CancellationException) {
                    throw e
                } catch (e: ModelUnavailableException) {
                    failureSummaries.add("GeminiAPI/$modelId: ${e.message}")
                    modelRejectedGlobally = true
                    break
                } catch (e: Exception) {
                    failureSummaries.add("GeminiAPI/$modelId key#${allocated.slotNumber}: ${e.message?.take(80)}")
                }
            }
            if (modelRejectedGlobally) {
                continue
            }
        }
        return null
    }

    private suspend fun attemptFirebaseGeminiChain(
        primaryModel: String,
        promptText: String,
        onStatusUpdate: (String) -> Unit,
        failureSummaries: MutableList<String>
    ): FailoverCompletionResult? {
        val modelChain = buildList {
            val cleanPrimary = primaryModel.trim().ifBlank { AiProviderStore.DEFAULT_GEMINI_MODEL }
            if (cleanPrimary in AiProviderStore.FIREBASE_PREVIEW_GEMINI_MODELS) {
                add(cleanPrimary)
            }
            GEMINI_FALLBACK_CHAIN.forEach { candidate ->
                if (candidate !in this) add(candidate)
            }
        }

        for ((idx, modelName) in modelChain.withIndex()) {
            currentCoroutineContext().ensureActive()
            if (idx > 0) {
                onStatusUpdate("Failover: switching Firebase Gemini model to $modelName...")
            }
            try {
                val model = getOrCreateGeminiModel(modelName)
                val raw = withTimeout(GEMINI_TIMEOUT_MS) {
                    val buffer = StringBuilder()
                    model.generateContentStream(promptText).collect { chunk ->
                        val delta = chunk.text
                        if (!delta.isNullOrEmpty()) {
                            buffer.append(delta)
                        }
                    }
                    buffer.toString().trim()
                }
                if (raw.isNotBlank() && looksLikeStructuredJson(raw)) {
                    return FailoverCompletionResult(
                        rawJson = raw,
                        providerLabel = "Gemini ($modelName)"
                    )
                }
                failureSummaries.add("FirebaseGemini/$modelName: empty or non-JSON response")
            } catch (e: TimeoutCancellationException) {
                currentCoroutineContext().ensureActive()
                Log.w(TAG, "Firebase Gemini $modelName timed out", e)
                failureSummaries.add("FirebaseGemini/$modelName: timeout")
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Firebase Gemini $modelName failed: ${e.message}", e)
                val shortMsg = when (e) {
                    is QuotaExceededException -> "quota exceeded (429)"
                    is RequestTimeoutException -> "request timeout"
                    is ServerException -> e.message?.take(90) ?: "server error"
                    else -> e.message?.take(90) ?: e::class.simpleName.orEmpty()
                }
                failureSummaries.add("FirebaseGemini/$modelName: $shortMsg")
            }
        }
        return null
    }

    private fun buildAgentSchemaHint(): String = """
        Return ONLY a valid JSON object matching:
        {
          "action": "READ_FILES | WRITE_FILE | APPEND_FILE | RUN_PYTHON_SCRIPT | SYNC_AND_BUILD_MODEL | TRAIN_AND_EVALUATE | COMPLETE_TODO | SAVE_REPORT | CODE_SNIPPET | FINAL_REPLY",
          "thought": "short reasoning",
          "set_todos": ["optional step list only on step 1"] or null,
          "completed_todo_ids": [1] or null,
          "paths_to_read": ["relative/path"] or null,
          "target_path": "relative/path" or null,
          "file_content": "string or null",
          "train_params": {"config_path": "...", "model_path": "...", "train_dataset": "...", "val_dataset": "...", "epochs": 30, "learning_rate": 0.03, "batch_size": 16, "hidden_dim": 32, "notes": "..."} or null,
          "reply": "clear markdown/plain summary"
        }
    """.trimIndent()

    private fun buildDirectGeminiRequestJson(
        systemPrompt: String,
        userPrompt: String,
        includeJsonMimeType: Boolean
    ): String {
        val genCfg = JSONObject().apply {
            put("temperature", 0.2)
            put("maxOutputTokens", 8192)
            if (includeJsonMimeType) {
                put("responseMimeType", "application/json")
            }
        }
        return JSONObject().apply {
            put(
                "system_instruction",
                JSONObject().put("parts", JSONArray().put(JSONObject().put("text", systemPrompt)))
            )
            put(
                "contents",
                JSONArray().put(
                    JSONObject().apply {
                        put("role", "user")
                        put("parts", JSONArray().put(JSONObject().put("text", userPrompt)))
                    }
                )
            )
            put("generationConfig", genCfg)
        }.toString()
    }

    private fun extractTextFromDirectGeminiResponse(rawBody: String): String {
        val root = runCatching { JSONObject(rawBody) }.getOrNull() ?: return rawBody
        val candidates = root.optJSONArray("candidates") ?: return rawBody
        if (candidates.length() == 0) return rawBody
        val parts = candidates.optJSONObject(0)
            ?.optJSONObject("content")
            ?.optJSONArray("parts")
            ?: return rawBody
        val sb = StringBuilder()
        for (i in 0 until parts.length()) {
            val partText = parts.optJSONObject(i)?.optString("text")
            if (!partText.isNullOrBlank()) {
                sb.append(partText)
            }
        }
        return sb.toString().ifBlank { rawBody }
    }

    private suspend fun attemptCustomProvider(
        provider: CustomAiProviderConfig,
        promptText: String,
        cachedModels: List<ProviderModelOption>,
        onStatusUpdate: (String) -> Unit,
        failureSummaries: MutableList<String>
    ): FailoverCompletionResult? {
        val url = provider.fullEndpointUrl()
        if (!url.startsWith("http://", ignoreCase = true) && !url.startsWith("https://", ignoreCase = true)) {
            failureSummaries.add("${provider.name}: invalid base URL")
            return null
        }

        val candidateModels = buildCandidateModelsForProvider(provider, cachedModels)
        val totalKeys = provider.apiKeys.size
        if (totalKeys == 0) {
            failureSummaries.add("${provider.name}: 0 API keys")
            return null
        }

        val isOpenRouter = provider.baseUrl.contains("openrouter.ai", ignoreCase = true)
        val schemaHint = """
            Return ONLY a valid JSON object matching:
            {
              "action": "READ_FILES | WRITE_FILE | APPEND_FILE | RUN_PYTHON_SCRIPT | SYNC_AND_BUILD_MODEL | TRAIN_AND_EVALUATE | COMPLETE_TODO | SAVE_REPORT | CODE_SNIPPET | FINAL_REPLY",
              "thought": "short reasoning",
              "set_todos": ["optional step list only on step 1"] or null,
              "completed_todo_ids": [1] or null,
              "paths_to_read": ["relative/path"] or null,
              "target_path": "relative/path" or null,
              "file_content": "string or null",
              "train_params": {"config_path": "...", "model_path": "...", "train_dataset": "...", "val_dataset": "...", "epochs": 30, "learning_rate": 0.03, "batch_size": 16, "hidden_dim": 32, "notes": "..."} or null,
              "reply": "clear markdown/plain summary"
            }
        """.trimIndent()
        val fullSystemPrompt = "$agentSystemInstructionText\n\n$schemaHint"

        for ((modelIdx, modelId) in candidateModels.withIndex()) {
            currentCoroutineContext().ensureActive()
            if (modelIdx > 0) {
                onStatusUpdate("Failover: trying ${provider.name} model $modelId...")
            }

            var modelRejectedGlobally = false
            for (keyAttempt in 1..totalKeys) {
                currentCoroutineContext().ensureActive()
                val allocated = providerStore.nextRoundRobinKey(provider.id) ?: break
                onStatusUpdate(
                    "Calling ${provider.name} ($modelId • key #${allocated.slotNumber}/${allocated.totalKeys})..."
                )

                var includeJsonFormat = provider.wireFormat == AiWireFormat.OPENAI &&
                    !modelId.equals("openrouter/free", ignoreCase = true)

                try {
                    val textResponse = withTimeout(CUSTOM_TIMEOUT_MS) {
                        var parsedResult: String? = null
                        for (formatTry in 0..1) {
                            val requestBodyJson = buildCustomRequestJson(
                                provider = provider,
                                modelName = modelId,
                                systemPrompt = fullSystemPrompt,
                                userPrompt = promptText,
                                includeResponseFormat = includeJsonFormat
                            )

                            val reqBuilder = Request.Builder()
                                .url(url)
                                .post(requestBodyJson.toRequestBody("application/json; charset=utf-8".toMediaType()))
                                .header("Content-Type", "application/json")

                            val headerValue = if (provider.useBearerPrefix) "Bearer ${allocated.key}" else allocated.key
                            reqBuilder.header(provider.authHeaderName.ifBlank { "Authorization" }, headerValue)

                            if (provider.wireFormat == AiWireFormat.ANTHROPIC) {
                                reqBuilder.header("anthropic-version", "2023-06-01")
                            }
                            if (isOpenRouter) {
                                reqBuilder.header("HTTP-Referer", "https://execulab.android")
                                reqBuilder.header("X-Title", "ExecuLab")
                            }

                            var retryWithoutFormat = false
                            httpClient.newCall(reqBuilder.build()).execute().use { resp ->
                                val respBody = resp.body?.string().orEmpty()
                                if (!resp.isSuccessful) {
                                    val code = resp.code
                                    val snippet = respBody.take(240).ifBlank { resp.message }
                                    if (formatTry == 0 && includeJsonFormat && code == 400 &&
                                        (snippet.contains("response_format", ignoreCase = true) ||
                                            snippet.contains("json_object", ignoreCase = true))
                                    ) {
                                        includeJsonFormat = false
                                        retryWithoutFormat = true
                                    } else {
                                        val isModelSpecificError = (code == 400 || code == 404 || code == 422) &&
                                            (snippet.contains("model", ignoreCase = true) ||
                                                snippet.contains("not found", ignoreCase = true) ||
                                                snippet.contains("unsupported", ignoreCase = true))
                                        if (isModelSpecificError) {
                                            throw ModelUnavailableException("HTTP $code ($modelId): $snippet")
                                        }
                                        throw KeyAttemptFailedException("HTTP $code (key #${allocated.slotNumber}): $snippet")
                                    }
                                } else {
                                    parsedResult = extractAssistantTextFromCustomResponse(respBody)
                                }
                            }
                            if (!retryWithoutFormat) break
                        }
                        parsedResult
                    }

                    if (!textResponse.isNullOrBlank() && looksLikeStructuredJson(textResponse)) {
                        return FailoverCompletionResult(
                            rawJson = textResponse,
                            providerLabel = "${provider.name} ($modelId)"
                        )
                    } else {
                        failureSummaries.add("${provider.name}/$modelId key#${allocated.slotNumber}: invalid/empty JSON")
                    }
                } catch (e: TimeoutCancellationException) {
                    currentCoroutineContext().ensureActive()
                    failureSummaries.add("${provider.name}/$modelId key#${allocated.slotNumber}: timeout")
                } catch (e: CancellationException) {
                    throw e
                } catch (e: ModelUnavailableException) {
                    failureSummaries.add("${provider.name}/$modelId: ${e.message}")
                    modelRejectedGlobally = true
                    break
                } catch (e: Exception) {
                    failureSummaries.add("${provider.name}/$modelId key#${allocated.slotNumber}: ${e.message?.take(80)}")
                }
            }
            if (modelRejectedGlobally) {
                continue
            }
        }
        return null
    }

    private class ModelUnavailableException(message: String) : Exception(message)
    private class KeyAttemptFailedException(message: String) : Exception(message)

    private fun buildCandidateModelsForProvider(
        provider: CustomAiProviderConfig,
        cachedModels: List<ProviderModelOption>
    ): List<String> {
        val candidates = linkedSetOf<String>()
        if (provider.modelName.isNotBlank()) {
            candidates.add(provider.modelName.trim())
        }
        sortProviderModelsFreeFirst(cachedModels).take(4).forEach {
            if (it.id.isNotBlank()) candidates.add(it.id)
        }
        when {
            provider.baseUrl.contains("openrouter.ai", ignoreCase = true) -> {
                candidates.add("openrouter/free")
                candidates.add("meta-llama/llama-3.3-70b-instruct:free")
                candidates.add("google/gemma-3-27b-it:free")
            }
            provider.baseUrl.contains("nvidia.com", ignoreCase = true) -> {
                candidates.add("meta/llama-3.3-70b-instruct")
                candidates.add("mistralai/mistral-7b-instruct-v0.3")
            }
        }
        return candidates.take(4)
    }

    private fun looksLikeStructuredJson(raw: String): Boolean {
        val trimmed = raw.trim()
        val first = trimmed.indexOf('{')
        val last = trimmed.lastIndexOf('}')
        if (first < 0 || last <= first) return false
        return runCatching { JSONObject(trimmed.substring(first, last + 1)) }.isSuccess
    }

    private fun buildCustomRequestJson(
        provider: CustomAiProviderConfig,
        modelName: String,
        systemPrompt: String,
        userPrompt: String,
        includeResponseFormat: Boolean
    ): String {
        val root = JSONObject()
        root.put("model", modelName)
        when (provider.wireFormat) {
            AiWireFormat.ANTHROPIC -> {
                root.put("max_tokens", 4096)
                root.put("system", systemPrompt)
                root.put(
                    "messages",
                    JSONArray().put(
                        JSONObject().apply {
                            put("role", "user")
                            put("content", userPrompt)
                        }
                    )
                )
            }
            AiWireFormat.OPENAI -> {
                root.put("temperature", 0.2)
                if (includeResponseFormat) {
                    root.put("response_format", JSONObject().put("type", "json_object"))
                }
                root.put(
                    "messages",
                    JSONArray().apply {
                        put(JSONObject().put("role", "system").put("content", systemPrompt))
                        put(JSONObject().put("role", "user").put("content", userPrompt))
                    }
                )
            }
            AiWireFormat.CUSTOM -> {
                root.put("max_tokens", 4096)
                root.put("system", systemPrompt)
                root.put(
                    "messages",
                    JSONArray().apply {
                        put(JSONObject().put("role", "system").put("content", systemPrompt))
                        put(JSONObject().put("role", "user").put("content", userPrompt))
                    }
                )
            }
        }
        return root.toString()
    }

    private fun extractAssistantTextFromCustomResponse(rawBody: String): String {
        val json = runCatching { JSONObject(rawBody) }.getOrNull() ?: return rawBody
        val choices = json.optJSONArray("choices")
        if (choices != null && choices.length() > 0) {
            val firstChoice = choices.optJSONObject(0)
            val content = firstChoice?.optJSONObject("message")?.optString("content")
                ?: firstChoice?.optString("text")
            if (!content.isNullOrBlank()) return content
        }
        val contentArr = json.optJSONArray("content")
        if (contentArr != null && contentArr.length() > 0) {
            val sb = StringBuilder()
            for (i in 0 until contentArr.length()) {
                val block = contentArr.optJSONObject(i)
                val blockText = block?.optString("text")
                if (!blockText.isNullOrBlank()) sb.append(blockText)
            }
            if (sb.isNotBlank()) return sb.toString()
        }
        for (key in listOf("reply", "output", "text", "response", "message", "answer")) {
            val v = json.optString(key)
            if (v.isNotBlank()) return v
        }
        return rawBody
    }
}
