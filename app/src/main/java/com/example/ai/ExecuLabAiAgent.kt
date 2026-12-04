package com.example.ai

import android.util.Log
import com.example.ai.db.ChatMessageEntity
import com.example.engine.ExecuTorchNativeEngine
import com.example.workspace.WorkspaceFolder
import com.example.workspace.WorkspaceManager
import com.example.workspace.WorkspaceProject
import com.google.firebase.Firebase
import com.google.firebase.ai.GenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.Content
import com.google.firebase.ai.type.QuotaExceededException
import com.google.firebase.ai.type.RequestTimeoutException
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.ServerException
import com.google.firebase.ai.type.ThinkingLevel
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.generationConfig
import com.google.firebase.ai.type.thinkingConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.TimeUnit

data class AgentExecutionResult(
    val reply: String,
    val referencedFiles: List<String>,
    val actionType: String?,
    val targetPath: String?,
    val payloadContent: String?,
    val actionApplied: Boolean,
    val providerLabel: String
)

private data class ParsedAgentDecision(
    val action: String,
    val thought: String,
    val pathsToRead: List<String>,
    val targetPath: String?,
    val fileContent: String?,
    val reply: String
)

class ExecuLabAiAgent(
    private val workspaceManager: WorkspaceManager,
    private val providerStore: AiProviderStore
) {
    companion object {
        private const val TAG = "ExecuLabAiAgent"
        private const val MAX_AGENT_STEPS = 4
        private const val PRIMARY_TIMEOUT_MS = 25_000L
        private const val FALLBACK_TIMEOUT_MS = 35_000L

        private val TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:429|503|504)\\b")
        private val NON_TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:400|401|403)\\b")
        private val TRANSIENT_SERVER_ERROR_PHRASES = listOf(
            "unavailable",
            "overloaded",
            "high demand",
            "resource exhausted",
            "resource_exhausted",
            "quota",
            "rate limit",
            "too many requests",
            "deadline exceeded"
        )
    }

    private val httpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(55, TimeUnit.SECONDS)
            .writeTimeout(20, TimeUnit.SECONDS)
            .build()
    }

    private val agentStepSchema by lazy {
        Schema.obj(
            properties = mapOf(
                "action" to Schema.enumeration(
                    values = listOf("READ_FILES", "WRITE_FILE", "APPEND_FILE", "CODE_SNIPPET", "FINAL_REPLY"),
                    description = "Next agent action to perform inside the active project."
                ),
                "thought" to Schema.string(
                    description = "Brief reasoning noting which minimal files are needed and why."
                ),
                "paths_to_read" to Schema.array(
                    items = Schema.string(),
                    description = "Relative paths inside the project to inspect when action is READ_FILES. Never request unrelated files.",
                    nullable = true
                ),
                "target_path" to Schema.string(
                    description = "Relative target path inside the project (e.g. datasets/val_split.csv or scripts/custom_model.py).",
                    nullable = true
                ),
                "file_content" to Schema.string(
                    description = "Full file text (for WRITE_FILE / CODE_SNIPPET) or new CSV rows only without repeated header (for APPEND_FILE).",
                    nullable = true
                ),
                "reply" to Schema.string(
                    description = "Clear user-facing explanation, summary, or direct code answer."
                )
            ),
            optionalProperties = listOf("thought", "paths_to_read", "target_path", "file_content")
        )
    }

    private val agentSystemInstructionText = """
        You are ExecuLab Copilot, an on-device ML & ExecuTorch agent operating inside ONE active isolated Android project directory.
        Core rules:
        1. STRICT SELECTIVE FILE ACCESS: You start with only a file manifest (paths + sizes + optional .pte dimensions), never full file contents.
           Only call READ_FILES when file contents are genuinely required AND missing from the user's prompt.
           - For dataset generation or appending rows: inspect ONLY relevant dataset CSV files (and configs JSON if model dimensions/classes are unclear). Do NOT inspect .py scripts unless the user explicitly asks about code or export scripts.
           - For coding help / explanations: inspect ONLY the specific script(s) or config referenced by the user or currently open in the editor. Never read unrelated datasets or files.
           - Never request the same file twice in a row.
        2. WORKSPACE CONFINEMENT & PATH CONSTANTS: Every file path you read or write MUST be a relative path inside the active project (e.g., datasets/val_split.csv, scripts/my_net.py, configs/pipeline.json).
           When generating Python or config snippets, prefer ExecuLab path constants (/proj/, /ex/, /sdcard/, ../) rather than hardcoded device-specific paths.
        3. ACTIONS:
           - READ_FILES: Request 1..3 strictly necessary relative paths in paths_to_read.
           - WRITE_FILE: Create or overwrite target_path with full valid file text in file_content (include CSV header when creating a new CSV).
           - APPEND_FILE: Append new rows/lines to an existing file target_path. For CSV datasets, provide ONLY new data rows in file_content (no duplicate header row).
           - CODE_SNIPPET: Return a reusable Python/JSON/YAML code snippet in file_content (and suggested target_path like scripts/new_model.py) without modifying disk files yet, plus explanation in reply.
           - FINAL_REPLY: Respond directly to the user with explanation/guidance in reply.
        4. DATASET QUALITY: Ensure CSV columns, feature count, numeric ranges, and class labels match existing project datasets and model input/output dimensions. Do not invent broken columns.
        5. Output strict JSON matching the schema without markdown wrappers around the outer JSON object.
    """.trimIndent()

    private fun buildAgentConfig(level: ThinkingLevel) = generationConfig {
        responseMimeType = "application/json"
        responseSchema = agentStepSchema
        maxOutputTokens = 8192
        thinkingConfig = thinkingConfig {
            thinkingLevel = level
        }
    }

    private val geminiModelCache = mutableMapOf<String, GenerativeModel>()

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

    private val fallbackGeminiModel: GenerativeModel by lazy {
        getOrCreateGeminiModel("gemini-3.5-flash-lite")
    }

    suspend fun runAgentTurn(
        project: WorkspaceProject,
        activeOpenRelativePath: String?,
        history: List<ChatMessageEntity>,
        userPrompt: String,
        activeProviderId: String,
        onStatusUpdate: (String) -> Unit
    ): AgentExecutionResult = withContext(Dispatchers.IO) {
        val manifest = buildProjectManifest(project)
        val inspectedFiles = linkedSetOf<String>()
        val alreadyRead = mutableSetOf<String>()
        val stepObservations = StringBuilder()

        val selectedCustomProvider = if (activeProviderId != AiProviderStore.FIREBASE_GEMINI_ID) {
            providerStore.listProviders().find { it.id == activeProviderId }
        } else {
            null
        }

        if (activeProviderId != AiProviderStore.FIREBASE_GEMINI_ID && selectedCustomProvider == null) {
            throw IllegalStateException("Selected custom provider no longer exists. Switch provider or re-configure it.")
        }

        val activeGeminiModel = providerStore.getActiveGeminiModel()
        val providerDisplay = selectedCustomProvider?.let { "${it.name} (${it.modelName})" }
            ?: "Gemini ($activeGeminiModel)"

        for (step in 1..MAX_AGENT_STEPS) {
            currentCoroutineContext().ensureActive()
            onStatusUpdate(
                if (step == 1) "Planning minimal project inspection via $providerDisplay..."
                else "Analyzing inspected context (step $step/$MAX_AGENT_STEPS)..."
            )

            val turnPrompt = buildAgentTurnPrompt(
                project = project,
                activeOpenRelativePath = activeOpenRelativePath,
                manifest = manifest,
                history = history,
                userPrompt = userPrompt,
                observations = stepObservations.toString(),
                stepNumber = step,
                mustFinalize = step == MAX_AGENT_STEPS
            )

            val rawJson = if (selectedCustomProvider == null) {
                callFirebaseGeminiStructured(activeGeminiModel, turnPrompt)
            } else {
                callCustomProviderRoundRobin(selectedCustomProvider, turnPrompt, onStatusUpdate)
            }

            val decision = parseAgentDecision(rawJson)

            when (decision.action) {
                "READ_FILES" -> {
                    val requested = decision.pathsToRead
                        .map { normalizeRelativePath(it) }
                        .filter { it.isNotBlank() && it !in alreadyRead }
                        .take(3)

                    if (requested.isEmpty() || step == MAX_AGENT_STEPS) {
                        return@withContext AgentExecutionResult(
                            reply = decision.reply.ifBlank {
                                "Completed inspection without additional file changes."
                            },
                            referencedFiles = inspectedFiles.toList(),
                            actionType = null,
                            targetPath = null,
                            payloadContent = null,
                            actionApplied = false,
                            providerLabel = providerDisplay
                        )
                    }

                    onStatusUpdate("Reading ${requested.joinToString(", ")}...")
                    requested.forEach { relPath ->
                        alreadyRead.add(relPath)
                        val preview = readSelectiveProjectFile(project, relPath)
                        if (!preview.startsWith("[ERROR")) {
                            inspectedFiles.add(relPath)
                        }
                        stepObservations.append("\n--- FILE: $relPath ---\n")
                        stepObservations.append(preview)
                        stepObservations.append("\n--- END FILE: $relPath ---\n")
                    }
                }

                "WRITE_FILE" -> {
                    val relTarget = normalizeRelativePath(decision.targetPath.orEmpty())
                    val body = decision.fileContent.orEmpty()
                    if (relTarget.isBlank() || body.isBlank()) {
                        return@withContext AgentExecutionResult(
                            reply = decision.reply.ifBlank { "Agent returned incomplete file write specification." },
                            referencedFiles = inspectedFiles.toList(),
                            actionType = "CODE_SNIPPET",
                            targetPath = relTarget.ifBlank { null },
                            payloadContent = body.ifBlank { null },
                            actionApplied = false,
                            providerLabel = providerDisplay
                        )
                    }

                    onStatusUpdate("Writing $relTarget...")
                    val writtenRel = writeConfinedFile(project, relTarget, body, appendMode = false)
                    inspectedFiles.add(writtenRel)
                    return@withContext AgentExecutionResult(
                        reply = decision.reply.ifBlank { "Created `$writtenRel` in project `${project.name}`." },
                        referencedFiles = inspectedFiles.toList(),
                        actionType = "WRITE_FILE",
                        targetPath = writtenRel,
                        payloadContent = body,
                        actionApplied = true,
                        providerLabel = providerDisplay
                    )
                }

                "APPEND_FILE" -> {
                    val relTarget = normalizeRelativePath(decision.targetPath.orEmpty())
                    val rows = decision.fileContent.orEmpty()
                    if (relTarget.isBlank() || rows.isBlank()) {
                        return@withContext AgentExecutionResult(
                            reply = decision.reply.ifBlank { "Agent returned empty append payload." },
                            referencedFiles = inspectedFiles.toList(),
                            actionType = null,
                            targetPath = null,
                            payloadContent = null,
                            actionApplied = false,
                            providerLabel = providerDisplay
                        )
                    }

                    onStatusUpdate("Appending rows to $relTarget...")
                    val updatedRel = writeConfinedFile(project, relTarget, rows, appendMode = true)
                    inspectedFiles.add(updatedRel)
                    return@withContext AgentExecutionResult(
                        reply = decision.reply.ifBlank { "Appended new entries to `$updatedRel`." },
                        referencedFiles = inspectedFiles.toList(),
                        actionType = "APPEND_FILE",
                        targetPath = updatedRel,
                        payloadContent = rows,
                        actionApplied = true,
                        providerLabel = providerDisplay
                    )
                }

                "CODE_SNIPPET" -> {
                    val suggested = decision.targetPath?.let { normalizeRelativePath(it) }?.ifBlank { null }
                    return@withContext AgentExecutionResult(
                        reply = decision.reply.ifBlank { "Generated code snippet." },
                        referencedFiles = inspectedFiles.toList(),
                        actionType = "CODE_SNIPPET",
                        targetPath = suggested,
                        payloadContent = decision.fileContent?.takeIf { it.isNotBlank() },
                        actionApplied = false,
                        providerLabel = providerDisplay
                    )
                }

                else -> {
                    return@withContext AgentExecutionResult(
                        reply = decision.reply.ifBlank { "Done." },
                        referencedFiles = inspectedFiles.toList(),
                        actionType = null,
                        targetPath = null,
                        payloadContent = null,
                        actionApplied = false,
                        providerLabel = providerDisplay
                    )
                }
            }
        }

        AgentExecutionResult(
            reply = "Reached maximum inspection steps without a final answer. Try refining your prompt.",
            referencedFiles = inspectedFiles.toList(),
            actionType = null,
            targetPath = null,
            payloadContent = null,
            actionApplied = false,
            providerLabel = providerDisplay
        )
    }

    suspend fun fetchAvailableModels(activeProviderId: String): List<ProviderModelOption> =
        withContext(Dispatchers.IO) {
            if (activeProviderId == AiProviderStore.FIREBASE_GEMINI_ID) {
                return@withContext sortProviderModelsFreeFirst(AiProviderStore.supportedGeminiModels())
            }

            val provider = providerStore.listProviders().find { it.id == activeProviderId }
                ?: throw IllegalStateException("Selected custom provider not found.")

            val modelsUrl = provider.modelsEndpointUrl()
            if (!modelsUrl.startsWith("http://", ignoreCase = true) &&
                !modelsUrl.startsWith("https://", ignoreCase = true)
            ) {
                throw IllegalArgumentException("Provider '${provider.name}' needs a valid http(s) Base URL.")
            }

            val reqBuilder = Request.Builder()
                .url(modelsUrl)
                .get()
                .header("Accept", "application/json")

            val firstKey = provider.apiKeys.firstOrNull()
            if (!firstKey.isNullOrBlank()) {
                val headerValue = if (provider.useBearerPrefix) "Bearer $firstKey" else firstKey
                reqBuilder.header(provider.authHeaderName.ifBlank { "Authorization" }, headerValue)
            }
            if (provider.wireFormat == AiWireFormat.ANTHROPIC) {
                reqBuilder.header("anthropic-version", "2023-06-01")
            }
            if (provider.baseUrl.contains("openrouter.ai", ignoreCase = true)) {
                reqBuilder.header("HTTP-Referer", "https://execulab.android")
                reqBuilder.header("X-Title", "ExecuLab")
            }

            val rawBody = withTimeout(20_000L) {
                httpClient.newCall(reqBuilder.build()).execute().use { resp ->
                    val body = resp.body?.string().orEmpty()
                    if (!resp.isSuccessful) {
                        if ((resp.code == 401 || resp.code == 403) && firstKey.isNullOrBlank()) {
                            throw IllegalStateException(
                                "${provider.name} requires an API key to fetch models. Tap '${provider.name}' in the provider panel to add your key."
                            )
                        }
                        val snippet = body.take(240).ifBlank { resp.message }
                        throw IllegalStateException("HTTP ${resp.code} fetching models from ${provider.name}: $snippet")
                    }
                    body
                }
            }

            val parsed = parseModelsCatalogJson(rawBody)
            if (parsed.isEmpty()) {
                throw IllegalStateException("No models returned by ${provider.modelsEndpointUrl()}.")
            }
            sortProviderModelsFreeFirst(parsed)
        }

    private fun parseModelsCatalogJson(rawBody: String): List<ProviderModelOption> {
        val trimmed = rawBody.trim()
        if (trimmed.isEmpty()) return emptyList()

        val array: JSONArray = when {
            trimmed.startsWith("[") -> runCatching { JSONArray(trimmed) }.getOrNull() ?: JSONArray()
            else -> {
                val root = runCatching { JSONObject(trimmed) }.getOrNull() ?: return emptyList()
                root.optJSONArray("data")
                    ?: root.optJSONArray("models")
                    ?: root.optJSONArray("items")
                    ?: JSONArray()
            }
        }

        val results = mutableListOf<ProviderModelOption>()
        for (i in 0 until array.length()) {
            when (val item = array.opt(i)) {
                is String -> {
                    val id = item.trim()
                    if (id.isNotEmpty()) {
                        results.add(ProviderModelOption(id = id, displayName = id))
                    }
                }
                is JSONObject -> {
                    val id = item.optString("id").ifBlank { item.optString("name") }.trim()
                    if (id.isNotEmpty()) {
                        val display = item.optString("display_name")
                            .ifBlank { item.optString("name") }
                            .ifBlank { id }
                            .trim()
                        val ctx = item.optInt("context_length", 0).takeIf { it > 0 }
                            ?: item.optInt("max_model_len", 0).takeIf { it > 0 }
                        results.add(
                            ProviderModelOption(
                                id = id,
                                displayName = display,
                                contextLength = ctx
                            )
                        )
                    }
                }
            }
        }
        return results
    }

    private suspend fun callFirebaseGeminiStructured(
        primaryModelName: String,
        promptText: String
    ): String {
        val primaryModel = getOrCreateGeminiModel(primaryModelName)
        return runWithFallback(primaryModel, primaryModelName) { model ->
            val buffer = StringBuilder()
            model.generateContentStream(promptText).collect { chunk ->
                val delta = chunk.text
                if (!delta.isNullOrEmpty()) {
                    buffer.append(delta)
                }
            }
            val result = buffer.toString()
            if (result.isBlank()) {
                throw IllegalStateException("Gemini returned an empty response.")
            }
            result
        }
    }

    private suspend fun <T> runWithFallback(
        primaryModel: GenerativeModel,
        primaryModelName: String,
        block: suspend (GenerativeModel) -> T
    ): T {
        try {
            return withTimeout(PRIMARY_TIMEOUT_MS) { block(primaryModel) }
        } catch (e: TimeoutCancellationException) {
            currentCoroutineContext().ensureActive()
            Log.w(TAG, "Primary $primaryModelName timed out after ${PRIMARY_TIMEOUT_MS}ms; failing over", e)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (!isTransientAiFailure(e)) {
                throw e
            }
            Log.w(TAG, "Primary $primaryModelName hit transient failure; failing over", e)
        }
        return withTimeout(FALLBACK_TIMEOUT_MS) { block(fallbackGeminiModel) }
    }

    private fun isTransientAiFailure(e: Exception): Boolean {
        if (e is RequestTimeoutException || e is QuotaExceededException) {
            return true
        }
        if (e is ServerException) {
            val message = e.message.orEmpty().lowercase()
            if ("app check" in message || NON_TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message)) {
                return false
            }
            return TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message) ||
                TRANSIENT_SERVER_ERROR_PHRASES.any { it in message }
        }
        return false
    }

    private suspend fun callCustomProviderRoundRobin(
        provider: CustomAiProviderConfig,
        userTurnPrompt: String,
        onStatusUpdate: (String) -> Unit
    ): String {
        val url = provider.fullEndpointUrl()
        if (!url.startsWith("http://", ignoreCase = true) && !url.startsWith("https://", ignoreCase = true)) {
            throw IllegalArgumentException("Custom provider '${provider.name}' needs a valid http(s) base URL.")
        }
        if (provider.apiKeys.isEmpty()) {
            throw IllegalStateException(
                "${provider.name} has no API key configured yet. Tap the provider badge at the top right to add your API key(s)."
            )
        }
        if (provider.modelName.isBlank()) {
            throw IllegalStateException("Custom provider '${provider.name}' requires a model name.")
        }

        val maxAttempts = minOf(provider.apiKeys.size, 3)
        var lastError: Exception? = null
        val isOpenRouter = provider.baseUrl.contains("openrouter.ai", ignoreCase = true)

        for (attempt in 1..maxAttempts) {
            currentCoroutineContext().ensureActive()
            val allocated = providerStore.nextRoundRobinKey(provider.id)
                ?: throw IllegalStateException("No API keys available for '${provider.name}'.")

            onStatusUpdate("Calling ${provider.name} (round-robin key #${allocated.slotNumber}/${allocated.totalKeys})...")

            val schemaHint = """
                Return ONLY a valid JSON object matching:
                {
                  "action": "READ_FILES | WRITE_FILE | APPEND_FILE | CODE_SNIPPET | FINAL_REPLY",
                  "thought": "short internal reason",
                  "paths_to_read": ["relative/path"] or null,
                  "target_path": "relative/path" or null,
                  "file_content": "string or null",
                  "reply": "clear markdown/plain answer for user"
                }
            """.trimIndent()

            val fullSystemPrompt = "$agentSystemInstructionText\n\n$schemaHint"
            var includeJsonFormat = provider.wireFormat == AiWireFormat.OPENAI &&
                !provider.modelName.equals("openrouter/free", ignoreCase = true)

            try {
                val response = withTimeout(45_000L) {
                    var parsedResult: String? = null
                    for (formatTry in 0..1) {
                        val requestBodyJson = buildCustomRequestJson(
                            provider = provider,
                            systemPrompt = fullSystemPrompt,
                            userPrompt = userTurnPrompt,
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
                                val snippet = respBody.take(300).ifBlank { resp.message }
                                if (formatTry == 0 && includeJsonFormat && code == 400 &&
                                    (snippet.contains("response_format", ignoreCase = true) ||
                                        snippet.contains("json_object", ignoreCase = true))
                                ) {
                                    includeJsonFormat = false
                                    retryWithoutFormat = true
                                } else {
                                    val msg = "HTTP $code from ${provider.name} (key #${allocated.slotNumber}): $snippet"
                                    if (code == 401 || code == 403 || code == 429 || code in 500..504) {
                                        throw RetryableCustomKeyException(msg)
                                    } else {
                                        throw IllegalStateException(msg)
                                    }
                                }
                            } else {
                                parsedResult = extractAssistantTextFromCustomResponse(provider.wireFormat, respBody)
                            }
                        }
                        if (!retryWithoutFormat) break
                    }
                    parsedResult ?: throw IllegalStateException("Empty response from ${provider.name}.")
                }
                return response
            } catch (e: RetryableCustomKeyException) {
                Log.w(TAG, "Attempt $attempt/${maxAttempts} failed for ${provider.name}: ${e.message}")
                lastError = e
            }
        }

        throw lastError ?: IllegalStateException("All configured API keys failed for ${provider.name}.")
    }

    private class RetryableCustomKeyException(message: String) : Exception(message)

    private fun buildCustomRequestJson(
        provider: CustomAiProviderConfig,
        systemPrompt: String,
        userPrompt: String,
        includeResponseFormat: Boolean = true
    ): String {
        val root = JSONObject()
        root.put("model", provider.modelName)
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
                    root.put(
                        "response_format",
                        JSONObject().put("type", "json_object")
                    )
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

    private fun extractAssistantTextFromCustomResponse(
        format: AiWireFormat,
        rawBody: String
    ): String {
        val json = runCatching { JSONObject(rawBody) }.getOrNull() ?: return rawBody

        // OpenAI format: choices[0].message.content
        val choices = json.optJSONArray("choices")
        if (choices != null && choices.length() > 0) {
            val firstChoice = choices.optJSONObject(0)
            val content = firstChoice?.optJSONObject("message")?.optString("content")
                ?: firstChoice?.optString("text")
            if (!content.isNullOrBlank()) return content
        }

        // Anthropic / custom Messages API format: content[0].text
        val contentArr = json.optJSONArray("content")
        if (contentArr != null && contentArr.length() > 0) {
            val sb = StringBuilder()
            for (i in 0 until contentArr.length()) {
                val block = contentArr.optJSONObject(i)
                val blockText = block?.optString("text")
                if (!blockText.isNullOrBlank()) {
                    sb.append(blockText)
                }
            }
            if (sb.isNotBlank()) return sb.toString()
        }

        // Generic JSON fallback fields
        for (key in listOf("reply", "output", "text", "response", "message", "answer")) {
            val v = json.optString(key)
            if (v.isNotBlank()) return v
        }
        return rawBody
    }

    private fun parseAgentDecision(rawText: String): ParsedAgentDecision {
        val cleaned = rawText.trim()
        val candidateJson = runCatching { JSONObject(cleaned) }.getOrNull()
            ?: run {
                val firstBrace = cleaned.indexOf('{')
                val lastBrace = cleaned.lastIndexOf('}')
                if (firstBrace >= 0 && lastBrace > firstBrace) {
                    runCatching { JSONObject(cleaned.substring(firstBrace, lastBrace + 1)) }.getOrNull()
                } else {
                    null
                }
            }

        if (candidateJson == null) {
            return ParsedAgentDecision(
                action = "FINAL_REPLY",
                thought = "",
                pathsToRead = emptyList(),
                targetPath = null,
                fileContent = null,
                reply = cleaned
            )
        }

        val pathsArr = candidateJson.optJSONArray("paths_to_read")
        val pathsList = mutableListOf<String>()
        if (pathsArr != null) {
            for (i in 0 until pathsArr.length()) {
                val p = pathsArr.optString(i).trim()
                if (p.isNotEmpty() && p != "null") pathsList.add(p)
            }
        }

        val actionRaw = candidateJson.optString("action", "FINAL_REPLY").trim().uppercase()
        val validActions = setOf("READ_FILES", "WRITE_FILE", "APPEND_FILE", "CODE_SNIPPET", "FINAL_REPLY")
        val action = if (actionRaw in validActions) actionRaw else "FINAL_REPLY"

        fun optNullableString(key: String): String? {
            if (!candidateJson.has(key) || candidateJson.isNull(key)) return null
            val v = candidateJson.optString(key)
            return if (v.isBlank() || v == "null") null else v
        }

        return ParsedAgentDecision(
            action = action,
            thought = candidateJson.optString("thought", ""),
            pathsToRead = pathsList,
            targetPath = optNullableString("target_path"),
            fileContent = optNullableString("file_content"),
            reply = candidateJson.optString("reply", "").ifBlank {
                candidateJson.optString("thought", "")
            }
        )
    }

    private fun buildProjectManifest(project: WorkspaceProject): String {
        val files = workspaceManager.listAllFilesInProject(project)
        val lines = mutableListOf<String>()
        lines.add("Active Project: ${project.name}")
        lines.add("Path Constants: /ex/ -> ${workspaceManager.getWorkspaceRoot().absolutePath}, /proj/ -> ${project.dir.absolutePath}, /${project.name}/ -> ${project.dir.absolutePath}, ../ supported cleanly")
        if (files.isEmpty()) {
            lines.add("Files: (empty project)")
        } else {
            lines.add("Project Files Manifest (paths only; read ONLY if necessary):")
            val projRootCanonical = project.dir.canonicalPath.trimEnd('/') + "/"
            files.forEach { wf ->
                val rel = wf.file.canonicalPath.removePrefix(projRootCanonical)
                val extra = if (wf.isModelContainer && wf.name.endsWith(".pte", ignoreCase = true)) {
                    val meta = runCatching { ExecuTorchNativeEngine.loadModelFile(wf.file.absolutePath) }.getOrNull()
                    if (meta != null) {
                        " [${if (meta.isTrainable) "ET12 Trainable" else "Inference .pte"} | in=${meta.inputDim}, hidden=${meta.hiddenDim}, out=${meta.outputDim}, layers=${meta.layers.size}]"
                    } else ""
                } else {
                    ""
                }
                lines.add(" - $rel (${wf.sizeBytes} bytes)$extra")
            }
        }
        return lines.joinToString("\n")
    }

    private fun buildAgentTurnPrompt(
        project: WorkspaceProject,
        activeOpenRelativePath: String?,
        manifest: String,
        history: List<ChatMessageEntity>,
        userPrompt: String,
        observations: String,
        stepNumber: Int,
        mustFinalize: Boolean
    ): String {
        val sb = StringBuilder()
        sb.appendLine(manifest)
        if (!activeOpenRelativePath.isNullOrBlank()) {
            sb.appendLine("Currently open editor file: $activeOpenRelativePath")
        }

        val recentHistory = history.takeLast(8)
        if (recentHistory.isNotEmpty()) {
            sb.appendLine("\nRecent Session Conversation:")
            recentHistory.forEach { msg ->
                val roleLabel = if (msg.role == "user") "User" else "Assistant"
                sb.appendLine("$roleLabel: ${msg.content.take(500)}")
            }
        }

        sb.appendLine("\nCurrent User Request:\n$userPrompt")

        if (observations.isNotBlank()) {
            sb.appendLine("\nSelectively Inspected File Contents:")
            sb.appendLine(observations)
        }

        if (mustFinalize) {
            sb.appendLine("\nFINAL STEP ($stepNumber/$MAX_AGENT_STEPS): Do NOT choose READ_FILES. Return WRITE_FILE, APPEND_FILE, CODE_SNIPPET, or FINAL_REPLY now.")
        } else {
            sb.appendLine("\nStep $stepNumber/$MAX_AGENT_STEPS: Decide the next action JSON. Only call READ_FILES if strictly needed for this exact request.")
        }
        return sb.toString()
    }

    private fun normalizeRelativePath(raw: String): String {
        var cleaned = raw.trim().replace('\\', '/')
        if (cleaned.startsWith("/proj/")) cleaned = cleaned.removePrefix("/proj/")
        cleaned = cleaned.trimStart('/')
        return cleaned
    }

    private fun resolveInsideProject(project: WorkspaceProject, relPath: String): File? {
        if (relPath.isBlank()) return null
        val rootCanonical = project.dir.canonicalFile
        val candidate = File(rootCanonical, relPath).canonicalFile
        val rootPrefix = rootCanonical.path.trimEnd('/') + File.separator
        if (candidate.path != rootCanonical.path && !candidate.path.startsWith(rootPrefix)) {
            return null
        }
        return candidate
    }

    private fun readSelectiveProjectFile(project: WorkspaceProject, relPath: String): String {
        val target = resolveInsideProject(project, relPath)
            ?: return "[ERROR: Path '$relPath' is outside active project '${project.name}'.]"
        if (!target.exists() || !target.isFile) {
            return "[ERROR: File '$relPath' does not exist in '${project.name}'.]"
        }

        val lower = target.name.lowercase()
        if (lower.endsWith(".pte") || lower.endsWith(".bin") || lower.endsWith(".pt") || lower.endsWith(".onnx")) {
            val meta = runCatching { ExecuTorchNativeEngine.loadModelFile(target.absolutePath) }.getOrNull()
            return if (meta != null) {
                "Binary Model Metadata ($relPath): format=${meta.containerFormat}, trainable=${meta.isTrainable}, inputDim=${meta.inputDim}, hiddenDim=${meta.hiddenDim}, outputDim=${meta.outputDim}, layers=${meta.layers.size}, delegates=${meta.detectedDelegates.joinToString("+").ifBlank { "CPU" }}, size=${target.length()} bytes"
            } else {
                "[Binary model file ($relPath), ${target.length()} bytes]"
            }
        }

        return try {
            val lines = target.readLines()
            if (lower.endsWith(".csv")) {
                if (lines.size <= 45) {
                    lines.joinToString("\n")
                } else {
                    val head = lines.take(25).joinToString("\n")
                    val tail = lines.takeLast(10).joinToString("\n")
                    "$head\n... (${lines.size - 35} middle rows omitted, total lines=${lines.size}) ...\n$tail"
                }
            } else {
                val joined = lines.take(220).joinToString("\n")
                val clipped = if (joined.length > 9000) joined.take(9000) + "\n... [truncated]" else joined
                if (lines.size > 220) "$clipped\n... (${lines.size - 220} more lines)" else clipped
            }
        } catch (e: Exception) {
            "[ERROR reading $relPath: ${e.message}]"
        }
    }

    private fun writeConfinedFile(
        project: WorkspaceProject,
        relPath: String,
        content: String,
        appendMode: Boolean
    ): String {
        val normalizedRel = if (!relPath.contains('/')) {
            val folder = workspaceManager.inferFolderForFileName(relPath)
            "${folder.dirName}/$relPath"
        } else {
            relPath
        }

        val target = resolveInsideProject(project, normalizedRel)
            ?: throw SecurityException("Refusing to write outside active project '${project.name}': $normalizedRel")

        val lower = target.name.lowercase()
        if (lower.endsWith(".pte") || lower.endsWith(".bin") || lower.endsWith(".so")) {
            throw IllegalArgumentException("AI agent cannot directly overwrite binary container '${target.name}'.")
        }

        target.parentFile?.let { parent ->
            if (!parent.exists()) parent.mkdirs()
        }

        if (appendMode && target.exists() && target.length() > 0L) {
            val existingText = target.readText()
            var payload = content.trimStart('\r', '\n')
            if (lower.endsWith(".csv")) {
                val existingHeader = existingText.lineSequence().firstOrNull { it.isNotBlank() }?.trim()
                val incomingLines = payload.lines().filter { it.isNotBlank() }
                val strippedLines = if (existingHeader != null &&
                    incomingLines.firstOrNull()?.trim().equals(existingHeader, ignoreCase = true)
                ) {
                    incomingLines.drop(1)
                } else {
                    incomingLines
                }
                payload = strippedLines.joinToString("\n")
            }
            if (payload.isNotBlank()) {
                val separator = if (existingText.endsWith("\n")) "" else "\n"
                target.writeText(existingText + separator + payload + "\n")
            }
        } else {
            val normalizedText = if (content.endsWith("\n")) content else "$content\n"
            target.writeText(normalizedText)
        }

        val projRootCanonical = project.dir.canonicalPath.trimEnd('/') + "/"
        return target.canonicalPath.removePrefix(projRootCanonical)
    }
}
