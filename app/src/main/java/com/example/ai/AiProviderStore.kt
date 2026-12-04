package com.example.ai

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

enum class AiWireFormat(val displayName: String, val defaultEndpoint: String, val defaultAuthHeader: String) {
    OPENAI("OpenAI Compatible", "/v1/chat/completions", "Authorization"),
    ANTHROPIC("Anthropic Messages", "/v1/messages", "x-api-key"),
    CUSTOM("Custom JSON Endpoint", "/messages", "Authorization")
}

data class ProviderModelOption(
    val id: String,
    val displayName: String = id,
    val isFree: Boolean = id.contains("free", ignoreCase = true) || displayName.contains("free", ignoreCase = true),
    val contextLength: Int? = null
)

fun sortProviderModelsFreeFirst(models: List<ProviderModelOption>): List<ProviderModelOption> {
    return models
        .distinctBy { it.id }
        .sortedWith(
            compareBy<ProviderModelOption> {
                val hasFreeWord = it.id.contains("free", ignoreCase = true) ||
                    it.displayName.contains("free", ignoreCase = true)
                if (hasFreeWord) 0 else 1
            }.thenBy { it.id.lowercase() }
        )
}

data class CustomAiProviderConfig(
    val id: String = UUID.randomUUID().toString(),
    val name: String,
    val wireFormat: AiWireFormat,
    val baseUrl: String,
    val endpointPath: String,
    val modelName: String,
    val authHeaderName: String,
    val useBearerPrefix: Boolean = true,
    val apiKeys: List<String>,
    val nextKeyIndex: Int = 0,
    val isBuiltIn: Boolean = false
) {
    fun fullEndpointUrl(): String {
        val base = baseUrl.trim().trimEnd('/')
        val path = endpointPath.trim().let { if (it.isEmpty()) "" else if (it.startsWith("/")) it else "/$it" }
        return "$base$path"
    }

    fun modelsEndpointUrl(): String {
        val base = baseUrl.trim().trimEnd('/')
        val path = endpointPath.trim()
        return when {
            path.endsWith("/chat/completions") -> "$base${path.removeSuffix("/chat/completions")}/models"
            path.endsWith("/completions") -> "$base${path.removeSuffix("/completions")}/models"
            path.endsWith("/messages") -> "$base${path.removeSuffix("/messages")}/models"
            base.endsWith("/v1") -> "$base/models"
            else -> "$base/v1/models"
        }
    }
}

data class AllocatedApiKey(
    val key: String,
    val slotNumber: Int,
    val totalKeys: Int
)

class AiProviderStore(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val lock = Any()

    companion object {
        private const val PREFS_NAME = "execulab_ai_providers"
        private const val KEY_PROVIDERS_JSON = "custom_providers_json"
        private const val KEY_ACTIVE_PROVIDER_ID = "active_provider_id"
        private const val KEY_ACTIVE_GEMINI_MODEL = "active_gemini_model"
        private const val KEY_BUILTINS_SEEDED_V1 = "builtins_seeded_v1"
        private const val KEY_GEMINI_API_KEYS_JSON = "built_in_gemini_api_keys_json"
        private const val KEY_GEMINI_NEXT_KEY_INDEX = "built_in_gemini_next_key_index"
        const val FIREBASE_GEMINI_ID = "firebase_gemini_default"
        const val DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
        const val DEFAULT_GEMINI_API_KEY_MODEL = "gemini-2.5-flash"
        const val BUILTIN_OPENROUTER_ID = "builtin_openrouter"
        const val BUILTIN_NVIDIA_ID = "builtin_nvidia"

        val FIREBASE_PREVIEW_GEMINI_MODELS = setOf(
            "gemini-4-hydrogen",
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-4-argon"
        )

        fun directGeminiApiModels(): List<ProviderModelOption> = listOf(
            ProviderModelOption(
                id = "gemini-2.5-flash",
                displayName = "Gemini 2.5 Flash (API Key Default)",
                isFree = false
            ),
            ProviderModelOption(
                id = "gemini-2.5-flash-lite",
                displayName = "Gemini 2.5 Flash-Lite (Fast API Key)",
                isFree = false
            ),
            ProviderModelOption(
                id = "gemini-2.5-pro",
                displayName = "Gemini 2.5 Pro (API Key)",
                isFree = false
            ),
            ProviderModelOption(
                id = "gemini-2.0-flash",
                displayName = "Gemini 2.0 Flash (API Key)",
                isFree = false
            )
        )

        fun supportedGeminiModels(hasApiKeys: Boolean = false): List<ProviderModelOption> {
            val firebaseModels = listOf(
                ProviderModelOption(
                    id = "gemini-4-hydrogen",
                    displayName = "Gemini 4 Hydrogen (Firebase • Thinking LOW)",
                    isFree = false
                ),
                ProviderModelOption(
                    id = "gemini-3.5-flash-lite",
                    displayName = "Gemini 3.5 Flash-Lite (Firebase • Thinking MINIMAL)",
                    isFree = false
                ),
                ProviderModelOption(
                    id = "gemini-3.8-flash",
                    displayName = "Gemini 3.8 Flash (Firebase • Thinking LOW)",
                    isFree = false
                ),
                ProviderModelOption(
                    id = "gemini-4-argon",
                    displayName = "Gemini 4 Argon (Firebase • Deep Reasoning)",
                    isFree = false
                )
            )
            return if (hasApiKeys) {
                directGeminiApiModels() + firebaseModels
            } else {
                firebaseModels + directGeminiApiModels()
            }
        }

        fun openRouterDefaultConfig(): CustomAiProviderConfig = CustomAiProviderConfig(
            id = BUILTIN_OPENROUTER_ID,
            name = "OpenRouter",
            wireFormat = AiWireFormat.OPENAI,
            baseUrl = "https://openrouter.ai/api",
            endpointPath = "/v1/chat/completions",
            modelName = "openrouter/free",
            authHeaderName = "Authorization",
            useBearerPrefix = true,
            apiKeys = emptyList(),
            nextKeyIndex = 0,
            isBuiltIn = true
        )

        fun nvidiaDefaultConfig(): CustomAiProviderConfig = CustomAiProviderConfig(
            id = BUILTIN_NVIDIA_ID,
            name = "NVIDIA NIM",
            wireFormat = AiWireFormat.OPENAI,
            baseUrl = "https://integrate.api.nvidia.com",
            endpointPath = "/v1/chat/completions",
            modelName = "meta/llama-3.3-70b-instruct",
            authHeaderName = "Authorization",
            useBearerPrefix = true,
            apiKeys = emptyList(),
            nextKeyIndex = 0,
            isBuiltIn = true
        )

        fun builtInDefaults(): List<CustomAiProviderConfig> = listOf(
            openRouterDefaultConfig(),
            nvidiaDefaultConfig()
        )
    }

    fun getActiveProviderId(): String = synchronized(lock) {
        prefs.getString(KEY_ACTIVE_PROVIDER_ID, FIREBASE_GEMINI_ID) ?: FIREBASE_GEMINI_ID
    }

    fun setActiveProviderId(id: String) = synchronized(lock) {
        prefs.edit().putString(KEY_ACTIVE_PROVIDER_ID, id).commit()
    }

    fun getActiveGeminiModel(): String = synchronized(lock) {
        prefs.getString(KEY_ACTIVE_GEMINI_MODEL, DEFAULT_GEMINI_MODEL)
            ?.takeIf { it.isNotBlank() }
            ?: DEFAULT_GEMINI_MODEL
    }

    fun setActiveGeminiModel(modelName: String) = synchronized(lock) {
        prefs.edit().putString(KEY_ACTIVE_GEMINI_MODEL, modelName.trim().ifBlank { DEFAULT_GEMINI_MODEL }).commit()
    }

    fun getGeminiApiKeys(): List<String> = synchronized(lock) {
        val raw = prefs.getString(KEY_GEMINI_API_KEYS_JSON, null) ?: return@synchronized emptyList()
        return@synchronized try {
            val arr = JSONArray(raw)
            (0 until arr.length())
                .mapNotNull { arr.optString(it).trim().takeIf { k -> k.isNotEmpty() } }
                .distinct()
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun setGeminiApiKeys(keys: List<String>): List<String> = synchronized(lock) {
        val sanitized = keys.map { it.trim() }.filter { it.isNotEmpty() }.distinct()
        val arr = JSONArray(sanitized)
        val currentIdx = prefs.getInt(KEY_GEMINI_NEXT_KEY_INDEX, 0)
        val clampedIdx = if (sanitized.isEmpty()) 0 else (currentIdx % sanitized.size)
        prefs.edit()
            .putString(KEY_GEMINI_API_KEYS_JSON, arr.toString())
            .putInt(KEY_GEMINI_NEXT_KEY_INDEX, clampedIdx)
            .commit()
        sanitized
    }

    fun nextRoundRobinGeminiKey(): AllocatedApiKey? = synchronized(lock) {
        val keys = getGeminiApiKeys()
        if (keys.isEmpty()) return@synchronized null
        val currentIdx = prefs.getInt(KEY_GEMINI_NEXT_KEY_INDEX, 0)
        val safeIdx = ((currentIdx % keys.size) + keys.size) % keys.size
        val selected = keys[safeIdx]
        val nextIdx = (safeIdx + 1) % keys.size
        prefs.edit().putInt(KEY_GEMINI_NEXT_KEY_INDEX, nextIdx).commit()
        AllocatedApiKey(
            key = selected,
            slotNumber = safeIdx + 1,
            totalKeys = keys.size
        )
    }

    fun listProviders(): List<CustomAiProviderConfig> = synchronized(lock) {
        val current = parseProvidersJson(prefs.getString(KEY_PROVIDERS_JSON, null)).toMutableList()
        val seeded = prefs.getBoolean(KEY_BUILTINS_SEEDED_V1, false)
        val existingIds = current.map { it.id }.toSet()
        val missingBuiltIns = builtInDefaults().filter { it.id !in existingIds }

        if (!seeded || missingBuiltIns.isNotEmpty()) {
            // Keep built-in custom providers ahead of user-added custom entries
            val combined = (missingBuiltIns + current)
            persistList(combined)
            prefs.edit().putBoolean(KEY_BUILTINS_SEEDED_V1, true).commit()
            return@synchronized combined
        }
        current
    }

    private fun parseProvidersJson(raw: String?): List<CustomAiProviderConfig> {
        if (raw.isNullOrBlank()) return emptyList()
        return try {
            val arr = JSONArray(raw)
            (0 until arr.length()).mapNotNull { idx ->
                val obj = arr.optJSONObject(idx) ?: return@mapNotNull null
                val fmt = runCatching {
                    AiWireFormat.valueOf(obj.optString("wireFormat", AiWireFormat.OPENAI.name))
                }.getOrDefault(AiWireFormat.OPENAI)

                val keysArr = obj.optJSONArray("apiKeys") ?: JSONArray()
                val keys = (0 until keysArr.length())
                    .mapNotNull { kIdx -> keysArr.optString(kIdx).trim().takeIf { it.isNotEmpty() } }

                val id = obj.optString("id").ifBlank { UUID.randomUUID().toString() }
                val isBuiltIn = obj.optBoolean(
                    "isBuiltIn",
                    id == BUILTIN_OPENROUTER_ID || id == BUILTIN_NVIDIA_ID
                )

                CustomAiProviderConfig(
                    id = id,
                    name = obj.optString("name", "Custom Provider"),
                    wireFormat = fmt,
                    baseUrl = obj.optString("baseUrl", ""),
                    endpointPath = obj.optString("endpointPath", fmt.defaultEndpoint),
                    modelName = obj.optString("modelName", ""),
                    authHeaderName = obj.optString("authHeaderName", fmt.defaultAuthHeader),
                    useBearerPrefix = obj.optBoolean("useBearerPrefix", fmt != AiWireFormat.ANTHROPIC),
                    apiKeys = keys,
                    nextKeyIndex = obj.optInt("nextKeyIndex", 0),
                    isBuiltIn = isBuiltIn
                )
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun saveProvider(config: CustomAiProviderConfig): List<CustomAiProviderConfig> = synchronized(lock) {
        val current = listProviders().toMutableList()
        val existingIdx = current.indexOfFirst { it.id == config.id }
        val sanitized = config.copy(
            name = config.name.trim().ifBlank { "Custom Provider" },
            baseUrl = config.baseUrl.trim(),
            endpointPath = config.endpointPath.trim().ifBlank { config.wireFormat.defaultEndpoint },
            modelName = config.modelName.trim(),
            authHeaderName = config.authHeaderName.trim().ifBlank { config.wireFormat.defaultAuthHeader },
            apiKeys = config.apiKeys.map { it.trim() }.filter { it.isNotEmpty() }.distinct(),
            nextKeyIndex = if (config.apiKeys.isEmpty()) 0 else (config.nextKeyIndex % maxOf(1, config.apiKeys.size)),
            isBuiltIn = config.isBuiltIn || config.id == BUILTIN_OPENROUTER_ID || config.id == BUILTIN_NVIDIA_ID
        )
        if (existingIdx >= 0) {
            current[existingIdx] = sanitized
        } else {
            current.add(sanitized)
        }
        persistList(current)
        current
    }

    fun deleteProvider(providerId: String): List<CustomAiProviderConfig> = synchronized(lock) {
        val defaultBuiltIn = builtInDefaults().find { it.id == providerId }
        val current = listProviders()
        val updated = if (defaultBuiltIn != null) {
            // Restore built-in provider to defaults instead of deleting it
            current.map { if (it.id == providerId) defaultBuiltIn else it }
        } else {
            current.filterNot { it.id == providerId }
        }
        persistList(updated)
        if (getActiveProviderId() == providerId) {
            setActiveProviderId(FIREBASE_GEMINI_ID)
        }
        updated
    }

    /**
     * Atomically retrieves the next API key using persistent round-robin indexing across multiple keys.
     */
    fun nextRoundRobinKey(providerId: String): AllocatedApiKey? = synchronized(lock) {
        val list = listProviders().toMutableList()
        val idx = list.indexOfFirst { it.id == providerId }
        if (idx < 0) return null
        val provider = list[idx]
        if (provider.apiKeys.isEmpty()) return null

        val safeIndex = ((provider.nextKeyIndex % provider.apiKeys.size) + provider.apiKeys.size) % provider.apiKeys.size
        val selectedKey = provider.apiKeys[safeIndex]
        val nextIndex = (safeIndex + 1) % provider.apiKeys.size
        list[idx] = provider.copy(nextKeyIndex = nextIndex)
        persistList(list)

        return AllocatedApiKey(
            key = selectedKey,
            slotNumber = safeIndex + 1,
            totalKeys = provider.apiKeys.size
        )
    }

    private fun persistList(list: List<CustomAiProviderConfig>) {
        val arr = JSONArray()
        list.forEach { p ->
            arr.put(JSONObject().apply {
                put("id", p.id)
                put("name", p.name)
                put("wireFormat", p.wireFormat.name)
                put("baseUrl", p.baseUrl)
                put("endpointPath", p.endpointPath)
                put("modelName", p.modelName)
                put("authHeaderName", p.authHeaderName)
                put("useBearerPrefix", p.useBearerPrefix)
                put("nextKeyIndex", p.nextKeyIndex)
                put("isBuiltIn", p.isBuiltIn)
                put("apiKeys", JSONArray(p.apiKeys))
            })
        }
        prefs.edit().putString(KEY_PROVIDERS_JSON, arr.toString()).commit()
    }
}
