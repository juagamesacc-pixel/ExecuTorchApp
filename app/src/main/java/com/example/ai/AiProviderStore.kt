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
    val nextKeyIndex: Int = 0
) {
    fun fullEndpointUrl(): String {
        val base = baseUrl.trim().trimEnd('/')
        val path = endpointPath.trim().let { if (it.isEmpty()) "" else if (it.startsWith("/")) it else "/$it" }
        return "$base$path"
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
        const val FIREBASE_GEMINI_ID = "firebase_gemini_default"
    }

    fun getActiveProviderId(): String = synchronized(lock) {
        prefs.getString(KEY_ACTIVE_PROVIDER_ID, FIREBASE_GEMINI_ID) ?: FIREBASE_GEMINI_ID
    }

    fun setActiveProviderId(id: String) = synchronized(lock) {
        prefs.edit().putString(KEY_ACTIVE_PROVIDER_ID, id).commit()
    }

    fun listProviders(): List<CustomAiProviderConfig> = synchronized(lock) {
        val raw = prefs.getString(KEY_PROVIDERS_JSON, null) ?: return emptyList()
        try {
            val arr = JSONArray(raw)
            (0 until arr.length()).mapNotNull { idx ->
                val obj = arr.optJSONObject(idx) ?: return@mapNotNull null
                val fmt = runCatching {
                    AiWireFormat.valueOf(obj.optString("wireFormat", AiWireFormat.OPENAI.name))
                }.getOrDefault(AiWireFormat.OPENAI)

                val keysArr = obj.optJSONArray("apiKeys") ?: JSONArray()
                val keys = (0 until keysArr.length())
                    .mapNotNull { kIdx -> keysArr.optString(kIdx).trim().takeIf { it.isNotEmpty() } }

                CustomAiProviderConfig(
                    id = obj.optString("id").ifBlank { UUID.randomUUID().toString() },
                    name = obj.optString("name", "Custom Provider"),
                    wireFormat = fmt,
                    baseUrl = obj.optString("baseUrl", ""),
                    endpointPath = obj.optString("endpointPath", fmt.defaultEndpoint),
                    modelName = obj.optString("modelName", ""),
                    authHeaderName = obj.optString("authHeaderName", fmt.defaultAuthHeader),
                    useBearerPrefix = obj.optBoolean("useBearerPrefix", fmt != AiWireFormat.ANTHROPIC),
                    apiKeys = keys,
                    nextKeyIndex = obj.optInt("nextKeyIndex", 0)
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
            nextKeyIndex = if (config.apiKeys.isEmpty()) 0 else (config.nextKeyIndex % maxOf(1, config.apiKeys.size))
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
        val updated = listProviders().filterNot { it.id == providerId }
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
                put("apiKeys", JSONArray(p.apiKeys))
            })
        }
        prefs.edit().putString(KEY_PROVIDERS_JSON, arr.toString()).commit()
    }
}
