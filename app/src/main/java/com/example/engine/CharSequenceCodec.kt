package com.example.engine

import java.io.File
import java.util.Locale
import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random

enum class SequenceEncodingMode(val key: String, val label: String) {
    AUTO("auto", "Auto"),
    ONE_HOT("one_hot", "One-Hot"),
    TOKEN_IDS("token_ids", "Token IDs");

    companion object {
        fun fromKey(raw: String?): SequenceEncodingMode {
            val k = raw?.trim()?.lowercase(Locale.US) ?: return AUTO
            return when {
                k.contains("id") || k.contains("embed") || k.contains("index") -> TOKEN_IDS
                k.contains("one") || k.contains("hot") -> ONE_HOT
                else -> AUTO
            }
        }
    }
}

data class SequenceTokenizerSpec(
    val tokens: List<String>,
    val isTokenList: Boolean,
    val encodingMode: SequenceEncodingMode = SequenceEncodingMode.AUTO,
    val lowercaseInput: Boolean = tokens.none { tok -> tok.any { it.isUpperCase() } }
) {
    val vocabSize: Int get() = tokens.size.coerceAtLeast(1)

    private val tokenToId: Map<String, Int> by lazy {
        buildMap(tokens.size) {
            tokens.forEachIndexed { idx, tok ->
                if (!containsKey(tok)) put(tok, idx)
            }
        }
    }

    val padId: Int by lazy {
        tokenToId["<pad>"] ?: tokenToId["[PAD]"] ?: tokenToId[" "] ?: 0
    }

    val unkId: Int by lazy {
        tokenToId["<unk>"] ?: tokenToId["[UNK]"] ?: padId
    }

    val eosId: Int? by lazy {
        tokenToId["\n"] ?: tokenToId["<eos>"] ?: tokenToId["</s>"] ?: tokenToId["[EOS]"]
    }

    fun tokenForId(id: Int): String {
        return tokens.getOrElse(id) {
            if (isTokenList) "" else (tokens.firstOrNull() ?: " ")
        }
    }

    fun displayToken(id: Int): String {
        val tok = tokenForId(id)
        return when (tok) {
            " " -> "␣ (space)"
            "\n" -> "↵ (newline)"
            "\t" -> "⇥ (tab)"
            "" -> "#$id"
            else -> if (isTokenList) tok else "'$tok'"
        }
    }

    fun formatAppendedToken(id: Int, existingText: String): String {
        val tok = tokenForId(id)
        if (!isTokenList) return tok
        if (tok == "<pad>" || tok == "<unk>" || tok == "[PAD]" || tok == "[UNK]") return ""
        if (tok == "<eos>" || tok == "</s>" || tok == "[EOS]") return "\n"
        val needSpace = existingText.isNotEmpty() &&
            !existingText.last().isWhitespace() &&
            tok !in listOf(".", ",", "!", "?", ";", ":", "\n")
        return if (needSpace) " $tok" else tok
    }

    fun isStopToken(id: Int): Boolean {
        val tok = tokenForId(id)
        return tok == "\n" || tok == "<eos>" || tok == "</s>" || tok == "[EOS]"
    }

    fun encodeToIds(text: String, contextLen: Int): IntArray {
        val ctx = contextLen.coerceIn(1, 2048)
        val normalizedText = if (lowercaseInput) text.lowercase(Locale.US) else text
        val ids = IntArray(ctx) { padId }

        if (!isTokenList) {
            val mapped = normalizedText.map { ch ->
                tokenToId[ch.toString()] ?: unkId
            }
            val tail = mapped.takeLast(ctx)
            val offset = ctx - tail.size
            for (i in tail.indices) {
                ids[offset + i] = tail[i]
            }
            return ids
        }

        // Token-list mode: whitespace tokenization with punctuation separation & greedy char fallback
        val splitTokens = mutableListOf<String>()
        val rawParts = normalizedText.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        for (part in rawParts) {
            if (part in tokenToId) {
                splitTokens.add(part)
            } else {
                var remaining = part
                while (remaining.isNotEmpty()) {
                    var matched: String? = null
                    for (cand in tokens) {
                        if (cand.isNotEmpty() && remaining.startsWith(cand) && (matched == null || cand.length > matched.length)) {
                            matched = cand
                        }
                    }
                    if (matched != null) {
                        splitTokens.add(matched)
                        remaining = remaining.substring(matched.length)
                    } else {
                        splitTokens.add(remaining.substring(0, 1))
                        remaining = remaining.substring(1)
                    }
                }
            }
        }
        val mapped = splitTokens.map { tokenToId[it] ?: unkId }
        val tail = mapped.takeLast(ctx)
        val offset = ctx - tail.size
        for (i in tail.indices) {
            ids[offset + i] = tail[i]
        }
        return ids
    }

    fun encodeWindow(text: String, contextLen: Int, useTokenIds: Boolean): FloatArray {
        val ids = encodeToIds(text, contextLen)
        if (useTokenIds) {
            return FloatArray(ids.size) { idx -> ids[idx].toFloat() }
        }
        val vLen = vocabSize
        val result = FloatArray(ids.size * vLen)
        for (pos in ids.indices) {
            val tid = ids[pos].coerceIn(0, vLen - 1)
            result[pos * vLen + tid] = 1.0f
        }
        return result
    }
}

object CharSequenceCodec {
    const val DEFAULT_VOCAB = " abcdefghijklmnopqrstuvwxyz.,\n"
    const val VOCAB = DEFAULT_VOCAB
    const val VOCAB_SIZE = DEFAULT_VOCAB.length // 30

    fun unescapeVocabString(raw: String): String {
        if (!raw.contains('\\')) return raw
        val sb = StringBuilder(raw.length)
        var i = 0
        while (i < raw.length) {
            val ch = raw[i]
            if (ch == '\\' && i + 1 < raw.length) {
                when (raw[i + 1]) {
                    'n' -> { sb.append('\n'); i += 2; continue }
                    't' -> { sb.append('\t'); i += 2; continue }
                    'r' -> { sb.append('\r'); i += 2; continue }
                    '\\' -> { sb.append('\\'); i += 2; continue }
                }
            }
            sb.append(ch)
            i++
        }
        return sb.toString()
    }

    fun escapeVocabForDisplay(vocab: String): String {
        return vocab
            .replace("\\", "\\\\")
            .replace("\n", "\\n")
            .replace("\t", "\\t")
            .replace("\r", "\\r")
    }

    fun resolveVocab(customVocab: String?): String {
        val unescaped = customVocab?.let { unescapeVocabString(it) }
        return if (unescaped.isNullOrEmpty()) DEFAULT_VOCAB else unescaped
    }

    fun buildSpec(
        customVocab: String? = null,
        vocabTokens: List<String> = emptyList(),
        encodingMode: SequenceEncodingMode = SequenceEncodingMode.AUTO
    ): SequenceTokenizerSpec {
        if (vocabTokens.isNotEmpty()) {
            val normalized = vocabTokens.map { unescapeVocabString(it) }.filter { it.isNotEmpty() }
            val isWordList = normalized.any { it.length > 1 }
            return SequenceTokenizerSpec(
                tokens = normalized,
                isTokenList = isWordList,
                encodingMode = encodingMode
            )
        }
        val vocabStr = resolveVocab(customVocab)
        val charTokens = vocabStr.map { it.toString() }
        return SequenceTokenizerSpec(
            tokens = charTokens,
            isTokenList = false,
            encodingMode = encodingMode
        )
    }

    private fun buildCharMap(vocab: String): Map<Char, Int> {
        return buildMap(vocab.length) {
            vocab.forEachIndexed { idx, ch ->
                if (!containsKey(ch)) put(ch, idx)
            }
        }
    }

    fun isGenerativeCharModel(meta: ModelMetadata?, customVocab: String? = null): Boolean {
        if (meta == null) return false
        val vocab = resolveVocab(customVocab)
        return meta.outputDim == vocab.length &&
            meta.inputDim >= vocab.length &&
            meta.inputDim % vocab.length == 0
    }

    fun isGenerativeModel(
        meta: ModelMetadata?,
        spec: SequenceTokenizerSpec,
        taskType: ModelTaskType? = null,
        inputDtype: TensorDtype = TensorDtype.FLOAT32
    ): Boolean {
        if (taskType == ModelTaskType.TEXT_GENERATION) return true
        if (meta == null) return false
        if (!meta.hasKnownDims) return spec.tokens.isNotEmpty()
        if (meta.outputDim == spec.vocabSize && meta.outputDim > 0) {
            if (meta.inputDim >= spec.vocabSize && meta.inputDim % spec.vocabSize == 0) return true
            if (inputDtype == TensorDtype.INT64 || inputDtype == TensorDtype.INT32) return true
        }
        return false
    }

    fun resolvedEncodingIsTokenIds(
        meta: ModelMetadata?,
        spec: SequenceTokenizerSpec,
        inputDtype: TensorDtype = TensorDtype.FLOAT32,
        inputShape: List<Int> = emptyList()
    ): Boolean {
        return when (spec.encodingMode) {
            SequenceEncodingMode.TOKEN_IDS -> true
            SequenceEncodingMode.ONE_HOT -> false
            SequenceEncodingMode.AUTO -> {
                if (inputDtype == TensorDtype.INT64 || inputDtype == TensorDtype.INT32) {
                    true
                } else {
                    val effectiveIn = inputShape.fold(1) { acc, v -> acc * v.coerceAtLeast(1) }
                        .takeIf { inputShape.isNotEmpty() }
                        ?: (meta?.inputDim ?: 0)
                    if (effectiveIn >= spec.vocabSize && spec.vocabSize > 1 && effectiveIn % spec.vocabSize == 0) {
                        false
                    } else {
                        spec.isTokenList || (meta?.isFlatBufferPte == true && !meta.hasKnownDims)
                    }
                }
            }
        }
    }

    fun contextLengthFor(
        meta: ModelMetadata?,
        spec: SequenceTokenizerSpec,
        configContextChars: Int = 0,
        inputShapeOverride: List<Int> = emptyList(),
        inputDtype: TensorDtype = TensorDtype.FLOAT32
    ): Int {
        val useIds = resolvedEncodingIsTokenIds(meta, spec, inputDtype, inputShapeOverride)
        if (useIds) {
            val shapeSeq = inputShapeOverride.lastOrNull()?.takeIf { it > 0 }
            val metaSeq = meta?.inputShape?.lastOrNull()?.takeIf { it > 0 && meta.hasKnownDims }
            return (shapeSeq ?: metaSeq ?: configContextChars.takeIf { it > 0 } ?: 16).coerceIn(1, 2048)
        }
        val totalIn = inputShapeOverride.fold(1) { acc, v -> acc * v.coerceAtLeast(1) }
            .takeIf { inputShapeOverride.isNotEmpty() }
            ?: meta?.inputDim?.takeIf { it > 0 }
        if (totalIn != null && spec.vocabSize > 0 && totalIn >= spec.vocabSize && totalIn % spec.vocabSize == 0) {
            return (totalIn / spec.vocabSize).coerceIn(1, 2048)
        }
        return (configContextChars.takeIf { it > 0 } ?: 4).coerceIn(1, 2048)
    }

    fun contextLengthFor(meta: ModelMetadata?, customVocab: String? = null): Int {
        val vocab = resolveVocab(customVocab)
        val inDim = meta?.inputDim?.takeIf { it > 0 } ?: (4 * vocab.length)
        return (inDim / vocab.length).coerceIn(1, 2048)
    }

    fun charForId(id: Int, customVocab: String? = null): Char {
        val vocab = resolveVocab(customVocab)
        return vocab.getOrElse(id) { vocab.firstOrNull() ?: ' ' }
    }

    fun displayToken(id: Int, customVocab: String? = null): String {
        return when (val ch = charForId(id, customVocab)) {
            ' ' -> "␣ (space)"
            '\n' -> "↵ (newline)"
            '\t' -> "⇥ (tab)"
            else -> "'$ch'"
        }
    }

    fun inferVocabFromTextFile(
        sourceFile: File,
        tokenListMode: Boolean = false,
        maxTokens: Int = 512
    ): Pair<String, List<String>> {
        val sentences = extractSentencesFromFile(sourceFile)
        if (sentences.isEmpty()) {
            return if (tokenListMode) "" to listOf("<pad>", "<unk>", "<eos>") else DEFAULT_VOCAB to emptyList()
        }
        if (tokenListMode) {
            val freq = LinkedHashMap<String, Int>()
            for (s in sentences) {
                s.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }.forEach { w ->
                    freq[w] = (freq[w] ?: 0) + 1
                }
            }
            val ordered = freq.entries
                .sortedByDescending { it.value }
                .take((maxTokens - 3).coerceAtLeast(1))
                .map { it.key }
            val fullList = listOf("<pad>", "<unk>", "<eos>") + ordered
            return "" to fullList
        } else {
            val seen = LinkedHashSet<Char>()
            seen.add(' ')
            for (s in sentences) {
                for (ch in s) {
                    if (ch != '\r') {
                        seen.add(ch)
                        if (seen.size >= maxTokens - 1) break
                    }
                }
                if (seen.size >= maxTokens - 1) break
            }
            seen.add('\n')
            val built = seen.joinToString("")
            return built to emptyList()
        }
    }

    /**
     * Returns true when [file] contains human-readable text sequences (CSV or TXT) rather than
     * purely numeric (inputDim + 1) feature vectors.
     */
    fun isSentenceTextFile(file: File, expectedInputDim: Int): Boolean {
        if (!file.exists() || !file.isFile) return false
        val lines = try {
            file.useLines { seq -> seq.filter { it.isNotBlank() }.take(8).toList() }
        } catch (_: Exception) {
            return false
        }
        if (lines.isEmpty()) return false

        val firstLine = lines.first().trim().lowercase(Locale.US)
        if (firstLine == "sentence" ||
            firstLine.startsWith("sentence,") ||
            firstLine == "text" ||
            firstLine.startsWith("text,")
        ) {
            return true
        }

        val candidateRows = if (lines.size > 1) lines.drop(1) else lines
        val numericMatch = candidateRows.any { row ->
            val parts = row.split(",")
            parts.size >= expectedInputDim + 1 &&
                parts.take(expectedInputDim).all { it.trim().toFloatOrNull() != null }
        }
        return !numericMatch
    }

    fun extractQuickPromptsFromDataset(sourceFile: File, maxPrompts: Int = 5): List<String> {
        val sentences = extractSentencesFromFile(sourceFile)
        if (sentences.isEmpty()) return emptyList()
        val prompts = LinkedHashSet<String>()
        for (raw in sentences) {
            val clean = raw.trim()
            if (clean.length < 4) continue
            val words = clean.split(Regex("\\s+")).filter { it.isNotEmpty() }
            val prefix = when {
                words.size >= 2 && (words[0].length + words[1].length + 2) <= 24 ->
                    "${words[0]} ${words[1]} "
                else -> clean.take(10)
            }
            if (prefix.length >= 3) {
                prompts.add(prefix)
            }
            if (prompts.size >= maxPrompts) break
        }
        return prompts.toList()
    }

    fun encodeSentenceDatasetToCsv(
        sourceFile: File,
        destNumericCsv: File,
        contextLen: Int,
        customVocab: String? = null
    ): Int {
        val vocab = resolveVocab(customVocab)
        val charToId = buildCharMap(vocab)
        val sentences = extractSentencesFromFile(sourceFile)
        if (sentences.isEmpty()) return 0

        destNumericCsv.parentFile?.let { if (!it.exists()) it.mkdirs() }

        val ctx = contextLen.coerceIn(1, 2048)
        val vLen = vocab.length
        val inDim = ctx * vLen
        var sampleCount = 0
        val padChar = vocab.firstOrNull() ?: ' '
        val endChar = if ('\n' in charToId) '\n' else padChar

        destNumericCsv.bufferedWriter().use { writer ->
            val headerCols = (0 until inDim).joinToString(",") { "f$it" }
            writer.write("$headerCols,target_id\n")

            val padPrefix = padChar.toString().repeat(ctx)
            val rowBuf = IntArray(inDim)

            for (rawSentence in sentences) {
                val clean = normalizeSentenceForVocab(rawSentence, vocab)
                if (clean.isEmpty()) continue
                val padded = "$padPrefix$clean$endChar"
                for (i in ctx until padded.length) {
                    val targetId = charToId[padded[i]] ?: continue
                    rowBuf.fill(0)
                    var validWindow = true
                    for (pos in 0 until ctx) {
                        val cId = charToId[padded[i - ctx + pos]]
                        if (cId == null) {
                            validWindow = false
                            break
                        }
                        rowBuf[pos * vLen + cId] = 1
                    }
                    if (validWindow) {
                        val sb = StringBuilder(inDim * 2 + 6)
                        for (d in 0 until inDim) {
                            sb.append(rowBuf[d]).append(',')
                        }
                        sb.append(targetId).append('\n')
                        writer.write(sb.toString())
                        sampleCount++
                    }
                }
            }
        }
        return sampleCount
    }

    fun extractSentencesFromFile(sourceFile: File): List<String> {
        if (!sourceFile.exists() || !sourceFile.isFile) return emptyList()
        val lines = sourceFile.readLines().map { it.trim() }.filter { it.isNotEmpty() }
        if (lines.isEmpty()) return emptyList()

        val firstLower = lines.first().lowercase(Locale.US)
        val hasHeader = firstLower == "sentence" ||
            firstLower.startsWith("sentence,") ||
            firstLower == "text" ||
            firstLower.startsWith("text,")

        val dataLines = if (hasHeader) lines.drop(1) else lines
        return dataLines.mapNotNull { row ->
            extractFirstCsvField(row).trim().takeIf { it.isNotEmpty() }
        }
    }

    private fun extractFirstCsvField(line: String): String {
        if (!line.startsWith("\"")) {
            val commaIdx = line.indexOf(',')
            return if (commaIdx >= 0 && !line.endsWith(",")) {
                val candidateSentence = line.substring(0, commaIdx)
                if (candidateSentence.any { it.isLetter() }) candidateSentence else line
            } else {
                line
            }
        }
        val sb = StringBuilder()
        var i = 1
        while (i < line.length) {
            val ch = line[i]
            if (ch == '"') {
                if (i + 1 < line.length && line[i + 1] == '"') {
                    sb.append('"')
                    i += 2
                    continue
                } else {
                    break
                }
            }
            sb.append(ch)
            i++
        }
        return sb.toString()
    }

    fun normalizeSentenceForVocab(raw: String, vocab: String = DEFAULT_VOCAB): String {
        val resolved = resolveVocab(vocab)
        val charToId = buildCharMap(resolved)
        val hasUpper = resolved.any { it.isUpperCase() }
        val source = if (hasUpper) raw else raw.lowercase(Locale.US)
        val hasSpace = ' ' in charToId
        val sb = StringBuilder(source.length)
        var lastWasSpace = false
        for (ch in source) {
            val mapped = when {
                ch in charToId -> ch
                (ch == '\r' || ch == '\t') && hasSpace -> ' '
                else -> continue
            }
            if (mapped == ' ') {
                if (!lastWasSpace) sb.append(' ')
                lastWasSpace = true
            } else {
                sb.append(mapped)
                lastWasSpace = false
            }
        }
        return sb.toString().trim()
    }

    fun encodeContextWindow(seedText: String, contextLen: Int, customVocab: String? = null): FloatArray {
        val vocab = resolveVocab(customVocab)
        val charToId = buildCharMap(vocab)
        val hasUpper = vocab.any { it.isUpperCase() }
        val vLen = vocab.length
        val ctx = contextLen.coerceIn(1, 2048)
        val inDim = ctx * vLen
        val result = FloatArray(inDim)
        val padChar = vocab.firstOrNull() ?: ' '
        val source = if (hasUpper) seedText else seedText.lowercase(Locale.US)
        val clean = source.map { if (it in charToId) it else padChar }.joinToString("")
        val padded = (padChar.toString().repeat(ctx) + clean).takeLast(ctx)
        for (pos in 0 until ctx) {
            val cId = charToId[padded[pos]] ?: 0
            result[pos * vLen + cId] = 1.0f
        }
        return result
    }

    fun sampleNextToken(
        probabilities: FloatArray,
        temperature: Float,
        rng: Random = Random.Default
    ): Int {
        if (probabilities.isEmpty()) return 0
        if (temperature <= 0.05f) {
            return probabilities.indices.maxByOrNull { probabilities[it] } ?: 0
        }

        val invTemp = 1.0 / temperature.coerceIn(0.05f, 2.0f)
        var maxScaled = Double.NEGATIVE_INFINITY
        val scaled = DoubleArray(probabilities.size)
        for (i in probabilities.indices) {
            val p = maxOf(1e-7, probabilities[i].toDouble())
            val s = ln(p) * invTemp
            scaled[i] = s
            if (s > maxScaled) maxScaled = s
        }

        var sumExp = 0.0
        for (i in scaled.indices) {
            scaled[i] = exp(scaled[i] - maxScaled)
            sumExp += scaled[i]
        }

        val r = rng.nextDouble() * sumExp
        var cumulative = 0.0
        for (i in scaled.indices) {
            cumulative += scaled[i]
            if (cumulative >= r) return i
        }
        return probabilities.indices.maxByOrNull { probabilities[it] } ?: 0
    }

    fun topTokenCandidates(probabilities: FloatArray, topK: Int = 6): List<Pair<Int, Float>> {
        return probabilities.indices
            .sortedByDescending { probabilities[it] }
            .take(topK)
            .map { idx -> idx to probabilities[idx] }
    }
}
