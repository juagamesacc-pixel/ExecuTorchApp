package com.example.engine

import java.io.File
import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random

object CharSequenceCodec {
    const val DEFAULT_VOCAB = " abcdefghijklmnopqrstuvwxyz.,\n"
    const val VOCAB = DEFAULT_VOCAB
    const val VOCAB_SIZE = DEFAULT_VOCAB.length // 30

    fun resolveVocab(customVocab: String?): String {
        return if (customVocab.isNullOrEmpty()) DEFAULT_VOCAB else customVocab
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

    fun contextLengthFor(meta: ModelMetadata?, customVocab: String? = null): Int {
        val vocab = resolveVocab(customVocab)
        val inDim = meta?.inputDim ?: (4 * vocab.length)
        return (inDim / vocab.length).coerceIn(1, 16)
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

        val firstLine = lines.first().trim().lowercase()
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
            val clean = raw.trim().lowercase()
            if (clean.length < 4) continue
            val words = clean.split(Regex("\\s+")).filter { it.isNotEmpty() }
            val prefix = when {
                words.size >= 2 && (words[0].length + words[1].length + 2) <= 16 ->
                    "${words[0]} ${words[1]} "
                else -> clean.take(8)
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

        val ctx = contextLen.coerceIn(1, 16)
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

        val firstLower = lines.first().lowercase()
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
        val charToId = buildCharMap(vocab)
        val hasSpace = ' ' in charToId
        val sb = StringBuilder(raw.length)
        var lastWasSpace = false
        for (ch in raw.lowercase()) {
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
        val vLen = vocab.length
        val ctx = contextLen.coerceIn(1, 16)
        val inDim = ctx * vLen
        val result = FloatArray(inDim)
        val padChar = vocab.firstOrNull() ?: ' '
        val clean = seedText.lowercase().map { if (it in charToId) it else padChar }.joinToString("")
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
