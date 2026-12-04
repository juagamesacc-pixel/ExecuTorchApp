package com.example.engine

import java.io.File
import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random

object CharSequenceCodec {
    const val VOCAB = " abcdefghijklmnopqrstuvwxyz.,\n"
    const val VOCAB_SIZE = VOCAB.length // 30

    private val CHAR_TO_ID: Map<Char, Int> = buildMap {
        VOCAB.forEachIndexed { idx, ch -> put(ch, idx) }
    }

    fun isGenerativeCharModel(meta: ModelMetadata?): Boolean {
        if (meta == null) return false
        return meta.outputDim == VOCAB_SIZE &&
            meta.inputDim >= VOCAB_SIZE &&
            meta.inputDim % VOCAB_SIZE == 0
    }

    fun contextLengthFor(meta: ModelMetadata?): Int {
        val inDim = meta?.inputDim ?: (4 * VOCAB_SIZE)
        return (inDim / VOCAB_SIZE).coerceIn(1, 16)
    }

    fun charForId(id: Int): Char {
        return VOCAB.getOrElse(id) { ' ' }
    }

    fun displayToken(id: Int): String {
        return when (val ch = charForId(id)) {
            ' ' -> "␣ (space)"
            '\n' -> "↵ (newline)"
            else -> "'$ch'"
        }
    }

    /**
     * Returns true when [file] contains human-readable sentences (CSV or TXT) rather than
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

        // Check if rows look like numeric feature vectors
        val candidateRows = if (lines.size > 1) lines.drop(1) else lines
        val numericMatch = candidateRows.any { row ->
            val parts = row.split(",")
            parts.size >= expectedInputDim + 1 &&
                parts.take(expectedInputDim).all { it.trim().toFloatOrNull() != null }
        }
        return !numericMatch
    }

    /**
     * Parses either plain lines or a CSV whose first column holds sentence text
     * (handling double-quoted CSV strings) and writes sliding character windows
     * into [destNumericCsv] matching [contextLen] * 30 input dims + 1 label.
     */
    fun encodeSentenceDatasetToCsv(
        sourceFile: File,
        destNumericCsv: File,
        contextLen: Int
    ): Int {
        val sentences = extractSentencesFromFile(sourceFile)
        if (sentences.isEmpty()) return 0

        destNumericCsv.parentFile?.let { if (!it.exists()) it.mkdirs() }

        val ctx = contextLen.coerceIn(1, 16)
        val inDim = ctx * VOCAB_SIZE
        var sampleCount = 0

        destNumericCsv.bufferedWriter().use { writer ->
            // Write compact header
            val headerCols = (0 until inDim).joinToString(",") { "f$it" }
            writer.write("$headerCols,target_id\n")

            val padPrefix = " ".repeat(ctx)
            val rowBuf = IntArray(inDim)

            for (rawSentence in sentences) {
                val clean = normalizeSentenceForVocab(rawSentence)
                if (clean.isEmpty()) continue
                val padded = "$padPrefix$clean\n"
                for (i in ctx until padded.length) {
                    val targetId = CHAR_TO_ID[padded[i]] ?: continue
                    rowBuf.fill(0)
                    var validWindow = true
                    for (pos in 0 until ctx) {
                        val cId = CHAR_TO_ID[padded[i - ctx + pos]]
                        if (cId == null) {
                            validWindow = false
                            break
                        }
                        rowBuf[pos * VOCAB_SIZE + cId] = 1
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
                // Only treat comma as CSV delimiter if second column looks like a category tag or if explicitly CSV formatted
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

    fun normalizeSentenceForVocab(raw: String): String {
        val sb = StringBuilder(raw.length)
        var lastWasSpace = false
        for (ch in raw.lowercase()) {
            val mapped = when {
                ch in CHAR_TO_ID -> ch
                ch == '\r' || ch == '\t' -> ' '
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

    fun encodeContextWindow(seedText: String, contextLen: Int): FloatArray {
        val ctx = contextLen.coerceIn(1, 16)
        val inDim = ctx * VOCAB_SIZE
        val result = FloatArray(inDim)
        val clean = seedText.lowercase().map { if (it in CHAR_TO_ID) it else ' ' }.joinToString("")
        val padded = (" ".repeat(ctx) + clean).takeLast(ctx)
        for (pos in 0 until ctx) {
            val cId = CHAR_TO_ID[padded[pos]] ?: 0
            result[pos * VOCAB_SIZE + cId] = 1.0f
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
