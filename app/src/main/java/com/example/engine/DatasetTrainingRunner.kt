package com.example.engine

import android.content.Context
import com.example.ui.ValidationSummary
import com.example.workspace.WorkspaceProject
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import kotlin.math.ln

object DatasetTrainingRunner {

    fun computeDatasetFingerprint(file: File): String {
        if (!file.exists()) return "missing"
        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            if (file.isFile) {
                file.inputStream().use { input ->
                    val buf = ByteArray(8192)
                    var read: Int
                    while (input.read(buf).also { read = it } > 0) {
                        digest.update(buf, 0, read)
                    }
                }
            } else if (file.isDirectory) {
                val files = file.walkTopDown().filter { it.isFile }.sortedBy { it.absolutePath }.toList()
                files.forEach { child ->
                    digest.update("${child.name}:${child.length()}:${child.lastModified()};".toByteArray())
                }
            }
            digest.digest().take(8).joinToString("") { "%02x".format(it) }
        } catch (_: Exception) {
            "${file.length()}_${file.lastModified()}"
        }
    }

    fun resolveModalityDatasetCsv(
        context: Context,
        project: WorkspaceProject,
        dataset: ModalityDataset,
        config: PipelineConfig,
        meta: ModelMetadata?,
        maxSamples: Int = 0
    ): Pair<File?, List<String>> {
        val expectedInDim = config.totalInputElements(meta).coerceIn(1, 65536)
        val cacheDir = File(project.dir, ".execulab").apply { if (!exists()) mkdirs() }

        return when {
            dataset.isImage || dataset.isAudio -> {
                val safeName = dataset.displayName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
                val encodedFile = File(
                    cacheDir,
                    "encoded_${dataset.kind.name.lowercase(Locale.US)}_${safeName}_d${expectedInDim}.csv"
                )
                val res = ModalityDatasetCodec.encodeModalityDatasetToCsv(
                    context = context,
                    project = project,
                    dataset = dataset,
                    destCsv = encodedFile,
                    targetDim = expectedInDim,
                    config = config,
                    maxSamples = maxSamples
                )
                if (res != null && res.sampleCount > 0) {
                    res.csvFile to res.discoveredLabels
                } else {
                    null to emptyList()
                }
            }

            config.isGenerativeCapable(meta) &&
                CharSequenceCodec.isSentenceTextFile(dataset.rootFile, expectedInDim) -> {
                val vocab = config.effectiveVocab
                val ctxLen = CharSequenceCodec.contextLengthFor(meta, vocab)
                val encodedFile = File(
                    cacheDir,
                    "encoded_${dataset.rootFile.nameWithoutExtension}_ctx${ctxLen}_v${vocab.length}.csv"
                )
                val count = CharSequenceCodec.encodeSentenceDatasetToCsv(
                    sourceFile = dataset.rootFile,
                    destNumericCsv = encodedFile,
                    contextLen = ctxLen,
                    customVocab = vocab
                )
                (if (count > 0) encodedFile else null) to emptyList()
            }

            else -> dataset.rootFile to emptyList()
        }
    }

    fun evaluateValidationDataset(
        context: Context,
        project: WorkspaceProject,
        valDataset: ModalityDataset,
        config: PipelineConfig,
        meta: ModelMetadata?,
        preferredBackend: String,
        maxEvalSamples: Int = config.maxEvalSamples
    ): ValidationSummary? {
        val expectedInDim = config.totalInputElements(meta).coerceIn(1, 65536)
        val shapeArg = config.effectiveInputShape(meta).map { it.toLong() }.toLongArray()
        val (resolvedFile, _) = resolveModalityDatasetCsv(
            context = context,
            project = project,
            dataset = valDataset,
            config = config,
            meta = meta,
            maxSamples = maxEvalSamples
        )
        val lines = resolvedFile?.readLines()?.filter { it.isNotBlank() }.orEmpty()
        if (lines.isEmpty()) return null

        val firstTokens = lines[0].split(",")
        val hasHeader = firstTokens.firstOrNull()?.trim()?.toFloatOrNull() == null
        val allDataRows = if (hasHeader) lines.drop(1) else lines
        val dataRows = if (maxEvalSamples > 0) allDataRows.take(maxEvalSamples) else allDataRows

        var correct = 0
        var totalLoss = 0.0f
        var totalLatency = 0.0f
        var evaluatedCount = 0

        for (row in dataRows) {
            val tokens = row.split(",")
            if (tokens.size >= expectedInDim + 1) {
                val features = tokens.take(expectedInDim).mapNotNull { it.trim().toFloatOrNull() }.toFloatArray()
                val targetClass = tokens[expectedInDim].trim().toIntOrNull() ?: 0
                if (features.size == expectedInDim) {
                    val output = ExecuTorchNativeEngine.executeInference(
                        inputData = features,
                        backend = preferredBackend,
                        inputShape = shapeArg,
                        inputDtype = config.inputDtype,
                        methodName = config.inputMethodName,
                        applySoftmax = config.applySoftmax
                    )
                    totalLatency += output.latencyMs
                    val pred = output.probabilities.indices.maxByOrNull { output.probabilities[it] } ?: 0
                    if (pred == targetClass) correct++
                    val prob = output.probabilities.getOrNull(targetClass) ?: 0.001f
                    totalLoss += -ln(maxOf(1e-7f, prob))
                    evaluatedCount++
                }
            }
        }

        if (evaluatedCount == 0) return null

        return ValidationSummary(
            accuracy = correct.toFloat() / evaluatedCount,
            averageLoss = totalLoss / evaluatedCount,
            evaluatedSamples = evaluatedCount,
            avgLatencyMs = totalLatency / evaluatedCount
        )
    }
}
