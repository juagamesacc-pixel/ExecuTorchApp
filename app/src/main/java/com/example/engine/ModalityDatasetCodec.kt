package com.example.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import android.util.Log
import com.example.workspace.WorkspaceProject
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sqrt

enum class DatasetKind(val badge: String, val taskType: ModelTaskType) {
    TABULAR_CSV("CSV", ModelTaskType.TABULAR_CLASSIFICATION),
    TEXT_CORPUS("TXT", ModelTaskType.TEXT_GENERATION),
    IMAGE_FOLDER("IMG SET", ModelTaskType.IMAGE_VISION),
    IMAGE_FILE("IMG", ModelTaskType.IMAGE_VISION),
    IMAGE_MANIFEST("IMG CSV", ModelTaskType.IMAGE_VISION),
    AUDIO_FOLDER("AUD SET", ModelTaskType.AUDIO_SPECTRUM),
    AUDIO_FILE("AUD", ModelTaskType.AUDIO_SPECTRUM),
    AUDIO_MANIFEST("AUD CSV", ModelTaskType.AUDIO_SPECTRUM)
}

data class ModalityDataset(
    val id: String,
    val displayName: String,
    val projectName: String,
    val kind: DatasetKind,
    val rootFile: File,
    val sampleCount: Int,
    val classLabels: List<String>,
    val summary: String
) {
    val isImage: Boolean get() = kind.taskType == ModelTaskType.IMAGE_VISION
    val isAudio: Boolean get() = kind.taskType == ModelTaskType.AUDIO_SPECTRUM
    val isTabular: Boolean get() = kind == DatasetKind.TABULAR_CSV
    val isTextCorpus: Boolean get() = kind == DatasetKind.TEXT_CORPUS
}

data class LabeledSampleSource(
    val file: File,
    val displayName: String,
    val className: String,
    val labelIndex: Int
)

data class EncodedDatasetResult(
    val csvFile: File,
    val sampleCount: Int,
    val discoveredLabels: List<String>
)

data class DecodedAudioInfo(
    val samples: ShortArray,
    val sampleRateHz: Int,
    val durationSec: Float
)

object ModalityDatasetCodec {
    private const val TAG = "ModalityDatasetCodec"

    val IMAGE_EXTENSIONS = setOf("jpg", "jpeg", "png", "webp", "bmp", "heic", "heif")
    val AUDIO_EXTENSIONS = setOf("wav", "mp3", "m4a", "aac", "ogg", "oga", "opus", "flac", "3gp", "amr")

    fun isImageFileName(name: String): Boolean {
        val ext = name.substringAfterLast('.', "").lowercase(Locale.US)
        return ext in IMAGE_EXTENSIONS
    }

    fun isAudioFileName(name: String): Boolean {
        val ext = name.substringAfterLast('.', "").lowercase(Locale.US)
        return ext in AUDIO_EXTENSIONS
    }

    fun scanProjectDatasets(
        project: WorkspaceProject,
        datasetsDir: File
    ): List<ModalityDataset> {
        if (!datasetsDir.exists() || !datasetsDir.isDirectory) return emptyList()
        val entries = datasetsDir.listFiles() ?: return emptyList()
        val result = mutableListOf<ModalityDataset>()

        // 1. Subfolders inside /datasets (each subfolder can be an Image Set or Audio Set)
        entries.filter { it.isDirectory && !it.name.startsWith(".") }.forEach { dir ->
            val mediaFiles = collectMediaFilesRecursively(dir)
            val imgs = mediaFiles.filter { isImageFileName(it.name) }
            val auds = mediaFiles.filter { isAudioFileName(it.name) }
            when {
                imgs.isNotEmpty() && imgs.size >= auds.size -> {
                    val labels = discoverSubfolderLabels(dir, imgs)
                    result.add(
                        ModalityDataset(
                            id = dir.absolutePath,
                            displayName = dir.name,
                            projectName = project.name,
                            kind = DatasetKind.IMAGE_FOLDER,
                            rootFile = dir,
                            sampleCount = imgs.size,
                            classLabels = labels,
                            summary = "${imgs.size} imgs" + if (labels.isNotEmpty()) " · ${labels.size} cls" else ""
                        )
                    )
                }
                auds.isNotEmpty() -> {
                    val labels = discoverSubfolderLabels(dir, auds)
                    result.add(
                        ModalityDataset(
                            id = dir.absolutePath,
                            displayName = dir.name,
                            projectName = project.name,
                            kind = DatasetKind.AUDIO_FOLDER,
                            rootFile = dir,
                            sampleCount = auds.size,
                            classLabels = labels,
                            summary = "${auds.size} clips" + if (labels.isNotEmpty()) " · ${labels.size} cls" else ""
                        )
                    )
                }
            }
        }

        // 2. Direct files inside /datasets (CSVs, TXTs, or standalone Images / Audio clips)
        entries.filter { it.isFile && !it.name.startsWith(".") }.forEach { file ->
            when {
                isImageFileName(file.name) -> {
                    result.add(
                        ModalityDataset(
                            id = file.absolutePath,
                            displayName = file.name,
                            projectName = project.name,
                            kind = DatasetKind.IMAGE_FILE,
                            rootFile = file,
                            sampleCount = 1,
                            classLabels = listOf(file.nameWithoutExtension),
                            summary = "1 image"
                        )
                    )
                }
                isAudioFileName(file.name) -> {
                    result.add(
                        ModalityDataset(
                            id = file.absolutePath,
                            displayName = file.name,
                            projectName = project.name,
                            kind = DatasetKind.AUDIO_FILE,
                            rootFile = file,
                            sampleCount = 1,
                            classLabels = listOf(file.nameWithoutExtension),
                            summary = "1 audio clip"
                        )
                    )
                }
                file.name.endsWith(".csv", ignoreCase = true) ||
                    file.name.endsWith(".txt", ignoreCase = true) -> {
                    result.add(classifyTextOrCsvFile(project, file))
                }
            }
        }

        // Group standalone direct images/audio if there are multiple loose ones? We already list folders first!
        return result.sortedWith(
            compareByDescending<ModalityDataset> { it.rootFile.isDirectory }
                .thenByDescending { it.rootFile.lastModified() }
        )
    }

    private fun classifyTextOrCsvFile(project: WorkspaceProject, file: File): ModalityDataset {
        val sampleLines = try {
            file.useLines { seq -> seq.filter { it.isNotBlank() }.take(12).toList() }
        } catch (_: Exception) {
            emptyList()
        }
        val lineCount = try {
            var count = 0
            file.useLines { seq ->
                seq.forEach { if (it.isNotBlank()) count++ }
            }
            (count - 1).coerceAtLeast(1)
        } catch (_: Exception) {
            sampleLines.size.coerceAtLeast(0)
        }

        val firstLower = sampleLines.firstOrNull()?.trim()?.lowercase(Locale.US) ?: ""
        val dataSample = if (sampleLines.size > 1) sampleLines.drop(1) else sampleLines

        val looksImageManifest = dataSample.any { row ->
            val firstCol = row.split(",").firstOrNull()?.trim()?.trim('"', '\'') ?: ""
            isImageFileName(firstCol)
        }
        if (looksImageManifest) {
            return ModalityDataset(
                id = file.absolutePath,
                displayName = file.name,
                projectName = project.name,
                kind = DatasetKind.IMAGE_MANIFEST,
                rootFile = file,
                sampleCount = lineCount,
                classLabels = emptyList(),
                summary = "$lineCount image refs"
            )
        }

        val looksAudioManifest = dataSample.any { row ->
            val firstCol = row.split(",").firstOrNull()?.trim()?.trim('"', '\'') ?: ""
            isAudioFileName(firstCol)
        }
        if (looksAudioManifest) {
            return ModalityDataset(
                id = file.absolutePath,
                displayName = file.name,
                projectName = project.name,
                kind = DatasetKind.AUDIO_MANIFEST,
                rootFile = file,
                sampleCount = lineCount,
                classLabels = emptyList(),
                summary = "$lineCount audio refs"
            )
        }

        val isNumericCsv = dataSample.any { row ->
            val parts = row.split(",")
            parts.size >= 2 && parts.dropLast(1).all { it.trim().toFloatOrNull() != null }
        }
        val isTextHeader = firstLower == "sentence" ||
            firstLower.startsWith("sentence,") ||
            firstLower == "text" ||
            firstLower.startsWith("text,")

        val kind = if (!isNumericCsv || isTextHeader) DatasetKind.TEXT_CORPUS else DatasetKind.TABULAR_CSV
        return ModalityDataset(
            id = file.absolutePath,
            displayName = file.name,
            projectName = project.name,
            kind = kind,
            rootFile = file,
            sampleCount = lineCount,
            classLabels = emptyList(),
            summary = if (kind == DatasetKind.TEXT_CORPUS) "$lineCount lines" else "$lineCount rows"
        )
    }

    fun filterForTask(
        datasets: List<ModalityDataset>,
        taskType: ModelTaskType
    ): List<ModalityDataset> {
        return datasets.sortedWith(
            compareByDescending<ModalityDataset> { it.kind.taskType == taskType }
                .thenByDescending { it.kind == DatasetKind.TABULAR_CSV }
                .thenBy { it.displayName.lowercase(Locale.US) }
        )
    }

    fun firstMatchingForTask(
        datasets: List<ModalityDataset>,
        taskType: ModelTaskType,
        preferValidation: Boolean
    ): ModalityDataset? {
        val exact = datasets.filter { it.kind.taskType == taskType }
        if (exact.isNotEmpty()) {
            return if (preferValidation) {
                exact.firstOrNull { it.displayName.contains("val", ignoreCase = true) } ?: exact.lastOrNull()
            } else {
                exact.firstOrNull { it.displayName.contains("train", ignoreCase = true) } ?: exact.firstOrNull()
            }
        }
        val tabular = datasets.filter { it.kind == DatasetKind.TABULAR_CSV }
        if (tabular.isNotEmpty() && taskType == ModelTaskType.TABULAR_CLASSIFICATION) {
            return if (preferValidation) {
                tabular.firstOrNull { it.displayName.contains("val", ignoreCase = true) } ?: tabular.lastOrNull()
            } else {
                tabular.firstOrNull { it.displayName.contains("train", ignoreCase = true) } ?: tabular.firstOrNull()
            }
        }
        return null
    }

    private fun collectMediaFilesRecursively(dir: File): List<File> {
        val out = mutableListOf<File>()
        fun walk(cur: File) {
            val children = cur.listFiles() ?: return
            for (c in children) {
                if (c.name.startsWith(".")) continue
                if (c.isDirectory) {
                    walk(c)
                } else if (c.isFile && (isImageFileName(c.name) || isAudioFileName(c.name))) {
                    out.add(c)
                }
            }
        }
        walk(dir)
        return out.sortedBy { it.absolutePath }
    }

    private fun discoverSubfolderLabels(datasetRoot: File, files: List<File>): List<String> {
        val rootPath = datasetRoot.canonicalPath
        val labels = LinkedHashSet<String>()
        for (f in files) {
            val parent = f.parentFile ?: continue
            if (parent.canonicalPath != rootPath) {
                labels.add(parent.name)
            }
        }
        return labels.toList().sorted()
    }

    fun resolveSamples(
        dataset: ModalityDataset,
        configuredLabels: List<String>,
        projectDir: File
    ): Pair<List<LabeledSampleSource>, List<String>> {
        return when (dataset.kind) {
            DatasetKind.IMAGE_FOLDER, DatasetKind.AUDIO_FOLDER -> {
                val files = collectMediaFilesRecursively(dataset.rootFile).filter {
                    if (dataset.isImage) isImageFileName(it.name) else isAudioFileName(it.name)
                }
                val rootPath = dataset.rootFile.canonicalPath
                val rawClasses = files.map { f ->
                    val parent = f.parentFile
                    if (parent != null && parent.canonicalPath != rootPath) parent.name else "default"
                }
                val labelIndexMap = LinkedHashMap<String, Int>()
                configuredLabels.forEachIndexed { idx, lbl ->
                    if (lbl.isNotBlank() && !labelIndexMap.containsKey(lbl)) {
                        labelIndexMap[lbl] = idx
                    }
                }
                rawClasses.distinct().sorted().forEach { cls ->
                    if (!labelIndexMap.containsKey(cls)) {
                        labelIndexMap[cls] = labelIndexMap.size
                    }
                }
                val samples = files.mapIndexed { idx, f ->
                    val cls = rawClasses[idx]
                    val labelIdx = labelIndexMap[cls] ?: 0
                    val relName = if (cls == "default") f.name else "$cls/${f.name}"
                    LabeledSampleSource(f, relName, cls, labelIdx)
                }
                val resolvedLabels = labelIndexMap.entries.sortedBy { it.value }.map { it.key }
                samples to resolvedLabels
            }

            DatasetKind.IMAGE_FILE, DatasetKind.AUDIO_FILE -> {
                val cls = configuredLabels.firstOrNull() ?: dataset.rootFile.nameWithoutExtension
                listOf(LabeledSampleSource(dataset.rootFile, dataset.rootFile.name, cls, 0)) to listOf(cls)
            }

            DatasetKind.IMAGE_MANIFEST, DatasetKind.AUDIO_MANIFEST -> {
                val lines = try {
                    dataset.rootFile.readLines().map { it.trim() }.filter { it.isNotEmpty() }
                } catch (_: Exception) {
                    emptyList()
                }
                if (lines.isEmpty()) return emptyList<LabeledSampleSource>() to emptyList()
                val firstCol = lines.first().split(",").firstOrNull()?.trim()?.trim('"', '\'') ?: ""
                val hasHeader = !isImageFileName(firstCol) && !isAudioFileName(firstCol)
                val rows = if (hasHeader) lines.drop(1) else lines

                val labelMap = LinkedHashMap<String, Int>()
                configuredLabels.forEachIndexed { idx, lbl ->
                    if (lbl.isNotBlank() && !labelMap.containsKey(lbl)) labelMap[lbl] = idx
                }

                val parsedPairs = mutableListOf<Pair<File, String>>()
                for (row in rows) {
                    val parts = row.split(",").map { it.trim().trim('"', '\'') }
                    val rawPath = parts.getOrNull(0)?.takeIf { it.isNotEmpty() } ?: continue
                    val rawLabel = parts.getOrNull(1)?.takeIf { it.isNotEmpty() } ?: "0"
                    val resolvedFile = resolveManifestMediaFile(rawPath, dataset.rootFile.parentFile, projectDir) ?: continue
                    parsedPairs.add(resolvedFile to rawLabel)
                    if (rawLabel.toIntOrNull() == null && !labelMap.containsKey(rawLabel)) {
                        labelMap[rawLabel] = labelMap.size
                    }
                }

                val samples = parsedPairs.map { (file, rawLabel) ->
                    val numeric = rawLabel.toIntOrNull()
                    val labelIdx = numeric ?: (labelMap[rawLabel] ?: 0)
                    val className = if (numeric != null) {
                        configuredLabels.getOrNull(numeric) ?: "Class $numeric"
                    } else {
                        rawLabel
                    }
                    LabeledSampleSource(file, file.name, className, labelIdx)
                }
                val labels = labelMap.entries.sortedBy { it.value }.map { it.key }
                samples to labels
            }

            DatasetKind.TABULAR_CSV, DatasetKind.TEXT_CORPUS -> emptyList<LabeledSampleSource>() to emptyList()
        }
    }

    private fun resolveManifestMediaFile(rawPath: String, manifestDir: File?, projectDir: File): File? {
        val direct = File(rawPath)
        if (direct.exists() && direct.isFile) return direct
        manifestDir?.let { dir ->
            val rel = File(dir, rawPath)
            if (rel.exists() && rel.isFile) return rel
        }
        val fromProj = File(projectDir, rawPath)
        if (fromProj.exists() && fromProj.isFile) return fromProj
        return null
    }

    fun encodeModalityDatasetToCsv(
        context: Context,
        project: WorkspaceProject,
        dataset: ModalityDataset,
        destCsv: File,
        targetDim: Int,
        config: PipelineConfig,
        maxSamples: Int = 0
    ): EncodedDatasetResult? {
        val (allSamples, discoveredLabels) = resolveSamples(dataset, config.classLabels, project.dir)
        val samples = if (maxSamples > 0) allSamples.take(maxSamples) else allSamples
        if (samples.isEmpty()) return null

        val safeDim = targetDim.coerceIn(1, 65536)
        destCsv.parentFile?.let { if (!it.exists()) it.mkdirs() }

        var writtenCount = 0
        destCsv.bufferedWriter().use { writer ->
            val header = (0 until safeDim).joinToString(",") { "f$it" } + ",label\n"
            writer.write(header)

            for (sample in samples) {
                val features = if (dataset.isImage) {
                    extractImageFeaturesFromFile(
                        file = sample.file,
                        targetDim = safeDim,
                        scale = config.imageScale,
                        colorMode = config.imageColorMode,
                        inputShape = config.inputShape
                    )
                } else {
                    extractAudioFeaturesFromFile(
                        context = context,
                        file = sample.file,
                        targetDim = safeDim,
                        gain = config.audioGain
                    )
                } ?: continue

                val sb = StringBuilder(safeDim * 8 + 8)
                for (i in 0 until safeDim) {
                    sb.append(String.format(Locale.US, "%.5f", features[i])).append(',')
                }
                sb.append(sample.labelIndex).append('\n')
                writer.write(sb.toString())
                writtenCount++
            }
        }

        return if (writtenCount > 0) {
            EncodedDatasetResult(destCsv, writtenCount, discoveredLabels)
        } else {
            null
        }
    }

    fun decodeBoundedBitmapFromUri(context: Context, uri: Uri, maxEdgePx: Int = 256): Bitmap? {
        return try {
            val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, boundsOpts)
            }
            val sampleSize = computeInSampleSize(boundsOpts.outWidth, boundsOpts.outHeight, maxEdgePx)
            val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sampleSize }
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to decode bitmap from URI: ${e.message}")
            null
        }
    }

    fun decodeBoundedBitmapFromFile(file: File, maxEdgePx: Int = 256): Bitmap? {
        if (!file.exists() || !file.isFile) return null
        return try {
            val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            FileInputStream(file).use { stream ->
                BitmapFactory.decodeStream(stream, null, boundsOpts)
            }
            val sampleSize = computeInSampleSize(boundsOpts.outWidth, boundsOpts.outHeight, maxEdgePx)
            val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sampleSize }
            FileInputStream(file).use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to decode bitmap ${file.name}: ${e.message}")
            null
        }
    }

    private fun computeInSampleSize(width: Int, height: Int, maxEdgePx: Int): Int {
        var inSampleSize = 1
        if (width > maxEdgePx || height > maxEdgePx) {
            var halfW = width / 2
            var halfH = height / 2
            while ((halfW / inSampleSize) >= maxEdgePx && (halfH / inSampleSize) >= maxEdgePx) {
                inSampleSize *= 2
            }
        }
        return maxOf(1, inSampleSize)
    }

    fun extractImageFeaturesFromFile(
        file: File,
        targetDim: Int,
        scale: Float = 1.0f,
        colorMode: String = "luma_quads",
        inputShape: List<Int> = emptyList()
    ): FloatArray? {
        val bmp = decodeBoundedBitmapFromFile(file, maxEdgePx = 256) ?: return null
        return try {
            extractBitmapFeatures(bmp, targetDim, scale, colorMode, inputShape)
        } finally {
            bmp.recycle()
        }
    }

    fun extractBitmapFeatures(
        bitmap: Bitmap,
        targetDim: Int = 4,
        scale: Float = 1.0f,
        colorMode: String = "luma_quads",
        inputShape: List<Int> = emptyList()
    ): FloatArray {
        val spatialDims = resolveSpatialLayout(inputShape, targetDim, colorMode)
        if (spatialDims != null) {
            val (channels, height, width, isNchw) = spatialDims
            return extractSpatialTensorFromBitmap(
                bitmap = bitmap,
                channels = channels,
                height = height,
                width = width,
                isNchw = isNchw,
                scale = scale,
                colorMode = colorMode
            )
        }

        val w = bitmap.width.coerceAtLeast(1)
        val h = bitmap.height.coerceAtLeast(1)
        val stepX = maxOf(1, w / 32)
        val stepY = maxOf(1, h / 32)

        var rSum = 0.0
        var gSum = 0.0
        var bSum = 0.0
        var lumaSqSum = 0.0
        var q0 = 0.0
        var q1 = 0.0
        var q2 = 0.0
        var q3 = 0.0
        var c0 = 0
        var c1 = 0
        var c2 = 0
        var c3 = 0
        var count = 0

        val gridSum = DoubleArray(16)
        val gridCnt = IntArray(16)

        for (y in 0 until h step stepY) {
            val gy = ((y * 4) / h).coerceIn(0, 3)
            for (x in 0 until w step stepX) {
                val gx = ((x * 4) / w).coerceIn(0, 3)
                val px = bitmap.getPixel(x, y)
                val r = ((px shr 16) and 0xFF) / 255.0
                val g = ((px shr 8) and 0xFF) / 255.0
                val b = (px and 0xFF) / 255.0
                val luma = 0.299 * r + 0.587 * g + 0.114 * b
                rSum += r
                gSum += g
                bSum += b
                lumaSqSum += luma * luma

                val cell = gy * 4 + gx
                gridSum[cell] += luma
                gridCnt[cell]++

                when {
                    y < h / 2 && x < w / 2 -> { q0 += luma; c0++ }
                    y < h / 2 && x >= w / 2 -> { q1 += luma; c1++ }
                    y >= h / 2 && x < w / 2 -> { q2 += luma; c2++ }
                    else -> { q3 += luma; c3++ }
                }
                count++
            }
        }

        val n = maxOf(1, count)
        val base = when (colorMode) {
            "rgb_luma" -> floatArrayOf(
                ((rSum / n) * scale).toFloat(),
                ((gSum / n) * scale).toFloat(),
                ((bSum / n) * scale).toFloat(),
                (sqrt(lumaSqSum / n) * scale).toFloat()
            )
            "patch_grid" -> floatArrayOf(
                ((q0 / maxOf(1, c0)) * scale).toFloat(),
                ((q1 / maxOf(1, c1)) * scale).toFloat(),
                ((q2 / maxOf(1, c2)) * scale).toFloat(),
                ((q3 / maxOf(1, c3)) * scale).toFloat(),
                ((rSum / n) * scale).toFloat(),
                ((bSum / n) * scale).toFloat()
            )
            else -> floatArrayOf(
                ((q0 / maxOf(1, c0)) * scale).toFloat(),
                ((q1 / maxOf(1, c1)) * scale).toFloat(),
                ((q2 / maxOf(1, c2)) * scale).toFloat(),
                ((q3 / maxOf(1, c3)) * scale).toFloat()
            )
        }

        val safeTarget = targetDim.coerceIn(1, 262144)
        if (safeTarget <= base.size) {
            return base.copyOf(safeTarget)
        }

        // For larger input dimensions without explicit spatial tensor dims, populate high-res grayscale spatial patches
        if (safeTarget >= 49) {
            val side = sqrt(safeTarget.toDouble()).toInt().coerceIn(7, 128)
            val grid = extractSpatialTensorFromBitmap(
                bitmap = bitmap,
                channels = 1,
                height = side,
                width = side,
                isNchw = true,
                scale = scale,
                colorMode = colorMode
            )
            return FloatArray(safeTarget) { idx -> grid[idx % grid.size] }
        }

        val extended = FloatArray(safeTarget)
        for (i in base.indices) {
            if (i < safeTarget) extended[i] = base[i]
        }
        val extraPool = FloatArray(20)
        for (cell in 0 until 16) {
            extraPool[cell] = ((gridSum[cell] / maxOf(1, gridCnt[cell])) * scale).toFloat()
        }
        extraPool[16] = ((rSum / n) * scale).toFloat()
        extraPool[17] = ((gSum / n) * scale).toFloat()
        extraPool[18] = ((bSum / n) * scale).toFloat()
        extraPool[19] = (sqrt(lumaSqSum / n) * scale).toFloat()

        for (i in base.size until safeTarget) {
            extended[i] = extraPool[(i - base.size) % extraPool.size]
        }
        return extended
    }

    private data class SpatialLayout(val channels: Int, val height: Int, val width: Int, val isNchw: Boolean)

    private fun resolveSpatialLayout(
        inputShape: List<Int>,
        targetDim: Int,
        colorMode: String
    ): SpatialLayout? {
        if (inputShape.size == 4) {
            val d1 = inputShape[1]
            val d2 = inputShape[2]
            val d3 = inputShape[3]
            return when {
                d1 in 1..4 && d2 > 1 && d3 > 1 -> SpatialLayout(d1, d2, d3, isNchw = true)
                d3 in 1..4 && d1 > 1 && d2 > 1 -> SpatialLayout(d3, d1, d2, isNchw = false)
                else -> null
            }
        }
        if (inputShape.size == 3) {
            val d0 = inputShape[0]
            val d1 = inputShape[1]
            val d2 = inputShape[2]
            return when {
                d0 in 1..4 && d1 > 1 && d2 > 1 -> SpatialLayout(d0, d1, d2, isNchw = true)
                d2 in 1..4 && d0 > 1 && d1 > 1 -> SpatialLayout(d2, d0, d1, isNchw = false)
                else -> null
            }
        }
        if (colorMode == "tensor_rgb" && targetDim >= 12 && targetDim % 3 == 0) {
            val perChannel = targetDim / 3
            val side = sqrt(perChannel.toDouble()).toInt()
            if (side * side == perChannel && side >= 2) {
                return SpatialLayout(3, side, side, isNchw = true)
            }
        }
        if (colorMode == "tensor_gray" && targetDim >= 4) {
            val side = sqrt(targetDim.toDouble()).toInt()
            if (side * side == targetDim && side >= 2) {
                return SpatialLayout(1, side, side, isNchw = true)
            }
        }
        return null
    }

    private fun extractSpatialTensorFromBitmap(
        bitmap: Bitmap,
        channels: Int,
        height: Int,
        width: Int,
        isNchw: Boolean,
        scale: Float,
        colorMode: String
    ): FloatArray {
        val h = height.coerceIn(1, 512)
        val w = width.coerceIn(1, 512)
        val c = channels.coerceIn(1, 4)
        val scaled = if (bitmap.width != w || bitmap.height != h) {
            Bitmap.createScaledBitmap(bitmap, w, h, true)
        } else {
            bitmap
        }
        return try {
            val pixels = IntArray(w * h)
            scaled.getPixels(pixels, 0, w, 0, 0, w, h)
            val out = FloatArray(c * h * w)
            val signed = colorMode == "tensor_signed"
            val planeSize = h * w
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val idx = y * w + x
                    val px = pixels[idx]
                    val r = ((px shr 16) and 0xFF) / 255.0f
                    val g = ((px shr 8) and 0xFF) / 255.0f
                    val b = (px and 0xFF) / 255.0f
                    val luma = 0.299f * r + 0.587f * g + 0.114f * b
                    for (ch in 0 until c) {
                        val rawCh = when {
                            c == 1 -> luma
                            ch == 0 -> r
                            ch == 1 -> g
                            ch == 2 -> b
                            else -> ((px ushr 24) and 0xFF) / 255.0f
                        }
                        val valNorm = if (signed) ((rawCh * 2f) - 1f) * scale else rawCh * scale
                        if (isNchw) {
                            out[ch * planeSize + idx] = valNorm
                        } else {
                            out[idx * c + ch] = valNorm
                        }
                    }
                }
            }
            out
        } finally {
            if (scaled !== bitmap) {
                scaled.recycle()
            }
        }
    }

    fun extractAudioFeaturesFromFile(
        context: Context,
        file: File,
        targetDim: Int,
        gain: Float = 1.0f
    ): FloatArray? {
        val decoded = decodeAudioFile(context, file) ?: return null
        return extractAudioFeatures(decoded.samples, decoded.samples.size, targetDim, gain)
    }

    fun decodeAudioUri(context: Context, uri: Uri, maxSeconds: Int = 6): DecodedAudioInfo? {
        var tempFile: File? = null
        return try {
            val ext = queryDisplayName(context, uri).substringAfterLast('.', "tmp")
            tempFile = File.createTempFile("execulab_aud_", ".$ext", context.cacheDir)
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(tempFile).use { output ->
                    input.copyTo(output)
                }
            } ?: return null
            decodeAudioFile(context, tempFile, maxSeconds)
        } catch (e: Exception) {
            Log.w(TAG, "Audio URI decode failed: ${e.message}")
            null
        } finally {
            tempFile?.delete()
        }
    }

    fun decodeAudioFile(context: Context, file: File, maxSeconds: Int = 6): DecodedAudioInfo? {
        if (!file.exists() || !file.isFile) return null
        if (file.extension.equals("wav", ignoreCase = true)) {
            parsePcmWav(file, maxSeconds)?.let { return it }
        }
        return decodeViaMediaExtractor(file, maxSeconds)
    }

    private fun parsePcmWav(file: File, maxSeconds: Int): DecodedAudioInfo? {
        return try {
            val bytes = file.readBytes()
            if (bytes.size < 44) return null
            val riff = String(bytes, 0, 4, Charsets.US_ASCII)
            val wave = String(bytes, 8, 4, Charsets.US_ASCII)
            if (riff != "RIFF" || wave != "WAVE") return null

            var audioFormat = 1
            var channels = 1
            var sampleRate = 16000
            var bitsPerSample = 16
            var dataOffset = -1
            var dataSize = 0

            var offset = 12
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            while (offset + 8 <= bytes.size) {
                val chunkId = String(bytes, offset, 4, Charsets.US_ASCII)
                val chunkSize = buf.getInt(offset + 4).coerceAtLeast(0)
                val bodyStart = offset + 8
                if (chunkId == "fmt " && bodyStart + 16 <= bytes.size) {
                    audioFormat = buf.getShort(bodyStart).toInt() and 0xFFFF
                    channels = (buf.getShort(bodyStart + 2).toInt() and 0xFFFF).coerceAtLeast(1)
                    sampleRate = buf.getInt(bodyStart + 4).coerceAtLeast(8000)
                    bitsPerSample = buf.getShort(bodyStart + 14).toInt() and 0xFFFF
                } else if (chunkId == "data") {
                    dataOffset = bodyStart
                    dataSize = min(chunkSize, bytes.size - bodyStart)
                    break
                }
                offset = bodyStart + chunkSize + (chunkSize % 2)
            }

            if (audioFormat != 1 || dataOffset < 0 || dataSize <= 0) return null
            if (bitsPerSample != 16 && bitsPerSample != 8) return null

            val bytesPerSample = bitsPerSample / 8
            val frameSize = bytesPerSample * channels
            val maxFrames = min(dataSize / frameSize, sampleRate * maxSeconds)
            if (maxFrames <= 0) return null

            val samples = ShortArray(maxFrames)
            for (i in 0 until maxFrames) {
                val sampleBytePos = dataOffset + i * frameSize
                if (bitsPerSample == 16 && sampleBytePos + 1 < bytes.size) {
                    samples[i] = buf.getShort(sampleBytePos)
                } else if (bitsPerSample == 8 && sampleBytePos < bytes.size) {
                    val u = (bytes[sampleBytePos].toInt() and 0xFF) - 128
                    samples[i] = (u shl 8).toShort()
                }
            }
            DecodedAudioInfo(
                samples = samples,
                sampleRateHz = sampleRate,
                durationSec = maxFrames.toFloat() / sampleRate.toFloat()
            )
        } catch (_: Exception) {
            null
        }
    }

    private fun decodeViaMediaExtractor(file: File, maxSeconds: Int): DecodedAudioInfo? {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        return try {
            extractor.setDataSource(file.absolutePath)
            var audioTrackIndex = -1
            var trackFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    trackFormat = fmt
                    break
                }
            }
            val fmt = trackFormat ?: return null
            if (audioTrackIndex < 0) return null
            extractor.selectTrack(audioTrackIndex)

            val mime = fmt.getString(MediaFormat.KEY_MIME) ?: return null
            val sampleRate = if (fmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE).coerceAtLeast(8000)
            } else 16000
            var channels = if (fmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
            } else 1

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(fmt, null, null, 0)
            codec.start()

            val maxMonoSamples = sampleRate * maxSeconds
            val collected = ArrayList<Short>(minOf(maxMonoSamples, 32768))
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var isFloatPcm = false

            while (!outputDone && collected.size < maxMonoSamples) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)
                        val sampleSize = if (inBuf != null) extractor.readSampleData(inBuf, 0) else -1
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(inIdx, 0, sampleSize, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(info, 10_000L)
                when {
                    outIdx >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outIdx)
                        if (outBuf != null && info.size > 0) {
                            outBuf.position(info.offset)
                            outBuf.limit(info.offset + info.size)
                            val chunk = ByteArray(info.size)
                            outBuf.get(chunk)
                            val bb = ByteBuffer.wrap(chunk).order(ByteOrder.LITTLE_ENDIAN)

                            if (isFloatPcm) {
                                val step = 4 * channels
                                var pos = 0
                                while (pos + step <= chunk.size && collected.size < maxMonoSamples) {
                                    var sum = 0f
                                    for (c in 0 until channels) {
                                        sum += bb.getFloat(pos + c * 4)
                                    }
                                    val mono = (sum / channels).coerceIn(-1f, 1f)
                                    collected.add((mono * 32767f).toInt().toShort())
                                    pos += step
                                }
                            } else {
                                val step = 2 * channels
                                var pos = 0
                                while (pos + step <= chunk.size && collected.size < maxMonoSamples) {
                                    var sum = 0
                                    for (c in 0 until channels) {
                                        sum += bb.getShort(pos + c * 2).toInt()
                                    }
                                    collected.add((sum / channels).toShort())
                                    pos += step
                                }
                            }
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val outFmt = codec.outputFormat
                        if (outFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                            channels = outFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
                        }
                        if (outFmt.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                            isFloatPcm = outFmt.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
                        }
                    }
                }
            }

            if (collected.isEmpty()) return null
            val arr = ShortArray(collected.size) { collected[it] }
            DecodedAudioInfo(
                samples = arr,
                sampleRateHz = sampleRate,
                durationSec = arr.size.toFloat() / sampleRate.toFloat()
            )
        } catch (e: Exception) {
            Log.w(TAG, "MediaExtractor decode error for ${file.name}: ${e.message}")
            null
        } finally {
            try { codec?.stop() } catch (_: Exception) {}
            try { codec?.release() } catch (_: Exception) {}
            try { extractor.release() } catch (_: Exception) {}
        }
    }

    fun computeAudioBands(samples: ShortArray, count: Int, gain: Float = 1.0f): FloatArray {
        val safeCount = min(count, samples.size)
        if (safeCount <= 1) return floatArrayOf(0.08f, 0.08f, 0.08f, 0.08f)

        var sqSum = 0.0
        var lowDiffSum = 0.0
        var zeroCrossings = 0
        var peak = 0

        var prev = samples[0].toInt()
        for (i in 0 until safeCount) {
            val s = samples[i].toInt()
            val absS = abs(s)
            if (absS > peak) peak = absS
            val norm = s / 32768.0
            sqSum += norm * norm
            if (i > 0) {
                lowDiffSum += abs(s - prev) / 32768.0
                if ((s >= 0 && prev < 0) || (s < 0 && prev >= 0)) {
                    zeroCrossings++
                }
            }
            prev = s
        }

        val rms = sqrt(sqSum / safeCount).toFloat()
        val avgDelta = (lowDiffSum / safeCount).toFloat()
        val zcr = (zeroCrossings.toFloat() / safeCount).coerceIn(0f, 1f)
        val peakNorm = (peak / 32768f).coerceIn(0f, 1f)
        val g = gain.coerceIn(0.2f, 10.0f)

        return floatArrayOf(
            (rms * 4.5f * g).coerceIn(0.05f, 1.0f),
            (avgDelta * 5.0f * g).coerceIn(0.05f, 1.0f),
            (zcr * 2.5f * g).coerceIn(0.05f, 1.0f),
            (peakNorm * g).coerceIn(0.05f, 1.0f)
        )
    }

    fun extractAudioFeatures(
        samples: ShortArray,
        count: Int,
        targetDim: Int,
        gain: Float = 1.0f
    ): FloatArray {
        val base4 = computeAudioBands(samples, count, gain)
        val safeTarget = targetDim.coerceIn(1, 65536)
        if (safeTarget <= 4) {
            return base4.copyOf(safeTarget)
        }
        val safeCount = min(count, samples.size).coerceAtLeast(1)
        val result = FloatArray(safeTarget)
        for (i in 0 until 4) {
            result[i] = base4[i]
        }

        val remaining = safeTarget - 4
        val windows = maxOf(1, (remaining + 3) / 4)
        val winLen = maxOf(1, safeCount / windows)
        val pool = ArrayList<Float>(windows * 4)
        for (w in 0 until windows) {
            val start = w * winLen
            val end = min(safeCount, start + winLen)
            if (end <= start) {
                pool.addAll(base4.toList())
            } else {
                val slice = samples.copyOfRange(start, end)
                pool.addAll(computeAudioBands(slice, slice.size, gain).toList())
            }
        }
        for (i in 4 until safeTarget) {
            result[i] = pool[(i - 4) % pool.size]
        }
        return result
    }

    /**
     * Imports user-selected files (images or audio URIs) into
     * `<project>/datasets/<datasetName>/<classLabel>/<filename>`.
     */
    fun importMediaUrisToDataset(
        context: Context,
        datasetsRoot: File,
        datasetName: String,
        classLabel: String,
        uris: List<Uri>,
        isImage: Boolean
    ): Int {
        val safeDs = datasetName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank {
            if (isImage) "image_dataset" else "audio_dataset"
        }
        val safeCls = classLabel.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank { "class_0" }
        val targetDir = File(File(datasetsRoot, safeDs), safeCls).apply { if (!exists()) mkdirs() }
        var imported = 0
        uris.forEachIndexed { idx, uri ->
            val rawName = queryDisplayName(context, uri)
            val fallbackExt = if (isImage) "jpg" else "wav"
            val sanitizedName = rawName.replace(Regex("[^a-zA-Z0-9._-]"), "_").let { n ->
                if (n.contains('.')) n else "sample_${idx + 1}.$fallbackExt"
            }
            var dest = File(targetDir, sanitizedName)
            if (dest.exists()) {
                val base = dest.nameWithoutExtension
                val ext = dest.extension.ifEmpty { fallbackExt }
                dest = File(targetDir, "${base}_${System.currentTimeMillis() % 100000}.$ext")
            }
            try {
                context.contentResolver.openInputStream(uri)?.use { input ->
                    FileOutputStream(dest).use { out -> input.copyTo(out) }
                }
                if (dest.exists() && dest.length() > 0L) imported++
            } catch (e: Exception) {
                Log.w(TAG, "Failed importing $sanitizedName: ${e.message}")
            }
        }
        return imported
    }

    /**
     * Imports a user-chosen SAF directory (`OpenDocumentTree`) into
     * `<project>/datasets/<datasetName>/...`, preserving class subfolders if present
     * or placing flat files under [fallbackClassLabel].
     */
    fun importDocumentTreeToDataset(
        context: Context,
        datasetsRoot: File,
        treeUri: Uri,
        datasetName: String,
        fallbackClassLabel: String,
        expectImages: Boolean
    ): Int {
        val safeDs = datasetName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank {
            if (expectImages) "image_dataset" else "audio_dataset"
        }
        val safeFallbackCls = fallbackClassLabel.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank { "class_0" }
        val targetRoot = File(datasetsRoot, safeDs).apply { if (!exists()) mkdirs() }
        val rootDocId = DocumentsContract.getTreeDocumentId(treeUri)

        var imported = 0
        fun copyFile(docUri: Uri, className: String, displayName: String) {
            val matchesModality = if (expectImages) {
                isImageFileName(displayName)
            } else {
                isAudioFileName(displayName)
            }
            if (!matchesModality) return

            val safeCls = className.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank { safeFallbackCls }
            val clsDir = File(targetRoot, safeCls).apply { if (!exists()) mkdirs() }
            val safeFileName = displayName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
            val dest = File(clsDir, safeFileName)
            try {
                context.contentResolver.openInputStream(docUri)?.use { input ->
                    FileOutputStream(dest).use { out -> input.copyTo(out) }
                }
                if (dest.exists() && dest.length() > 0L) imported++
            } catch (e: Exception) {
                Log.w(TAG, "Tree import copy failed for $displayName: ${e.message}")
            }
        }

        fun traverse(parentDocId: String, currentClassName: String?, depth: Int) {
            if (depth > 3) return
            val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId)
            val projection = arrayOf(
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE
            )
            context.contentResolver.query(childrenUri, projection, null, null, null)?.use { cursor ->
                val idIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val nameIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                val mimeIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                while (cursor.moveToNext()) {
                    val docId = if (idIdx >= 0) cursor.getString(idIdx) else continue
                    val name = (if (nameIdx >= 0) cursor.getString(nameIdx) else null) ?: continue
                    val mime = (if (mimeIdx >= 0) cursor.getString(mimeIdx) else null) ?: ""
                    if (name.startsWith(".")) continue
                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                        traverse(docId, name, depth + 1)
                    } else {
                        val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
                        copyFile(docUri, currentClassName ?: safeFallbackCls, name)
                    }
                }
            }
        }

        try {
            traverse(rootDocId, null, 0)
        } catch (e: Exception) {
            Log.w(TAG, "Document tree traversal failed: ${e.message}")
        }
        return imported
    }

    fun queryDisplayName(context: Context, uri: Uri): String {
        try {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) {
                        val name = cursor.getString(idx)
                        if (!name.isNullOrBlank()) return name
                    }
                }
            }
        } catch (_: Exception) {
        }
        return uri.lastPathSegment?.substringAfterLast("/")?.substringAfterLast(":") ?: "sample_file"
    }
}
