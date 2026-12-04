package com.example.ai

import android.content.Context
import com.example.ai.db.ExperimentLedgerEntity
import com.example.ai.db.ProjectChatRepository
import com.example.engine.CharSequenceCodec
import com.example.engine.DatasetTrainingRunner
import com.example.engine.EpochProgressCallback
import com.example.engine.ExecuTorchNativeEngine
import com.example.engine.ModalityDataset
import com.example.engine.ModalityDatasetCodec
import com.example.engine.ModelMetadata
import com.example.engine.ModelTaskType
import com.example.engine.PipelineConfig
import com.example.python.PythonExportBridge
import com.example.ui.EpochMetric
import com.example.ui.ValidationSummary
import com.example.workspace.WorkspaceFile
import com.example.workspace.WorkspaceFolder
import com.example.workspace.WorkspaceManager
import com.example.workspace.WorkspaceProject
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class AgentTrainParams(
    val configPath: String? = null,
    val modelPath: String? = null,
    val trainDataset: String? = null,
    val valDataset: String? = null,
    val epochs: Int? = null,
    val learningRate: Float? = null,
    val batchSize: Int? = null,
    val hiddenDim: Int? = null,
    val notes: String? = null
)

data class AgentTrainRunResult(
    val observation: String,
    val modelFile: WorkspaceFile? = null,
    val configFile: WorkspaceFile? = null,
    val updatedConfig: PipelineConfig? = null,
    val epochMetrics: List<EpochMetric> = emptyList(),
    val validationSummary: ValidationSummary? = null,
    val blockedDuplicate: Boolean = false,
    val ledgerEntry: ExperimentLedgerEntity? = null
)

class AgentToolsExecutor(
    private val appContext: Context,
    private val workspaceManager: WorkspaceManager,
    private val exportBridge: PythonExportBridge,
    private val chatRepository: ProjectChatRepository
) {
    fun normalizeRelativePath(raw: String): String {
        var cleaned = raw.trim().replace('\\', '/')
        if (cleaned.startsWith("/proj/")) cleaned = cleaned.removePrefix("/proj/")
        cleaned = cleaned.trimStart('/')
        return cleaned
    }

    fun resolveInsideProject(project: WorkspaceProject, relPath: String): File? {
        if (relPath.isBlank()) return null
        val rootCanonical = project.dir.canonicalFile
        val candidate = File(rootCanonical, relPath).canonicalFile
        val rootPrefix = rootCanonical.path.trimEnd('/') + File.separator
        if (candidate.path != rootCanonical.path && !candidate.path.startsWith(rootPrefix)) {
            return null
        }
        return candidate
    }

    fun readSelectiveProjectFile(project: WorkspaceProject, relPath: String): String {
        val target = resolveInsideProject(project, relPath)
            ?: return "[ERROR: Path '$relPath' is outside active project '${project.name}'.]"
        if (!target.exists() || !target.isFile) {
            return "[ERROR: File '$relPath' does not exist in '${project.name}'.]"
        }

        val lower = target.name.lowercase(Locale.US)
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

    fun writeConfinedFile(
        project: WorkspaceProject,
        relPath: String,
        content: String,
        appendMode: Boolean
    ): String {
        val cleanedRel = normalizeRelativePath(relPath)
        val normalizedRel = if (!cleanedRel.contains('/')) {
            val folder = workspaceManager.inferFolderForFileName(cleanedRel)
            "${folder.dirName}/$cleanedRel"
        } else {
            cleanedRel
        }

        val target = resolveInsideProject(project, normalizedRel)
            ?: throw SecurityException("Refusing to write outside active project '${project.name}': $normalizedRel")

        val lower = target.name.lowercase(Locale.US)
        if (lower.endsWith(".pte") || lower.endsWith(".bin") || lower.endsWith(".so")) {
            throw IllegalArgumentException("AI agent cannot directly overwrite binary container '${target.name}'. Use SYNC_AND_BUILD_MODEL.")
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

    fun saveTaskReport(
        project: WorkspaceProject,
        suggestedPath: String?,
        markdownContent: String
    ): String {
        val raw = normalizeRelativePath(suggestedPath.orEmpty())
        val fileNameOnly = raw.substringAfterLast('/').ifBlank {
            val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            "agent_report_$ts.md"
        }.let { name ->
            if (name.endsWith(".md", ignoreCase = true)) name else "$name.md"
        }
        val relPath = "${WorkspaceFolder.REPORTS.dirName}/$fileNameOnly"
        return writeConfinedFile(project, relPath, markdownContent, appendMode = false)
    }

    suspend fun runPythonScript(
        project: WorkspaceProject,
        targetPath: String?,
        inlineScript: String?,
        onStatusLog: (String) -> Unit
    ): String {
        val logs = mutableListOf<String>()
        val rel = normalizeRelativePath(targetPath.orEmpty())
        val existingFile = if (rel.isNotBlank()) resolveInsideProject(project, rel)?.takeIf { it.isFile } else null

        val scriptContent = when {
            !inlineScript.isNullOrBlank() && existingFile == null -> inlineScript
            existingFile != null -> existingFile.readText()
            !inlineScript.isNullOrBlank() -> inlineScript
            else -> return "[ERROR: Neither an existing script path nor inline Python code was provided.]"
        }

        val resolvedWsFile = existingFile?.let { file ->
            WorkspaceFile(
                name = file.name,
                projectName = project.name,
                folder = WorkspaceFolder.SCRIPTS,
                file = file,
                sizeBytes = file.length(),
                lastModified = file.lastModified()
            )
        }

        val expanded = workspaceManager.expandPathConstantsInText(scriptContent, project)
        val ok = exportBridge.runLocalPythonScript(
            scriptContent = expanded,
            project = project,
            scriptFile = resolvedWsFile
        ) { line ->
            logs.add(line)
            onStatusLog(line)
        }

        val tailLogs = logs.takeLast(30).joinToString("\n").take(3500)
        return if (ok) {
            "Python execution SUCCEEDED (${existingFile?.name ?: "inline"}):\n$tailLogs"
        } else {
            "Python execution FINISHED WITH ERRORS (${existingFile?.name ?: "inline"}):\n$tailLogs"
        }
    }

    fun syncAndBuildModel(
        project: WorkspaceProject,
        configRelPath: String?,
        modelRelPath: String?
    ): String {
        val configFile = resolveConfigWorkspaceFile(project, configRelPath)
        val cfg = configFile?.let { PipelineConfig.fromConfigFile(it.file, null) } ?: PipelineConfig(projectName = project.name)

        val desiredModelName = normalizeRelativePath(modelRelPath.orEmpty())
            .substringAfterLast('/')
            .ifBlank {
                cfg.projectName.replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank { "model" } + "_model.pte"
            }

        val logs = mutableListOf<String>()
        val built = exportBridge.buildTrainableEt12Model(
            project = project,
            modelName = desiredModelName,
            inputDim = cfg.inputDim,
            hiddenDim = cfg.hiddenDim,
            outputDim = cfg.outputDim
        ) { logs.add(it) }

        return if (built != null) {
            val meta = ExecuTorchNativeEngine.loadModelFile(built.file.absolutePath)
            "Synced config '${configFile?.name ?: "default"}' and built trainable model '${WorkspaceFolder.MODELS.dirName}/${built.name}' [in=${meta.inputDim}, hidden=${meta.hiddenDim}, out=${meta.outputDim}, params=${meta.totalParameters}]. Logs: ${logs.joinToString(" | ")}"
        } else {
            "[ERROR: Failed to build trainable ET12 model '$desiredModelName': ${logs.joinToString(" | ")}]"
        }
    }

    suspend fun trainAndEvaluate(
        project: WorkspaceProject,
        sessionId: String,
        params: AgentTrainParams,
        preferredBackend: String,
        onEpochUpdate: (List<EpochMetric>, String) -> Unit,
        onValidationUpdate: (ValidationSummary) -> Unit,
        onStatusUpdate: (String) -> Unit
    ): AgentTrainRunResult {
        currentCoroutineContext().ensureActive()

        val configWsFile = resolveConfigWorkspaceFile(project, params.configPath)
        val baseConfig = configWsFile?.let { PipelineConfig.fromConfigFile(it.file, null) }
            ?: PipelineConfig(projectName = project.name)

        val datasetsDir = workspaceManager.getFolderDir(project, WorkspaceFolder.DATASETS)
        val modalityDatasets = ModalityDatasetCodec.scanProjectDatasets(project, datasetsDir)
        if (modalityDatasets.isEmpty()) {
            return AgentTrainRunResult(
                observation = "[ERROR: No datasets found in '${project.name}/datasets'. Write or generate a dataset first before training.]"
            )
        }

        val trainDataset = resolveDataset(
            datasets = modalityDatasets,
            requestedName = params.trainDataset ?: baseConfig.trainDatasetName,
            taskType = baseConfig.taskType,
            preferValidation = false
        ) ?: return AgentTrainRunResult(
            observation = "[ERROR: Could not resolve a training dataset in '${project.name}/datasets'.]"
        )

        val valDataset = resolveDataset(
            datasets = modalityDatasets,
            requestedName = params.valDataset ?: baseConfig.valDatasetName,
            taskType = baseConfig.taskType,
            preferValidation = true
        )?.takeIf { it.id != trainDataset.id || modalityDatasets.size == 1 }
            ?: modalityDatasets.firstOrNull { it.displayName.contains("val", ignoreCase = true) }

        val mergedConfig = baseConfig.copy(
            hiddenDim = (params.hiddenDim ?: baseConfig.hiddenDim).coerceIn(2, 512),
            epochs = (params.epochs ?: baseConfig.epochs).coerceIn(1, 500),
            learningRate = (params.learningRate ?: baseConfig.learningRate).coerceIn(0.00001f, 1.0f),
            batchSize = (params.batchSize ?: baseConfig.batchSize).coerceIn(1, 512),
            trainDatasetName = trainDataset.displayName,
            valDatasetName = valDataset?.displayName ?: baseConfig.valDatasetName
        )

        // Persist updated hyperparameters back to config file so workspace config matches trial
        val activeConfigFile = configWsFile ?: workspaceManager.createFile(
            project = project,
            folder = WorkspaceFolder.CONFIGS,
            rawName = "pipeline_config.json",
            initialContent = mergedConfig.toJsonString()
        )
        val existingCfgText = if (activeConfigFile.file.exists()) activeConfigFile.file.readText() else null
        val serializedCfg = if (activeConfigFile.name.endsWith(".yaml", ignoreCase = true) ||
            activeConfigFile.name.endsWith(".yml", ignoreCase = true)
        ) {
            mergedConfig.toYamlString()
        } else {
            mergedConfig.toJsonString(existingCfgText)
        }
        workspaceManager.writeFile(activeConfigFile, serializedCfg)

        val trainFp = DatasetTrainingRunner.computeDatasetFingerprint(trainDataset.rootFile)
        val valFp = valDataset?.let { DatasetTrainingRunner.computeDatasetFingerprint(it.rootFile) } ?: "none"
        val signature = buildString {
            append(mergedConfig.taskType.key)
            append("|in=").append(mergedConfig.inputDim)
            append("|hid=").append(mergedConfig.hiddenDim)
            append("|out=").append(mergedConfig.outputDim)
            append("|ep=").append(mergedConfig.epochs)
            append("|lr=").append(String.format(Locale.US, "%.5f", mergedConfig.learningRate))
            append("|bs=").append(mergedConfig.batchSize)
            append("|tr=").append(trainDataset.displayName).append(':').append(trainFp)
            append("|va=").append(valDataset?.displayName ?: "none").append(':').append(valFp)
        }

        // Anti-loop Ledger check: block identical already-tested configurations
        val priorTrial = chatRepository.findLedgerBySignature(signature)
        if (priorTrial != null) {
            val valStr = priorTrial.valAccuracy?.let {
                String.format(Locale.US, "%.1f%% (loss=%.4f)", it * 100f, priorTrial.valLoss ?: 0f)
            } ?: "N/A"
            return AgentTrainRunResult(
                blockedDuplicate = true,
                observation = "BLOCKED_DUPLICATE_CONFIG: Signature [$signature] was ALREADY tested in ledger #${priorTrial.id} (status=${priorTrial.status}, trainAcc=${String.format(Locale.US, "%.1f%%", priorTrial.finalTrainAccuracy * 100f)}, valAcc=$valStr). Do NOT repeat the exact same config+dataset. Mutate hidden_dim, learning_rate, epochs, batch_size, or improve/augment the dataset first.",
                configFile = activeConfigFile,
                updatedConfig = mergedConfig
            )
        }

        // Resolve or build matching trainable ET12 model
        val modelFile = ensureMatchingTrainableModel(
            project = project,
            requestedModelPath = params.modelPath,
            config = mergedConfig,
            onStatusUpdate = onStatusUpdate
        ) ?: return AgentTrainRunResult(
            observation = "[ERROR: Failed to build or load a trainable ET12 .pte model for [${mergedConfig.inputDim}->${mergedConfig.hiddenDim}->${mergedConfig.outputDim}].]"
        )

        val meta: ModelMetadata = ExecuTorchNativeEngine.loadModelFile(modelFile.file.absolutePath)
        if (!meta.isTrainable) {
            return AgentTrainRunResult(
                observation = "[ERROR: Model '${modelFile.name}' is an inference-only FlatBuffer .pte and cannot be trained on-device. Specify a new model_path like models/tuned_model.pte.]"
            )
        }

        onStatusUpdate("Encoding dataset ${trainDataset.displayName}...")
        val (resolvedTrainCsv, _) = DatasetTrainingRunner.resolveModalityDatasetCsv(
            context = appContext,
            project = project,
            dataset = trainDataset,
            config = mergedConfig,
            meta = meta
        )
        if (resolvedTrainCsv == null || !resolvedTrainCsv.exists()) {
            val failEntry = recordFailedLedgerEntry(
                sessionId = sessionId,
                signature = signature,
                configFilePath = "configs/${activeConfigFile.name}",
                modelFilePath = "models/${modelFile.name}",
                trainDatasetName = trainDataset.displayName,
                valDatasetName = valDataset?.displayName ?: "",
                config = mergedConfig,
                notes = "Dataset encoding failed for ${trainDataset.displayName}"
            )
            return AgentTrainRunResult(
                observation = "[ERROR: Could not decode training CSV samples from '${trainDataset.displayName}' for inputDim=${meta.inputDim}. Recorded FAILED entry #${failEntry.id} in ledger.]",
                configFile = activeConfigFile,
                updatedConfig = mergedConfig,
                ledgerEntry = failEntry
            )
        }

        val metricsList = mutableListOf<EpochMetric>()
        val backendToUse = mergedConfig.targetBackend.ifBlank { preferredBackend }
        onStatusUpdate("Training ${modelFile.name} [${meta.inputDim}->${meta.hiddenDim}->${meta.outputDim}] (${mergedConfig.epochs} epochs)...")

        val callback = EpochProgressCallback { epoch, loss, accuracy, samplesPerSec, activeBackend ->
            val metric = EpochMetric(epoch, loss, accuracy, samplesPerSec, activeBackend)
            metricsList.add(metric)
            onEpochUpdate(metricsList.toList(), activeBackend)
        }

        val ok = ExecuTorchNativeEngine.train(
            datasetPath = resolvedTrainCsv.absolutePath,
            epochs = mergedConfig.epochs,
            learningRate = mergedConfig.learningRate,
            batchSize = mergedConfig.batchSize,
            backend = backendToUse,
            callback = callback
        )

        currentCoroutineContext().ensureActive()

        if (!ok || metricsList.isEmpty()) {
            val failEntry = recordFailedLedgerEntry(
                sessionId = sessionId,
                signature = signature,
                configFilePath = "configs/${activeConfigFile.name}",
                modelFilePath = "models/${modelFile.name}",
                trainDatasetName = trainDataset.displayName,
                valDatasetName = valDataset?.displayName ?: "",
                config = mergedConfig,
                notes = "Native SGD failed (check feature dims=${meta.inputDim}+1 vs dataset columns)"
            )
            return AgentTrainRunResult(
                observation = "[TRAINING FAILED: Dataset '${trainDataset.displayName}' failed native training against model [${meta.inputDim}->${meta.hiddenDim}->${meta.outputDim}]. Recorded FAILED entry #${failEntry.id}.]",
                modelFile = modelFile,
                configFile = activeConfigFile,
                updatedConfig = mergedConfig,
                epochMetrics = metricsList.toList(),
                ledgerEntry = failEntry
            )
        }

        ExecuTorchNativeEngine.saveModelCheckpoint(modelFile.file.absolutePath)
        val refreshedModel = modelFile.copy(
            sizeBytes = modelFile.file.length(),
            lastModified = modelFile.file.lastModified()
        )
        val refreshedMeta = ExecuTorchNativeEngine.loadModelFile(refreshedModel.file.absolutePath)

        // Evaluate validation dataset
        var valSummary: ValidationSummary? = null
        if (valDataset != null) {
            onStatusUpdate("Validating ${refreshedModel.name} on ${valDataset.displayName}...")
            valSummary = DatasetTrainingRunner.evaluateValidationDataset(
                context = appContext,
                project = project,
                valDataset = valDataset,
                config = mergedConfig,
                meta = refreshedMeta,
                preferredBackend = backendToUse,
                maxEvalSamples = mergedConfig.maxEvalSamples
            )
            if (valSummary != null) {
                onValidationUpdate(valSummary)
            }
        }

        val lastEpoch = metricsList.last()
        val existingLedger = chatRepository.getLedger()
        val currentBest = existingLedger.find { it.status == "BEST" }
            ?: existingLedger.filter { it.status == "SUCCEEDED" }
                .maxByOrNull { it.valAccuracy ?: it.finalTrainAccuracy }

        val thisPrimaryScore = valSummary?.accuracy ?: lastEpoch.accuracy
        val thisLoss = valSummary?.averageLoss ?: lastEpoch.loss
        val bestPrimaryScore = currentBest?.let { it.valAccuracy ?: it.finalTrainAccuracy } ?: -1f
        val bestLoss = currentBest?.let { it.valLoss ?: it.finalTrainLoss } ?: Float.MAX_VALUE

        val isNewBest = currentBest == null ||
            thisPrimaryScore > bestPrimaryScore + 0.0005f ||
            (kotlin.math.abs(thisPrimaryScore - bestPrimaryScore) <= 0.0005f && thisLoss < bestLoss)

        if (isNewBest) {
            val bestDest = File(
                workspaceManager.getFolderDir(project, WorkspaceFolder.CHECKPOINTS),
                "best_${refreshedModel.name}"
            )
            ExecuTorchNativeEngine.saveModelCheckpoint(bestDest.absolutePath)
        }

        val ledgerStatus = if (isNewBest) "BEST" else "SUCCEEDED"
        val recordedEntry = chatRepository.recordLedgerEntry(
            ExperimentLedgerEntity(
                sessionId = sessionId,
                configSignature = signature,
                configFilePath = "configs/${activeConfigFile.name}",
                modelFilePath = "models/${refreshedModel.name}",
                trainDatasetName = trainDataset.displayName,
                valDatasetName = valDataset?.displayName ?: "",
                taskType = mergedConfig.taskType.key,
                inputDim = refreshedMeta.inputDim,
                hiddenDim = refreshedMeta.hiddenDim,
                outputDim = refreshedMeta.outputDim,
                epochs = mergedConfig.epochs,
                learningRate = mergedConfig.learningRate,
                batchSize = mergedConfig.batchSize,
                finalTrainLoss = lastEpoch.loss,
                finalTrainAccuracy = lastEpoch.accuracy,
                valAccuracy = valSummary?.accuracy,
                valLoss = valSummary?.averageLoss,
                avgLatencyMs = valSummary?.avgLatencyMs,
                status = ledgerStatus,
                notes = params.notes?.take(240).orEmpty()
            )
        )

        val valReportLine = if (valSummary != null) {
            String.format(
                Locale.US,
                "valAcc=%.2f%%, valLoss=%.4f, samples=%d, latency=%.2fms",
                valSummary.accuracy * 100f,
                valSummary.averageLoss,
                valSummary.evaluatedSamples,
                valSummary.avgLatencyMs
            )
        } else {
            "val=none"
        }

        val observation = buildString {
            appendLine("TRAINING_COMPLETED (Ledger #${recordedEntry.id}, status=$ledgerStatus${if (isNewBest) ", saved checkpoints/best_${refreshedModel.name}" else ""}):")
            appendLine("- Model: models/${refreshedModel.name} [${refreshedMeta.inputDim}->${refreshedMeta.hiddenDim}->${refreshedMeta.outputDim}]")
            appendLine("- Config: configs/${activeConfigFile.name} (ep=${mergedConfig.epochs}, lr=${mergedConfig.learningRate}, bs=${mergedConfig.batchSize})")
            appendLine("- Train Dataset: ${trainDataset.displayName} (fp=$trainFp) -> trainAcc=${String.format(Locale.US, "%.2f%%", lastEpoch.accuracy * 100f)}, trainLoss=${String.format(Locale.US, "%.4f", lastEpoch.loss)}, speed=${lastEpoch.samplesPerSec.toInt()} s/s, backend=${lastEpoch.backend}")
            appendLine("- Validation (${valDataset?.displayName ?: "none"}): $valReportLine")
            appendLine("- Signature: $signature")
        }.trim()

        return AgentTrainRunResult(
            observation = observation,
            modelFile = refreshedModel,
            configFile = activeConfigFile,
            updatedConfig = mergedConfig,
            epochMetrics = metricsList.toList(),
            validationSummary = valSummary,
            ledgerEntry = recordedEntry
        )
    }

    private suspend fun recordFailedLedgerEntry(
        sessionId: String,
        signature: String,
        configFilePath: String,
        modelFilePath: String,
        trainDatasetName: String,
        valDatasetName: String,
        config: PipelineConfig,
        notes: String
    ): ExperimentLedgerEntity {
        return chatRepository.recordLedgerEntry(
            ExperimentLedgerEntity(
                sessionId = sessionId,
                configSignature = signature,
                configFilePath = configFilePath,
                modelFilePath = modelFilePath,
                trainDatasetName = trainDatasetName,
                valDatasetName = valDatasetName,
                taskType = config.taskType.key,
                inputDim = config.inputDim,
                hiddenDim = config.hiddenDim,
                outputDim = config.outputDim,
                epochs = config.epochs,
                learningRate = config.learningRate,
                batchSize = config.batchSize,
                finalTrainLoss = 0f,
                finalTrainAccuracy = 0f,
                status = "FAILED",
                notes = notes
            )
        )
    }

    private fun ensureMatchingTrainableModel(
        project: WorkspaceProject,
        requestedModelPath: String?,
        config: PipelineConfig,
        onStatusUpdate: (String) -> Unit
    ): WorkspaceFile? {
        val models = workspaceManager.listFiles(project, WorkspaceFolder.MODELS)
        val checkpoints = workspaceManager.listFiles(project, WorkspaceFolder.CHECKPOINTS)
        val allModels = models + checkpoints

        val reqName = normalizeRelativePath(requestedModelPath.orEmpty()).substringAfterLast('/')
        val candidate = if (reqName.isNotBlank()) {
            allModels.find { it.name.equals(reqName, ignoreCase = true) }
        } else {
            models.firstOrNull()
        }

        if (candidate != null) {
            val meta = ExecuTorchNativeEngine.loadModelFile(candidate.file.absolutePath)
            val dimsMatch = meta.isTrainable &&
                meta.inputDim == config.inputDim &&
                meta.hiddenDim == config.hiddenDim &&
                meta.outputDim == config.outputDim
            if (dimsMatch) {
                return candidate
            }
        }

        val targetName = reqName.ifBlank {
            val safeProj = config.projectName.replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank { "model" }
            "${safeProj}_h${config.hiddenDim}.pte"
        }
        onStatusUpdate("Building ET12 trainable model $targetName [${config.inputDim}->${config.hiddenDim}->${config.outputDim}]...")
        return exportBridge.buildTrainableEt12Model(
            project = project,
            modelName = targetName,
            inputDim = config.inputDim,
            hiddenDim = config.hiddenDim,
            outputDim = config.outputDim
        )
    }

    private fun resolveConfigWorkspaceFile(
        project: WorkspaceProject,
        configRelPath: String?
    ): WorkspaceFile? {
        val configs = workspaceManager.listFiles(project, WorkspaceFolder.CONFIGS).filter {
            it.name.endsWith(".json", ignoreCase = true) ||
                it.name.endsWith(".yaml", ignoreCase = true) ||
                it.name.endsWith(".yml", ignoreCase = true)
        }
        val cleanReq = normalizeRelativePath(configRelPath.orEmpty()).substringAfterLast('/')
        if (cleanReq.isNotBlank()) {
            configs.find { it.name.equals(cleanReq, ignoreCase = true) }?.let { return it }
        }
        return configs.find { it.name.equals("pipeline_config.json", ignoreCase = true) } ?: configs.firstOrNull()
    }

    private fun resolveDataset(
        datasets: List<ModalityDataset>,
        requestedName: String?,
        taskType: ModelTaskType,
        preferValidation: Boolean
    ): ModalityDataset? {
        val clean = normalizeRelativePath(requestedName.orEmpty()).substringAfterLast('/')
        if (clean.isNotBlank()) {
            datasets.find {
                it.displayName.equals(clean, ignoreCase = true) ||
                    it.rootFile.name.equals(clean, ignoreCase = true)
            }?.let { return it }
        }
        return ModalityDatasetCodec.firstMatchingForTask(datasets, taskType, preferValidation = preferValidation)
    }
}
