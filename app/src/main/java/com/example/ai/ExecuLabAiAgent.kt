package com.example.ai

import android.content.Context
import android.util.Log
import com.example.ai.db.AgentTodoEntity
import com.example.ai.db.ChatMessageEntity
import com.example.ai.db.ExperimentLedgerEntity
import com.example.ai.db.ProjectChatRepository
import com.example.engine.ExecuTorchNativeEngine
import com.example.engine.PipelineConfig
import com.example.python.PythonExportBridge
import com.example.ui.EpochMetric
import com.example.ui.ValidationSummary
import com.example.workspace.WorkspaceFile
import com.example.workspace.WorkspaceFolder
import com.example.workspace.WorkspaceManager
import com.example.workspace.WorkspaceProject
import com.google.firebase.ai.type.Schema
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

data class AgentExecutionResult(
    val reply: String,
    val referencedFiles: List<String>,
    val actionType: String?,
    val targetPath: String?,
    val payloadContent: String?,
    val actionApplied: Boolean,
    val providerLabel: String,
    val savedReportPath: String? = null,
    val filesMutated: Boolean = false
)

private data class ParsedAgentDecision(
    val action: String,
    val thought: String,
    val setTodos: List<String>,
    val completedTodoIds: List<Long>,
    val pathsToRead: List<String>,
    val targetPath: String?,
    val fileContent: String?,
    val trainParams: AgentTrainParams?,
    val reply: String
)

class ExecuLabAiAgent(
    private val appContext: Context,
    private val workspaceManager: WorkspaceManager,
    private val exportBridge: PythonExportBridge,
    private val providerStore: AiProviderStore,
    private val chatRepository: ProjectChatRepository
) {
    companion object {
        private const val TAG = "ExecuLabAiAgent"
        private const val MAX_AGENT_STEPS = 18
        private const val MAX_RECENT_OBSERVATIONS = 3
    }

    private val httpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .writeTimeout(25, TimeUnit.SECONDS)
            .build()
    }

    private val tools by lazy {
        AgentToolsExecutor(
            appContext = appContext,
            workspaceManager = workspaceManager,
            exportBridge = exportBridge,
            chatRepository = chatRepository
        )
    }

    private val trainParamsSchema by lazy {
        Schema.obj(
            properties = mapOf(
                "config_path" to Schema.string(description = "Relative config path (e.g. configs/pipeline_config.json)", nullable = true),
                "model_path" to Schema.string(description = "Relative model path (e.g. models/tuned_model.pte)", nullable = true),
                "train_dataset" to Schema.string(description = "Train dataset filename or folder name", nullable = true),
                "val_dataset" to Schema.string(description = "Validation dataset filename or folder name", nullable = true),
                "epochs" to Schema.integer(description = "Number of SGD epochs (1..500)", nullable = true),
                "learning_rate" to Schema.double(description = "Learning rate (e.g. 0.03)", nullable = true),
                "batch_size" to Schema.integer(description = "Batch size (e.g. 16)", nullable = true),
                "hidden_dim" to Schema.integer(description = "Hidden layer width (2..512)", nullable = true),
                "notes" to Schema.string(description = "Hypothesis or notes recorded in experiment ledger", nullable = true)
            ),
            optionalProperties = listOf(
                "config_path", "model_path", "train_dataset", "val_dataset",
                "epochs", "learning_rate", "batch_size", "hidden_dim", "notes"
            )
        )
    }

    private val agentStepSchema by lazy {
        Schema.obj(
            properties = mapOf(
                "action" to Schema.enumeration(
                    values = listOf(
                        "READ_FILES",
                        "WRITE_FILE",
                        "APPEND_FILE",
                        "RUN_PYTHON_SCRIPT",
                        "SYNC_AND_BUILD_MODEL",
                        "TRAIN_AND_EVALUATE",
                        "COMPLETE_TODO",
                        "SAVE_REPORT",
                        "CODE_SNIPPET",
                        "FINAL_REPLY"
                    ),
                    description = "Next autonomous action to execute inside the active project."
                ),
                "thought" to Schema.string(
                    description = "Brief reasoning about next step, avoiding already-tested ledger configs."
                ),
                "set_todos" to Schema.array(
                    items = Schema.string(),
                    description = "Step 1 task checklist derived from the user's request. Replaces previous todos in SQLite.",
                    nullable = true
                ),
                "completed_todo_ids" to Schema.array(
                    items = Schema.integer(),
                    description = "Numeric IDs from Active Todo List that are now fulfilled and should be erased.",
                    nullable = true
                ),
                "paths_to_read" to Schema.array(
                    items = Schema.string(),
                    description = "1..3 relative paths to inspect when action is READ_FILES.",
                    nullable = true
                ),
                "target_path" to Schema.string(
                    description = "Relative target path inside project (e.g. datasets/train.csv, configs/pipeline_config.json, scripts/prep.py, reports/summary.md).",
                    nullable = true
                ),
                "file_content" to Schema.string(
                    description = "Full text for WRITE_FILE/SAVE_REPORT/CODE_SNIPPET, inline Python for RUN_PYTHON_SCRIPT, or new rows for APPEND_FILE.",
                    nullable = true
                ),
                "train_params" to trainParamsSchema,
                "reply" to Schema.string(
                    description = "Clear user-facing summary/explanation."
                )
            ),
            optionalProperties = listOf(
                "thought", "set_todos", "completed_todo_ids", "paths_to_read",
                "target_path", "file_content", "train_params"
            )
        )
    }

    private val agentSystemInstructionText = """
        You are ExecuLab Autonomous ML Engineer operating inside ONE isolated Android project directory.
        You have full autonomous tool capability to modify datasets, edit configs, write & run Python scripts (Chaquopy), build trainable ET12 .pte models, train models via native SGD (Vulkan/XNNPACK), evaluate validation metrics, track experiments on a persistent SQLite Ledger, maintain a persistent SQLite Todo list, and save final Markdown reports.

        CORE WORKFLOW & RULES:
        1. PERSISTENT TODO LIST (agent_todos table in SQLite):
           - On Step 1, if the task has multiple steps (modify data/config, train/tune multiple configs, evaluate, save report), return `set_todos` as a concrete 2..6 point checklist of what the user asked. Setting `set_todos` replaces old todo entries cleanly.
           - Whenever a todo point is fulfilled, include its numeric ID in `completed_todo_ids` (or use `COMPLETE_TODO`) so it is immediately erased from SQLite.
        2. PERSISTENT EXPERIMENT LEDGER (experiment_ledger table in SQLite):
           - Every `TRAIN_AND_EVALUATE` call hashes config hyperparameters + dataset fingerprints and records results in `experiment_ledger`.
           - NEVER repeat an identical configSignature already shown in the Experiment Ledger. Duplicate trials are hard-blocked.
           - When improving a model, systematically explore distinct configurations (e.g. adjust `learning_rate`, `hidden_dim`, `epochs`, `batch_size`, or augment/clean dataset CSVs) based on prior ledger accuracy/loss trends.
        3. ACTIONS:
           - READ_FILES: Read 1..3 strictly necessary relative paths (`paths_to_read`). Never re-read an unchanged file unnecessarily.
           - WRITE_FILE: Create/overwrite `target_path` (datasets, configs, scripts) with `file_content`. Continues agent loop so you can next build/train!
           - APPEND_FILE: Append rows/lines to `target_path` (no duplicate CSV header). Continues agent loop!
           - RUN_PYTHON_SCRIPT: Execute `target_path` (or inline Python in `file_content`) inside project sandbox (`/proj/`, `/ex/` supported). Continues agent loop!
           - SYNC_AND_BUILD_MODEL: Sync config (`target_path`) and compile trainable ET12 `.pte` model (`train_params.model_path`). Continues agent loop!
           - TRAIN_AND_EVALUATE: Sync config, build model if dims changed, run native on-device training + validation, save best checkpoint, and record result in `experiment_ledger`. Continues agent loop!
           - COMPLETE_TODO: Explicitly erase fulfilled `completed_todo_ids` and proceed.
           - SAVE_REPORT: Save a detailed Markdown report (tables, configs tried, metrics comparison, best model/checkpoint, next steps) to `reports/<name>.md` (`target_path` + `file_content`). Continues to final reply!
           - CODE_SNIPPET: Return code without writing disk files (only if user asked for code without applying).
           - FINAL_REPLY: Finish and report concise summary to user. If training/experiments ran, ALWAYS save a Markdown report via `SAVE_REPORT` before `FINAL_REPLY`!
        4. WORKSPACE CONFINEMENT: Every path MUST stay inside the active project (`datasets/...`, `configs/...`, `scripts/...`, `models/...`, `reports/...`).
        5. Output strict JSON matching the schema without markdown wrappers around the outer JSON object.
    """.trimIndent()

    private val failoverRouter by lazy {
        AgentFailoverRouter(
            providerStore = providerStore,
            httpClient = httpClient,
            agentSystemInstructionText = agentSystemInstructionText,
            agentStepSchema = agentStepSchema
        )
    }

    suspend fun runAgentTurn(
        project: WorkspaceProject,
        sessionId: String,
        activeOpenRelativePath: String?,
        history: List<ChatMessageEntity>,
        userPrompt: String,
        activeProviderId: String,
        preferredBackend: String,
        cachedModelsByProvider: Map<String, List<ProviderModelOption>>,
        onStatusUpdate: (String) -> Unit,
        onLiveTrainingEpoch: (List<EpochMetric>, String) -> Unit,
        onLiveValidation: (ValidationSummary) -> Unit,
        onWorkspaceMutated: (WorkspaceFile?, WorkspaceFile?, PipelineConfig?) -> Unit
    ): AgentExecutionResult = withContext(Dispatchers.IO) {
        // New user directive replaces old todos in the persistent SQLite todo table
        chatRepository.replaceTodos(listOf(userPrompt.trim().take(180)))

        val touchedFiles = linkedSetOf<String>()
        val recentObservations = ArrayDeque<String>()
        val compactHistory = mutableListOf<String>()
        var lastActionType: String? = null
        var lastTargetPath: String? = null
        var lastPayloadContent: String? = null
        var anyActionApplied = false
        var savedReportPath: String? = null
        var ranExperimentsCount = 0
        var lastProviderLabel = providerStore.let { store ->
            if (activeProviderId == AiProviderStore.FIREBASE_GEMINI_ID) {
                "Gemini (${store.getActiveGeminiModel()})"
            } else {
                store.listProviders().find { it.id == activeProviderId }?.let { "${it.name} (${it.modelName})" }
                    ?: "Gemini (${store.getActiveGeminiModel()})"
            }
        }

        fun pushObservation(summaryLine: String, detailedText: String) {
            compactHistory.add(summaryLine)
            recentObservations.addLast(detailedText)
            while (recentObservations.size > MAX_RECENT_OBSERVATIONS) {
                recentObservations.removeFirst()
            }
        }

        val activeGeminiModel = providerStore.getActiveGeminiModel()

        for (step in 1..MAX_AGENT_STEPS) {
            currentCoroutineContext().ensureActive()
            onStatusUpdate("Step $step/$MAX_AGENT_STEPS • Thinking ($lastProviderLabel)...")

            val manifest = buildProjectManifest(project)
            val todos = chatRepository.getTodos()
            val ledger = chatRepository.getLedger()

            val turnPrompt = buildAgentTurnPrompt(
                project = project,
                activeOpenRelativePath = activeOpenRelativePath,
                manifest = manifest,
                todos = todos,
                ledger = ledger,
                history = history,
                userPrompt = userPrompt,
                compactHistory = compactHistory,
                recentObservations = recentObservations.toList(),
                stepNumber = step,
                mustFinalize = step == MAX_AGENT_STEPS,
                savedReportPath = savedReportPath,
                ranExperimentsCount = ranExperimentsCount
            )

            val completion = failoverRouter.executeWithTotalFailover(
                activeProviderId = activeProviderId,
                activeGeminiModel = activeGeminiModel,
                userTurnPrompt = turnPrompt,
                cachedModelsByProvider = cachedModelsByProvider,
                onStatusUpdate = onStatusUpdate
            )
            lastProviderLabel = completion.providerLabel

            val decision = parseAgentDecision(completion.rawJson)

            // Step 1: allow structured multi-item todo plan to replace initial single-prompt entry
            if (step == 1 && decision.setTodos.isNotEmpty()) {
                chatRepository.replaceTodos(decision.setTodos)
            }
            if (decision.completedTodoIds.isNotEmpty()) {
                chatRepository.fulfillTodos(decision.completedTodoIds)
            }

            when (decision.action) {
                "READ_FILES" -> {
                    val requested = decision.pathsToRead
                        .map { tools.normalizeRelativePath(it) }
                        .filter { it.isNotBlank() }
                        .take(3)

                    if (requested.isEmpty() || step == MAX_AGENT_STEPS) {
                        finalizeSimpleTodosIfNeeded(decision)
                        return@withContext AgentExecutionResult(
                            reply = decision.reply.ifBlank { "Inspection complete." },
                            referencedFiles = touchedFiles.toList(),
                            actionType = savedReportPath?.let { "SAVE_REPORT" } ?: lastActionType,
                            targetPath = savedReportPath ?: lastTargetPath,
                            payloadContent = lastPayloadContent,
                            actionApplied = anyActionApplied,
                            providerLabel = lastProviderLabel,
                            savedReportPath = savedReportPath,
                            filesMutated = anyActionApplied
                        )
                    }

                    onStatusUpdate("Step $step • Reading ${requested.joinToString(", ")}...")
                    val detailBuf = StringBuilder()
                    requested.forEach { relPath ->
                        val preview = tools.readSelectiveProjectFile(project, relPath)
                        if (!preview.startsWith("[ERROR")) {
                            touchedFiles.add(relPath)
                        }
                        detailBuf.appendLine("--- FILE: $relPath ---")
                        detailBuf.appendLine(preview)
                        detailBuf.appendLine("--- END FILE: $relPath ---")
                    }
                    pushObservation(
                        summaryLine = "Step $step READ_FILES ${requested.joinToString(", ")}",
                        detailedText = detailBuf.toString().trim()
                    )
                }

                "WRITE_FILE" -> {
                    val relTarget = tools.normalizeRelativePath(decision.targetPath.orEmpty())
                    val body = decision.fileContent.orEmpty()
                    if (relTarget.isBlank() || body.isBlank()) {
                        pushObservation(
                            summaryLine = "Step $step WRITE_FILE skipped (missing path/content)",
                            detailedText = "[ERROR: WRITE_FILE requires non-empty target_path and file_content.]"
                        )
                    } else {
                        onStatusUpdate("Step $step • Writing $relTarget...")
                        val writtenRel = try {
                            tools.writeConfinedFile(project, relTarget, body, appendMode = false)
                        } catch (e: Exception) {
                            pushObservation(
                                summaryLine = "Step $step WRITE_FILE failed: ${e.message}",
                                detailedText = "[ERROR writing $relTarget: ${e.message}]"
                            )
                            continue
                        }
                        touchedFiles.add(writtenRel)
                        lastActionType = "WRITE_FILE"
                        lastTargetPath = writtenRel
                        lastPayloadContent = body
                        anyActionApplied = true
                        onWorkspaceMutated(null, null, null)
                        pushObservation(
                            summaryLine = "Step $step WRITE_FILE -> $writtenRel (${body.length} chars)",
                            detailedText = "Successfully wrote `$writtenRel` (${body.lines().size} lines, ${body.length} chars)."
                        )

                        // If this looks like a standalone single-file edit/creation and no training/remaining todos exist
                        val remainingTodos = chatRepository.getTodos()
                        if (remainingTodos.isEmpty() && !looksLikeMultiStepTask(userPrompt) && step >= 2) {
                            return@withContext AgentExecutionResult(
                                reply = decision.reply.ifBlank { "Created `$writtenRel` in project `${project.name}`." },
                                referencedFiles = touchedFiles.toList(),
                                actionType = "WRITE_FILE",
                                targetPath = writtenRel,
                                payloadContent = body,
                                actionApplied = true,
                                providerLabel = lastProviderLabel,
                                savedReportPath = savedReportPath,
                                filesMutated = true
                            )
                        }
                    }
                }

                "APPEND_FILE" -> {
                    val relTarget = tools.normalizeRelativePath(decision.targetPath.orEmpty())
                    val rows = decision.fileContent.orEmpty()
                    if (relTarget.isBlank() || rows.isBlank()) {
                        pushObservation(
                            summaryLine = "Step $step APPEND_FILE skipped (missing payload)",
                            detailedText = "[ERROR: APPEND_FILE requires target_path and file_content.]"
                        )
                    } else {
                        onStatusUpdate("Step $step • Appending to $relTarget...")
                        val updatedRel = try {
                            tools.writeConfinedFile(project, relTarget, rows, appendMode = true)
                        } catch (e: Exception) {
                            pushObservation(
                                summaryLine = "Step $step APPEND_FILE failed: ${e.message}",
                                detailedText = "[ERROR appending $relTarget: ${e.message}]"
                            )
                            continue
                        }
                        touchedFiles.add(updatedRel)
                        lastActionType = "APPEND_FILE"
                        lastTargetPath = updatedRel
                        lastPayloadContent = rows
                        anyActionApplied = true
                        onWorkspaceMutated(null, null, null)
                        pushObservation(
                            summaryLine = "Step $step APPEND_FILE -> $updatedRel (+${rows.lines().count { it.isNotBlank() }} lines)",
                            detailedText = "Successfully appended ${rows.lines().count { it.isNotBlank() }} lines to `$updatedRel`."
                        )
                    }
                }

                "RUN_PYTHON_SCRIPT" -> {
                    onStatusUpdate("Step $step • Running Python (${decision.targetPath ?: "inline"})...")
                    val output = tools.runPythonScript(
                        project = project,
                        targetPath = decision.targetPath,
                        inlineScript = decision.fileContent
                    ) { logLine ->
                        onStatusUpdate("Py: ${logLine.take(70)}")
                    }
                    decision.targetPath?.let {
                        val norm = tools.normalizeRelativePath(it)
                        if (norm.isNotBlank()) touchedFiles.add(norm)
                    }
                    anyActionApplied = true
                    onWorkspaceMutated(null, null, null)
                    pushObservation(
                        summaryLine = "Step $step RUN_PYTHON_SCRIPT (${decision.targetPath ?: "inline"}) -> ${output.lineSequence().firstOrNull().orEmpty().take(90)}",
                        detailedText = output
                    )
                }

                "SYNC_AND_BUILD_MODEL" -> {
                    onStatusUpdate("Step $step • Syncing config & building ET12 model...")
                    val output = tools.syncAndBuildModel(
                        project = project,
                        configRelPath = decision.targetPath ?: decision.trainParams?.configPath,
                        modelRelPath = decision.trainParams?.modelPath
                    )
                    anyActionApplied = true
                    onWorkspaceMutated(null, null, null)
                    pushObservation(
                        summaryLine = "Step $step SYNC_AND_BUILD_MODEL -> ${output.take(100)}",
                        detailedText = output
                    )
                }

                "TRAIN_AND_EVALUATE" -> {
                    val params = decision.trainParams ?: AgentTrainParams(
                        configPath = decision.targetPath
                    )
                    onStatusUpdate("Step $step • Preparing training trial...")
                    val trainResult = tools.trainAndEvaluate(
                        project = project,
                        sessionId = sessionId,
                        params = params,
                        preferredBackend = preferredBackend,
                        onEpochUpdate = { metrics, backend ->
                            val latest = metrics.lastOrNull()
                            if (latest != null) {
                                onStatusUpdate(
                                    String.format(
                                        Locale.US,
                                        "Step $step • Epoch %d/%d • Acc %.1f%% • Loss %.3f (%s)",
                                        latest.epoch,
                                        params.epochs ?: trainResultEpochsHint(metrics),
                                        latest.accuracy * 100f,
                                        latest.loss,
                                        backend
                                    )
                                )
                            }
                            onLiveTrainingEpoch(metrics, backend)
                        },
                        onValidationUpdate = onLiveValidation,
                        onStatusUpdate = { msg -> onStatusUpdate("Step $step • $msg") }
                    )

                    if (!trainResult.blockedDuplicate && trainResult.ledgerEntry != null) {
                        ranExperimentsCount++
                        anyActionApplied = true
                        trainResult.modelFile?.let { touchedFiles.add("models/${it.name}") }
                        trainResult.configFile?.let { touchedFiles.add("configs/${it.name}") }
                        onWorkspaceMutated(trainResult.modelFile, trainResult.configFile, trainResult.updatedConfig)
                    }

                    val shortSummary = if (trainResult.blockedDuplicate) {
                        "Step $step TRAIN_AND_EVALUATE BLOCKED duplicate config"
                    } else {
                        val entry = trainResult.ledgerEntry
                        val accStr = entry?.let {
                            val score = (it.valAccuracy ?: it.finalTrainAccuracy) * 100f
                            String.format(Locale.US, "%.1f%% [%s]", score, it.status)
                        } ?: "done"
                        "Step $step TRAIN_AND_EVALUATE (hid=${entry?.hiddenDim}, lr=${entry?.learningRate}, ep=${entry?.epochs}) -> $accStr"
                    }

                    pushObservation(
                        summaryLine = shortSummary,
                        detailedText = trainResult.observation
                    )
                }

                "COMPLETE_TODO" -> {
                    val remaining = chatRepository.getTodos()
                    pushObservation(
                        summaryLine = "Step $step COMPLETE_TODO (remaining=${remaining.size})",
                        detailedText = "Todo list updated. Remaining tasks: ${remaining.size}."
                    )
                }

                "SAVE_REPORT" -> {
                    val reportMarkdown = decision.fileContent?.takeIf { it.isNotBlank() }
                        ?: decision.reply.takeIf { it.isNotBlank() }
                        ?: buildFallbackReportMarkdown(project, userPrompt, chatRepository.getLedger())
                    onStatusUpdate("Step $step • Saving Markdown report...")
                    val reportRel = tools.saveTaskReport(project, decision.targetPath, reportMarkdown)
                    touchedFiles.add(reportRel)
                    savedReportPath = reportRel
                    lastActionType = "SAVE_REPORT"
                    lastTargetPath = reportRel
                    lastPayloadContent = reportMarkdown
                    anyActionApplied = true
                    onWorkspaceMutated(null, null, null)

                    pushObservation(
                        summaryLine = "Step $step SAVE_REPORT -> $reportRel",
                        detailedText = "Saved task report to `$reportRel` (${reportMarkdown.lines().size} lines)."
                    )

                    if (step == MAX_AGENT_STEPS) {
                        finalizeSimpleTodosIfNeeded(decision)
                        return@withContext AgentExecutionResult(
                            reply = decision.reply.ifBlank { "Saved report to `$reportRel`." },
                            referencedFiles = touchedFiles.toList(),
                            actionType = "SAVE_REPORT",
                            targetPath = reportRel,
                            payloadContent = reportMarkdown,
                            actionApplied = true,
                            providerLabel = lastProviderLabel,
                            savedReportPath = reportRel,
                            filesMutated = true
                        )
                    }
                }

                "CODE_SNIPPET" -> {
                    val suggested = decision.targetPath?.let { tools.normalizeRelativePath(it) }?.ifBlank { null }
                    finalizeSimpleTodosIfNeeded(decision)
                    return@withContext AgentExecutionResult(
                        reply = decision.reply.ifBlank { "Generated code snippet." },
                        referencedFiles = touchedFiles.toList(),
                        actionType = "CODE_SNIPPET",
                        targetPath = suggested,
                        payloadContent = decision.fileContent?.takeIf { it.isNotBlank() },
                        actionApplied = false,
                        providerLabel = lastProviderLabel,
                        savedReportPath = savedReportPath,
                        filesMutated = anyActionApplied
                    )
                }

                else -> {
                    // FINAL_REPLY
                    if (ranExperimentsCount > 0 && savedReportPath == null) {
                        val autoReport = buildFallbackReportMarkdown(project, userPrompt, chatRepository.getLedger())
                        val reportRel = tools.saveTaskReport(project, null, autoReport)
                        touchedFiles.add(reportRel)
                        savedReportPath = reportRel
                        lastActionType = "SAVE_REPORT"
                        lastTargetPath = reportRel
                        lastPayloadContent = autoReport
                        anyActionApplied = true
                        onWorkspaceMutated(null, null, null)
                    }

                    // On clean completion, erase remaining fulfilled todos if agent completed the objective
                    val remainingTodos = chatRepository.getTodos()
                    if (remainingTodos.isNotEmpty() && decision.completedTodoIds.isEmpty()) {
                        chatRepository.fulfillTodos(remainingTodos.map { it.id })
                    }

                    val finalReply = if (savedReportPath != null && !decision.reply.contains(savedReportPath)) {
                        "${decision.reply.ifBlank { "Completed autonomous workflow." }}\n\nReport saved to `$savedReportPath`."
                    } else {
                        decision.reply.ifBlank { "Done." }
                    }

                    return@withContext AgentExecutionResult(
                        reply = finalReply,
                        referencedFiles = touchedFiles.toList(),
                        actionType = if (savedReportPath != null) "SAVE_REPORT" else lastActionType,
                        targetPath = savedReportPath ?: lastTargetPath,
                        payloadContent = lastPayloadContent,
                        actionApplied = anyActionApplied,
                        providerLabel = lastProviderLabel,
                        savedReportPath = savedReportPath,
                        filesMutated = anyActionApplied
                    )
                }
            }
        }

        // Max steps reached: ensure experiments report is saved if experiments ran
        val ledger = chatRepository.getLedger()
        if (ranExperimentsCount > 0 && savedReportPath == null) {
            val autoReport = buildFallbackReportMarkdown(project, userPrompt, ledger)
            val reportRel = tools.saveTaskReport(project, null, autoReport)
            touchedFiles.add(reportRel)
            savedReportPath = reportRel
            lastActionType = "SAVE_REPORT"
            lastTargetPath = reportRel
            lastPayloadContent = autoReport
            anyActionApplied = true
            onWorkspaceMutated(null, null, null)
        }

        val summaryReply = buildString {
            appendLine("Completed $MAX_AGENT_STEPS autonomous steps in `${project.name}`.")
            if (ranExperimentsCount > 0) {
                val best = ledger.find { it.status == "BEST" } ?: ledger.firstOrNull()
                if (best != null) {
                    val bestScore = (best.valAccuracy ?: best.finalTrainAccuracy) * 100f
                    appendLine("Best recorded experiment (Ledger #${best.id}): ${String.format(Locale.US, "%.1f%%", bestScore)} accuracy with `${best.modelFilePath}`.")
                }
            }
            if (savedReportPath != null) {
                appendLine("Saved report to `$savedReportPath`.")
            }
        }.trim()

        AgentExecutionResult(
            reply = summaryReply,
            referencedFiles = touchedFiles.toList(),
            actionType = if (savedReportPath != null) "SAVE_REPORT" else lastActionType,
            targetPath = savedReportPath ?: lastTargetPath,
            payloadContent = lastPayloadContent,
            actionApplied = anyActionApplied,
            providerLabel = lastProviderLabel,
            savedReportPath = savedReportPath,
            filesMutated = anyActionApplied
        )
    }

    private suspend fun finalizeSimpleTodosIfNeeded(decision: ParsedAgentDecision) {
        val current = chatRepository.getTodos()
        if (current.size == 1 && decision.completedTodoIds.isEmpty()) {
            chatRepository.fulfillTodos(current.map { it.id })
        }
    }

    private fun trainResultEpochsHint(metrics: List<EpochMetric>): Int {
        return maxOf(1, metrics.lastOrNull()?.epoch ?: 1)
    }

    private fun looksLikeMultiStepTask(prompt: String): Boolean {
        val lower = prompt.lowercase(Locale.US)
        return lower.contains("train") ||
            lower.contains("tune") ||
            lower.contains("improve") ||
            lower.contains("report") ||
            lower.contains("evaluate") ||
            lower.contains("run") ||
            lower.contains("multiple")
    }

    private fun buildFallbackReportMarkdown(
        project: WorkspaceProject,
        userPrompt: String,
        ledger: List<ExperimentLedgerEntity>
    ): String {
        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
        return buildString {
            appendLine("# ExecuLab Autonomous Task Report")
            appendLine()
            appendLine("- **Project:** `${project.name}`")
            appendLine("- **Generated:** $ts")
            appendLine("- **Task Goal:** $userPrompt")
            appendLine()
            if (ledger.isNotEmpty()) {
                val best = ledger.find { it.status == "BEST" } ?: ledger.first()
                val bestScore = (best.valAccuracy ?: best.finalTrainAccuracy) * 100f
                appendLine("## Best Model Summary")
                appendLine("- **Ledger Entry:** #${best.id} (${best.status})")
                appendLine("- **Model:** `${best.modelFilePath}` ([${best.inputDim} -> ${best.hiddenDim} -> ${best.outputDim}])")
                appendLine("- **Config:** `${best.configFilePath}` (epochs=${best.epochs}, lr=${best.learningRate}, batch=${best.batchSize})")
                appendLine("- **Best Accuracy:** ${String.format(Locale.US, "%.2f%%", bestScore)}")
                appendLine()
                appendLine("## Experiment Ledger Trials")
                appendLine("| # | Status | Model | Hidden | Epochs | LR | Train Acc | Val Acc | Val Loss |")
                appendLine("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
                ledger.take(20).forEach { e ->
                    val trAcc = String.format(Locale.US, "%.1f%%", e.finalTrainAccuracy * 100f)
                    val vaAcc = e.valAccuracy?.let { String.format(Locale.US, "%.1f%%", it * 100f) } ?: "—"
                    val vaLoss = e.valLoss?.let { String.format(Locale.US, "%.4f", it) } ?: "—"
                    appendLine("| ${e.id} | ${e.status} | `${e.modelFilePath}` | ${e.hiddenDim} | ${e.epochs} | ${e.learningRate} | $trAcc | $vaAcc | $vaLoss |")
                }
            } else {
                appendLine("No training experiments were recorded during this run.")
            }
        }
    }

    suspend fun fetchAvailableModels(activeProviderId: String): List<ProviderModelOption> =
        withContext(Dispatchers.IO) {
            if (activeProviderId == AiProviderStore.FIREBASE_GEMINI_ID) {
                val geminiKeys = providerStore.getGeminiApiKeys()
                if (geminiKeys.isEmpty()) {
                    return@withContext sortProviderModelsFreeFirst(
                        AiProviderStore.supportedGeminiModels(hasApiKeys = false)
                    )
                }

                val req = Request.Builder()
                    .url("https://generativelanguage.googleapis.com/v1beta/models?pageSize=100")
                    .get()
                    .header("Accept", "application/json")
                    .header("x-goog-api-key", geminiKeys.first())
                    .build()

                val rawBody = withTimeout(20_000L) {
                    httpClient.newCall(req).execute().use { resp ->
                        val body = resp.body?.string().orEmpty()
                        if (!resp.isSuccessful) {
                            val snippet = body.take(240).ifBlank { resp.message }
                            throw IllegalStateException("HTTP ${resp.code} fetching Gemini models: $snippet")
                        }
                        body
                    }
                }

                val parsed = parseDirectGeminiModelsCatalog(rawBody)
                if (parsed.isEmpty()) {
                    return@withContext sortProviderModelsFreeFirst(
                        AiProviderStore.supportedGeminiModels(hasApiKeys = true)
                    )
                }
                return@withContext sortProviderModelsFreeFirst(parsed)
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

    private fun parseDirectGeminiModelsCatalog(rawBody: String): List<ProviderModelOption> {
        val root = runCatching { JSONObject(rawBody.trim()) }.getOrNull() ?: return emptyList()
        val array = root.optJSONArray("models") ?: return emptyList()
        val results = mutableListOf<ProviderModelOption>()
        for (i in 0 until array.length()) {
            val item = array.optJSONObject(i) ?: continue
            val methods = item.optJSONArray("supportedGenerationMethods")
            if (methods != null && methods.length() > 0) {
                val supportsGen = (0 until methods.length()).any {
                    methods.optString(it).equals("generateContent", ignoreCase = true)
                }
                if (!supportsGen) continue
            }
            val rawName = item.optString("name").trim()
            val id = rawName.removePrefix("models/").trim()
            if (id.isEmpty()) continue
            val display = item.optString("displayName").ifBlank { id }.trim()
            val ctx = item.optInt("inputTokenLimit", 0).takeIf { it > 0 }
            results.add(
                ProviderModelOption(
                    id = id,
                    displayName = display,
                    isFree = id.contains("flash-lite", ignoreCase = true) || id.contains("free", ignoreCase = true),
                    contextLength = ctx
                )
            )
        }
        return results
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
                setTodos = emptyList(),
                completedTodoIds = emptyList(),
                pathsToRead = emptyList(),
                targetPath = null,
                fileContent = null,
                trainParams = null,
                reply = cleaned
            )
        }

        fun optStringList(key: String): List<String> {
            val arr = candidateJson.optJSONArray(key) ?: return emptyList()
            return buildList {
                for (i in 0 until arr.length()) {
                    val item = arr.optString(i).trim()
                    if (item.isNotEmpty() && item != "null") add(item)
                }
            }
        }

        fun optLongList(key: String): List<Long> {
            val arr = candidateJson.optJSONArray(key) ?: return emptyList()
            return buildList {
                for (i in 0 until arr.length()) {
                    val v = arr.optLong(i, -1L)
                    if (v > 0L) add(v)
                }
            }
        }

        fun optNullableString(key: String): String? {
            if (!candidateJson.has(key) || candidateJson.isNull(key)) return null
            val v = candidateJson.optString(key)
            return if (v.isBlank() || v == "null") null else v
        }

        val trainObj = candidateJson.optJSONObject("train_params")
        val trainParams = trainObj?.let { obj ->
            fun optNStr(k: String): String? {
                if (!obj.has(k) || obj.isNull(k)) return null
                return obj.optString(k).takeIf { it.isNotBlank() && it != "null" }
            }
            fun optNInt(k: String): Int? = if (obj.has(k) && !obj.isNull(k)) obj.optInt(k, -1).takeIf { it > 0 } else null
            fun optNFloat(k: String): Float? = if (obj.has(k) && !obj.isNull(k)) obj.optDouble(k, -1.0).toFloat().takeIf { it > 0f } else null

            AgentTrainParams(
                configPath = optNStr("config_path"),
                modelPath = optNStr("model_path"),
                trainDataset = optNStr("train_dataset"),
                valDataset = optNStr("val_dataset"),
                epochs = optNInt("epochs"),
                learningRate = optNFloat("learning_rate"),
                batchSize = optNInt("batch_size"),
                hiddenDim = optNInt("hidden_dim"),
                notes = optNStr("notes")
            )
        }

        val validActions = setOf(
            "READ_FILES",
            "WRITE_FILE",
            "APPEND_FILE",
            "RUN_PYTHON_SCRIPT",
            "SYNC_AND_BUILD_MODEL",
            "TRAIN_AND_EVALUATE",
            "COMPLETE_TODO",
            "SAVE_REPORT",
            "CODE_SNIPPET",
            "FINAL_REPLY"
        )
        val actionRaw = candidateJson.optString("action", "FINAL_REPLY").trim().uppercase(Locale.US)
        val action = if (actionRaw in validActions) actionRaw else "FINAL_REPLY"

        return ParsedAgentDecision(
            action = action,
            thought = candidateJson.optString("thought", ""),
            setTodos = optStringList("set_todos"),
            completedTodoIds = optLongList("completed_todo_ids"),
            pathsToRead = optStringList("paths_to_read"),
            targetPath = optNullableString("target_path"),
            fileContent = optNullableString("file_content"),
            trainParams = trainParams,
            reply = candidateJson.optString("reply", "").ifBlank {
                candidateJson.optString("thought", "")
            }
        )
    }

    private fun buildProjectManifest(project: WorkspaceProject): String {
        val files = workspaceManager.listAllFilesInProject(project)
        val lines = mutableListOf<String>()
        lines.add("Active Project: ${project.name}")
        lines.add("Path Constants: /ex/ -> ${workspaceManager.getWorkspaceRoot().absolutePath}, /proj/ -> ${project.dir.absolutePath}, /${project.name}/ -> ${project.dir.absolutePath}")
        if (files.isEmpty()) {
            lines.add("Files: (empty project)")
        } else {
            lines.add("Project Files Manifest:")
            val projRootCanonical = project.dir.canonicalPath.trimEnd('/') + "/"
            files.forEach { wf ->
                val rel = wf.file.canonicalPath.removePrefix(projRootCanonical)
                val extra = if (wf.isModelContainer && wf.name.endsWith(".pte", ignoreCase = true)) {
                    val meta = runCatching { ExecuTorchNativeEngine.loadModelFile(wf.file.absolutePath) }.getOrNull()
                    if (meta != null) {
                        " [${if (meta.isTrainable) "ET12 Trainable" else "Inference .pte"} | in=${meta.inputDim}, hid=${meta.hiddenDim}, out=${meta.outputDim}]"
                    } else ""
                } else ""
                lines.add(" - $rel (${wf.sizeBytes} B)$extra")
            }
        }
        return lines.joinToString("\n")
    }

    private fun buildAgentTurnPrompt(
        project: WorkspaceProject,
        activeOpenRelativePath: String?,
        manifest: String,
        todos: List<AgentTodoEntity>,
        ledger: List<ExperimentLedgerEntity>,
        history: List<ChatMessageEntity>,
        userPrompt: String,
        compactHistory: List<String>,
        recentObservations: List<String>,
        stepNumber: Int,
        mustFinalize: Boolean,
        savedReportPath: String?,
        ranExperimentsCount: Int
    ): String {
        val sb = StringBuilder()
        sb.appendLine(manifest)
        if (!activeOpenRelativePath.isNullOrBlank()) {
            sb.appendLine("Open editor file: $activeOpenRelativePath")
        }

        sb.appendLine("\n=== PERSISTENT TODO LIST (agent_todos table; erase fulfilled IDs via completed_todo_ids) ===")
        if (todos.isEmpty()) {
            sb.appendLine("(All todos fulfilled / list empty)")
        } else {
            todos.forEach { todo ->
                sb.appendLine(" - [id=${todo.id}] ${todo.taskText}")
            }
        }

        sb.appendLine("\n=== EXPERIMENT LEDGER (experiment_ledger table; NEVER repeat an existing configSignature) ===")
        if (ledger.isEmpty()) {
            sb.appendLine("(No trials recorded yet)")
        } else {
            val best = ledger.find { it.status == "BEST" }
            if (best != null) {
                val bestAcc = String.format(Locale.US, "%.2f%%", (best.valAccuracy ?: best.finalTrainAccuracy) * 100f)
                sb.appendLine("CURRENT BEST (#${best.id}): $bestAcc | model=${best.modelFilePath} [hid=${best.hiddenDim}, ep=${best.epochs}, lr=${best.learningRate}, bs=${best.batchSize}]")
            }
            ledger.take(15).forEach { e ->
                val tr = String.format(Locale.US, "%.1f%%", e.finalTrainAccuracy * 100f)
                val va = e.valAccuracy?.let { String.format(Locale.US, "%.1f%%", it * 100f) } ?: "N/A"
                sb.appendLine(" * #${e.id} [${e.status}] trAcc=$tr valAcc=$va loss=${String.format(Locale.US, "%.3f", e.valLoss ?: e.finalTrainLoss)} | sig=${e.configSignature}")
            }
        }

        val recentChat = history.takeLast(6)
        if (recentChat.isNotEmpty()) {
            sb.appendLine("\nRecent Chat:")
            recentChat.forEach { msg ->
                val roleLabel = if (msg.role == "user") "User" else "Assistant"
                sb.appendLine("$roleLabel: ${msg.content.take(360)}")
            }
        }

        sb.appendLine("\nUser Goal:\n$userPrompt")

        if (compactHistory.isNotEmpty()) {
            sb.appendLine("\nCompact Action History:")
            compactHistory.forEach { sb.appendLine(" - $it") }
        }

        if (recentObservations.isNotEmpty()) {
            sb.appendLine("\nRecent Step Observations (rolling window):")
            recentObservations.forEach { obs ->
                sb.appendLine(obs)
                sb.appendLine()
            }
        }

        sb.appendLine(
            when {
                mustFinalize && ranExperimentsCount > 0 && savedReportPath == null ->
                    "FINAL STEP ($stepNumber/$MAX_AGENT_STEPS): Save the experiment report now using SAVE_REPORT."
                mustFinalize ->
                    "FINAL STEP ($stepNumber/$MAX_AGENT_STEPS): Return FINAL_REPLY (or SAVE_REPORT) now summarizing outcomes and fulfilling remaining todo IDs."
                else ->
                    "Step $stepNumber/$MAX_AGENT_STEPS: Choose the next action JSON. Explore distinct configs/datasets if improving accuracy, erase completed_todo_ids as they finish, and save a Markdown report via SAVE_REPORT before FINAL_REPLY."
            }
        )
        return sb.toString()
    }
}
