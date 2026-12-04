package com.example.service

import android.content.Context
import android.util.Log
import com.example.ai.AiProviderStore
import com.example.ai.ExecuLabAiAgent
import com.example.ai.ProviderModelOption
import com.example.ai.db.ChatMessageEntity
import com.example.ai.db.ProjectChatRepository
import com.example.engine.DatasetTrainingRunner
import com.example.engine.EpochProgressCallback
import com.example.engine.ExecuTorchNativeEngine
import com.example.engine.ModalityDataset
import com.example.engine.ModelMetadata
import com.example.engine.PipelineConfig
import com.example.python.PythonExportBridge
import com.example.ui.EpochMetric
import com.example.ui.ValidationSummary
import com.example.workspace.WorkspaceFile
import com.example.workspace.WorkspaceProject
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.Locale

data class BackgroundTaskEvent(
    val projectName: String,
    val modelFile: WorkspaceFile? = null,
    val configFile: WorkspaceFile? = null,
    val updatedConfig: PipelineConfig? = null,
    val discoveredLabels: List<String> = emptyList(),
    val refreshedMeta: ModelMetadata? = null,
    val triggerCharPreview: Boolean = false,
    val targetPathToReload: String? = null,
    val notificationMessage: String? = null
)

class ExecuLabTaskCoordinator private constructor(private val appContext: Context) {

    companion object {
        private const val TAG = "ExecuLabTaskCoord"

        @Volatile
        private var instance: ExecuLabTaskCoordinator? = null

        fun getInstance(context: Context): ExecuLabTaskCoordinator {
            return instance ?: synchronized(this) {
                instance ?: ExecuLabTaskCoordinator(context.applicationContext).also { instance = it }
            }
        }
    }

    private val coordinatorScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    val workspaceManager = WorkspaceManagerHolder.create(appContext, this)
    val exportBridge = PythonExportBridge(appContext, workspaceManager)
    val aiProviderStore = AiProviderStore(appContext)
    val chatRepository = ProjectChatRepository(appContext)
    val aiAgent = ExecuLabAiAgent(
        appContext = appContext,
        workspaceManager = workspaceManager,
        exportBridge = exportBridge,
        providerStore = aiProviderStore,
        chatRepository = chatRepository
    )

    private var trainingJob: Job? = null
    private var agentJob: Job? = null

    private val _isTraining = MutableStateFlow(false)
    val isTraining: StateFlow<Boolean> = _isTraining.asStateFlow()

    private val _epochMetrics = MutableStateFlow<List<EpochMetric>>(emptyList())
    val epochMetrics: StateFlow<List<EpochMetric>> = _epochMetrics.asStateFlow()

    private val _activeBackend = MutableStateFlow("XNNPACK CPU")
    val activeBackend: StateFlow<String> = _activeBackend.asStateFlow()

    private val _validationSummary = MutableStateFlow<ValidationSummary?>(null)
    val validationSummary: StateFlow<ValidationSummary?> = _validationSummary.asStateFlow()

    private val _isAgentRunning = MutableStateFlow(false)
    val isAgentRunning: StateFlow<Boolean> = _isAgentRunning.asStateFlow()

    private val _agentStatusText = MutableStateFlow<String?>(null)
    val agentStatusText: StateFlow<String?> = _agentStatusText.asStateFlow()

    private val _chatError = MutableStateFlow<String?>(null)
    val chatError: StateFlow<String?> = _chatError.asStateFlow()

    private val _taskEvents = MutableSharedFlow<BackgroundTaskEvent>(extraBufferCapacity = 24)
    val taskEvents: SharedFlow<BackgroundTaskEvent> = _taskEvents.asSharedFlow()

    private val _chatSessionUpdated = MutableSharedFlow<String>(extraBufferCapacity = 24)
    val chatSessionUpdated: SharedFlow<String> = _chatSessionUpdated.asSharedFlow()

    private val _trainingProjectName = MutableStateFlow<String?>(null)
    private val _agentProjectName = MutableStateFlow<String?>(null)

    @Volatile
    private var currentTrainLabel: String = ""

    @Volatile
    private var currentTrainTotalEpochs: Int = 0

    @Volatile
    private var lastNotificationEpochTimeMs: Long = 0L

    init {
        ExecuLabBackgroundService.onStopRequestedFromNotification = {
            stopAllBackgroundTasks()
        }
    }

    fun clearChatError() {
        _chatError.value = null
    }

    fun setBaselineBackend(backend: String) {
        if (!_isTraining.value) {
            _activeBackend.value = backend
        }
    }

    fun startTraining(
        project: WorkspaceProject,
        model: WorkspaceFile,
        dataset: ModalityDataset,
        config: PipelineConfig,
        epochs: Int,
        learningRate: Float,
        batchSize: Int,
        preferredBackend: String
    ) {
        if (_isTraining.value) return

        _isTraining.value = true
        _trainingProjectName.value = project.name
        _epochMetrics.value = emptyList()
        _validationSummary.value = null
        currentTrainLabel = model.name
        currentTrainTotalEpochs = epochs
        refreshServiceNotification(force = true)

        trainingJob = coordinatorScope.launch {
            try {
                val meta = ExecuTorchNativeEngine.loadModelFile(model.file.absolutePath)
                if (!meta.isTrainable) {
                    _isTraining.value = false
                    _trainingProjectName.value = null
                    refreshServiceNotification(force = true)
                    _taskEvents.tryEmit(
                        BackgroundTaskEvent(
                            projectName = project.name,
                            refreshedMeta = meta,
                            notificationMessage = "'${model.name}' is an inference-only FlatBuffer .pte. Select or export an ET12 trainable model."
                        )
                    )
                    return@launch
                }

                val (resolvedDatasetFile, discoveredLabels) = DatasetTrainingRunner.resolveModalityDatasetCsv(
                    context = appContext,
                    project = project,
                    dataset = dataset,
                    config = config,
                    meta = meta
                )
                if (resolvedDatasetFile == null) {
                    _isTraining.value = false
                    _trainingProjectName.value = null
                    refreshServiceNotification(force = true)
                    _taskEvents.tryEmit(
                        BackgroundTaskEvent(
                            projectName = project.name,
                            refreshedMeta = meta,
                            notificationMessage = "No valid samples decoded from ${dataset.displayName}"
                        )
                    )
                    return@launch
                }

                if (discoveredLabels.isNotEmpty()) {
                    _taskEvents.tryEmit(
                        BackgroundTaskEvent(
                            projectName = project.name,
                            discoveredLabels = discoveredLabels
                        )
                    )
                }

                val metricsList = mutableListOf<EpochMetric>()
                val callback = EpochProgressCallback { epoch, loss, accuracy, samplesPerSec, backend ->
                    val metric = EpochMetric(epoch, loss, accuracy, samplesPerSec, backend)
                    metricsList.add(metric)
                    _epochMetrics.value = metricsList.toList()
                    _activeBackend.value = backend
                    refreshServiceNotification(force = epoch == epochs || epoch == 1)
                }

                val ok = ExecuTorchNativeEngine.train(
                    datasetPath = resolvedDatasetFile.absolutePath,
                    epochs = epochs,
                    learningRate = learningRate,
                    batchSize = batchSize,
                    backend = preferredBackend,
                    callback = callback
                )

                var persisted = false
                var updatedModel = model
                if (ok && model.file.exists()) {
                    persisted = ExecuTorchNativeEngine.saveModelCheckpoint(model.file.absolutePath)
                    if (persisted) {
                        updatedModel = model.copy(
                            sizeBytes = model.file.length(),
                            lastModified = model.file.lastModified()
                        )
                    }
                }

                val refreshedMeta = ExecuTorchNativeEngine.loadModelFile(model.file.absolutePath)
                _isTraining.value = false
                _trainingProjectName.value = null
                refreshServiceNotification(force = true)

                _taskEvents.tryEmit(
                    BackgroundTaskEvent(
                        projectName = project.name,
                        modelFile = updatedModel,
                        refreshedMeta = refreshedMeta,
                        triggerCharPreview = ok && config.isGenerativeCapable(refreshedMeta),
                        notificationMessage = when {
                            ok && persisted -> "Trained & saved weights to ${model.name}!"
                            ok -> "Training completed in ${project.name}!"
                            else -> "Training failed: dataset incompatible with ${meta.inputDim}+1 tensor shape"
                        }
                    )
                )
            } catch (e: CancellationException) {
                _isTraining.value = false
                _trainingProjectName.value = null
                refreshServiceNotification(force = true)
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Background training failed: ${e.message}", e)
                _isTraining.value = false
                _trainingProjectName.value = null
                refreshServiceNotification(force = true)
                _taskEvents.tryEmit(
                    BackgroundTaskEvent(
                        projectName = project.name,
                        notificationMessage = "Training error: ${e.localizedMessage ?: "unknown"}"
                    )
                )
            }
        }
    }

    fun stopTraining() {
        ExecuTorchNativeEngine.cancelTraining()
        trainingJob?.cancel()
        trainingJob = null
        _isTraining.value = false
        _trainingProjectName.value = null
        refreshServiceNotification(force = true)
    }

    fun startAgentRun(
        project: WorkspaceProject,
        requestedSessionId: String?,
        isFirstMessage: Boolean,
        activeOpenRelativePath: String?,
        historySnapshot: List<ChatMessageEntity>,
        prompt: String,
        activeProviderId: String,
        preferredBackend: String,
        cachedModelsByProvider: Map<String, List<ProviderModelOption>>
    ) {
        if (_isAgentRunning.value) return

        agentJob?.cancel()
        _isAgentRunning.value = true
        _agentProjectName.value = project.name
        _agentStatusText.value = "Starting autonomous workflow..."
        _chatError.value = null
        refreshServiceNotification(force = true)

        agentJob = coordinatorScope.launch {
            var resolvedSessionId = requestedSessionId
            try {
                if (resolvedSessionId == null) {
                    val created = chatRepository.createSession("${project.name} Session 1")
                    resolvedSessionId = created.id
                }
                chatRepository.appendMessage(
                    sessionId = resolvedSessionId,
                    role = "user",
                    content = prompt,
                    autoTitleFromPrompt = if (isFirstMessage) prompt else null
                )
                _chatSessionUpdated.tryEmit(resolvedSessionId)

                val result = aiAgent.runAgentTurn(
                    project = project,
                    sessionId = resolvedSessionId,
                    activeOpenRelativePath = activeOpenRelativePath,
                    history = historySnapshot,
                    userPrompt = prompt,
                    activeProviderId = activeProviderId,
                    preferredBackend = preferredBackend,
                    cachedModelsByProvider = cachedModelsByProvider,
                    onStatusUpdate = { status ->
                        _agentStatusText.value = status
                        refreshServiceNotification(force = false)
                    },
                    onLiveTrainingEpoch = { metrics, backend ->
                        _epochMetrics.value = metrics
                        _activeBackend.value = backend
                        val last = metrics.lastOrNull()
                        if (last != null) {
                            currentTrainLabel = "Agent SGD"
                            currentTrainTotalEpochs = maxOf(currentTrainTotalEpochs, last.epoch)
                        }
                    },
                    onLiveValidation = { summary ->
                        _validationSummary.value = summary
                    },
                    onWorkspaceMutated = { modelFile, configFile, updatedCfg ->
                        _taskEvents.tryEmit(
                            BackgroundTaskEvent(
                                projectName = project.name,
                                modelFile = modelFile,
                                configFile = configFile,
                                updatedConfig = updatedCfg
                            )
                        )
                    }
                )

                chatRepository.appendMessage(
                    sessionId = resolvedSessionId,
                    role = "assistant",
                    content = result.reply,
                    referencedFiles = result.referencedFiles,
                    actionType = result.actionType,
                    targetPath = result.targetPath,
                    payloadContent = result.payloadContent,
                    actionApplied = result.actionApplied,
                    providerLabel = result.providerLabel
                )
                _chatSessionUpdated.tryEmit(resolvedSessionId)

                _isAgentRunning.value = false
                _agentProjectName.value = null
                _agentStatusText.value = null
                refreshServiceNotification(force = true)

                val notifyMsg = when {
                    result.savedReportPath != null -> "AI saved report: ${result.savedReportPath}"
                    result.actionApplied && result.targetPath != null -> "AI updated ${result.targetPath}"
                    else -> null
                }
                _taskEvents.tryEmit(
                    BackgroundTaskEvent(
                        projectName = project.name,
                        targetPathToReload = result.targetPath,
                        notificationMessage = notifyMsg
                    )
                )
            } catch (e: TimeoutCancellationException) {
                Log.e(TAG, "AI agent timed out", e)
                _isAgentRunning.value = false
                _agentProjectName.value = null
                _agentStatusText.value = null
                _chatError.value = "AI request timed out. Check network connection or retry."
                refreshServiceNotification(force = true)
            } catch (e: CancellationException) {
                _isAgentRunning.value = false
                _agentProjectName.value = null
                _agentStatusText.value = null
                refreshServiceNotification(force = true)
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "AI agent run failed", e)
                _isAgentRunning.value = false
                _agentProjectName.value = null
                _agentStatusText.value = null
                _chatError.value = e.localizedMessage ?: "Autonomous AI run failed."
                refreshServiceNotification(force = true)
            }
        }
    }

    fun stopAgent() {
        ExecuTorchNativeEngine.cancelTraining()
        agentJob?.cancel()
        agentJob = null
        _isAgentRunning.value = false
        _agentProjectName.value = null
        _agentStatusText.value = null
        refreshServiceNotification(force = true)
    }

    fun stopAllBackgroundTasks() {
        ExecuTorchNativeEngine.cancelTraining()
        trainingJob?.cancel()
        trainingJob = null
        agentJob?.cancel()
        agentJob = null
        val project = _trainingProjectName.value ?: _agentProjectName.value ?: ""
        _isTraining.value = false
        _isAgentRunning.value = false
        _trainingProjectName.value = null
        _agentProjectName.value = null
        _agentStatusText.value = null
        ExecuLabBackgroundService.stopService(appContext)
        _taskEvents.tryEmit(
            BackgroundTaskEvent(
                projectName = project,
                notificationMessage = "Background task stopped"
            )
        )
    }

    private fun refreshServiceNotification(force: Boolean) {
        val trainingActive = _isTraining.value
        val agentActive = _isAgentRunning.value
        if (!trainingActive && !agentActive) {
            ExecuLabBackgroundService.stopService(appContext)
            return
        }

        val now = System.currentTimeMillis()
        if (!force && (now - lastNotificationEpochTimeMs) < 600L) {
            return
        }
        lastNotificationEpochTimeMs = now

        val latestEpoch = _epochMetrics.value.lastOrNull()
        when {
            trainingActive -> {
                val total = currentTrainTotalEpochs.coerceAtLeast(1)
                val progress = latestEpoch?.epoch ?: 0
                val detail = if (latestEpoch != null) {
                    String.format(
                        Locale.US,
                        "Epoch %d/%d • Acc %.1f%% • Loss %.3f (%s)",
                        latestEpoch.epoch,
                        total,
                        latestEpoch.accuracy * 100f,
                        latestEpoch.loss,
                        latestEpoch.backend
                    )
                } else {
                    "Preparing dataset & tensors..."
                }
                ExecuLabBackgroundService.startOrUpdate(
                    context = appContext,
                    title = "Training $currentTrainLabel (${_trainingProjectName.value ?: "ExecuLab"})",
                    detail = detail,
                    progress = progress,
                    progressMax = total,
                    indeterminate = latestEpoch == null
                )
            }
            agentActive -> {
                val status = _agentStatusText.value ?: "Running autonomous workflow..."
                ExecuLabBackgroundService.startOrUpdate(
                    context = appContext,
                    title = "ExecuLab AI Agent (${_agentProjectName.value ?: "project"})",
                    detail = status,
                    progress = 0,
                    progressMax = 0,
                    indeterminate = true
                )
            }
        }
    }

    private object WorkspaceManagerHolder {
        fun create(context: Context, coordinator: ExecuLabTaskCoordinator): com.example.workspace.WorkspaceManager {
            return com.example.workspace.WorkspaceManager(context)
        }
    }
}
