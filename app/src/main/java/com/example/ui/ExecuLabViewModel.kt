package com.example.ui

import android.app.Application
import android.content.Context
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.engine.CharSequenceCodec
import com.example.engine.EpochProgressCallback
import com.example.engine.ExecuTorchNativeEngine
import com.example.engine.HardwareTelemetry
import com.example.engine.InferenceOutput
import com.example.engine.ModalityDataset
import com.example.engine.ModalityDatasetCodec
import com.example.engine.ModelMetadata
import com.example.engine.ModelTaskType
import com.example.engine.PipelineConfig
import com.example.engine.SequenceEncodingMode
import com.example.engine.TensorDtype
import com.example.python.PythonExportBridge
import com.example.python.ValidationResult
import com.example.workspace.WorkspaceFile
import com.example.workspace.WorkspaceFolder
import com.example.workspace.WorkspaceManager
import com.example.workspace.WorkspaceProject
import android.util.Log
import com.example.ai.AiProviderStore
import com.example.ai.CustomAiProviderConfig
import com.example.ai.ExecuLabAiAgent
import com.example.ai.ProviderModelOption
import com.example.ai.sortProviderModelsFreeFirst
import com.example.ai.db.AgentTodoEntity
import com.example.ai.db.ChatMessageEntity
import com.example.ai.db.ChatSessionEntity
import com.example.ai.db.ExperimentLedgerEntity
import com.example.ai.db.ProjectChatRepository
import com.example.service.ExecuLabTaskCoordinator
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.ln

enum class AppTab(val title: String) {
    WORKSPACE("Workspace"),
    TRAIN_TEST("Train & Test"),
    INFERENCE("Inference")
}

enum class InspectorSheetType {
    NONE,
    PROJECTS,
    FILES,
    HARDWARE,
    EXPORT_BRIDGE,
    LAYER_TELEMETRY
}

enum class InferenceInputMode(val label: String) {
    MANUAL("Manual Tensor"),
    CSV_BATCH("CSV Batch"),
    CAMERA("Vision / Cam"),
    AUDIO("Audio / Signal"),
    TEXT_GENERATE("Sequence Gen");

    fun displayLabelFor(taskType: ModelTaskType): String {
        return when (this) {
            CSV_BATCH -> when (taskType) {
                ModelTaskType.IMAGE_VISION -> "Image Dataset"
                ModelTaskType.AUDIO_SPECTRUM -> "Audio Dataset"
                ModelTaskType.TEXT_GENERATION -> "Corpus Batch"
                ModelTaskType.TABULAR_CLASSIFICATION -> "CSV Batch"
            }
            else -> label
        }
    }
}

data class EpochMetric(
    val epoch: Int,
    val loss: Float,
    val accuracy: Float,
    val samplesPerSec: Float,
    val backend: String
)

data class BatchResultRow(
    val index: Int,
    val features: List<Float>,
    val predictedClass: Int,
    val confidence: Float,
    val latencyMs: Float,
    val sampleName: String = "#$index",
    val targetClass: Int? = null,
    val targetLabel: String? = null
)

data class ValidationSummary(
    val accuracy: Float,
    val averageLoss: Float,
    val evaluatedSamples: Int,
    val avgLatencyMs: Float
)

data class PendingProjectSwitch(
    val targetProject: WorkspaceProject,
    val targetFolder: WorkspaceFolder? = null,
    val targetFile: WorkspaceFile? = null
)

data class ExecuLabUiState(
    val currentTab: AppTab = AppTab.WORKSPACE,
    val inspectorSheet: InspectorSheetType = InspectorSheetType.NONE,
    val isFileSliderOpen: Boolean = false,
    val hasPublicStorageAccess: Boolean = false,
    val workspaceRootPath: String = "",
    val projectsList: List<WorkspaceProject> = emptyList(),
    val activeProject: WorkspaceProject? = null,
    val projectFilesMap: Map<String, List<WorkspaceFile>> = emptyMap(),
    val pendingProjectSwitch: PendingProjectSwitch? = null,
    val hardwareTelemetry: HardwareTelemetry = HardwareTelemetry(
        vulkanSupported = false,
        deviceName = "Probing GPU...",
        deviceType = "Mobile GPU",
        apiVersion = "1.1.0",
        hasComputeQueue = false,
        defaultBackend = "XNNPACK CPU"
    ),
    val preferredBackend: String = "auto",
    val activeBackend: String = "XNNPACK CPU",
    val activeFolder: WorkspaceFolder = WorkspaceFolder.SCRIPTS,
    val folderFiles: List<WorkspaceFile> = emptyList(),
    val selectedFile: WorkspaceFile? = null,
    val inspectedBinaryMetadata: ModelMetadata? = null,
    val editorText: String = "",
    val isDirty: Boolean = false,
    val validationResult: ValidationResult? = null,
    val exportLogs: List<String> = emptyList(),
    val isExporting: Boolean = false,
    val remoteHost: String = "http://10.0.2.2:8000",
    val modelsList: List<WorkspaceFile> = emptyList(),
    val datasetsList: List<WorkspaceFile> = emptyList(),
    val modalityDatasets: List<ModalityDataset> = emptyList(),
    val configsList: List<WorkspaceFile> = emptyList(),
    val selectedConfigFile: WorkspaceFile? = null,
    val activeConfig: PipelineConfig = PipelineConfig(),
    val configDirtyFromUi: Boolean = false,
    val selectedTrainingModel: WorkspaceFile? = null,
    val selectedDataset: WorkspaceFile? = null,
    val selectedValDataset: WorkspaceFile? = null,
    val selectedTrainModalityDataset: ModalityDataset? = null,
    val selectedValModalityDataset: ModalityDataset? = null,
    val selectedInferenceBatchDataset: ModalityDataset? = null,
    val epochs: Int = 25,
    val learningRate: Float = 0.05f,
    val batchSize: Int = 16,
    val isTraining: Boolean = false,
    val epochMetrics: List<EpochMetric> = emptyList(),
    val validationSummary: ValidationSummary? = null,
    val selectedInferenceModel: WorkspaceFile? = null,
    val inputMode: InferenceInputMode = InferenceInputMode.MANUAL,
    val manualInputs: List<Float> = List(4) { 0.5f },
    val textPromptSeed: String = "",
    val generatedTextOutput: String = "",
    val generationTemperature: Float = 0.25f,
    val generationMaxChars: Int = 72,
    val isGeneratingText: Boolean = false,
    val generatedCharsCount: Int = 0,
    val inferenceOutput: InferenceOutput? = null,
    val batchResults: List<BatchResultRow> = emptyList(),
    val isBatchEvaluating: Boolean = false,
    val cameraActive: Boolean = false,
    val audioActive: Boolean = false,
    val audioEnergyBands: FloatArray = floatArrayOf(0.12f, 0.35f, 0.68f, 0.22f),
    val pickedImagePreviewPath: String? = null,
    val pickedImageSummary: String? = null,
    val pickedAudioSummary: String? = null,
    val isAiOverlayOpen: Boolean = false,
    val chatSessions: List<ChatSessionEntity> = emptyList(),
    val activeChatSessionId: String? = null,
    val chatMessages: List<ChatMessageEntity> = emptyList(),
    val hasMoreChatMessages: Boolean = false,
    val isLoadingOlderMessages: Boolean = false,
    val isAgentRunning: Boolean = false,
    val agentStatusText: String? = null,
    val agentTodos: List<AgentTodoEntity> = emptyList(),
    val experimentLedger: List<ExperimentLedgerEntity> = emptyList(),
    val chatError: String? = null,
    val activeProviderId: String = AiProviderStore.FIREBASE_GEMINI_ID,
    val activeGeminiModel: String = AiProviderStore.DEFAULT_GEMINI_MODEL,
    val builtInGeminiApiKeys: List<String> = emptyList(),
    val customProviders: List<CustomAiProviderConfig> = emptyList(),
    val fetchedModelsByProvider: Map<String, List<ProviderModelOption>> = emptyMap(),
    val isFetchingModels: Boolean = false,
    val modelFetchError: String? = null,
    val chatFontSizeSp: Float = 12.5f,
    val chatBubblePaddingDp: Float = 10f,
    val chatBubbleMarginDp: Float = 8f,
    val notificationMessage: String? = null
)

class ExecuLabViewModel(application: Application) : AndroidViewModel(application) {
    private val coordinator = ExecuLabTaskCoordinator.getInstance(application)
    private val workspaceManager = coordinator.workspaceManager
    private val exportBridge = coordinator.exportBridge
    private val prefs = application.getSharedPreferences("execulab_prefs", Context.MODE_PRIVATE)
    private val aiProviderStore = coordinator.aiProviderStore
    private val chatRepository = coordinator.chatRepository
    private val aiAgent = coordinator.aiAgent
    private var generationJob: Job? = null
    private var lastSubmittedPrompt: String? = null
    @Volatile
    private var loadedNativeModelPath: String? = null

    private fun loadNativeModelTracked(model: WorkspaceFile): ModelMetadata {
        val path = model.file.absolutePath
        loadedNativeModelPath = path
        return ExecuTorchNativeEngine.loadModelFile(path)
    }

    private fun ensureNativeModelLoaded(model: WorkspaceFile): ModelMetadata {
        val path = model.file.absolutePath
        val cached = _uiState.value.inspectedBinaryMetadata
        if (loadedNativeModelPath == path && cached != null) {
            return cached
        }
        return loadNativeModelTracked(model)
    }

    private val _uiState = MutableStateFlow(ExecuLabUiState())
    val uiState: StateFlow<ExecuLabUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            coordinator.isTraining.collect { training ->
                _uiState.update { it.copy(isTraining = training) }
            }
        }
        viewModelScope.launch {
            coordinator.epochMetrics.collect { metrics ->
                _uiState.update { it.copy(epochMetrics = metrics) }
            }
        }
        viewModelScope.launch {
            coordinator.activeBackend.collect { backend ->
                _uiState.update { it.copy(activeBackend = backend) }
            }
        }
        viewModelScope.launch {
            coordinator.validationSummary.collect { summary ->
                if (summary != null) {
                    _uiState.update { it.copy(validationSummary = summary) }
                }
            }
        }
        viewModelScope.launch {
            coordinator.isAgentRunning.collect { running ->
                _uiState.update { it.copy(isAgentRunning = running) }
            }
        }
        viewModelScope.launch {
            coordinator.agentStatusText.collect { status ->
                _uiState.update { it.copy(agentStatusText = status) }
            }
        }
        viewModelScope.launch {
            coordinator.chatError.collect { err ->
                _uiState.update { it.copy(chatError = err) }
            }
        }
        viewModelScope.launch {
            chatRepository.todosFlow.collect { todos ->
                _uiState.update { it.copy(agentTodos = todos) }
            }
        }
        viewModelScope.launch {
            chatRepository.ledgerFlow.collect { ledger ->
                _uiState.update { it.copy(experimentLedger = ledger) }
            }
        }
        viewModelScope.launch {
            coordinator.chatSessionUpdated.collect { updatedSessionId ->
                val proj = _uiState.value.activeProject ?: return@collect
                val sessions = chatRepository.listSessions()
                val currentSession = _uiState.value.activeChatSessionId ?: updatedSessionId
                val page = chatRepository.loadLatestPage(currentSession, ProjectChatRepository.PAGE_SIZE)
                _uiState.update { state ->
                    if (state.activeProject?.name != proj.name) return@update state
                    state.copy(
                        chatSessions = sessions,
                        activeChatSessionId = currentSession,
                        chatMessages = page.messages,
                        hasMoreChatMessages = page.hasMoreOlder
                    )
                }
            }
        }
        viewModelScope.launch {
            coordinator.taskEvents.collect { ev ->
                val activeProj = _uiState.value.activeProject
                if (activeProj != null && (ev.projectName.isBlank() || ev.projectName == activeProj.name)) {
                    refreshWorkspaceFiles()
                    val selected = _uiState.value.selectedFile
                    if (ev.targetPathToReload != null && selected != null && !selected.isBinary) {
                        val rootPrefix = activeProj.dir.canonicalPath.trimEnd('/') + "/"
                        val openRel = selected.file.canonicalPath.removePrefix(rootPrefix)
                        if (openRel == ev.targetPathToReload && selected.file.exists()) {
                            val newBody = withContext(Dispatchers.IO) { workspaceManager.readFile(selected) }
                            _uiState.update { it.copy(editorText = newBody, isDirty = false) }
                        }
                    }
                    _uiState.update { state ->
                        val nextCfg = ev.updatedConfig ?: if (ev.discoveredLabels.isNotEmpty() && state.activeConfig.classLabels.isEmpty()) {
                            state.activeConfig.copy(classLabels = ev.discoveredLabels)
                        } else {
                            state.activeConfig
                        }
                        val nextMeta = ev.refreshedMeta ?: state.inspectedBinaryMetadata
                        val nextTrainModel = ev.modelFile ?: state.selectedTrainingModel
                        val nextInfModel = if (ev.modelFile != null &&
                            state.selectedInferenceModel?.file?.absolutePath == ev.modelFile.file.absolutePath
                        ) {
                            ev.modelFile
                        } else {
                            state.selectedInferenceModel
                        }
                        state.copy(
                            activeConfig = nextCfg,
                            epochs = nextCfg.epochs,
                            learningRate = nextCfg.learningRate,
                            batchSize = nextCfg.batchSize,
                            selectedConfigFile = ev.configFile ?: state.selectedConfigFile,
                            selectedTrainingModel = nextTrainModel,
                            selectedInferenceModel = nextInfModel,
                            inspectedBinaryMetadata = nextMeta,
                            manualInputs = if (ev.refreshedMeta != null) {
                                resizedManualInputs(state.manualInputs, ev.refreshedMeta.inputDim, nextCfg)
                            } else {
                                state.manualInputs
                            },
                            notificationMessage = ev.notificationMessage ?: state.notificationMessage
                        )
                    }
                    if (ev.triggerCharPreview) {
                        previewNextCharForSeed()
                    }
                } else if (ev.notificationMessage != null) {
                    _uiState.update { it.copy(notificationMessage = ev.notificationMessage) }
                }
            }
        }

        viewModelScope.launch(Dispatchers.IO) {
            val projects = workspaceManager.initializeWorkspace()
            val hw = ExecuTorchNativeEngine.probeHardware()
            val savedProjectName = prefs.getString("last_active_project", null)
            val initialProject = projects.find { it.name == savedProjectName } ?: projects.firstOrNull()
            val providers = aiProviderStore.listProviders()
            val activeProv = aiProviderStore.getActiveProviderId()
            val activeGemini = aiProviderStore.getActiveGeminiModel()
            val geminiKeys = aiProviderStore.getGeminiApiKeys()
            val initialCatalog = mapOf(
                AiProviderStore.FIREBASE_GEMINI_ID to sortProviderModelsFreeFirst(
                    AiProviderStore.supportedGeminiModels(hasApiKeys = geminiKeys.isNotEmpty())
                )
            )
            val savedFontSp = prefs.getFloat("chat_font_size_sp", 12.5f).coerceIn(10f, 20f)
            val savedPaddingDp = prefs.getFloat("chat_bubble_padding_dp", 10f).coerceIn(4f, 22f)
            val savedMarginDp = prefs.getFloat("chat_bubble_margin_dp", 8f).coerceIn(0f, 24f)

            val defaultBackend = if (hw.vulkanSupported) "Vulkan GPU" else "XNNPACK CPU"
            coordinator.setBaselineBackend(defaultBackend)

            _uiState.update {
                it.copy(
                    hardwareTelemetry = hw,
                    activeBackend = if (coordinator.isTraining.value) coordinator.activeBackend.value else defaultBackend,
                    hasPublicStorageAccess = workspaceManager.hasPublicStoragePermission(),
                    workspaceRootPath = workspaceManager.getWorkspaceRoot().absolutePath,
                    projectsList = projects,
                    customProviders = providers,
                    activeProviderId = activeProv,
                    activeGeminiModel = activeGemini,
                    builtInGeminiApiKeys = geminiKeys,
                    fetchedModelsByProvider = initialCatalog,
                    chatFontSizeSp = savedFontSp,
                    chatBubblePaddingDp = savedPaddingDp,
                    chatBubbleMarginDp = savedMarginDp
                )
            }

            if (initialProject != null) {
                openProjectExclusivelyInternal(initialProject)
            }
            refreshCrossProjectIndex()
        }
    }

    fun refreshStorageAccessAndReload() {
        viewModelScope.launch(Dispatchers.IO) {
            val hasAccess = workspaceManager.hasPublicStoragePermission()
            val prevAccess = _uiState.value.hasPublicStorageAccess
            if (hasAccess && !prevAccess) {
                workspaceManager.migrateSandboxProjectsToPublicStorageIfReady()
                val projects = workspaceManager.initializeWorkspace()
                val currentName = _uiState.value.activeProject?.name
                val matching = projects.find { it.name == currentName } ?: projects.firstOrNull()
                _uiState.update {
                    it.copy(
                        hasPublicStorageAccess = true,
                        workspaceRootPath = workspaceManager.getWorkspaceRoot().absolutePath,
                        projectsList = projects,
                        notificationMessage = "Public storage enabled: ${workspaceManager.getWorkspaceRoot().absolutePath}"
                    )
                }
                if (matching != null) {
                    openProjectExclusivelyInternal(matching)
                }
                refreshCrossProjectIndex()
            } else {
                val projects = workspaceManager.listProjects()
                _uiState.update {
                    it.copy(
                        hasPublicStorageAccess = hasAccess,
                        workspaceRootPath = workspaceManager.getWorkspaceRoot().absolutePath,
                        projectsList = projects
                    )
                }
                refreshCrossProjectIndex()
            }
        }
    }

    private suspend fun refreshCrossProjectIndex() {
        val projects = withContext(Dispatchers.IO) { workspaceManager.listProjects() }
        val index = withContext(Dispatchers.IO) {
            projects.associate { proj ->
                proj.name to workspaceManager.listAllFilesInProject(proj)
            }
        }
        _uiState.update { it.copy(projectsList = projects, projectFilesMap = index) }
    }

    fun requestSwitchProject(
        project: WorkspaceProject,
        targetFolder: WorkspaceFolder? = null,
        targetFile: WorkspaceFile? = null
    ) {
        val state = _uiState.value
        if (state.isTraining) {
            _uiState.update { it.copy(notificationMessage = "Stop active training before switching projects") }
            return
        }
        if (state.activeProject?.name == project.name) {
            // Same project: open requested folder/file directly without resetting
            if (targetFile != null) {
                selectFileInActiveProject(targetFile)
            } else if (targetFolder != null) {
                selectFolder(targetFolder)
            }
            return
        }
        if (state.isDirty && state.selectedFile != null) {
            _uiState.update {
                it.copy(pendingProjectSwitch = PendingProjectSwitch(project, targetFolder, targetFile))
            }
            return
        }
        viewModelScope.launch(Dispatchers.IO) {
            openProjectExclusivelyInternal(project, targetFolder, targetFile)
        }
    }

    fun confirmProjectSwitch(saveBeforeSwitch: Boolean) {
        val pending = _uiState.value.pendingProjectSwitch ?: return
        val currentFile = _uiState.value.selectedFile
        val currentText = _uiState.value.editorText
        viewModelScope.launch(Dispatchers.IO) {
            if (saveBeforeSwitch && currentFile != null && !currentFile.isBinary) {
                workspaceManager.writeFile(currentFile, currentText)
            }
            _uiState.update { it.copy(pendingProjectSwitch = null) }
            openProjectExclusivelyInternal(pending.targetProject, pending.targetFolder, pending.targetFile)
        }
    }

    fun cancelProjectSwitch() {
        _uiState.update { it.copy(pendingProjectSwitch = null) }
    }

    fun requestOpenFileAcrossProjects(file: WorkspaceFile) {
        val state = _uiState.value
        val activeName = state.activeProject?.name
        if (activeName == file.projectName) {
            selectFileInActiveProject(file)
            _uiState.update {
                it.copy(
                    currentTab = AppTab.WORKSPACE,
                    inspectorSheet = InspectorSheetType.NONE,
                    isFileSliderOpen = false
                )
            }
            return
        }
        val cachedOwner = state.projectsList.find { it.name == file.projectName }
        if (cachedOwner != null) {
            requestSwitchProject(cachedOwner, file.folder, file)
            return
        }
        viewModelScope.launch(Dispatchers.IO) {
            val projects = workspaceManager.listProjects()
            val ownerProject = projects.find { it.name == file.projectName }
            if (ownerProject != null) {
                requestSwitchProject(ownerProject, file.folder, file)
            }
        }
    }

    fun handleIncomingIntentUri(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            val resolved = workspaceManager.resolveExternalUriToProjectFile(uri)
            if (resolved != null) {
                if (_uiState.value.isTraining) {
                    ExecuTorchNativeEngine.cancelTraining()
                }
                openProjectExclusivelyInternal(
                    project = resolved.project,
                    targetFolder = resolved.folder,
                    targetFile = resolved.file
                )
                refreshCrossProjectIndex()
                _uiState.update {
                    it.copy(notificationMessage = "Opened project '${resolved.project.name}' exclusively (${resolved.file.name})")
                }
                return@launch
            }

            // External file outside /ExecuLab: import cleanly into active project ONLY
            val activeProj = _uiState.value.activeProject ?: workspaceManager.initializeWorkspace().firstOrNull() ?: return@launch
            val fileName = workspaceManager.queryDisplayName(uri)
            val targetFolder = workspaceManager.inferFolderForFileName(fileName)
            val imported = getApplication<Application>().contentResolver.openInputStream(uri)?.use { stream ->
                workspaceManager.importFile(activeProj, targetFolder, fileName, stream)
            }
            if (imported != null) {
                val updatedFiles = workspaceManager.listFiles(activeProj, targetFolder)
                val content = workspaceManager.readFile(imported)
                val meta = if (imported.isBinary) ExecuTorchNativeEngine.loadModelFile(imported.file.absolutePath) else null
                _uiState.update {
                    it.copy(
                        activeFolder = targetFolder,
                        folderFiles = updatedFiles,
                        selectedFile = imported,
                        inspectedBinaryMetadata = meta,
                        editorText = content,
                        isDirty = false,
                        currentTab = if (imported.isBinary) AppTab.WORKSPACE else it.currentTab,
                        isFileSliderOpen = false,
                        inspectorSheet = InspectorSheetType.NONE,
                        notificationMessage = "Imported ${imported.name} into '${activeProj.name}'"
                    )
                }
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
            }
        }
    }

    private suspend fun openProjectExclusivelyInternal(
        project: WorkspaceProject,
        targetFolder: WorkspaceFolder? = null,
        targetFile: WorkspaceFile? = null
    ) {
        workspaceManager.ensureProjectSubfolders(project.dir)
        prefs.edit().putString("last_active_project", project.name).apply()

        // Completely reset native runtime state if not actively running background training/agent
        generationJob?.cancel()
        generationJob = null
        val backgroundBusy = coordinator.isTraining.value || coordinator.isAgentRunning.value
        val switchingProject = _uiState.value.activeProject?.name != null &&
            _uiState.value.activeProject?.name != project.name
        if (switchingProject || !backgroundBusy) {
            if (switchingProject) {
                coordinator.stopAllBackgroundTasks()
            }
            loadedNativeModelPath = null
            ExecuTorchNativeEngine.reset()
        }

        val sessions = chatRepository.switchProjectDb(project)
        val firstSessionId = sessions.firstOrNull()?.id
        val initialMessagesPage = firstSessionId?.let {
            chatRepository.loadLatestPage(it, ProjectChatRepository.PAGE_SIZE)
        }

        val projects = workspaceManager.listProjects()
        val chosenFolder = targetFile?.folder ?: targetFolder ?: WorkspaceFolder.SCRIPTS
        val folderFiles = workspaceManager.listFiles(project, chosenFolder)
        val chosenFile = targetFile?.let { tf ->
            folderFiles.find { it.file.absolutePath == tf.file.absolutePath } ?: tf
        } ?: folderFiles.firstOrNull()
        val content = chosenFile?.let { workspaceManager.readFile(it) } ?: ""

        val models = workspaceManager.listFiles(project, WorkspaceFolder.MODELS)
        val checkpoints = workspaceManager.listFiles(project, WorkspaceFolder.CHECKPOINTS)
        val allModels = models + checkpoints
        val datasets = workspaceManager.listFiles(project, WorkspaceFolder.DATASETS)
        val datasetsDir = workspaceManager.getFolderDir(project, WorkspaceFolder.DATASETS)
        val modalityDatasets = ModalityDatasetCodec.scanProjectDatasets(project, datasetsDir)
        val configs = workspaceManager.listFiles(project, WorkspaceFolder.CONFIGS).filter {
            it.name.endsWith(".json", ignoreCase = true) ||
                it.name.endsWith(".yaml", ignoreCase = true) ||
                it.name.endsWith(".yml", ignoreCase = true)
        }

        val defaultModel = if (chosenFile?.isBinary == true && allModels.any { it.file.absolutePath == chosenFile.file.absolutePath }) {
            chosenFile
        } else {
            allModels.firstOrNull()
        }

        val defaultMeta = defaultModel?.let { loadNativeModelTracked(it) }
        val inspectedMeta = if (chosenFile?.isBinary == true) {
            if (defaultModel?.file?.absolutePath == chosenFile.file.absolutePath && defaultMeta != null) {
                defaultMeta
            } else {
                loadNativeModelTracked(chosenFile)
            }
        } else {
            null
        }

        val primaryConfigFile = if (chosenFile != null && chosenFile.folder == WorkspaceFolder.CONFIGS && configs.any { it.file.absolutePath == chosenFile.file.absolutePath }) {
            chosenFile
        } else {
            configs.find { it.name.equals("pipeline_config.json", ignoreCase = true) } ?: configs.firstOrNull()
        }

        val rawParsedConfig = primaryConfigFile?.let {
            PipelineConfig.fromConfigFile(it.file, defaultMeta)
        } ?: run {
            val knownMeta = defaultMeta?.takeIf { it.hasKnownDims }
            val defaultSpec = CharSequenceCodec.buildSpec()
            val isGenDefault = knownMeta != null && CharSequenceCodec.isGenerativeModel(
                knownMeta,
                defaultSpec,
                inputDtype = knownMeta.inputDtype
            )
            PipelineConfig(
                projectName = project.name,
                taskType = if (isGenDefault) ModelTaskType.TEXT_GENERATION else ModelTaskType.TABULAR_CLASSIFICATION,
                inputDim = knownMeta?.inputDim?.takeIf { it > 0 } ?: 4,
                hiddenDim = knownMeta?.hiddenDim?.takeIf { it > 0 } ?: 16,
                outputDim = knownMeta?.outputDim?.takeIf { it > 0 } ?: 3,
                inputShape = knownMeta?.inputShape.orEmpty(),
                inputDtype = knownMeta?.inputDtype ?: TensorDtype.FLOAT32,
                inputMethodName = defaultMeta?.entryMethods?.firstOrNull() ?: "forward"
            )
        }

        val trainDataset = if (chosenFile != null && chosenFile.folder == WorkspaceFolder.DATASETS) {
            chosenFile
        } else {
            rawParsedConfig.trainDatasetName?.let { cfgTrain ->
                datasets.find { it.name.equals(cfgTrain, ignoreCase = true) }
            } ?: datasets.firstOrNull { it.name.contains("train", ignoreCase = true) } ?: datasets.firstOrNull()
        }
        val valDataset = rawParsedConfig.valDatasetName?.let { cfgVal ->
            datasets.find { it.name.equals(cfgVal, ignoreCase = true) }
        } ?: datasets.firstOrNull { it.name.contains("val", ignoreCase = true) } ?: datasets.lastOrNull()

        val matchedTrainMod = if (chosenFile != null && chosenFile.folder == WorkspaceFolder.DATASETS) {
            modalityDatasets.find { it.rootFile.absolutePath == chosenFile.file.absolutePath }
        } else {
            rawParsedConfig.trainDatasetName?.let { cfgTrain ->
                modalityDatasets.find { it.displayName.equals(cfgTrain, ignoreCase = true) }
            } ?: ModalityDatasetCodec.firstMatchingForTask(modalityDatasets, rawParsedConfig.taskType, preferValidation = false)
        }
        val matchedValMod = rawParsedConfig.valDatasetName?.let { cfgVal ->
            modalityDatasets.find { it.displayName.equals(cfgVal, ignoreCase = true) }
        } ?: ModalityDatasetCodec.firstMatchingForTask(modalityDatasets, rawParsedConfig.taskType, preferValidation = true)
            ?: matchedTrainMod

        val resolvedPrompts = if (rawParsedConfig.quickPrompts.isNotEmpty()) {
            rawParsedConfig.quickPrompts
        } else if (rawParsedConfig.taskType == ModelTaskType.TEXT_GENERATION && trainDataset != null) {
            CharSequenceCodec.extractQuickPromptsFromDataset(trainDataset.file)
        } else {
            emptyList()
        }
        val resolvedConfig = rawParsedConfig.copy(quickPrompts = resolvedPrompts)
        val initialSeed = resolvedConfig.seedPrompt.ifEmpty { resolvedPrompts.firstOrNull() ?: "" }

        val defaultInputDim = resolvedConfig.totalInputElements(defaultMeta)
        val defaultInputMode = resolvedConfig.resolvedDefaultMode(defaultMeta)

        _uiState.update { state ->
            state.copy(
                projectsList = projects,
                activeProject = project,
                hasPublicStorageAccess = workspaceManager.hasPublicStoragePermission(),
                workspaceRootPath = workspaceManager.getWorkspaceRoot().absolutePath,
                activeFolder = chosenFolder,
                folderFiles = folderFiles,
                selectedFile = chosenFile,
                inspectedBinaryMetadata = inspectedMeta ?: defaultMeta,
                editorText = content,
                isDirty = false,
                validationResult = null,
                exportLogs = emptyList(),
                isExporting = false,
                modelsList = allModels,
                datasetsList = datasets,
                modalityDatasets = modalityDatasets,
                configsList = configs,
                selectedConfigFile = primaryConfigFile,
                activeConfig = resolvedConfig,
                configDirtyFromUi = false,
                preferredBackend = resolvedConfig.targetBackend,
                remoteHost = resolvedConfig.remoteHost,
                selectedTrainingModel = defaultModel,
                selectedInferenceModel = defaultModel,
                selectedDataset = trainDataset,
                selectedValDataset = valDataset,
                selectedTrainModalityDataset = matchedTrainMod,
                selectedValModalityDataset = matchedValMod,
                selectedInferenceBatchDataset = matchedValMod ?: matchedTrainMod,
                epochs = resolvedConfig.epochs,
                learningRate = resolvedConfig.learningRate,
                batchSize = resolvedConfig.batchSize,
                inputMode = defaultInputMode,
                manualInputs = resizedManualInputs(emptyList(), defaultInputDim, resolvedConfig, initialSeed),
                textPromptSeed = initialSeed,
                generatedTextOutput = "",
                generationTemperature = resolvedConfig.temperature,
                generationMaxChars = resolvedConfig.maxTokens,
                isGeneratingText = false,
                generatedCharsCount = 0,
                isTraining = coordinator.isTraining.value,
                epochMetrics = if (coordinator.isTraining.value || coordinator.isAgentRunning.value) {
                    coordinator.epochMetrics.value
                } else {
                    emptyList()
                },
                validationSummary = if (coordinator.isTraining.value || coordinator.isAgentRunning.value) {
                    coordinator.validationSummary.value
                } else {
                    null
                },
                inferenceOutput = null,
                batchResults = emptyList(),
                pickedImagePreviewPath = null,
                pickedImageSummary = null,
                pickedAudioSummary = null,
                chatSessions = sessions,
                activeChatSessionId = firstSessionId,
                chatMessages = initialMessagesPage?.messages ?: emptyList(),
                hasMoreChatMessages = initialMessagesPage?.hasMoreOlder ?: false,
                isLoadingOlderMessages = false,
                isAgentRunning = coordinator.isAgentRunning.value,
                agentStatusText = coordinator.agentStatusText.value,
                chatError = coordinator.chatError.value,
                currentTab = if (targetFile != null) AppTab.WORKSPACE else state.currentTab,
                inspectorSheet = InspectorSheetType.NONE,
                isFileSliderOpen = if (targetFile != null) false else state.isFileSliderOpen,
                notificationMessage = "Active project: ${project.name} (${resolvedConfig.taskType.label})"
            )
        }

        if (defaultModel != null) {
            if (defaultInputMode == InferenceInputMode.TEXT_GENERATE && resolvedConfig.isGenerativeCapable(defaultMeta)) {
                previewNextCharForSeed()
            } else {
                runManualInference()
            }
        }
    }

    fun createNewProject(name: String) {
        if (_uiState.value.isTraining) {
            _uiState.update { it.copy(notificationMessage = "Stop training before creating a new project") }
            return
        }
        viewModelScope.launch(Dispatchers.IO) {
            val newProj = workspaceManager.createProject(name, seedStarterFiles = true)
            refreshCrossProjectIndex()
            requestSwitchProject(newProj, WorkspaceFolder.SCRIPTS, null)
        }
    }

    fun renameProject(project: WorkspaceProject, newName: String) {
        viewModelScope.launch(Dispatchers.IO) {
            val wasActive = _uiState.value.activeProject?.name == project.name
            val renamed = workspaceManager.renameProject(project, newName)
            if (renamed != null) {
                refreshCrossProjectIndex()
                if (wasActive) {
                    openProjectExclusivelyInternal(renamed, _uiState.value.activeFolder, null)
                } else {
                    _uiState.update { it.copy(notificationMessage = "Renamed project to ${renamed.name}") }
                }
            } else {
                _uiState.update { it.copy(notificationMessage = "Project rename failed: invalid or duplicate name") }
            }
        }
    }

    fun deleteProject(project: WorkspaceProject) {
        if (_uiState.value.isTraining) return
        viewModelScope.launch(Dispatchers.IO) {
            val wasActive = _uiState.value.activeProject?.name == project.name
            workspaceManager.deleteProject(project)
            val remaining = workspaceManager.initializeWorkspace()
            refreshCrossProjectIndex()
            if (wasActive) {
                remaining.firstOrNull()?.let { openProjectExclusivelyInternal(it) }
            } else {
                _uiState.update {
                    it.copy(
                        projectsList = remaining,
                        notificationMessage = "Deleted project ${project.name}"
                    )
                }
            }
        }
    }

    fun setTab(tab: AppTab) {
        _uiState.update { it.copy(currentTab = tab) }
    }

    fun openInspector(sheetType: InspectorSheetType) {
        if (sheetType == InspectorSheetType.PROJECTS) {
            viewModelScope.launch(Dispatchers.IO) { refreshCrossProjectIndex() }
        }
        _uiState.update { it.copy(inspectorSheet = sheetType) }
    }

    fun closeInspector() {
        _uiState.update { it.copy(inspectorSheet = InspectorSheetType.NONE) }
    }

    fun openFileSlider() {
        viewModelScope.launch(Dispatchers.IO) { refreshCrossProjectIndex() }
        _uiState.update { it.copy(isFileSliderOpen = true) }
    }

    fun closeFileSlider() {
        _uiState.update { it.copy(isFileSliderOpen = false) }
    }

    fun toggleFileSlider() {
        val nextOpen = !_uiState.value.isFileSliderOpen
        if (nextOpen) {
            openFileSlider()
        } else {
            closeFileSlider()
        }
    }

    fun refreshWorkspaceFiles() {
        val project = _uiState.value.activeProject ?: return
        val folder = _uiState.value.activeFolder
        viewModelScope.launch(Dispatchers.IO) {
            val files = workspaceManager.listFiles(project, folder)
            _uiState.update { it.copy(folderFiles = files) }
            refreshModelAndDatasetLists()
            refreshCrossProjectIndex()
        }
    }

    fun openFileFromSlider(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        selectFileInActiveProject(file)
        _uiState.update {
            it.copy(
                currentTab = AppTab.WORKSPACE,
                isFileSliderOpen = false
            )
        }
    }

    fun setPreferredBackend(backend: String) {
        _uiState.update { it.copy(preferredBackend = backend) }
        runManualInference()
    }

    fun selectFolder(folder: WorkspaceFolder) {
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val files = workspaceManager.listFiles(project, folder)
            val first = files.firstOrNull()
            val content = first?.let { workspaceManager.readFile(it) } ?: ""
            val meta = if (first?.isBinary == true) {
                ExecuTorchNativeEngine.loadModelFile(first.file.absolutePath)
            } else null

            _uiState.update {
                it.copy(
                    activeFolder = folder,
                    folderFiles = files,
                    selectedFile = first,
                    inspectedBinaryMetadata = meta,
                    editorText = content,
                    isDirty = false,
                    validationResult = null
                )
            }
        }
    }

    fun selectFile(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        selectFileInActiveProject(file)
    }

    private fun selectFileInActiveProject(file: WorkspaceFile) {
        viewModelScope.launch(Dispatchers.IO) {
            val project = _uiState.value.activeProject ?: return@launch
            val folderFiles = workspaceManager.listFiles(project, file.folder)
            val content = workspaceManager.readFile(file)
            val meta = if (file.isBinary) {
                ExecuTorchNativeEngine.loadModelFile(file.file.absolutePath)
            } else null

            _uiState.update { state ->
                val isModel = file.isModelContainer &&
                    (file.folder == WorkspaceFolder.MODELS || file.folder == WorkspaceFolder.CHECKPOINTS)
                state.copy(
                    activeFolder = file.folder,
                    folderFiles = folderFiles,
                    selectedFile = file,
                    inspectedBinaryMetadata = meta,
                    selectedTrainingModel = if (isModel) file else state.selectedTrainingModel,
                    selectedInferenceModel = if (isModel) file else state.selectedInferenceModel,
                    editorText = content,
                    isDirty = false,
                    validationResult = null
                )
            }
        }
    }

    fun onEditorTextChanged(newText: String) {
        if (_uiState.value.selectedFile?.isBinary == true) return
        _uiState.update {
            it.copy(
                editorText = newText,
                isDirty = true,
                validationResult = null
            )
        }
    }

    fun validateCurrentFile() {
        val file = _uiState.value.selectedFile ?: return
        val content = _uiState.value.editorText
        viewModelScope.launch(Dispatchers.IO) {
            val result = exportBridge.validateSyntax(file.name, content)
            _uiState.update { it.copy(validationResult = result) }
        }
    }

    fun saveCurrentFile() {
        val project = _uiState.value.activeProject ?: return
        val file = _uiState.value.selectedFile ?: return
        if (file.isBinary || file.projectName != project.name) return
        viewModelScope.launch(Dispatchers.IO) {
            val savedBody = _uiState.value.editorText
            val success = workspaceManager.writeFile(file, savedBody)
            if (success) {
                val updatedList = workspaceManager.listFiles(project, file.folder)
                val updatedFile = updatedList.find { it.name == file.name } ?: file
                _uiState.update {
                    it.copy(
                        folderFiles = updatedList,
                        selectedFile = updatedFile,
                        isDirty = false,
                        notificationMessage = "Saved ${project.name}/${file.folder.dirName}/${file.name}"
                    )
                }
                if (file.folder == WorkspaceFolder.CONFIGS && isConfigFileName(file.name)) {
                    syncUiWithParsedConfig(updatedFile, savedBody, buildModelIfDimsDiffer = false)
                }
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
            }
        }
    }

    private fun isConfigFileName(name: String): Boolean {
        return name.endsWith(".json", ignoreCase = true) ||
            name.endsWith(".yaml", ignoreCase = true) ||
            name.endsWith(".yml", ignoreCase = true)
    }

    private fun resizedManualInputs(
        existing: List<Float>,
        targetDim: Int,
        config: PipelineConfig = _uiState.value.activeConfig,
        seedOverride: String? = null
    ): List<Float> {
        val safeDim = targetDim.coerceIn(1, 4096)
        if (existing.size == safeDim) return existing
        val spec = config.tokenizerSpec()
        if (config.taskType == ModelTaskType.TEXT_GENERATION) {
            val useTokenIds = CharSequenceCodec.resolvedEncodingIsTokenIds(
                meta = _uiState.value.inspectedBinaryMetadata,
                spec = spec,
                inputDtype = config.inputDtype,
                inputShape = config.inputShape
            )
            val ctxLen = if (useTokenIds) {
                safeDim
            } else if (safeDim >= spec.vocabSize && safeDim % spec.vocabSize == 0) {
                safeDim / spec.vocabSize
            } else {
                0
            }
            if (ctxLen > 0) {
                val seed = (seedOverride ?: _uiState.value.textPromptSeed).ifEmpty { " " }
                val encoded = spec.encodeWindow(seed, ctxLen, useTokenIds)
                if (encoded.size == safeDim) return encoded.toList()
            }
        }
        val mid = if (config.inputDtype == TensorDtype.FLOAT32) {
            ((config.featureMin + config.featureMax) * 0.5f)
        } else {
            0f
        }
        return List(safeDim) { idx -> existing.getOrElse(idx) { mid } }
    }

    fun expandPathConstantsInEditor() {
        val project = _uiState.value.activeProject ?: return
        val file = _uiState.value.selectedFile ?: return
        if (file.isBinary) return
        val original = _uiState.value.editorText
        val expanded = workspaceManager.expandPathConstantsInText(original, project)
        if (expanded != original) {
            _uiState.update {
                it.copy(
                    editorText = expanded,
                    isDirty = true,
                    validationResult = ValidationResult(true, -1, "Expanded path constants to full storage paths"),
                    notificationMessage = "Expanded short path constants in ${file.name}"
                )
            }
        } else {
            _uiState.update {
                it.copy(
                    notificationMessage = "Constants supported: /sdcard/, /ex/, /${project.name}/, ../"
                )
            }
        }
    }

    fun applyConfigToStudio() {
        val project = _uiState.value.activeProject ?: return
        val file = _uiState.value.selectedFile ?: return
        if (!isConfigFileName(file.name)) return
        val text = workspaceManager.expandPathConstantsInText(_uiState.value.editorText, project)
        viewModelScope.launch(Dispatchers.IO) {
            syncUiWithParsedConfig(file, text, buildModelIfDimsDiffer = true)
        }
    }

    fun selectActiveConfigFile(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        viewModelScope.launch(Dispatchers.IO) {
            val text = workspaceManager.readFile(file)
            syncUiWithParsedConfig(file, text, buildModelIfDimsDiffer = false)
        }
    }

    private suspend fun syncUiWithParsedConfig(
        configFile: WorkspaceFile,
        rawText: String,
        buildModelIfDimsDiffer: Boolean
    ) {
        val project = _uiState.value.activeProject ?: return
        val curMeta = _uiState.value.inspectedBinaryMetadata
        val parsed = PipelineConfig.parse(rawText, configFile.name, curMeta)

        val datasets = _uiState.value.datasetsList
        val modalityDatasets = _uiState.value.modalityDatasets
        val matchedTrainDs = parsed.trainDatasetName?.let { name ->
            datasets.find { it.name.equals(name, ignoreCase = true) }
        } ?: _uiState.value.selectedDataset
        val matchedValDs = parsed.valDatasetName?.let { name ->
            datasets.find { it.name.equals(name, ignoreCase = true) }
        } ?: _uiState.value.selectedValDataset

        val matchedTrainMod = parsed.trainDatasetName?.let { name ->
            modalityDatasets.find { it.displayName.equals(name, ignoreCase = true) }
        } ?: ModalityDatasetCodec.firstMatchingForTask(modalityDatasets, parsed.taskType, preferValidation = false)
        val matchedValMod = parsed.valDatasetName?.let { name ->
            modalityDatasets.find { it.displayName.equals(name, ignoreCase = true) }
        } ?: ModalityDatasetCodec.firstMatchingForTask(modalityDatasets, parsed.taskType, preferValidation = true)
            ?: matchedTrainMod

        val quickPrompts = if (parsed.quickPrompts.isNotEmpty()) {
            parsed.quickPrompts
        } else if (parsed.taskType == ModelTaskType.TEXT_GENERATION && matchedTrainDs != null) {
            CharSequenceCodec.extractQuickPromptsFromDataset(matchedTrainDs.file)
        } else {
            emptyList()
        }
        val finalConfig = parsed.copy(quickPrompts = quickPrompts)

        var builtModel: WorkspaceFile? = null
        var builtMeta = curMeta
        if (buildModelIfDimsDiffer) {
            val curTrainMeta = _uiState.value.selectedTrainingModel?.let { loadNativeModelTracked(it) }
            val dimsDiffer = curTrainMeta == null ||
                !curTrainMeta.isTrainable ||
                curTrainMeta.inputDim != finalConfig.inputDim ||
                curTrainMeta.hiddenDim != finalConfig.hiddenDim ||
                curTrainMeta.outputDim != finalConfig.outputDim
            if (dimsDiffer) {
                val baseModelName = finalConfig.projectName
                    .replace(Regex("[^a-zA-Z0-9._-]"), "_")
                    .ifEmpty { "configured" } + "_model.pte"
                builtModel = exportBridge.buildTrainableEt12Model(
                    project = project,
                    modelName = baseModelName,
                    inputDim = finalConfig.inputDim,
                    hiddenDim = finalConfig.hiddenDim,
                    outputDim = finalConfig.outputDim
                )
                if (builtModel != null) {
                    builtMeta = loadNativeModelTracked(builtModel)
                }
            }
        }

        _uiState.update { state ->
            val resolvedModel = builtModel ?: state.selectedTrainingModel
            val resolvedInfModel = builtModel ?: state.selectedInferenceModel
            val activeMeta = builtMeta ?: state.inspectedBinaryMetadata
            val effectiveInDim = finalConfig.totalInputElements(activeMeta)
            val nextSeed = finalConfig.seedPrompt.ifEmpty {
                quickPrompts.firstOrNull() ?: state.textPromptSeed
            }
            val nextMode = finalConfig.resolvedDefaultMode(builtMeta)

            state.copy(
                selectedConfigFile = configFile,
                activeConfig = finalConfig,
                configDirtyFromUi = false,
                epochs = finalConfig.epochs,
                learningRate = finalConfig.learningRate,
                batchSize = finalConfig.batchSize,
                preferredBackend = finalConfig.targetBackend,
                remoteHost = finalConfig.remoteHost,
                selectedDataset = matchedTrainDs,
                selectedValDataset = matchedValDs,
                selectedTrainModalityDataset = matchedTrainMod,
                selectedValModalityDataset = matchedValMod,
                selectedInferenceBatchDataset = matchedValMod ?: matchedTrainMod,
                selectedTrainingModel = resolvedModel,
                selectedInferenceModel = resolvedInfModel,
                inspectedBinaryMetadata = builtMeta ?: state.inspectedBinaryMetadata,
                inputMode = nextMode,
                textPromptSeed = nextSeed,
                generationTemperature = finalConfig.temperature,
                generationMaxChars = finalConfig.maxTokens,
                manualInputs = resizedManualInputs(emptyList(), effectiveInDim, finalConfig, nextSeed),
                validationResult = ValidationResult(
                    true,
                    -1,
                    if (builtModel != null) {
                        "Synced ${configFile.name} (${finalConfig.taskType.label}) & built ${builtModel.name} [${finalConfig.inputDim}->${finalConfig.hiddenDim}->${finalConfig.outputDim}]"
                    } else {
                        "Synced ${configFile.name} (${finalConfig.taskType.label})"
                    }
                ),
                notificationMessage = if (builtModel != null) {
                    "Applied ${configFile.name} & built ${builtModel.name}"
                } else {
                    "Synced ${configFile.name} (${finalConfig.taskType.label})"
                }
            )
        }
        refreshModelAndDatasetLists()
        refreshCrossProjectIndex()
    }

    fun updateInteractiveConfig(transform: (PipelineConfig) -> PipelineConfig) {
        _uiState.update { state ->
            val updated = transform(state.activeConfig)
            val taskChanged = updated.taskType != state.activeConfig.taskType
            val nextMode = if (taskChanged) {
                updated.resolvedDefaultMode(state.inspectedBinaryMetadata)
            } else {
                state.inputMode
            }

            val nextTrainMod = if (taskChanged) {
                val curTrain = state.selectedTrainModalityDataset
                if (curTrain != null && curTrain.kind.taskType == updated.taskType) {
                    curTrain
                } else {
                    ModalityDatasetCodec.firstMatchingForTask(state.modalityDatasets, updated.taskType, preferValidation = false)
                }
            } else {
                state.selectedTrainModalityDataset
            }
            val nextValMod = if (taskChanged) {
                val curVal = state.selectedValModalityDataset
                if (curVal != null && curVal.kind.taskType == updated.taskType) {
                    curVal
                } else {
                    ModalityDatasetCodec.firstMatchingForTask(state.modalityDatasets, updated.taskType, preferValidation = true)
                        ?: nextTrainMod
                }
            } else {
                state.selectedValModalityDataset
            }
            val nextBatchMod = if (taskChanged) {
                nextValMod ?: nextTrainMod
            } else {
                state.selectedInferenceBatchDataset
            }

            state.copy(
                activeConfig = updated,
                configDirtyFromUi = true,
                epochs = updated.epochs,
                learningRate = updated.learningRate,
                batchSize = updated.batchSize,
                preferredBackend = updated.targetBackend,
                generationTemperature = updated.temperature,
                generationMaxChars = updated.maxTokens,
                inputMode = nextMode,
                selectedTrainModalityDataset = nextTrainMod,
                selectedValModalityDataset = nextValMod,
                selectedInferenceBatchDataset = nextBatchMod,
                batchResults = if (taskChanged) emptyList() else state.batchResults,
                validationSummary = if (taskChanged) null else state.validationSummary,
                cameraActive = nextMode == InferenceInputMode.CAMERA,
                audioActive = nextMode == InferenceInputMode.AUDIO
            )
        }
    }

    fun saveActiveConfigToFile() {
        val project = _uiState.value.activeProject ?: return
        val cfg = _uiState.value.activeConfig
        viewModelScope.launch(Dispatchers.IO) {
            val targetFile = _uiState.value.selectedConfigFile?.takeIf { isConfigFileName(it.name) }
                ?: workspaceManager.createFile(project, WorkspaceFolder.CONFIGS, "pipeline_config.json", "")

            val existingRaw = if (targetFile.file.exists()) targetFile.file.readText() else null
            val mergedCfg = cfg.copy(
                configFileName = targetFile.name,
                epochs = _uiState.value.epochs,
                learningRate = _uiState.value.learningRate,
                batchSize = _uiState.value.batchSize,
                temperature = _uiState.value.generationTemperature,
                maxTokens = _uiState.value.generationMaxChars,
                seedPrompt = _uiState.value.textPromptSeed,
                trainDatasetName = _uiState.value.selectedTrainModalityDataset?.displayName ?: _uiState.value.selectedDataset?.name,
                valDatasetName = _uiState.value.selectedValModalityDataset?.displayName ?: _uiState.value.selectedValDataset?.name,
                defaultInferenceMode = _uiState.value.inputMode
            )
            val serialized = if (targetFile.name.endsWith(".yaml", ignoreCase = true) ||
                targetFile.name.endsWith(".yml", ignoreCase = true)
            ) {
                mergedCfg.toYamlString()
            } else {
                mergedCfg.toJsonString(existingRaw)
            }

            val saved = workspaceManager.writeFile(targetFile, serialized)
            if (saved) {
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
                _uiState.update { state ->
                    val editingSameFile = state.selectedFile?.file?.absolutePath == targetFile.file.absolutePath
                    state.copy(
                        selectedConfigFile = targetFile,
                        configDirtyFromUi = false,
                        editorText = if (editingSameFile) serialized else state.editorText,
                        isDirty = if (editingSameFile) false else state.isDirty,
                        notificationMessage = "Saved config changes to ${project.name}/configs/${targetFile.name}"
                    )
                }
            }
        }
    }

    fun runLocalPythonScript() {
        if (_uiState.value.isExporting) return
        val project = _uiState.value.activeProject ?: return
        val file = _uiState.value.selectedFile ?: return
        if (!file.name.endsWith(".py", ignoreCase = true)) return

        val logs = mutableListOf<String>()
        _uiState.update {
            it.copy(
                isExporting = true,
                exportLogs = listOf("Executing ${project.name}/${file.name} via Chaquopy...")
            )
        }
        openInspector(InspectorSheetType.EXPORT_BRIDGE)

        viewModelScope.launch {
            val ok = exportBridge.runLocalPythonScript(
                scriptContent = _uiState.value.editorText,
                project = project,
                scriptFile = file
            ) { line ->
                logs.add(line)
                _uiState.update { it.copy(exportLogs = logs.toList()) }
            }
            refreshWorkspaceFiles()
            _uiState.update {
                it.copy(
                    isExporting = false,
                    notificationMessage = if (ok) "Script finished" else "Script finished with warnings"
                )
            }
        }
    }

    fun createNewFile(folder: WorkspaceFolder, name: String, template: String = "") {
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val newFile = workspaceManager.createFile(project, folder, name, template)
            val updated = workspaceManager.listFiles(project, folder)
            val content = workspaceManager.readFile(newFile)
            _uiState.update {
                it.copy(
                    activeFolder = folder,
                    folderFiles = updated,
                    selectedFile = newFile,
                    inspectedBinaryMetadata = null,
                    editorText = content,
                    isDirty = false,
                    validationResult = null,
                    currentTab = AppTab.WORKSPACE,
                    inspectorSheet = InspectorSheetType.NONE,
                    isFileSliderOpen = false,
                    notificationMessage = "Created ${project.name}/${folder.dirName}/${newFile.name}"
                )
            }
            refreshModelAndDatasetLists()
            refreshCrossProjectIndex()
        }
    }

    fun deleteCurrentFile(file: WorkspaceFile) {
        val project = _uiState.value.activeProject ?: return
        if (file.projectName != project.name) return
        viewModelScope.launch(Dispatchers.IO) {
            workspaceManager.deleteFile(file)
            val updated = workspaceManager.listFiles(project, file.folder)
            val first = updated.firstOrNull()
            val content = first?.let { workspaceManager.readFile(it) } ?: ""
            val meta = if (first?.isBinary == true) {
                ExecuTorchNativeEngine.loadModelFile(first.file.absolutePath)
            } else null

            _uiState.update {
                it.copy(
                    folderFiles = updated,
                    selectedFile = first,
                    inspectedBinaryMetadata = meta,
                    editorText = content,
                    isDirty = false,
                    validationResult = null,
                    notificationMessage = "Deleted ${file.name}"
                )
            }
            refreshModelAndDatasetLists()
            refreshCrossProjectIndex()
        }
    }

    fun renameCurrentFile(file: WorkspaceFile, newName: String) {
        val project = _uiState.value.activeProject ?: return
        if (file.projectName != project.name) return
        viewModelScope.launch(Dispatchers.IO) {
            val renamed = workspaceManager.renameFile(file, newName)
            if (renamed != null) {
                val updated = workspaceManager.listFiles(project, file.folder)
                _uiState.update {
                    it.copy(
                        folderFiles = updated,
                        selectedFile = renamed,
                        notificationMessage = "Renamed to ${renamed.name}"
                    )
                }
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
            } else {
                _uiState.update { it.copy(notificationMessage = "Rename failed: invalid or duplicate name") }
            }
        }
    }

    fun importExternalFile(folder: WorkspaceFolder, name: String, uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            // If URI resolves directly to another project inside /storage/emulated/0/ExecuLab/, open that project wholly!
            val resolved = workspaceManager.resolveExternalUriToProjectFile(uri)
            if (resolved != null && resolved.project.name != _uiState.value.activeProject?.name) {
                if (_uiState.value.isTraining) {
                    _uiState.update { it.copy(notificationMessage = "Stop training before opening another project") }
                    return@launch
                }
                openProjectExclusivelyInternal(resolved.project, resolved.folder, resolved.file)
                refreshCrossProjectIndex()
                return@launch
            }

            val project = _uiState.value.activeProject ?: return@launch
            val resolver = getApplication<Application>().contentResolver
            val imported = resolver.openInputStream(uri)?.use { stream ->
                workspaceManager.importFile(project, folder, name, stream)
            }
            if (imported != null) {
                val updated = workspaceManager.listFiles(project, folder)
                val content = workspaceManager.readFile(imported)
                val meta = if (imported.isBinary) {
                    ExecuTorchNativeEngine.loadModelFile(imported.file.absolutePath)
                } else null

                _uiState.update {
                    it.copy(
                        activeFolder = folder,
                        folderFiles = updated,
                        selectedFile = imported,
                        inspectedBinaryMetadata = meta,
                        editorText = content,
                        isDirty = false,
                        currentTab = AppTab.WORKSPACE,
                        isFileSliderOpen = false,
                        notificationMessage = "Imported ${imported.name} into ${project.name}"
                    )
                }
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
            } else {
                _uiState.update { it.copy(notificationMessage = "Failed to import $name") }
            }
        }
    }

    fun exportFile(file: WorkspaceFile, uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            val resolver = getApplication<Application>().contentResolver
            val ok = resolver.openOutputStream(uri)?.use { outputStream ->
                workspaceManager.exportFileToStream(file, outputStream)
            } ?: false
            _uiState.update {
                it.copy(notificationMessage = if (ok) "Exported ${file.name}" else "Failed to export ${file.name}")
            }
        }
    }

    fun updateRemoteHost(host: String) {
        _uiState.update { it.copy(remoteHost = host) }
    }

    fun triggerExport() {
        if (_uiState.value.isExporting) return
        val project = _uiState.value.activeProject ?: return
        val file = _uiState.value.selectedFile ?: return
        val logs = mutableListOf<String>()
        _uiState.update {
            it.copy(
                isExporting = true,
                exportLogs = listOf("Initiating export pipeline for ${project.name}/${file.name}...")
            )
        }
        openInspector(InspectorSheetType.EXPORT_BRIDGE)

        viewModelScope.launch {
            val exported = exportBridge.executeExport(
                scriptContent = _uiState.value.editorText,
                project = project,
                outputModelName = file.name.substringBeforeLast(".") + "_vulkan.pte",
                targetBackend = _uiState.value.preferredBackend,
                remoteHost = _uiState.value.remoteHost,
                scriptFile = file
            ) { logLine ->
                logs.add(logLine)
                _uiState.update { it.copy(exportLogs = logs.toList()) }
            }

            refreshModelAndDatasetLists()
            refreshCrossProjectIndex()
            _uiState.update {
                it.copy(
                    isExporting = false,
                    selectedInferenceModel = exported ?: it.selectedInferenceModel,
                    selectedTrainingModel = exported ?: it.selectedTrainingModel,
                    notificationMessage = if (exported != null) "Exported ${exported.name} to ${project.name}" else "Export finished"
                )
            }
        }
    }

    private suspend fun refreshModelAndDatasetLists() {
        val project = _uiState.value.activeProject ?: return
        val models = withContext(Dispatchers.IO) { workspaceManager.listFiles(project, WorkspaceFolder.MODELS) }
        val checkpoints = withContext(Dispatchers.IO) { workspaceManager.listFiles(project, WorkspaceFolder.CHECKPOINTS) }
        val allModels = models + checkpoints
        val datasets = withContext(Dispatchers.IO) { workspaceManager.listFiles(project, WorkspaceFolder.DATASETS) }
        val modalityDatasets = withContext(Dispatchers.IO) {
            val dir = workspaceManager.getFolderDir(project, WorkspaceFolder.DATASETS)
            ModalityDatasetCodec.scanProjectDatasets(project, dir)
        }
        val configs = withContext(Dispatchers.IO) {
            workspaceManager.listFiles(project, WorkspaceFolder.CONFIGS).filter { isConfigFileName(it.name) }
        }
        _uiState.update { state ->
            if (state.activeProject?.name != project.name) return@update state
            val validTrainModel = allModels.find { it.file.absolutePath == state.selectedTrainingModel?.file?.absolutePath }
                ?: allModels.firstOrNull()
            val validInfModel = allModels.find { it.file.absolutePath == state.selectedInferenceModel?.file?.absolutePath }
                ?: allModels.firstOrNull()
            val validTrainDs = datasets.find { it.file.absolutePath == state.selectedDataset?.file?.absolutePath }
                ?: datasets.firstOrNull()
            val validValDs = datasets.find { it.file.absolutePath == state.selectedValDataset?.file?.absolutePath }
                ?: datasets.lastOrNull()
            val validTrainMod = modalityDatasets.find { it.id == state.selectedTrainModalityDataset?.id }
                ?: ModalityDatasetCodec.firstMatchingForTask(modalityDatasets, state.activeConfig.taskType, preferValidation = false)
            val validValMod = modalityDatasets.find { it.id == state.selectedValModalityDataset?.id }
                ?: ModalityDatasetCodec.firstMatchingForTask(modalityDatasets, state.activeConfig.taskType, preferValidation = true)
                ?: validTrainMod
            val validBatchMod = modalityDatasets.find { it.id == state.selectedInferenceBatchDataset?.id }
                ?: validValMod ?: validTrainMod
            val validCfg = configs.find { it.file.absolutePath == state.selectedConfigFile?.file?.absolutePath }
                ?: configs.find { it.name.equals("pipeline_config.json", ignoreCase = true) }
                ?: configs.firstOrNull()

            state.copy(
                modelsList = allModels,
                datasetsList = datasets,
                modalityDatasets = modalityDatasets,
                configsList = configs,
                selectedConfigFile = validCfg,
                selectedTrainingModel = validTrainModel,
                selectedInferenceModel = validInfModel,
                selectedDataset = validTrainDs,
                selectedValDataset = validValDs,
                selectedTrainModalityDataset = validTrainMod,
                selectedValModalityDataset = validValMod,
                selectedInferenceBatchDataset = validBatchMod
            )
        }
    }

    // Training Controls (Strictly scoped to activeProject)
    fun setTrainingHyperparams(epochs: Int? = null, lr: Float? = null, batchSize: Int? = null) {
        _uiState.update { state ->
            val nextEp = epochs?.coerceIn(1, 500) ?: state.epochs
            val nextLr = lr?.coerceIn(0.00001f, 1.0f) ?: state.learningRate
            val nextBs = batchSize?.coerceIn(1, 512) ?: state.batchSize
            val changed = nextEp != state.epochs || nextLr != state.learningRate || nextBs != state.batchSize
            state.copy(
                epochs = nextEp,
                learningRate = nextLr,
                batchSize = nextBs,
                activeConfig = state.activeConfig.copy(
                    epochs = nextEp,
                    learningRate = nextLr,
                    batchSize = nextBs
                ),
                configDirtyFromUi = state.configDirtyFromUi || changed
            )
        }
    }

    fun selectTrainingModel(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        _uiState.update { it.copy(selectedTrainingModel = file) }
        viewModelScope.launch(Dispatchers.IO) {
            val meta = loadNativeModelTracked(file)
            _uiState.update { state ->
                state.copy(
                    inspectedBinaryMetadata = meta,
                    manualInputs = resizedManualInputs(state.manualInputs, meta.inputDim, state.activeConfig)
                )
            }
        }
    }

    fun selectTrainingDataset(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        val matched = _uiState.value.modalityDatasets.find { it.rootFile.absolutePath == file.file.absolutePath }
        val cfg = _uiState.value.activeConfig
        _uiState.update { state ->
            val refreshedPrompts = if (cfg.taskType == ModelTaskType.TEXT_GENERATION && cfg.quickPrompts.isEmpty()) {
                CharSequenceCodec.extractQuickPromptsFromDataset(file.file)
            } else {
                cfg.quickPrompts
            }
            state.copy(
                selectedDataset = file,
                selectedTrainModalityDataset = matched ?: state.selectedTrainModalityDataset,
                activeConfig = state.activeConfig.copy(
                    trainDatasetName = file.name,
                    quickPrompts = refreshedPrompts
                )
            )
        }
    }

    fun selectValDataset(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        val matched = _uiState.value.modalityDatasets.find { it.rootFile.absolutePath == file.file.absolutePath }
        _uiState.update {
            it.copy(
                selectedValDataset = file,
                selectedValModalityDataset = matched ?: it.selectedValModalityDataset,
                activeConfig = it.activeConfig.copy(valDatasetName = file.name)
            )
        }
    }

    fun selectTrainModalityDataset(dataset: ModalityDataset) {
        val matchingFile = _uiState.value.datasetsList.find { it.file.absolutePath == dataset.rootFile.absolutePath }
        val cfg = _uiState.value.activeConfig
        _uiState.update { state ->
            val refreshedPrompts = if (cfg.taskType == ModelTaskType.TEXT_GENERATION &&
                dataset.rootFile.isFile &&
                cfg.quickPrompts.isEmpty()
            ) {
                CharSequenceCodec.extractQuickPromptsFromDataset(dataset.rootFile)
            } else {
                cfg.quickPrompts
            }
            val updatedLabels = if ((dataset.isImage || dataset.isAudio) && dataset.classLabels.isNotEmpty()) {
                dataset.classLabels
            } else {
                state.activeConfig.classLabels
            }
            state.copy(
                selectedTrainModalityDataset = dataset,
                selectedDataset = matchingFile ?: state.selectedDataset,
                activeConfig = state.activeConfig.copy(
                    trainDatasetName = dataset.displayName,
                    quickPrompts = refreshedPrompts,
                    classLabels = updatedLabels
                )
            )
        }
    }

    fun selectValModalityDataset(dataset: ModalityDataset) {
        val matchingFile = _uiState.value.datasetsList.find { it.file.absolutePath == dataset.rootFile.absolutePath }
        _uiState.update { state ->
            state.copy(
                selectedValModalityDataset = dataset,
                selectedValDataset = matchingFile ?: state.selectedValDataset,
                activeConfig = state.activeConfig.copy(valDatasetName = dataset.displayName)
            )
        }
    }

    fun selectInferenceBatchDataset(dataset: ModalityDataset) {
        _uiState.update {
            it.copy(
                selectedInferenceBatchDataset = dataset,
                batchResults = emptyList()
            )
        }
    }

    fun importMediaUrisIntoDataset(
        uris: List<Uri>,
        datasetName: String,
        classLabel: String,
        isImage: Boolean,
        assignTarget: String
    ) {
        if (uris.isEmpty()) return
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val datasetsDir = workspaceManager.getFolderDir(project, WorkspaceFolder.DATASETS)
            val importedCount = ModalityDatasetCodec.importMediaUrisToDataset(
                context = getApplication(),
                datasetsRoot = datasetsDir,
                datasetName = datasetName,
                classLabel = classLabel,
                uris = uris,
                isImage = isImage
            )
            if (importedCount > 0) {
                val scanned = ModalityDatasetCodec.scanProjectDatasets(project, datasetsDir)
                val targetFolder = File(datasetsDir, datasetName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank {
                    if (isImage) "image_dataset" else "audio_dataset"
                })
                val targetDs = scanned.find { it.rootFile.absolutePath == targetFolder.absolutePath }
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
                _uiState.update { state ->
                    val labels = if (targetDs != null && targetDs.classLabels.isNotEmpty()) {
                        targetDs.classLabels
                    } else {
                        state.activeConfig.classLabels
                    }
                    state.copy(
                        modalityDatasets = scanned,
                        selectedTrainModalityDataset = if (assignTarget == "train" && targetDs != null) targetDs else state.selectedTrainModalityDataset,
                        selectedValModalityDataset = if (assignTarget == "val" && targetDs != null) targetDs else state.selectedValModalityDataset,
                        selectedInferenceBatchDataset = if ((assignTarget == "batch" || state.selectedInferenceBatchDataset == null) && targetDs != null) targetDs else state.selectedInferenceBatchDataset,
                        activeConfig = state.activeConfig.copy(
                            classLabels = labels,
                            trainDatasetName = if (assignTarget == "train" && targetDs != null) targetDs.displayName else state.activeConfig.trainDatasetName,
                            valDatasetName = if (assignTarget == "val" && targetDs != null) targetDs.displayName else state.activeConfig.valDatasetName
                        ),
                        notificationMessage = "Added $importedCount ${if (isImage) "images" else "audio clips"} to '${targetDs?.displayName ?: datasetName}' ($classLabel)"
                    )
                }
            } else {
                _uiState.update {
                    it.copy(notificationMessage = "No ${if (isImage) "images" else "audio files"} could be imported")
                }
            }
        }
    }

    fun importFolderIntoDataset(
        treeUri: Uri,
        datasetName: String,
        fallbackClassLabel: String,
        isImage: Boolean,
        assignTarget: String
    ) {
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val datasetsDir = workspaceManager.getFolderDir(project, WorkspaceFolder.DATASETS)
            val importedCount = ModalityDatasetCodec.importDocumentTreeToDataset(
                context = getApplication(),
                datasetsRoot = datasetsDir,
                treeUri = treeUri,
                datasetName = datasetName,
                fallbackClassLabel = fallbackClassLabel,
                expectImages = isImage
            )
            if (importedCount > 0) {
                val scanned = ModalityDatasetCodec.scanProjectDatasets(project, datasetsDir)
                val safeName = datasetName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank {
                    if (isImage) "image_dataset" else "audio_dataset"
                }
                val targetDs = scanned.find { it.rootFile.absolutePath == File(datasetsDir, safeName).absolutePath }
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
                _uiState.update { state ->
                    val labels = if (targetDs != null && targetDs.classLabels.isNotEmpty()) {
                        targetDs.classLabels
                    } else {
                        state.activeConfig.classLabels
                    }
                    state.copy(
                        modalityDatasets = scanned,
                        selectedTrainModalityDataset = if (assignTarget == "train" && targetDs != null) targetDs else state.selectedTrainModalityDataset,
                        selectedValModalityDataset = if (assignTarget == "val" && targetDs != null) targetDs else state.selectedValModalityDataset,
                        selectedInferenceBatchDataset = if ((assignTarget == "batch" || state.selectedInferenceBatchDataset == null) && targetDs != null) targetDs else state.selectedInferenceBatchDataset,
                        activeConfig = state.activeConfig.copy(
                            classLabels = labels,
                            trainDatasetName = if (assignTarget == "train" && targetDs != null) targetDs.displayName else state.activeConfig.trainDatasetName,
                            valDatasetName = if (assignTarget == "val" && targetDs != null) targetDs.displayName else state.activeConfig.valDatasetName
                        ),
                        notificationMessage = "Imported $importedCount ${if (isImage) "images" else "audio files"} (${targetDs?.classLabels?.size ?: 1} classes)"
                    )
                }
            } else {
                _uiState.update {
                    it.copy(notificationMessage = "No ${if (isImage) "image" else "audio"} files found in selected folder")
                }
            }
        }
    }

    private fun resolveModalityDatasetCsv(
        project: WorkspaceProject,
        dataset: ModalityDataset,
        meta: ModelMetadata?,
        maxSamples: Int = 0
    ): Pair<File?, List<String>> {
        val cfg = _uiState.value.activeConfig
        val expectedInDim = cfg.totalInputElements(meta).coerceIn(1, 65536)
        val cacheDir = File(project.dir, ".execulab").apply { if (!exists()) mkdirs() }

        return when {
            dataset.isImage || dataset.isAudio -> {
                val safeName = dataset.displayName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
                val encodedFile = File(cacheDir, "encoded_${dataset.kind.name.lowercase(Locale.US)}_${safeName}_d${expectedInDim}.csv")
                val res = ModalityDatasetCodec.encodeModalityDatasetToCsv(
                    context = getApplication(),
                    project = project,
                    dataset = dataset,
                    destCsv = encodedFile,
                    targetDim = expectedInDim,
                    config = cfg,
                    maxSamples = maxSamples
                )
                if (res != null && res.sampleCount > 0) {
                    res.csvFile to res.discoveredLabels
                } else {
                    null to emptyList()
                }
            }

            cfg.isGenerativeCapable(meta) &&
                CharSequenceCodec.isSentenceTextFile(dataset.rootFile, expectedInDim) -> {
                val vocab = cfg.effectiveVocab
                val ctxLen = CharSequenceCodec.contextLengthFor(
                    meta = meta,
                    spec = cfg.tokenizerSpec(),
                    configContextChars = cfg.contextChars,
                    inputShapeOverride = cfg.inputShape,
                    inputDtype = cfg.inputDtype
                )
                val encodedFile = File(cacheDir, "encoded_${dataset.rootFile.nameWithoutExtension}_ctx${ctxLen}_v${vocab.length}.csv")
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

    private fun resolveDatasetFileForEngine(
        project: WorkspaceProject,
        sourceDataset: WorkspaceFile,
        meta: ModelMetadata?
    ): File? {
        val cfg = _uiState.value.activeConfig
        val vocab = cfg.effectiveVocab
        val expectedInDim = cfg.totalInputElements(meta).coerceIn(1, 65536)
        if (cfg.isGenerativeCapable(meta) &&
            CharSequenceCodec.isSentenceTextFile(sourceDataset.file, expectedInDim)
        ) {
            val ctxLen = CharSequenceCodec.contextLengthFor(
                meta = meta,
                spec = cfg.tokenizerSpec(),
                configContextChars = cfg.contextChars,
                inputShapeOverride = cfg.inputShape,
                inputDtype = cfg.inputDtype
            )
            val cacheDir = File(project.dir, ".execulab").apply { if (!exists()) mkdirs() }
            val encodedFile = File(cacheDir, "encoded_${sourceDataset.file.nameWithoutExtension}_ctx${ctxLen}_v${vocab.length}.csv")
            val count = CharSequenceCodec.encodeSentenceDatasetToCsv(
                sourceFile = sourceDataset.file,
                destNumericCsv = encodedFile,
                contextLen = ctxLen,
                customVocab = vocab
            )
            return if (count > 0) encodedFile else null
        }
        return sourceDataset.file
    }

    fun startTraining() {
        if (_uiState.value.isTraining) return
        val project = _uiState.value.activeProject ?: return
        val model = _uiState.value.selectedTrainingModel ?: run {
            _uiState.update { it.copy(notificationMessage = "No .pte model in ${project.name}") }
            return
        }
        val dataset = _uiState.value.selectedTrainModalityDataset ?: run {
            val taskLbl = _uiState.value.activeConfig.taskType.label
            _uiState.update { it.copy(notificationMessage = "Select or import a $taskLbl dataset first") }
            return
        }
        if (model.projectName != project.name || dataset.projectName != project.name) return

        generationJob?.cancel()
        generationJob = null
        _uiState.update {
            it.copy(
                isGeneratingText = false,
                validationSummary = null,
                notificationMessage = "Background training started: ${model.name} on ${dataset.displayName}"
            )
        }

        coordinator.startTraining(
            project = project,
            model = model,
            dataset = dataset,
            config = _uiState.value.activeConfig,
            epochs = _uiState.value.epochs,
            learningRate = _uiState.value.learningRate,
            batchSize = _uiState.value.batchSize,
            preferredBackend = _uiState.value.preferredBackend
        )
    }

    fun stopTraining() {
        coordinator.stopTraining()
        _uiState.update {
            it.copy(
                isTraining = false,
                notificationMessage = "Training stopped by user"
            )
        }
    }

    fun saveTrainingCheckpoint(name: String = "checkpoint_${System.currentTimeMillis()}.pte") {
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val destFile = File(workspaceManager.getFolderDir(project, WorkspaceFolder.CHECKPOINTS), name)
            val ok = ExecuTorchNativeEngine.saveModelCheckpoint(destFile.absolutePath)
            if (ok) {
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
                _uiState.update {
                    it.copy(notificationMessage = "Checkpoint saved to ${project.name}/checkpoints/$name")
                }
            } else {
                _uiState.update {
                    it.copy(notificationMessage = "Failed to save checkpoint")
                }
            }
        }
    }

    fun evaluateValidationDataset() {
        val project = _uiState.value.activeProject ?: return
        val valDataset = _uiState.value.selectedValModalityDataset ?: _uiState.value.selectedTrainModalityDataset ?: run {
            _uiState.update { it.copy(notificationMessage = "Select or import a validation dataset first") }
            return
        }
        val model = _uiState.value.selectedTrainingModel
        if (valDataset.projectName != project.name) return

        viewModelScope.launch(Dispatchers.IO) {
            val loadedMeta = if (model != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(model)
            } else {
                _uiState.value.inspectedBinaryMetadata
            }

            val cfg = _uiState.value.activeConfig
            val expectedInDim = cfg.totalInputElements(loadedMeta).coerceIn(1, 65536)
            val shapeArg = cfg.effectiveInputShape(loadedMeta).map { it.toLong() }.toLongArray()
            val evalLimit = cfg.maxEvalSamples
            val (resolvedFile, _) = resolveModalityDatasetCsv(project, valDataset, loadedMeta, maxSamples = evalLimit)
            val lines = resolvedFile?.readLines()?.filter { it.isNotBlank() }.orEmpty()
            if (lines.isEmpty()) {
                _uiState.update { it.copy(notificationMessage = "No valid samples found in ${valDataset.displayName}") }
                return@launch
            }

            val firstTokens = lines[0].split(",")
            val hasHeader = firstTokens.firstOrNull()?.trim()?.toFloatOrNull() == null
            val allDataRows = if (hasHeader) lines.drop(1) else lines
            val dataRows = if (evalLimit > 0) allDataRows.take(evalLimit) else allDataRows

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
                            backend = _uiState.value.preferredBackend,
                            inputShape = shapeArg,
                            inputDtype = cfg.inputDtype,
                            methodName = cfg.inputMethodName,
                            applySoftmax = cfg.applySoftmax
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

            if (evaluatedCount == 0) {
                _uiState.update {
                    it.copy(notificationMessage = "No valid samples (${expectedInDim}+1 dims) in ${valDataset.displayName}")
                }
                return@launch
            }

            val summary = ValidationSummary(
                accuracy = correct.toFloat() / evaluatedCount,
                averageLoss = totalLoss / evaluatedCount,
                evaluatedSamples = evaluatedCount,
                avgLatencyMs = totalLatency / evaluatedCount
            )
            val targetPct = (_uiState.value.activeConfig.valTargetAccuracy * 100).toInt()
            _uiState.update {
                it.copy(
                    validationSummary = summary,
                    notificationMessage = "Validation: ${(summary.accuracy * 100).toInt()}% on $evaluatedCount samples (Target >= $targetPct%)"
                )
            }
        }
    }

    // Inference Controls
    fun setInferenceInputMode(mode: InferenceInputMode) {
        if (mode != InferenceInputMode.TEXT_GENERATE) {
            generationJob?.cancel()
            generationJob = null
        }
        _uiState.update {
            it.copy(
                inputMode = mode,
                isGeneratingText = if (mode == InferenceInputMode.TEXT_GENERATE) it.isGeneratingText else false,
                cameraActive = mode == InferenceInputMode.CAMERA,
                audioActive = mode == InferenceInputMode.AUDIO
            )
        }
    }

    fun selectInferenceModel(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        generationJob?.cancel()
        generationJob = null
        _uiState.update {
            it.copy(
                selectedInferenceModel = file,
                isGeneratingText = false,
                generatedTextOutput = "",
                generatedCharsCount = 0,
                inferenceOutput = null
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
            val meta = loadNativeModelTracked(file)
            val curCfg = _uiState.value.activeConfig
            val adaptedCfg = if (meta.hasKnownDims) {
                val spec = curCfg.tokenizerSpec()
                val looksGen = CharSequenceCodec.isGenerativeModel(meta, spec, null, meta.inputDtype)
                val nextTask = when {
                    looksGen -> ModelTaskType.TEXT_GENERATION
                    meta.inputShape.size == 4 -> ModelTaskType.IMAGE_VISION
                    curCfg.taskType == ModelTaskType.TEXT_GENERATION -> ModelTaskType.TABULAR_CLASSIFICATION
                    else -> curCfg.taskType
                }
                curCfg.copy(
                    taskType = nextTask,
                    inputDim = meta.inputDim.coerceAtLeast(1),
                    hiddenDim = if (meta.hiddenDim > 0) meta.hiddenDim else curCfg.hiddenDim,
                    outputDim = meta.outputDim.coerceAtLeast(1),
                    inputShape = meta.inputShape,
                    inputDtype = meta.inputDtype,
                    inputMethodName = meta.entryMethods.firstOrNull() ?: curCfg.inputMethodName,
                    applySoftmax = meta.outputDim > 1
                )
            } else {
                val validMethod = if (curCfg.inputMethodName in meta.entryMethods) {
                    curCfg.inputMethodName
                } else {
                    meta.entryMethods.firstOrNull() ?: curCfg.inputMethodName
                }
                curCfg.copy(inputMethodName = validMethod)
            }

            val isGen = adaptedCfg.isGenerativeCapable(meta)
            val nextMode = if (isGen && adaptedCfg.taskType == ModelTaskType.TEXT_GENERATION) {
                InferenceInputMode.TEXT_GENERATE
            } else if (!isGen && _uiState.value.inputMode == InferenceInputMode.TEXT_GENERATE) {
                adaptedCfg.resolvedDefaultMode(meta)
            } else if (adaptedCfg.taskType != curCfg.taskType) {
                adaptedCfg.resolvedDefaultMode(meta)
            } else {
                _uiState.value.inputMode
            }
            val effectiveDim = adaptedCfg.totalInputElements(meta)
            _uiState.update { state ->
                state.copy(
                    inspectedBinaryMetadata = meta,
                    activeConfig = adaptedCfg,
                    inputMode = nextMode,
                    manualInputs = resizedManualInputs(emptyList(), effectiveDim, adaptedCfg, state.textPromptSeed)
                )
            }
            if (nextMode == InferenceInputMode.TEXT_GENERATE && isGen) {
                previewNextCharForSeed()
            } else if (nextMode == InferenceInputMode.MANUAL) {
                runManualInference()
            }
        }
    }

    fun applyModelSpec(
        shape: List<Int>,
        dtype: TensorDtype,
        outputDim: Int,
        methodName: String,
        applySoftmax: Boolean,
        classLabels: List<String>
    ) {
        val cleanShape = shape.filter { it > 0 }.ifEmpty { listOf(1, _uiState.value.activeConfig.inputDim.coerceAtLeast(1)) }
        val totalElems = cleanShape.fold(1L) { acc, v -> acc * v.toLong() }.coerceIn(1L, 1_048_576L).toInt()
        val cleanOut = outputDim.coerceIn(1, 65536)
        val cleanMethod = methodName.trim().ifEmpty { "forward" }
        _uiState.update { state ->
            val updatedCfg = state.activeConfig.copy(
                inputShape = cleanShape,
                inputDim = totalElems,
                outputDim = cleanOut,
                inputDtype = dtype,
                inputMethodName = cleanMethod,
                applySoftmax = applySoftmax,
                classLabels = classLabels
            )
            state.copy(
                activeConfig = updatedCfg,
                configDirtyFromUi = true,
                manualInputs = resizedManualInputs(state.manualInputs, totalElems, updatedCfg, state.textPromptSeed),
                notificationMessage = "Applied spec ${cleanShape.joinToString("×", "[", "]")} • ${dtype.label} • $cleanMethod()"
            )
        }
        if (!_uiState.value.isTraining) {
            if (_uiState.value.inputMode == InferenceInputMode.TEXT_GENERATE) {
                viewModelScope.launch(Dispatchers.IO) { previewNextCharForSeed() }
            } else if (_uiState.value.inputMode == InferenceInputMode.MANUAL) {
                runManualInference()
            }
        }
    }

    fun autoDetectVocabFromDataset(tokenListMode: Boolean = false) {
        val dataset = _uiState.value.selectedTrainModalityDataset
            ?: _uiState.value.selectedValModalityDataset
            ?: _uiState.value.modalityDatasets.firstOrNull { it.kind == com.example.engine.DatasetKind.TEXT_CORPUS }
            ?: _uiState.value.datasetsList.firstOrNull()?.let { wf ->
                ModalityDataset(
                    id = wf.file.absolutePath,
                    displayName = wf.name,
                    projectName = wf.projectName,
                    kind = com.example.engine.DatasetKind.TEXT_CORPUS,
                    rootFile = wf.file,
                    sampleCount = 0,
                    classLabels = emptyList(),
                    summary = ""
                )
            }
        if (dataset == null) {
            _uiState.update { it.copy(notificationMessage = "No text dataset available to inspect vocab") }
            return
        }
        viewModelScope.launch(Dispatchers.IO) {
            val (charVocab, wordTokens) = CharSequenceCodec.inferVocabFromTextFile(
                sourceFile = dataset.rootFile,
                tokenListMode = tokenListMode
            )
            val prompts = CharSequenceCodec.extractQuickPromptsFromDataset(dataset.rootFile)
            _uiState.update { state ->
                val updated = state.activeConfig.copy(
                    vocab = charVocab,
                    vocabTokens = wordTokens,
                    quickPrompts = prompts.ifEmpty { state.activeConfig.quickPrompts }
                )
                val count = if (tokenListMode) wordTokens.size else charVocab.length
                state.copy(
                    activeConfig = updated,
                    configDirtyFromUi = true,
                    notificationMessage = "Detected $count ${if (tokenListMode) "tokens" else "chars"} from ${dataset.displayName}"
                )
            }
            if (!_uiState.value.isTraining && _uiState.value.inputMode == InferenceInputMode.TEXT_GENERATE) {
                previewNextCharForSeed()
            }
        }
    }

    fun updateTextPromptSeed(seed: String) {
        generationJob?.cancel()
        generationJob = null
        _uiState.update {
            it.copy(
                textPromptSeed = seed,
                generatedTextOutput = "",
                generatedCharsCount = 0,
                isGeneratingText = false,
                activeConfig = it.activeConfig.copy(seedPrompt = seed),
                configDirtyFromUi = true
            )
        }
        if (!_uiState.value.isTraining) {
            viewModelScope.launch(Dispatchers.IO) {
                previewNextCharForSeed()
            }
        }
    }

    fun setGenerationTemperature(temp: Float) {
        val safeTemp = temp.coerceIn(0.0f, 2.0f)
        _uiState.update {
            it.copy(
                generationTemperature = safeTemp,
                activeConfig = it.activeConfig.copy(temperature = safeTemp),
                configDirtyFromUi = true
            )
        }
    }

    fun setGenerationMaxChars(maxChars: Int) {
        val safeMax = maxChars.coerceIn(1, 1024)
        _uiState.update {
            it.copy(
                generationMaxChars = safeMax,
                activeConfig = it.activeConfig.copy(maxTokens = safeMax),
                configDirtyFromUi = true
            )
        }
    }

    private suspend fun previewNextCharForSeed() {
        val state = _uiState.value
        val model = state.selectedInferenceModel ?: return
        val meta = ensureNativeModelLoaded(model)
        val cfg = state.activeConfig
        val spec = cfg.tokenizerSpec()
        if (!cfg.isGenerativeCapable(meta) && state.inputMode != InferenceInputMode.TEXT_GENERATE) return
        val effShape = cfg.effectiveInputShape(meta)
        val useIds = CharSequenceCodec.resolvedEncodingIsTokenIds(meta, spec, cfg.inputDtype, effShape)
        val ctxLen = CharSequenceCodec.contextLengthFor(meta, spec, cfg.contextChars, effShape, cfg.inputDtype)
        val windowVec = spec.encodeWindow(state.textPromptSeed, ctxLen, useIds)
        val execShape = if (effShape.fold(1) { acc, v -> acc * v } == windowVec.size) {
            effShape.map { it.toLong() }.toLongArray()
        } else {
            longArrayOf(1L, windowVec.size.toLong())
        }
        val output = ExecuTorchNativeEngine.executeInference(
            inputData = windowVec,
            backend = state.preferredBackend,
            inputShape = execShape,
            inputDtype = cfg.inputDtype,
            methodName = cfg.inputMethodName,
            applySoftmax = true
        )
        _uiState.update {
            it.copy(
                inspectedBinaryMetadata = meta,
                inferenceOutput = output,
                activeBackend = output.activeBackend
            )
        }
    }

    fun startTextGeneration(singleStepOnly: Boolean = false) {
        val state = _uiState.value
        if (state.isTraining) {
            _uiState.update { it.copy(notificationMessage = "Wait for active training to finish before generating") }
            return
        }
        val model = state.selectedInferenceModel ?: run {
            _uiState.update { it.copy(notificationMessage = "Select a .pte model first") }
            return
        }

        generationJob?.cancel()
        generationJob = viewModelScope.launch(Dispatchers.IO) {
            val meta = ensureNativeModelLoaded(model)
            val cfg = _uiState.value.activeConfig
            val spec = cfg.tokenizerSpec()
            val effShape = cfg.effectiveInputShape(meta)
            val useIds = CharSequenceCodec.resolvedEncodingIsTokenIds(meta, spec, cfg.inputDtype, effShape)
            val ctxLen = CharSequenceCodec.contextLengthFor(meta, spec, cfg.contextChars, effShape, cfg.inputDtype)
            val seed = _uiState.value.textPromptSeed
            val existingGenerated = if (singleStepOnly) _uiState.value.generatedTextOutput else ""
            val temperature = _uiState.value.generationTemperature
            val steps = if (singleStepOnly) 1 else _uiState.value.generationMaxChars.coerceIn(1, 1024)

            _uiState.update {
                it.copy(
                    isGeneratingText = !singleStepOnly,
                    generatedTextOutput = existingGenerated,
                    generatedCharsCount = _uiState.value.generatedCharsCount.takeIf { singleStepOnly } ?: 0
                )
            }

            val buffer = StringBuilder(seed).append(existingGenerated)
            val generatedOnly = StringBuilder(existingGenerated)
            var tokCount = if (singleStepOnly) _uiState.value.generatedCharsCount else 0

            for (step in 1..steps) {
                if (!isActive) break
                val windowVec = spec.encodeWindow(buffer.toString(), ctxLen, useIds)
                val execShape = if (effShape.fold(1) { acc, v -> acc * v } == windowVec.size) {
                    effShape.map { it.toLong() }.toLongArray()
                } else {
                    longArrayOf(1L, windowVec.size.toLong())
                }
                val output = ExecuTorchNativeEngine.executeInference(
                    inputData = windowVec,
                    backend = _uiState.value.preferredBackend,
                    inputShape = execShape,
                    inputDtype = cfg.inputDtype,
                    methodName = cfg.inputMethodName,
                    applySoftmax = true
                )
                if (output.errorMessage != null || output.probabilities.isEmpty()) {
                    _uiState.update {
                        it.copy(
                            isGeneratingText = false,
                            inferenceOutput = output,
                            activeBackend = output.activeBackend,
                            notificationMessage = output.errorMessage ?: "Empty model output"
                        )
                    }
                    break
                }

                val nextId = CharSequenceCodec.sampleNextToken(output.probabilities, temperature)
                if (!singleStepOnly && spec.isStopToken(nextId) && generatedOnly.isNotEmpty()) {
                    _uiState.update {
                        it.copy(
                            inferenceOutput = output,
                            activeBackend = output.activeBackend
                        )
                    }
                    break
                }

                val chunk = spec.formatAppendedToken(nextId, buffer.toString())
                buffer.append(chunk)
                generatedOnly.append(chunk)
                tokCount++

                _uiState.update {
                    it.copy(
                        generatedTextOutput = generatedOnly.toString(),
                        generatedCharsCount = tokCount,
                        inferenceOutput = output,
                        activeBackend = output.activeBackend
                    )
                }

                if (!singleStepOnly) {
                    delay(22L)
                }
            }

            _uiState.update { it.copy(isGeneratingText = false) }
        }
    }

    fun stopTextGeneration() {
        generationJob?.cancel()
        generationJob = null
        _uiState.update { it.copy(isGeneratingText = false) }
    }

    fun updateManualInput(index: Int, value: Float) {
        val current = _uiState.value.manualInputs.toMutableList()
        if (index in current.indices) {
            current[index] = value
            _uiState.update { it.copy(manualInputs = current) }
            runManualInference()
        }
    }

    fun setManualInputsBulk(values: List<Float>) {
        if (values.isEmpty()) return
        val cfg = _uiState.value.activeConfig
        val meta = _uiState.value.inspectedBinaryMetadata
        val targetDim = cfg.totalInputElements(meta).coerceIn(1, 4096)
        val resized = List(targetDim) { idx -> values.getOrElse(idx) { 0f } }
        _uiState.update {
            it.copy(
                manualInputs = resized,
                notificationMessage = "Applied ${minOf(values.size, targetDim)}/${targetDim} tensor values"
            )
        }
        runManualInference()
    }

    fun fillManualInputs(constantValue: Float?, randomize: Boolean = false) {
        val cfg = _uiState.value.activeConfig
        val meta = _uiState.value.inspectedBinaryMetadata
        val targetDim = cfg.totalInputElements(meta).coerceIn(1, 4096)
        val lo = cfg.featureMin
        val hi = if (cfg.featureMax > lo) cfg.featureMax else lo + 1.0f
        val filled = List(targetDim) {
            if (randomize) {
                val r = lo + kotlin.random.Random.nextFloat() * (hi - lo)
                if (cfg.inputDtype == TensorDtype.FLOAT32) r else kotlin.math.round(r)
            } else {
                constantValue ?: 0f
            }
        }
        _uiState.update { it.copy(manualInputs = filled) }
        runManualInference()
    }

    fun runManualInference() {
        val state = _uiState.value
        val cfg = state.activeConfig
        val meta = state.inspectedBinaryMetadata
        val totalElems = cfg.totalInputElements(meta)
        val rawVec = state.manualInputs
        val input = if (rawVec.size == totalElems) {
            rawVec.toFloatArray()
        } else {
            FloatArray(totalElems) { idx -> rawVec.getOrElse(idx) { 0f } }
        }
        val shapeArg = cfg.effectiveInputShape(meta).map { it.toLong() }.toLongArray()
        val infModel = state.selectedInferenceModel
        viewModelScope.launch(Dispatchers.IO) {
            if (infModel != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(infModel)
            }
            val output = ExecuTorchNativeEngine.executeInference(
                inputData = input,
                backend = _uiState.value.preferredBackend,
                inputShape = shapeArg,
                inputDtype = cfg.inputDtype,
                methodName = cfg.inputMethodName,
                applySoftmax = cfg.applySoftmax
            )
            _uiState.update {
                it.copy(
                    inferenceOutput = output,
                    activeBackend = output.activeBackend
                )
            }
        }
    }

    fun runCsvBatchInference(dataset: WorkspaceFile) {
        val mod = _uiState.value.modalityDatasets.find { it.rootFile.absolutePath == dataset.file.absolutePath }
            ?: ModalityDataset(
                id = dataset.file.absolutePath,
                displayName = dataset.name,
                projectName = dataset.projectName,
                kind = com.example.engine.DatasetKind.TABULAR_CSV,
                rootFile = dataset.file,
                sampleCount = 0,
                classLabels = emptyList(),
                summary = ""
            )
        runModalityBatchInference(mod)
    }

    fun runModalityBatchInference(dataset: ModalityDataset) {
        val project = _uiState.value.activeProject ?: return
        if (dataset.projectName != project.name) return
        val infModel = _uiState.value.selectedInferenceModel
        viewModelScope.launch(Dispatchers.IO) {
            _uiState.update { it.copy(isBatchEvaluating = true) }
            val meta = if (infModel != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(infModel)
            } else {
                _uiState.value.inspectedBinaryMetadata
            }
            val cfg = _uiState.value.activeConfig
            val effShape = cfg.effectiveInputShape(meta)
            val expectedInDim = cfg.totalInputElements(meta).coerceIn(1, 262144)
            val shapeArg = effShape.map { it.toLong() }.toLongArray()
            val results = mutableListOf<BatchResultRow>()

            if (dataset.isImage || dataset.isAudio) {
                val (samples, discoveredLabels) = ModalityDatasetCodec.resolveSamples(dataset, cfg.classLabels, project.dir)
                if (discoveredLabels.isNotEmpty() && cfg.classLabels.isEmpty()) {
                    _uiState.update { st -> st.copy(activeConfig = st.activeConfig.copy(classLabels = discoveredLabels)) }
                }
                samples.take(60).forEachIndexed { idx, sample ->
                    val features = if (dataset.isImage) {
                        ModalityDatasetCodec.extractImageFeaturesFromFile(
                            file = sample.file,
                            targetDim = expectedInDim,
                            scale = cfg.imageScale,
                            colorMode = cfg.imageColorMode,
                            inputShape = effShape
                        )
                    } else {
                        ModalityDatasetCodec.extractAudioFeaturesFromFile(
                            context = getApplication(),
                            file = sample.file,
                            targetDim = expectedInDim,
                            gain = cfg.audioGain
                        )
                    }
                    if (features != null && features.size == expectedInDim) {
                        val out = ExecuTorchNativeEngine.executeInference(
                            inputData = features,
                            backend = _uiState.value.preferredBackend,
                            inputShape = shapeArg,
                            inputDtype = cfg.inputDtype,
                            methodName = cfg.inputMethodName,
                            applySoftmax = cfg.applySoftmax
                        )
                        val pred = out.probabilities.indices.maxByOrNull { out.probabilities[it] } ?: 0
                        val conf = out.probabilities.getOrNull(pred) ?: 0.0f
                        results.add(
                            BatchResultRow(
                                index = idx + 1,
                                features = features.take(8),
                                predictedClass = pred,
                                confidence = conf,
                                latencyMs = out.latencyMs,
                                sampleName = sample.displayName,
                                targetClass = sample.labelIndex,
                                targetLabel = sample.className
                            )
                        )
                    }
                }
            } else {
                val wsFile = WorkspaceFile(
                    name = dataset.displayName,
                    projectName = dataset.projectName,
                    folder = WorkspaceFolder.DATASETS,
                    file = dataset.rootFile,
                    sizeBytes = dataset.rootFile.length(),
                    lastModified = dataset.rootFile.lastModified()
                )
                val resolvedFile = resolveDatasetFileForEngine(project, wsFile, meta)
                val lines = resolvedFile?.readLines()?.filter { it.isNotBlank() }.orEmpty()
                val hasHeader = lines.firstOrNull()?.split(",")?.firstOrNull()?.trim()?.toFloatOrNull() == null
                val dataRows = if (hasHeader) lines.drop(1) else lines

                dataRows.take(50).forEachIndexed { index, line ->
                    val tokens = line.split(",")
                    if (tokens.size >= expectedInDim) {
                        val floats = tokens.take(expectedInDim).mapNotNull { it.trim().toFloatOrNull() }
                        val tgt = tokens.getOrNull(expectedInDim)?.trim()?.toIntOrNull()
                        if (floats.size == expectedInDim) {
                            val out = ExecuTorchNativeEngine.executeInference(
                                inputData = floats.toFloatArray(),
                                backend = _uiState.value.preferredBackend,
                                inputShape = shapeArg,
                                inputDtype = cfg.inputDtype,
                                methodName = cfg.inputMethodName,
                                applySoftmax = cfg.applySoftmax
                            )
                            val pred = out.probabilities.indices.maxByOrNull { out.probabilities[it] } ?: 0
                            val conf = out.probabilities.getOrNull(pred) ?: 0.0f
                            results.add(
                                BatchResultRow(
                                    index = index + 1,
                                    features = floats.take(8),
                                    predictedClass = pred,
                                    confidence = conf,
                                    latencyMs = out.latencyMs,
                                    sampleName = "Row ${index + 1}",
                                    targetClass = tgt
                                )
                            )
                        }
                    }
                }
            }

            _uiState.update {
                it.copy(
                    batchResults = results,
                    isBatchEvaluating = false,
                    notificationMessage = "Evaluated ${results.size} samples from ${dataset.displayName}"
                )
            }
        }
    }

    fun runInferenceOnPickedImageUri(uri: Uri) {
        val ctx = getApplication<Application>()
        val cfg = _uiState.value.activeConfig
        viewModelScope.launch(Dispatchers.IO) {
            val infModel = _uiState.value.selectedInferenceModel
            val meta = if (infModel != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(infModel)
            } else {
                _uiState.value.inspectedBinaryMetadata
            }
            val effShape = cfg.effectiveInputShape(meta)
            val targetDim = cfg.totalInputElements(meta).coerceIn(1, 262144)
            val shapeArg = effShape.map { it.toLong() }.toLongArray()
            val bmp = ModalityDatasetCodec.decodeBoundedBitmapFromUri(ctx, uri, maxEdgePx = 256)
            if (bmp == null) {
                _uiState.update { it.copy(notificationMessage = "Failed to decode selected image") }
                return@launch
            }
            val previewFile = File(ctx.cacheDir, "picked_vision_preview.jpg")
            try {
                FileOutputStream(previewFile).use { fos ->
                    bmp.compress(Bitmap.CompressFormat.JPEG, 88, fos)
                }
            } catch (_: Exception) {
            }
            val features = ModalityDatasetCodec.extractBitmapFeatures(
                bitmap = bmp,
                targetDim = targetDim,
                scale = cfg.imageScale,
                colorMode = cfg.imageColorMode,
                inputShape = effShape
            )
            val dimsLabel = "${bmp.width}×${bmp.height}"
            bmp.recycle()

            val fileName = ModalityDatasetCodec.queryDisplayName(ctx, uri)
            val out = ExecuTorchNativeEngine.executeInference(
                inputData = features,
                backend = _uiState.value.preferredBackend,
                inputShape = shapeArg,
                inputDtype = cfg.inputDtype,
                methodName = cfg.inputMethodName,
                applySoftmax = cfg.applySoftmax
            )
            _uiState.update {
                it.copy(
                    inferenceOutput = out,
                    activeBackend = out.activeBackend,
                    pickedImagePreviewPath = previewFile.absolutePath,
                    pickedImageSummary = "$fileName ($dimsLabel → ${effShape.joinToString("×")})"
                )
            }
        }
    }

    fun runInferenceOnPickedAudioUri(uri: Uri) {
        val ctx = getApplication<Application>()
        val cfg = _uiState.value.activeConfig
        viewModelScope.launch(Dispatchers.IO) {
            val infModel = _uiState.value.selectedInferenceModel
            val meta = if (infModel != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(infModel)
            } else {
                _uiState.value.inspectedBinaryMetadata
            }
            val effShape = cfg.effectiveInputShape(meta)
            val targetDim = cfg.totalInputElements(meta).coerceIn(1, 65536)
            val shapeArg = effShape.map { it.toLong() }.toLongArray()
            val fileName = ModalityDatasetCodec.queryDisplayName(ctx, uri)
            val decoded = ModalityDatasetCodec.decodeAudioUri(ctx, uri)
            if (decoded == null) {
                _uiState.update { it.copy(notificationMessage = "Unable to decode audio file '$fileName'") }
                return@launch
            }
            val bands = ModalityDatasetCodec.computeAudioBands(decoded.samples, decoded.samples.size, cfg.audioGain)
            val features = ModalityDatasetCodec.extractAudioFeatures(decoded.samples, decoded.samples.size, targetDim, cfg.audioGain)
            val out = ExecuTorchNativeEngine.executeInference(
                inputData = features,
                backend = _uiState.value.preferredBackend,
                inputShape = shapeArg,
                inputDtype = cfg.inputDtype,
                methodName = cfg.inputMethodName,
                applySoftmax = cfg.applySoftmax
            )
            _uiState.update {
                it.copy(
                    audioEnergyBands = bands,
                    inferenceOutput = out,
                    activeBackend = out.activeBackend,
                    pickedAudioSummary = "$fileName · ${String.format(Locale.US, "%.1fs", decoded.durationSec)} · ${decoded.sampleRateHz / 1000}kHz"
                )
            }
        }
    }

    fun runInferenceOnDatasetClipOrImage(dataset: ModalityDataset, sampleIndex: Int = 0) {
        val project = _uiState.value.activeProject ?: return
        val cfg = _uiState.value.activeConfig
        viewModelScope.launch(Dispatchers.IO) {
            val infModel = _uiState.value.selectedInferenceModel
            val meta = if (infModel != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(infModel)
            } else {
                _uiState.value.inspectedBinaryMetadata
            }
            val (samples, _) = ModalityDatasetCodec.resolveSamples(dataset, cfg.classLabels, project.dir)
            val sample = samples.getOrNull(sampleIndex) ?: samples.firstOrNull() ?: return@launch
            val effShape = cfg.effectiveInputShape(meta)
            val targetDim = cfg.totalInputElements(meta).coerceIn(1, 262144)
            val shapeArg = effShape.map { it.toLong() }.toLongArray()

            if (dataset.isImage) {
                val features = ModalityDatasetCodec.extractImageFeaturesFromFile(
                    file = sample.file,
                    targetDim = targetDim,
                    scale = cfg.imageScale,
                    colorMode = cfg.imageColorMode,
                    inputShape = effShape
                ) ?: return@launch
                val out = ExecuTorchNativeEngine.executeInference(
                    inputData = features,
                    backend = _uiState.value.preferredBackend,
                    inputShape = shapeArg,
                    inputDtype = cfg.inputDtype,
                    methodName = cfg.inputMethodName,
                    applySoftmax = cfg.applySoftmax
                )
                _uiState.update {
                    it.copy(
                        inferenceOutput = out,
                        activeBackend = out.activeBackend,
                        pickedImagePreviewPath = sample.file.absolutePath,
                        pickedImageSummary = "${sample.displayName} (${sample.className})"
                    )
                }
            } else if (dataset.isAudio) {
                val decoded = ModalityDatasetCodec.decodeAudioFile(getApplication(), sample.file) ?: return@launch
                val bands = ModalityDatasetCodec.computeAudioBands(decoded.samples, decoded.samples.size, cfg.audioGain)
                val features = ModalityDatasetCodec.extractAudioFeatures(decoded.samples, decoded.samples.size, targetDim, cfg.audioGain)
                val out = ExecuTorchNativeEngine.executeInference(
                    inputData = features,
                    backend = _uiState.value.preferredBackend,
                    inputShape = shapeArg,
                    inputDtype = cfg.inputDtype,
                    methodName = cfg.inputMethodName,
                    applySoftmax = cfg.applySoftmax
                )
                _uiState.update {
                    it.copy(
                        audioEnergyBands = bands,
                        inferenceOutput = out,
                        activeBackend = out.activeBackend,
                        pickedAudioSummary = "${sample.displayName} (${sample.className}) · ${String.format(Locale.US, "%.1fs", decoded.durationSec)}"
                    )
                }
            }
        }
    }

    fun feedSensorTensor(tensor: FloatArray) {
        if (tensor.isEmpty()) return
        val cfg = _uiState.value.activeConfig
        val meta = _uiState.value.inspectedBinaryMetadata
        val effShape = cfg.effectiveInputShape(meta)
        val targetDim = cfg.totalInputElements(meta).coerceIn(1, 262144)
        val shapeArg = effShape.map { it.toLong() }.toLongArray()
        val adapted = if (tensor.size == targetDim) {
            tensor
        } else {
            FloatArray(targetDim) { idx -> tensor[idx % tensor.size] }
        }
        viewModelScope.launch(Dispatchers.IO) {
            val output = ExecuTorchNativeEngine.executeInference(
                inputData = adapted,
                backend = _uiState.value.preferredBackend,
                inputShape = shapeArg,
                inputDtype = cfg.inputDtype,
                methodName = cfg.inputMethodName,
                applySoftmax = cfg.applySoftmax
            )
            _uiState.update {
                it.copy(
                    inferenceOutput = output,
                    activeBackend = output.activeBackend
                )
            }
        }
    }

    fun setAudioEnergyBands(bands: FloatArray) {
        _uiState.update { it.copy(audioEnergyBands = bands) }
        feedSensorTensor(bands)
    }

    // --- Project-Local AI Assistant & Custom Round-Robin Providers ---

    fun toggleAiOverlay() {
        _uiState.update { it.copy(isAiOverlayOpen = !it.isAiOverlayOpen) }
    }

    fun closeAiOverlay() {
        _uiState.update { it.copy(isAiOverlayOpen = false) }
    }

    fun createChatSession() {
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val nextNum = _uiState.value.chatSessions.size + 1
            val created = chatRepository.createSession("${project.name} Session $nextNum")
            val all = chatRepository.listSessions()
            _uiState.update {
                it.copy(
                    chatSessions = all,
                    activeChatSessionId = created.id,
                    chatMessages = emptyList(),
                    hasMoreChatMessages = false,
                    chatError = null
                )
            }
        }
    }

    fun selectChatSession(sessionId: String) {
        if (sessionId == _uiState.value.activeChatSessionId) return
        viewModelScope.launch(Dispatchers.IO) {
            val page = chatRepository.loadLatestPage(sessionId, ProjectChatRepository.PAGE_SIZE)
            _uiState.update {
                it.copy(
                    activeChatSessionId = sessionId,
                    chatMessages = page.messages,
                    hasMoreChatMessages = page.hasMoreOlder,
                    isLoadingOlderMessages = false,
                    chatError = null
                )
            }
        }
    }

    fun deleteChatSession(sessionId: String) {
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            chatRepository.deleteSession(sessionId)
            var remaining = chatRepository.listSessions()
            if (remaining.isEmpty()) {
                chatRepository.createSession("${project.name} Session 1")
                remaining = chatRepository.listSessions()
            }
            val nextId = if (_uiState.value.activeChatSessionId == sessionId) {
                remaining.firstOrNull()?.id
            } else {
                _uiState.value.activeChatSessionId
            }
            val page = nextId?.let { chatRepository.loadLatestPage(it, ProjectChatRepository.PAGE_SIZE) }
            _uiState.update {
                it.copy(
                    chatSessions = remaining,
                    activeChatSessionId = nextId,
                    chatMessages = page?.messages ?: emptyList(),
                    hasMoreChatMessages = page?.hasMoreOlder ?: false
                )
            }
        }
    }

    fun loadOlderChatMessages() {
        val state = _uiState.value
        val sessionId = state.activeChatSessionId ?: return
        val firstId = state.chatMessages.firstOrNull()?.id ?: return
        if (!state.hasMoreChatMessages || state.isLoadingOlderMessages) return

        _uiState.update { it.copy(isLoadingOlderMessages = true) }
        viewModelScope.launch(Dispatchers.IO) {
            val olderPage = chatRepository.loadOlderPage(
                sessionId = sessionId,
                beforeMessageId = firstId,
                limit = ProjectChatRepository.PAGE_SIZE
            )
            _uiState.update { cur ->
                if (cur.activeChatSessionId != sessionId) return@update cur
                val existingIds = cur.chatMessages.map { it.id }.toHashSet()
                val prepend = olderPage.messages.filter { it.id !in existingIds }
                cur.copy(
                    chatMessages = prepend + cur.chatMessages,
                    hasMoreChatMessages = olderPage.hasMoreOlder,
                    isLoadingOlderMessages = false
                )
            }
        }
    }

    fun sendAiPrompt(rawPrompt: String) {
        val prompt = rawPrompt.trim()
        if (prompt.isEmpty() || _uiState.value.isAgentRunning) return
        val project = _uiState.value.activeProject ?: return

        lastSubmittedPrompt = prompt
        val stateSnapshot = _uiState.value
        val selectedFileRel = stateSnapshot.selectedFile?.let { wf ->
            val rootPrefix = project.dir.canonicalPath.trimEnd('/') + "/"
            wf.file.canonicalPath.removePrefix(rootPrefix)
        }

        coordinator.startAgentRun(
            project = project,
            requestedSessionId = stateSnapshot.activeChatSessionId,
            isFirstMessage = stateSnapshot.chatMessages.isEmpty(),
            activeOpenRelativePath = selectedFileRel,
            historySnapshot = stateSnapshot.chatMessages,
            prompt = prompt,
            activeProviderId = stateSnapshot.activeProviderId,
            preferredBackend = stateSnapshot.preferredBackend,
            cachedModelsByProvider = stateSnapshot.fetchedModelsByProvider
        )
    }

    fun stopAgent() {
        coordinator.stopAgent()
        _uiState.update {
            it.copy(notificationMessage = "AI agent stopped")
        }
    }

    fun clearAgentTodos() {
        viewModelScope.launch(Dispatchers.IO) {
            chatRepository.clearTodos()
        }
    }

    fun clearExperimentLedger() {
        viewModelScope.launch(Dispatchers.IO) {
            chatRepository.clearLedger()
            _uiState.update { it.copy(notificationMessage = "Cleared experiment ledger") }
        }
    }

    fun retryLastAiPrompt() {
        val last = lastSubmittedPrompt ?: return
        coordinator.clearChatError()
        sendAiPrompt(last)
    }

    fun openFileFromAiChip(relativePath: String) {
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val cleaned = relativePath.trim().removePrefix("/proj/").trimStart('/')
            val target = File(project.dir, cleaned).canonicalFile
            val projRoot = project.dir.canonicalFile
            if (!target.path.startsWith(projRoot.path) || !target.exists() || !target.isFile) {
                _uiState.update { it.copy(notificationMessage = "File not found in ${project.name}: $cleaned") }
                return@launch
            }
            val resolved = workspaceManager.resolveFilePathToProject(target.absolutePath)
            if (resolved != null) {
                selectFileInActiveProject(resolved.file)
                _uiState.update {
                    it.copy(
                        isAiOverlayOpen = false,
                        currentTab = AppTab.WORKSPACE
                    )
                }
            }
        }
    }

    fun saveSnippetToProject(suggestedPath: String?, code: String) {
        val project = _uiState.value.activeProject ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val fileName = suggestedPath?.substringAfterLast('/')?.ifBlank { null }
                ?: "ai_snippet_${System.currentTimeMillis()}.py"
            val folder = suggestedPath?.let { path ->
                val dirSeg = path.substringBefore('/', "")
                WorkspaceFolder.values().find { it.dirName.equals(dirSeg, ignoreCase = true) }
            } ?: workspaceManager.inferFolderForFileName(fileName)

            val created = workspaceManager.createFile(project, folder, fileName, code)
            workspaceManager.writeFile(created, code)
            val updated = workspaceManager.listFiles(project, folder)
            refreshModelAndDatasetLists()
            refreshCrossProjectIndex()
            _uiState.update {
                it.copy(
                    isAiOverlayOpen = false,
                    currentTab = AppTab.WORKSPACE,
                    activeFolder = folder,
                    folderFiles = updated,
                    selectedFile = created,
                    inspectedBinaryMetadata = null,
                    editorText = code,
                    isDirty = false,
                    notificationMessage = "Saved snippet to ${project.name}/${folder.dirName}/${created.name}"
                )
            }
        }
    }

    fun selectAiProvider(providerId: String) {
        aiProviderStore.setActiveProviderId(providerId)
        _uiState.update {
            it.copy(
                activeProviderId = providerId,
                chatError = null,
                modelFetchError = null
            )
        }
    }

    fun saveBuiltInGeminiApiKeys(keys: List<String>, preferredModel: String? = null) {
        val savedKeys = aiProviderStore.setGeminiApiKeys(keys)
        aiProviderStore.setActiveProviderId(AiProviderStore.FIREBASE_GEMINI_ID)
        val currentModel = _uiState.value.activeGeminiModel
        val targetModel = when {
            !preferredModel.isNullOrBlank() -> preferredModel.trim()
            savedKeys.isNotEmpty() && currentModel in AiProviderStore.FIREBASE_PREVIEW_GEMINI_MODELS ->
                AiProviderStore.DEFAULT_GEMINI_API_KEY_MODEL
            savedKeys.isEmpty() && currentModel !in AiProviderStore.FIREBASE_PREVIEW_GEMINI_MODELS ->
                AiProviderStore.DEFAULT_GEMINI_MODEL
            else -> currentModel
        }
        aiProviderStore.setActiveGeminiModel(targetModel)
        _uiState.update { state ->
            val updatedCatalog = state.fetchedModelsByProvider + (
                AiProviderStore.FIREBASE_GEMINI_ID to sortProviderModelsFreeFirst(
                    AiProviderStore.supportedGeminiModels(hasApiKeys = savedKeys.isNotEmpty())
                )
            )
            state.copy(
                builtInGeminiApiKeys = savedKeys,
                activeProviderId = AiProviderStore.FIREBASE_GEMINI_ID,
                activeGeminiModel = targetModel,
                fetchedModelsByProvider = updatedCatalog,
                chatError = null,
                modelFetchError = null,
                notificationMessage = if (savedKeys.isNotEmpty()) {
                    "Activated Gemini API with ${savedKeys.size} round-robin key(s) • model=$targetModel"
                } else {
                    "Cleared Gemini API keys • using Firebase AI Logic ($targetModel)"
                }
            )
        }
    }

    fun saveCustomAiProvider(config: CustomAiProviderConfig) {
        val updated = aiProviderStore.saveProvider(config)
        aiProviderStore.setActiveProviderId(config.id)
        _uiState.update {
            it.copy(
                customProviders = updated,
                activeProviderId = config.id,
                chatError = null,
                modelFetchError = null,
                notificationMessage = "Activated ${config.name} (${config.apiKeys.size} RR keys)"
            )
        }
    }

    fun deleteCustomAiProvider(providerId: String) {
        val wasBuiltIn = _uiState.value.customProviders.any { it.id == providerId && it.isBuiltIn }
        val updated = aiProviderStore.deleteProvider(providerId)
        val nextActive = aiProviderStore.getActiveProviderId()
        _uiState.update {
            it.copy(
                customProviders = updated,
                activeProviderId = nextActive,
                modelFetchError = null,
                notificationMessage = if (wasBuiltIn) "Reset built-in provider to defaults" else "Removed custom provider"
            )
        }
    }

    fun fetchModelsForActiveProvider() {
        val providerId = _uiState.value.activeProviderId
        if (_uiState.value.isFetchingModels) return
        viewModelScope.launch(Dispatchers.IO) {
            _uiState.update {
                it.copy(
                    isFetchingModels = true,
                    modelFetchError = null
                )
            }
            try {
                val models = aiAgent.fetchAvailableModels(providerId)
                val freeCount = models.count { it.isFree }
                _uiState.update { state ->
                    state.copy(
                        isFetchingModels = false,
                        modelFetchError = null,
                        fetchedModelsByProvider = state.fetchedModelsByProvider + (providerId to models),
                        notificationMessage = if (freeCount > 0) {
                            "Fetched ${models.size} models ($freeCount free listed first)"
                        } else {
                            "Fetched ${models.size} models"
                        }
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isFetchingModels = false,
                        modelFetchError = e.localizedMessage ?: "Failed to fetch models"
                    )
                }
            }
        }
    }

    fun selectModelForActiveProvider(modelId: String) {
        val cleaned = modelId.trim()
        if (cleaned.isEmpty()) return
        val activeId = _uiState.value.activeProviderId
        if (activeId == AiProviderStore.FIREBASE_GEMINI_ID) {
            aiProviderStore.setActiveGeminiModel(cleaned)
            _uiState.update {
                it.copy(
                    activeGeminiModel = cleaned,
                    chatError = null,
                    notificationMessage = "Selected model $cleaned"
                )
            }
        } else {
            val target = _uiState.value.customProviders.find { it.id == activeId } ?: return
            val updatedList = aiProviderStore.saveProvider(target.copy(modelName = cleaned))
            _uiState.update {
                it.copy(
                    customProviders = updatedList,
                    chatError = null,
                    notificationMessage = "Selected ${target.name} model: $cleaned"
                )
            }
        }
    }

    fun updateChatDisplaySettings(
        fontSizeSp: Float,
        bubblePaddingDp: Float,
        bubbleMarginDp: Float
    ) {
        val safeFont = fontSizeSp.coerceIn(10f, 20f)
        val safePad = bubblePaddingDp.coerceIn(4f, 22f)
        val safeMargin = bubbleMarginDp.coerceIn(0f, 24f)
        prefs.edit()
            .putFloat("chat_font_size_sp", safeFont)
            .putFloat("chat_bubble_padding_dp", safePad)
            .putFloat("chat_bubble_margin_dp", safeMargin)
            .apply()
        _uiState.update {
            it.copy(
                chatFontSizeSp = safeFont,
                chatBubblePaddingDp = safePad,
                chatBubbleMarginDp = safeMargin
            )
        }
    }

    fun exportTelemetryPng() {
        val snapshot = _uiState.value
        val project = snapshot.activeProject ?: run {
            _uiState.update { it.copy(notificationMessage = "No active project selected") }
            return
        }
        val metrics = snapshot.epochMetrics
        if (metrics.isEmpty()) {
            _uiState.update { it.copy(notificationMessage = "Run training first to export telemetry PNG") }
            return
        }

        val totalEpochs = maxOf(snapshot.epochs, metrics.size)
        val modelName = snapshot.selectedTrainingModel?.name ?: "model"

        viewModelScope.launch(Dispatchers.IO) {
            var bitmap: Bitmap? = null
            try {
                if (!project.dir.exists()) project.dir.mkdirs()

                val width = 1200
                val height = 720
                bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(bitmap)

                // Background & Card Frame (Obsidian palette)
                canvas.drawColor(Color.parseColor("#080B10"))
                val cardRect = RectF(28f, 28f, width - 28f, height - 28f)
                val cardFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.parseColor("#11161F")
                    style = Paint.Style.FILL
                }
                val cardStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.parseColor("#243042")
                    style = Paint.Style.STROKE
                    strokeWidth = 2.5f
                }
                canvas.drawRoundRect(cardRect, 24f, 24f, cardFill)
                canvas.drawRoundRect(cardRect, 24f, 24f, cardStroke)

                // Header Texts
                val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.parseColor("#00E5FF")
                    textSize = 26f
                    typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                }
                val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.parseColor("#8B9BB4")
                    textSize = 21f
                    typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
                }
                canvas.drawText("EXECULAB • LIVE SGD TELEMETRY", 64f, 82f, titlePaint)
                canvas.drawText("${project.name} / $modelName", 64f, 114f, subPaint)

                val latest = metrics.last()
                val amberColor = Color.parseColor("#FFB020")
                val emeraldColor = Color.parseColor("#10B981")
                val cyanColor = Color.parseColor("#00E5FF")

                val legendLossPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = amberColor
                    textSize = 22f
                    typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                }
                val legendAccPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = emeraldColor
                    textSize = 22f
                    typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                }
                val lossStr = String.format(Locale.US, "Loss: %.3f", latest.loss)
                val accStr = String.format(Locale.US, "Acc: %.1f%%", latest.accuracy * 100f)
                val accWidth = legendAccPaint.measureText(accStr)
                val lossWidth = legendLossPaint.measureText(lossStr)
                val accX = width - 64f - accWidth
                val lossX = accX - 48f - lossWidth
                canvas.drawCircle(lossX - 16f, 82f, 7f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = amberColor })
                canvas.drawText(lossStr, lossX, 90f, legendLossPaint)
                canvas.drawCircle(accX - 16f, 82f, 7f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = emeraldColor })
                canvas.drawText(accStr, accX, 90f, legendAccPaint)

                // Plot Area
                val plotLeft = 104f
                val plotTop = 144f
                val plotRight = width - 64f
                val plotBottom = height - 102f
                val plotRect = RectF(plotLeft, plotTop, plotRight, plotBottom)
                canvas.drawRoundRect(
                    plotRect,
                    16f,
                    16f,
                    Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#0A0E14") }
                )
                canvas.drawRoundRect(
                    plotRect,
                    16f,
                    16f,
                    Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        color = Color.parseColor("#1D2636")
                        style = Paint.Style.STROKE
                        strokeWidth = 2f
                    }
                )

                val plotPadX = 24f
                val plotPadY = 22f
                val innerLeft = plotLeft + plotPadX
                val innerTop = plotTop + plotPadY
                val innerW = (plotRight - plotLeft) - (plotPadX * 2f)
                val innerH = (plotBottom - plotTop) - (plotPadY * 2f)

                val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.parseColor("#1E2633")
                    strokeWidth = 1.5f
                }
                val axisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.parseColor("#64748B")
                    textSize = 16f
                    textAlign = Paint.Align.RIGHT
                    typeface = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL)
                }

                val maxLoss = maxOf(1.5f, metrics.maxOfOrNull { it.loss } ?: 1.5f)
                val gridLines = 4
                for (i in 0..gridLines) {
                    val y = innerTop + (innerH / gridLines) * i
                    canvas.drawLine(plotLeft + 8f, y, plotRight - 8f, y, gridPaint)
                    val pctLabel = "${100 - (i * 25)}%"
                    canvas.drawText(pctLabel, plotLeft - 12f, y + 6f, axisPaint)
                }

                val n = maxOf(totalEpochs, metrics.size)
                val xStep = innerW / maxOf(1, n - 1)
                val lossPath = Path()
                val accPath = Path()

                val lossStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = amberColor
                    style = Paint.Style.STROKE
                    strokeWidth = 5f
                    strokeCap = Paint.Cap.ROUND
                    strokeJoin = Paint.Join.ROUND
                }
                val accStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = emeraldColor
                    style = Paint.Style.STROKE
                    strokeWidth = 5f
                    strokeCap = Paint.Cap.ROUND
                    strokeJoin = Paint.Join.ROUND
                }
                val lossDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = amberColor
                    style = Paint.Style.FILL
                }
                val accDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = emeraldColor
                    style = Paint.Style.FILL
                }

                metrics.forEachIndexed { idx, m ->
                    val x = if (metrics.size == 1 && n == 1) innerLeft + innerW / 2f else innerLeft + idx * xStep
                    val normLoss = (m.loss / maxLoss).coerceIn(0f, 1f)
                    val yLoss = (innerTop + innerH) - (normLoss * innerH)
                    val yAcc = (innerTop + innerH) - (m.accuracy.coerceIn(0f, 1f) * innerH)

                    if (idx == 0) {
                        lossPath.moveTo(x, yLoss)
                        accPath.moveTo(x, yAcc)
                    } else {
                        lossPath.lineTo(x, yLoss)
                        accPath.lineTo(x, yAcc)
                    }

                    canvas.drawCircle(x, yLoss, 6f, lossDotPaint)
                    canvas.drawCircle(x, yAcc, 6f, accDotPaint)
                }

                if (metrics.size > 1) {
                    canvas.drawPath(lossPath, lossStrokePaint)
                    canvas.drawPath(accPath, accStrokePaint)
                }

                // Footer Metadata
                val footerLeftPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.parseColor("#CBD5E1")
                    textSize = 20f
                    typeface = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL)
                }
                val footerBackendPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = cyanColor
                    textSize = 20f
                    textAlign = Paint.Align.RIGHT
                    typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                }
                val footerText = "Epoch ${latest.epoch}/$totalEpochs  •  ${latest.samplesPerSec.toInt()} samples/s  •  MaxLoss ${String.format(Locale.US, "%.2f", maxLoss)}"
                canvas.drawText(footerText, 64f, height - 56f, footerLeftPaint)
                canvas.drawText(latest.backend, width - 64f, height - 56f, footerBackendPaint)

                val safeModel = modelName
                    .replace(Regex("[^a-zA-Z0-9_.-]"), "_")
                    .removeSuffix(".pte")
                    .ifBlank { "model" }
                val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                val outFile = File(project.dir, "telemetry_${safeModel}_$ts.png")
                FileOutputStream(outFile).use { fos ->
                    bitmap.compress(Bitmap.CompressFormat.PNG, 100, fos)
                }
                refreshCrossProjectIndex()
                _uiState.update {
                    it.copy(notificationMessage = "Exported PNG to ${project.name}/${outFile.name}")
                }
            } catch (e: Exception) {
                Log.e("ExecuLabViewModel", "Telemetry PNG export failed: ${e.message}", e)
                _uiState.update {
                    it.copy(notificationMessage = "PNG export failed: ${e.localizedMessage ?: "I/O error"}")
                }
            } finally {
                bitmap?.recycle()
            }
        }
    }

    fun showNotification(message: String) {
        _uiState.update { it.copy(notificationMessage = message) }
    }

    fun clearNotification() {
        _uiState.update { it.copy(notificationMessage = null) }
    }

    override fun onCleared() {
        super.onCleared()
        generationJob?.cancel()
    }
}
