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
import com.example.engine.ModelMetadata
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
import com.example.ai.db.ChatMessageEntity
import com.example.ai.db.ChatSessionEntity
import com.example.ai.db.ProjectChatRepository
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
import org.json.JSONObject
import java.io.File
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
    TEXT_GENERATE("Text Gen"),
    MANUAL("Manual Tensor"),
    CSV_BATCH("CSV Batch"),
    CAMERA("Live Camera"),
    AUDIO("Audio Spectrum")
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
    val latencyMs: Float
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
    val selectedTrainingModel: WorkspaceFile? = null,
    val selectedDataset: WorkspaceFile? = null,
    val selectedValDataset: WorkspaceFile? = null,
    val epochs: Int = 35,
    val learningRate: Float = 0.08f,
    val batchSize: Int = 16,
    val isTraining: Boolean = false,
    val epochMetrics: List<EpochMetric> = emptyList(),
    val validationSummary: ValidationSummary? = null,
    val selectedInferenceModel: WorkspaceFile? = null,
    val inputMode: InferenceInputMode = InferenceInputMode.TEXT_GENERATE,
    val manualInputs: List<Float> = List(120) { 0.0f },
    val textPromptSeed: String = "tiny neural ",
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
    val isAiOverlayOpen: Boolean = false,
    val chatSessions: List<ChatSessionEntity> = emptyList(),
    val activeChatSessionId: String? = null,
    val chatMessages: List<ChatMessageEntity> = emptyList(),
    val hasMoreChatMessages: Boolean = false,
    val isLoadingOlderMessages: Boolean = false,
    val isAgentRunning: Boolean = false,
    val agentStatusText: String? = null,
    val chatError: String? = null,
    val activeProviderId: String = AiProviderStore.FIREBASE_GEMINI_ID,
    val customProviders: List<CustomAiProviderConfig> = emptyList(),
    val notificationMessage: String? = null
)

class ExecuLabViewModel(application: Application) : AndroidViewModel(application) {
    private val workspaceManager = WorkspaceManager(application)
    private val exportBridge = PythonExportBridge(application, workspaceManager)
    private val prefs = application.getSharedPreferences("execulab_prefs", Context.MODE_PRIVATE)
    private val aiProviderStore = AiProviderStore(application)
    private val chatRepository = ProjectChatRepository(application)
    private val aiAgent = ExecuLabAiAgent(workspaceManager, aiProviderStore)
    private var agentJob: Job? = null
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
        viewModelScope.launch(Dispatchers.IO) {
            val projects = workspaceManager.initializeWorkspace()
            val hw = ExecuTorchNativeEngine.probeHardware()
            val savedProjectName = prefs.getString("last_active_project", null)
            val initialProject = projects.find { it.name == savedProjectName } ?: projects.firstOrNull()
            val providers = aiProviderStore.listProviders()
            val activeProv = aiProviderStore.getActiveProviderId()

            _uiState.update {
                it.copy(
                    hardwareTelemetry = hw,
                    activeBackend = if (hw.vulkanSupported) "Vulkan GPU" else "XNNPACK CPU",
                    hasPublicStorageAccess = workspaceManager.hasPublicStoragePermission(),
                    workspaceRootPath = workspaceManager.getWorkspaceRoot().absolutePath,
                    projectsList = projects,
                    customProviders = providers,
                    activeProviderId = activeProv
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

        // Completely reset native runtime state & cancel any previous project AI/generation tasks
        agentJob?.cancel()
        agentJob = null
        generationJob?.cancel()
        generationJob = null
        loadedNativeModelPath = null
        ExecuTorchNativeEngine.reset()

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

        val trainDataset = if (chosenFile != null && chosenFile.folder == WorkspaceFolder.DATASETS) {
            chosenFile
        } else {
            datasets.firstOrNull { it.name.contains("train", ignoreCase = true) } ?: datasets.firstOrNull()
        }
        val valDataset = datasets.firstOrNull { it.name.contains("val", ignoreCase = true) } ?: datasets.lastOrNull()

        val defaultInputDim = defaultMeta?.inputDim ?: 120
        val defaultInputMode = if (CharSequenceCodec.isGenerativeCharModel(defaultMeta)) {
            InferenceInputMode.TEXT_GENERATE
        } else {
            InferenceInputMode.MANUAL
        }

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
                selectedTrainingModel = defaultModel,
                selectedInferenceModel = defaultModel,
                selectedDataset = trainDataset,
                selectedValDataset = valDataset,
                inputMode = defaultInputMode,
                manualInputs = resizedManualInputs(emptyList(), defaultInputDim),
                generatedTextOutput = "",
                isGeneratingText = false,
                generatedCharsCount = 0,
                isTraining = false,
                epochMetrics = emptyList(),
                validationSummary = null,
                inferenceOutput = null,
                batchResults = emptyList(),
                chatSessions = sessions,
                activeChatSessionId = firstSessionId,
                chatMessages = initialMessagesPage?.messages ?: emptyList(),
                hasMoreChatMessages = initialMessagesPage?.hasMoreOlder ?: false,
                isLoadingOlderMessages = false,
                isAgentRunning = false,
                agentStatusText = null,
                chatError = null,
                currentTab = if (targetFile != null) AppTab.WORKSPACE else state.currentTab,
                inspectorSheet = InspectorSheetType.NONE,
                isFileSliderOpen = if (targetFile != null) false else state.isFileSliderOpen,
                notificationMessage = "Active project: ${project.name}"
            )
        }

        if (defaultModel != null) {
            if (CharSequenceCodec.isGenerativeCharModel(defaultMeta)) {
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
            val success = workspaceManager.writeFile(file, _uiState.value.editorText)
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
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
            }
        }
    }

    private fun resizedManualInputs(existing: List<Float>, targetDim: Int): List<Float> {
        val safeDim = targetDim.coerceIn(1, 512)
        if (existing.size == safeDim) return existing
        if (safeDim >= CharSequenceCodec.VOCAB_SIZE && safeDim % CharSequenceCodec.VOCAB_SIZE == 0) {
            val seed = _uiState.value.textPromptSeed.ifEmpty { "tiny" }
            val encoded = CharSequenceCodec.encodeContextWindow(seed, safeDim / CharSequenceCodec.VOCAB_SIZE)
            return encoded.toList()
        }
        return List(safeDim) { idx -> existing.getOrElse(idx) { 0.25f } }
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
        val text = workspaceManager.expandPathConstantsInText(_uiState.value.editorText, project)
        if (!file.name.endsWith(".json", ignoreCase = true)) return

        try {
            val obj = JSONObject(text)
            val modelObj = obj.optJSONObject("model")
            val trainObj = obj.optJSONObject("training")
            val exportObj = obj.optJSONObject("remote_export")

            val newEpochs = trainObj?.optInt("epochs", _uiState.value.epochs) ?: _uiState.value.epochs
            val newLr = trainObj?.optDouble("learning_rate", _uiState.value.learningRate.toDouble())?.toFloat()
                ?: _uiState.value.learningRate
            val newBatch = trainObj?.optInt("batch_size", _uiState.value.batchSize) ?: _uiState.value.batchSize
            val newBackend = modelObj?.optString("target_backend", _uiState.value.preferredBackend)
                ?: _uiState.value.preferredBackend
            val newHost = exportObj?.optString("host", _uiState.value.remoteHost) ?: _uiState.value.remoteHost

            val hasArchDims = modelObj != null &&
                (modelObj.has("input_dim") || modelObj.has("hidden_dim") || modelObj.has("output_dim"))
            val cfgInDim = modelObj?.optInt("input_dim", 120)?.coerceIn(1, 512) ?: 120
            val cfgHidDim = modelObj?.optInt("hidden_dim", 64)?.coerceIn(2, 512) ?: 64
            val cfgOutDim = modelObj?.optInt("output_dim", 30)?.coerceIn(2, 256) ?: 30
            val baseModelName = obj.optString("project_name", "configured")
                .trim()
                .replace(Regex("[^a-zA-Z0-9._-]"), "_")
                .ifEmpty { "configured" } + "_model.pte"

            viewModelScope.launch(Dispatchers.IO) {
                var builtModel: WorkspaceFile? = null
                var builtMeta = _uiState.value.inspectedBinaryMetadata
                if (hasArchDims) {
                    val curTrainMeta = _uiState.value.selectedTrainingModel?.let {
                        ExecuTorchNativeEngine.loadModelFile(it.file.absolutePath)
                    }
                    val dimsDiffer = curTrainMeta == null ||
                        !curTrainMeta.isTrainable ||
                        curTrainMeta.inputDim != cfgInDim ||
                        curTrainMeta.hiddenDim != cfgHidDim ||
                        curTrainMeta.outputDim != cfgOutDim
                    if (dimsDiffer) {
                        builtModel = exportBridge.buildTrainableEt12Model(
                            project = project,
                            modelName = baseModelName,
                            inputDim = cfgInDim,
                            hiddenDim = cfgHidDim,
                            outputDim = cfgOutDim
                        )
                        if (builtModel != null) {
                            builtMeta = ExecuTorchNativeEngine.loadModelFile(builtModel.file.absolutePath)
                        }
                    }
                }

                _uiState.update { state ->
                    val resolvedModel = builtModel ?: state.selectedTrainingModel
                    val effectiveInDim = builtMeta?.inputDim ?: cfgInDim
                    state.copy(
                        epochs = newEpochs.coerceIn(1, 500),
                        learningRate = newLr.coerceIn(0.0001f, 1.0f),
                        batchSize = newBatch.coerceIn(1, 256),
                        preferredBackend = newBackend.lowercase(),
                        remoteHost = newHost,
                        selectedTrainingModel = resolvedModel,
                        selectedInferenceModel = builtModel ?: state.selectedInferenceModel,
                        inspectedBinaryMetadata = builtMeta ?: state.inspectedBinaryMetadata,
                        manualInputs = if (hasArchDims) resizedManualInputs(state.manualInputs, effectiveInDim) else state.manualInputs,
                        validationResult = ValidationResult(
                            true,
                            -1,
                            if (builtModel != null) {
                                "Config synced & built trainable ${builtModel.name} [$cfgInDim -> $cfgHidDim -> $cfgOutDim]"
                            } else {
                                "Config synced to Trainer & Export Bridge"
                            }
                        ),
                        notificationMessage = if (builtModel != null) {
                            "Applied ${file.name} & built ${builtModel.name} [$cfgInDim->$cfgHidDim->$cfgOutDim]"
                        } else {
                            "Applied ${file.name} (${newEpochs}ep, lr=$newLr)"
                        }
                    )
                }
                refreshModelAndDatasetLists()
                refreshCrossProjectIndex()
            }
        } catch (e: Exception) {
            _uiState.update {
                it.copy(
                    validationResult = ValidationResult(false, 1, "Config Parse Error: ${e.localizedMessage}")
                )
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

            state.copy(
                modelsList = allModels,
                datasetsList = datasets,
                selectedTrainingModel = validTrainModel,
                selectedInferenceModel = validInfModel,
                selectedDataset = validTrainDs,
                selectedValDataset = validValDs
            )
        }
    }

    // Training Controls (Strictly scoped to activeProject)
    fun setTrainingHyperparams(epochs: Int? = null, lr: Float? = null, batchSize: Int? = null) {
        _uiState.update { state ->
            state.copy(
                epochs = epochs ?: state.epochs,
                learningRate = lr ?: state.learningRate,
                batchSize = batchSize ?: state.batchSize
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
                    manualInputs = resizedManualInputs(state.manualInputs, meta.inputDim)
                )
            }
        }
    }

    fun selectTrainingDataset(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        _uiState.update { it.copy(selectedDataset = file) }
    }

    fun selectValDataset(file: WorkspaceFile) {
        if (file.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(file)
            return
        }
        _uiState.update { it.copy(selectedValDataset = file) }
    }

    private fun resolveDatasetFileForEngine(
        project: WorkspaceProject,
        sourceDataset: WorkspaceFile,
        meta: ModelMetadata?
    ): File? {
        val expectedInDim = (meta?.inputDim ?: 120).coerceIn(1, 512)
        if (CharSequenceCodec.isGenerativeCharModel(meta) &&
            CharSequenceCodec.isSentenceTextFile(sourceDataset.file, expectedInDim)
        ) {
            val ctxLen = CharSequenceCodec.contextLengthFor(meta)
            val cacheDir = File(project.dir, ".execulab").apply { if (!exists()) mkdirs() }
            val encodedFile = File(cacheDir, "encoded_${sourceDataset.file.nameWithoutExtension}_ctx$ctxLen.csv")
            val count = CharSequenceCodec.encodeSentenceDatasetToCsv(
                sourceFile = sourceDataset.file,
                destNumericCsv = encodedFile,
                contextLen = ctxLen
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
        val dataset = _uiState.value.selectedDataset ?: run {
            _uiState.update { it.copy(notificationMessage = "No training CSV dataset in ${project.name}") }
            return
        }
        if (model.projectName != project.name || dataset.projectName != project.name) return

        generationJob?.cancel()
        generationJob = null
        _uiState.update {
            it.copy(
                isGeneratingText = false,
                isTraining = true,
                epochMetrics = emptyList(),
                validationSummary = null,
                notificationMessage = "Training started in ${project.name}: ${model.name}"
            )
        }

        viewModelScope.launch(Dispatchers.IO) {
            val meta = loadNativeModelTracked(model)
            if (!meta.isTrainable) {
                _uiState.update {
                    it.copy(
                        isTraining = false,
                        inspectedBinaryMetadata = meta,
                        notificationMessage = "'${model.name}' is an inference-only FlatBuffer .pte. Select or export an ET12 trainable model."
                    )
                }
                return@launch
            }

            val resolvedDatasetFile = resolveDatasetFileForEngine(project, dataset, meta)
            if (resolvedDatasetFile == null) {
                _uiState.update {
                    it.copy(
                        isTraining = false,
                        inspectedBinaryMetadata = meta,
                        notificationMessage = "No valid sentences found in ${dataset.name}"
                    )
                }
                return@launch
            }

            val metricsList = mutableListOf<EpochMetric>()
            val callback = EpochProgressCallback { epoch, loss, accuracy, samplesPerSec, backend ->
                val metric = EpochMetric(epoch, loss, accuracy, samplesPerSec, backend)
                metricsList.add(metric)
                _uiState.update { state ->
                    state.copy(
                        epochMetrics = metricsList.toList(),
                        activeBackend = backend
                    )
                }
            }

            val ok = ExecuTorchNativeEngine.train(
                datasetPath = resolvedDatasetFile.absolutePath,
                epochs = _uiState.value.epochs,
                learningRate = _uiState.value.learningRate,
                batchSize = _uiState.value.batchSize,
                backend = _uiState.value.preferredBackend,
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

            val refreshedMeta = loadNativeModelTracked(model)
            refreshModelAndDatasetLists()
            refreshCrossProjectIndex()

            _uiState.update { state ->
                state.copy(
                    isTraining = false,
                    selectedTrainingModel = updatedModel,
                    selectedInferenceModel = if (state.selectedInferenceModel?.file?.absolutePath == model.file.absolutePath) {
                        updatedModel
                    } else {
                        state.selectedInferenceModel
                    },
                    inspectedBinaryMetadata = refreshedMeta,
                    manualInputs = resizedManualInputs(state.manualInputs, refreshedMeta.inputDim),
                    notificationMessage = when {
                        ok && persisted -> "Trained & saved weights to ${model.name}!"
                        ok -> "Training completed in ${project.name}!"
                        else -> "Training failed: dataset incompatible with ${meta.inputDim}+1 tensor shape"
                    }
                )
            }

            if (ok && CharSequenceCodec.isGenerativeCharModel(refreshedMeta)) {
                previewNextCharForSeed()
            }
        }
    }

    fun stopTraining() {
        ExecuTorchNativeEngine.cancelTraining()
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
        val valDataset = _uiState.value.selectedValDataset ?: _uiState.value.selectedDataset ?: return
        val model = _uiState.value.selectedTrainingModel
        if (valDataset.projectName != project.name) return

        viewModelScope.launch(Dispatchers.IO) {
            val loadedMeta = if (model != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(model)
            } else {
                _uiState.value.inspectedBinaryMetadata
            }

            val expectedInDim = (loadedMeta?.inputDim ?: 120).coerceIn(1, 512)
            val resolvedFile = resolveDatasetFileForEngine(project, valDataset, loadedMeta)
            val lines = resolvedFile?.readLines()?.filter { it.isNotBlank() }.orEmpty()
            if (lines.isEmpty()) {
                _uiState.update { it.copy(notificationMessage = "No valid rows found in ${valDataset.name}") }
                return@launch
            }

            val firstTokens = lines[0].split(",")
            val hasHeader = firstTokens.firstOrNull()?.trim()?.toFloatOrNull() == null
            val dataRows = if (hasHeader) lines.drop(1) else lines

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
                        val output = ExecuTorchNativeEngine.executeInference(features, _uiState.value.preferredBackend)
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
                    it.copy(notificationMessage = "No valid rows (${expectedInDim}+1 cols) in ${valDataset.name}")
                }
                return@launch
            }

            val summary = ValidationSummary(
                accuracy = correct.toFloat() / evaluatedCount,
                averageLoss = totalLoss / evaluatedCount,
                evaluatedSamples = evaluatedCount,
                avgLatencyMs = totalLatency / evaluatedCount
            )
            _uiState.update {
                it.copy(
                    validationSummary = summary,
                    notificationMessage = "Validation: ${(summary.accuracy * 100).toInt()}% accuracy on $evaluatedCount samples"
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
                generatedCharsCount = 0
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
            val meta = loadNativeModelTracked(file)
            val isGen = CharSequenceCodec.isGenerativeCharModel(meta)
            _uiState.update { state ->
                state.copy(
                    inspectedBinaryMetadata = meta,
                    inputMode = if (isGen) InferenceInputMode.TEXT_GENERATE else {
                        if (state.inputMode == InferenceInputMode.TEXT_GENERATE) InferenceInputMode.MANUAL else state.inputMode
                    },
                    manualInputs = resizedManualInputs(state.manualInputs, meta.inputDim)
                )
            }
            if (isGen) {
                previewNextCharForSeed()
            } else {
                runManualInference()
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
                isGeneratingText = false
            )
        }
        if (!_uiState.value.isTraining) {
            viewModelScope.launch(Dispatchers.IO) {
                previewNextCharForSeed()
            }
        }
    }

    fun setGenerationTemperature(temp: Float) {
        _uiState.update { it.copy(generationTemperature = temp.coerceIn(0.0f, 1.5f)) }
    }

    fun setGenerationMaxChars(maxChars: Int) {
        _uiState.update { it.copy(generationMaxChars = maxChars.coerceIn(1, 240)) }
    }

    private suspend fun previewNextCharForSeed() {
        val state = _uiState.value
        val model = state.selectedInferenceModel ?: return
        val meta = ensureNativeModelLoaded(model)
        if (!CharSequenceCodec.isGenerativeCharModel(meta)) return
        val ctxLen = CharSequenceCodec.contextLengthFor(meta)
        val windowVec = CharSequenceCodec.encodeContextWindow(state.textPromptSeed, ctxLen)
        val output = ExecuTorchNativeEngine.executeInference(windowVec, state.preferredBackend)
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
            _uiState.update { it.copy(notificationMessage = "Select a CharLM .pte model first") }
            return
        }

        generationJob?.cancel()
        generationJob = viewModelScope.launch(Dispatchers.IO) {
            val meta = ensureNativeModelLoaded(model)
            if (!CharSequenceCodec.isGenerativeCharModel(meta)) {
                _uiState.update {
                    it.copy(
                        isGeneratingText = false,
                        notificationMessage = "Selected model outputDim=${meta.outputDim} does not match 30-token CharLM vocab"
                    )
                }
                return@launch
            }

            val ctxLen = CharSequenceCodec.contextLengthFor(meta)
            val seed = _uiState.value.textPromptSeed
            val existingGenerated = if (singleStepOnly) _uiState.value.generatedTextOutput else ""
            val temperature = _uiState.value.generationTemperature
            val steps = if (singleStepOnly) 1 else _uiState.value.generationMaxChars.coerceIn(1, 240)

            _uiState.update {
                it.copy(
                    isGeneratingText = !singleStepOnly,
                    generatedTextOutput = existingGenerated,
                    generatedCharsCount = existingGenerated.length
                )
            }

            val buffer = StringBuilder(seed).append(existingGenerated)
            val generatedOnly = StringBuilder(existingGenerated)

            for (step in 1..steps) {
                if (!isActive) break
                val windowVec = CharSequenceCodec.encodeContextWindow(buffer.toString(), ctxLen)
                val output = ExecuTorchNativeEngine.executeInference(windowVec, _uiState.value.preferredBackend)
                val nextId = CharSequenceCodec.sampleNextToken(output.probabilities, temperature)
                val nextChar = CharSequenceCodec.charForId(nextId)

                if (!singleStepOnly && nextChar == '\n' && generatedOnly.isNotEmpty()) {
                    _uiState.update {
                        it.copy(
                            inferenceOutput = output,
                            activeBackend = output.activeBackend
                        )
                    }
                    break
                }

                buffer.append(nextChar)
                generatedOnly.append(nextChar)

                _uiState.update {
                    it.copy(
                        generatedTextOutput = generatedOnly.toString(),
                        generatedCharsCount = generatedOnly.length,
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

    fun runManualInference() {
        val input = _uiState.value.manualInputs.toFloatArray()
        val infModel = _uiState.value.selectedInferenceModel
        viewModelScope.launch(Dispatchers.IO) {
            if (infModel != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(infModel)
            }
            val output = ExecuTorchNativeEngine.executeInference(input, _uiState.value.preferredBackend)
            _uiState.update {
                it.copy(
                    inferenceOutput = output,
                    activeBackend = output.activeBackend
                )
            }
        }
    }

    fun runCsvBatchInference(dataset: WorkspaceFile) {
        if (dataset.projectName != _uiState.value.activeProject?.name) {
            requestOpenFileAcrossProjects(dataset)
            return
        }
        val project = _uiState.value.activeProject ?: return
        val infModel = _uiState.value.selectedInferenceModel
        viewModelScope.launch(Dispatchers.IO) {
            _uiState.update { it.copy(isBatchEvaluating = true) }
            val meta = if (infModel != null && !_uiState.value.isTraining) {
                ensureNativeModelLoaded(infModel)
            } else {
                _uiState.value.inspectedBinaryMetadata
            }
            val expectedInDim = (meta?.inputDim ?: 120).coerceIn(1, 512)
            val resolvedFile = resolveDatasetFileForEngine(project, dataset, meta)
            val lines = resolvedFile?.readLines()?.filter { it.isNotBlank() }.orEmpty()
            val hasHeader = lines.firstOrNull()?.split(",")?.firstOrNull()?.trim()?.toFloatOrNull() == null
            val dataRows = if (hasHeader) lines.drop(1) else lines
            val results = mutableListOf<BatchResultRow>()

            dataRows.take(50).forEachIndexed { index, line ->
                val tokens = line.split(",")
                if (tokens.size >= expectedInDim) {
                    val floats = tokens.take(expectedInDim).mapNotNull { it.trim().toFloatOrNull() }
                    if (floats.size == expectedInDim) {
                        val out = ExecuTorchNativeEngine.executeInference(floats.toFloatArray(), _uiState.value.preferredBackend)
                        val pred = out.probabilities.indices.maxByOrNull { out.probabilities[it] } ?: 0
                        val conf = out.probabilities.getOrNull(pred) ?: 0.0f
                        results.add(BatchResultRow(index + 1, floats, pred, conf, out.latencyMs))
                    }
                }
            }

            _uiState.update {
                it.copy(
                    batchResults = results,
                    isBatchEvaluating = false,
                    notificationMessage = "Evaluated ${results.size} batch rows"
                )
            }
        }
    }

    fun feedSensorTensor(tensor: FloatArray) {
        if (tensor.isEmpty()) return
        val targetDim = (_uiState.value.inspectedBinaryMetadata?.inputDim ?: _uiState.value.manualInputs.size).coerceIn(1, 512)
        val adapted = FloatArray(targetDim) { idx -> tensor[idx % tensor.size] }
        viewModelScope.launch(Dispatchers.IO) {
            val output = ExecuTorchNativeEngine.executeInference(adapted, _uiState.value.preferredBackend)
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
        agentJob?.cancel()
        agentJob = viewModelScope.launch(Dispatchers.IO) {
            var sessionId = _uiState.value.activeChatSessionId
            if (sessionId == null) {
                val created = chatRepository.createSession("${project.name} Session 1")
                sessionId = created.id
            }
            val isFirstMessage = _uiState.value.chatMessages.isEmpty()
            val userMsg = chatRepository.appendMessage(
                sessionId = sessionId,
                role = "user",
                content = prompt,
                autoTitleFromPrompt = if (isFirstMessage) prompt else null
            )

            val updatedSessionsAfterUser = chatRepository.listSessions()
            _uiState.update { state ->
                state.copy(
                    activeChatSessionId = sessionId,
                    chatSessions = updatedSessionsAfterUser,
                    chatMessages = state.chatMessages + userMsg,
                    isAgentRunning = true,
                    agentStatusText = "Inspecting project manifest...",
                    chatError = null
                )
            }

            try {
                val selectedFileRel = _uiState.value.selectedFile?.let { wf ->
                    val rootPrefix = project.dir.canonicalPath.trimEnd('/') + "/"
                    wf.file.canonicalPath.removePrefix(rootPrefix)
                }

                val result = aiAgent.runAgentTurn(
                    project = project,
                    activeOpenRelativePath = selectedFileRel,
                    history = _uiState.value.chatMessages.dropLast(1),
                    userPrompt = prompt,
                    activeProviderId = _uiState.value.activeProviderId
                ) { status ->
                    _uiState.update { it.copy(agentStatusText = status) }
                }

                val assistantMsg = chatRepository.appendMessage(
                    sessionId = sessionId,
                    role = "assistant",
                    content = result.reply,
                    referencedFiles = result.referencedFiles,
                    actionType = result.actionType,
                    targetPath = result.targetPath,
                    payloadContent = result.payloadContent,
                    actionApplied = result.actionApplied,
                    providerLabel = result.providerLabel
                )
                val updatedSessions = chatRepository.listSessions()
                val refreshedProviders = aiProviderStore.listProviders()

                _uiState.update { state ->
                    state.copy(
                        chatSessions = updatedSessions,
                        chatMessages = state.chatMessages + assistantMsg,
                        isAgentRunning = false,
                        agentStatusText = null,
                        customProviders = refreshedProviders
                    )
                }

                if (result.actionApplied) {
                    refreshWorkspaceFiles()
                    val selected = _uiState.value.selectedFile
                    if (selected != null && !selected.isBinary) {
                        val rootPrefix = project.dir.canonicalPath.trimEnd('/') + "/"
                        val openRel = selected.file.canonicalPath.removePrefix(rootPrefix)
                        if (openRel == result.targetPath && selected.file.exists()) {
                            val newBody = workspaceManager.readFile(selected)
                            _uiState.update {
                                it.copy(
                                    editorText = newBody,
                                    isDirty = false,
                                    notificationMessage = "AI updated ${selected.name}"
                                )
                            }
                        } else {
                            _uiState.update {
                                it.copy(notificationMessage = "AI saved ${result.targetPath ?: "file"} in ${project.name}")
                            }
                        }
                    }
                }
            } catch (e: TimeoutCancellationException) {
                Log.e("ExecuLabViewModel", "AI agent request timed out", e)
                _uiState.update {
                    it.copy(
                        isAgentRunning = false,
                        agentStatusText = null,
                        chatError = "AI request timed out. Check network connection or retry."
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e("ExecuLabViewModel", "AI agent request failed", e)
                _uiState.update {
                    it.copy(
                        isAgentRunning = false,
                        agentStatusText = null,
                        chatError = e.localizedMessage ?: "AI request failed."
                    )
                }
            }
        }
    }

    fun retryLastAiPrompt() {
        val last = lastSubmittedPrompt ?: return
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
                chatError = null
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
                notificationMessage = "Activated ${config.name} (${config.apiKeys.size} RR keys)"
            )
        }
    }

    fun deleteCustomAiProvider(providerId: String) {
        val updated = aiProviderStore.deleteProvider(providerId)
        val nextActive = aiProviderStore.getActiveProviderId()
        _uiState.update {
            it.copy(
                customProviders = updated,
                activeProviderId = nextActive,
                notificationMessage = "Removed custom provider"
            )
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
        agentJob?.cancel()
        generationJob?.cancel()
        CoroutineScope(Dispatchers.IO).launch {
            chatRepository.closeCurrent()
        }
    }
}
