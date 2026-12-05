package com.example

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.core.content.ContextCompat
import androidx.compose.animation.Crossfade
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.exclude
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Timeline
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FloatingActionButton
import androidx.compose.material3.FloatingActionButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.NavigationRailItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.ui.platform.testTag
import com.example.ai.configureAppCheck
import com.example.ui.AppTab
import com.example.ui.ExecuLabUiState
import com.example.ui.ExecuLabViewModel
import com.example.ui.InspectorSheetType
import com.example.ui.components.AiAssistantOverlay
import com.example.ui.components.FileManagerSliderPanel
import com.example.ui.components.FloatingCommandPill
import com.example.ui.components.InspectorBottomSheet
import com.example.ui.components.InspectorContent
import com.example.ui.components.TopMicroHud
import com.example.ui.screens.InferenceScreen
import com.example.ui.screens.TrainTestScreen
import com.example.ui.screens.WorkspaceScreen
import com.example.ui.theme.AmberXNNPACK
import com.example.ui.theme.CyanVulkan
import com.example.ui.theme.EmeraldValid
import com.example.ui.theme.ExecuLabTheme
import com.example.ui.theme.ObsidianBorder
import com.example.ui.theme.ObsidianElevated
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.ObsidianVoid
import com.example.ui.theme.PurpleTorch
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary

class MainActivity : ComponentActivity() {
    private val viewModel: ExecuLabViewModel by viewModels()

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleFileIntent(intent)
    }

    private fun handleFileIntent(intent: Intent?) {
        val uri = intent?.data ?: return
        val action = intent.action
        if (action == Intent.ACTION_VIEW || action == Intent.ACTION_EDIT) {
            viewModel.handleIncomingIntentUri(uri)
        }
    }

    private fun openManageAllFilesSettings() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            try {
                val intent = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION).apply {
                    data = Uri.parse("package:$packageName")
                }
                startActivity(intent)
            } catch (_: Exception) {
                startActivity(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION))
            }
        }
    }

    @OptIn(ExperimentalMaterial3Api::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        configureAppCheck(this, intent)
        enableEdgeToEdge()
        handleFileIntent(intent)

        setContent {
            ExecuLabTheme {
                val uiState by viewModel.uiState.collectAsStateWithLifecycle()
                val snackbarHostState = remember { SnackbarHostState() }
                val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

                val legacyStorageLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.RequestMultiplePermissions()
                ) {
                    viewModel.refreshStorageAccessAndReload()
                }

                var askedNotificationPermission by remember { mutableStateOf(false) }
                var pendingAfterNotifPerm by remember { mutableStateOf<(() -> Unit)?>(null) }
                val notificationPermissionLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.RequestPermission()
                ) {
                    askedNotificationPermission = true
                    val action = pendingAfterNotifPerm
                    pendingAfterNotifPerm = null
                    action?.invoke()
                }

                val runWithBackgroundNotificationPermission: (() -> Unit) -> Unit = { action ->
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                        !askedNotificationPermission &&
                        ContextCompat.checkSelfPermission(
                            this@MainActivity,
                            Manifest.permission.POST_NOTIFICATIONS
                        ) != PackageManager.PERMISSION_GRANTED
                    ) {
                        pendingAfterNotifPerm = action
                        notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                    } else {
                        action()
                    }
                }

                val requestPublicStorage: () -> Unit = {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        openManageAllFilesSettings()
                    } else {
                        legacyStorageLauncher.launch(
                            arrayOf(
                                Manifest.permission.WRITE_EXTERNAL_STORAGE,
                                Manifest.permission.READ_EXTERNAL_STORAGE
                            )
                        )
                    }
                }

                LifecycleEventEffect(Lifecycle.Event.ON_RESUME) {
                    viewModel.refreshStorageAccessAndReload()
                }

                LaunchedEffect(uiState.notificationMessage) {
                    uiState.notificationMessage?.let { msg ->
                        snackbarHostState.showSnackbar(msg)
                        viewModel.clearNotification()
                    }
                }

                BackHandler(
                    enabled = uiState.isAiOverlayOpen ||
                        uiState.isFileSliderOpen ||
                        uiState.inspectorSheet != InspectorSheetType.NONE ||
                        uiState.currentTab != AppTab.WORKSPACE
                ) {
                    when {
                        uiState.isAiOverlayOpen -> viewModel.closeAiOverlay()
                        uiState.isFileSliderOpen -> viewModel.closeFileSlider()
                        uiState.inspectorSheet != InspectorSheetType.NONE -> viewModel.closeInspector()
                        else -> viewModel.setTab(AppTab.WORKSPACE)
                    }
                }

                // Unsaved-changes guard when switching projects exclusively
                uiState.pendingProjectSwitch?.let { pending ->
                    AlertDialog(
                        onDismissRequest = { viewModel.cancelProjectSwitch() },
                        containerColor = ObsidianElevated,
                        titleContentColor = TextPrimary,
                        textContentColor = TextSecondary,
                        title = { Text("Save before switching project?") },
                        text = {
                            Text(
                                "You have unsaved edits in '${uiState.selectedFile?.name}'. Opening '${pending.targetProject.name}' closes '${uiState.activeProject?.name}' completely to prevent cross-project misedits."
                            )
                        },
                        confirmButton = {
                            Button(
                                onClick = { viewModel.confirmProjectSwitch(saveBeforeSwitch = true) },
                                colors = ButtonDefaults.buttonColors(containerColor = EmeraldValid, contentColor = ObsidianVoid)
                            ) {
                                Text("Save & Switch")
                            }
                        },
                        dismissButton = {
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                TextButton(onClick = { viewModel.cancelProjectSwitch() }) {
                                    Text("Cancel", color = TextSecondary)
                                }
                                TextButton(onClick = { viewModel.confirmProjectSwitch(saveBeforeSwitch = false) }) {
                                    Text("Discard & Switch", color = AmberXNNPACK)
                                }
                            }
                        }
                    )
                }

                val isImeVisible = WindowInsets.ime.getBottom(LocalDensity.current) > 0

                Scaffold(
                    contentWindowInsets = WindowInsets(0, 0, 0, 0),
                    snackbarHost = {
                        SnackbarHost(
                            hostState = snackbarHostState,
                            modifier = Modifier.imePadding()
                        )
                    },
                    modifier = Modifier
                        .fillMaxSize()
                        .background(ObsidianVoid)
                ) { innerPadding ->
                    BoxWithConstraints(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(innerPadding)
                            .imePadding()
                            .background(ObsidianVoid)
                    ) {
                        val isWideScreen = maxWidth >= 700.dp

                        if (isWideScreen) {
                            Row(modifier = Modifier.fillMaxSize()) {
                                NavigationRail(
                                    containerColor = ObsidianSurface,
                                    contentColor = TextPrimary,
                                    modifier = Modifier
                                        .fillMaxHeight()
                                        .statusBarsPadding()
                                        .windowInsetsPadding(WindowInsets.navigationBars.exclude(WindowInsets.ime))
                                ) {
                                    Spacer(modifier = Modifier.weight(0.2f))
                                    NavigationRailItem(
                                        selected = uiState.currentTab == AppTab.WORKSPACE,
                                        onClick = { viewModel.setTab(AppTab.WORKSPACE) },
                                        icon = { Icon(Icons.Default.Code, contentDescription = "Workspace") },
                                        label = { Text("Workspace") },
                                        colors = NavigationRailItemDefaults.colors(
                                            selectedIconColor = ObsidianVoid,
                                            selectedTextColor = CyanVulkan,
                                            indicatorColor = CyanVulkan,
                                            unselectedIconColor = TextSecondary,
                                            unselectedTextColor = TextSecondary
                                        )
                                    )
                                    NavigationRailItem(
                                        selected = uiState.currentTab == AppTab.TRAIN_TEST,
                                        onClick = { viewModel.setTab(AppTab.TRAIN_TEST) },
                                        icon = { Icon(Icons.Default.Timeline, contentDescription = "Train & Test") },
                                        label = { Text("Train") },
                                        colors = NavigationRailItemDefaults.colors(
                                            selectedIconColor = ObsidianVoid,
                                            selectedTextColor = CyanVulkan,
                                            indicatorColor = CyanVulkan,
                                            unselectedIconColor = TextSecondary,
                                            unselectedTextColor = TextSecondary
                                        )
                                    )
                                    NavigationRailItem(
                                        selected = uiState.currentTab == AppTab.INFERENCE,
                                        onClick = { viewModel.setTab(AppTab.INFERENCE) },
                                        icon = { Icon(Icons.Default.PlayArrow, contentDescription = "Inference") },
                                        label = { Text("Infer") },
                                        colors = NavigationRailItemDefaults.colors(
                                            selectedIconColor = ObsidianVoid,
                                            selectedTextColor = CyanVulkan,
                                            indicatorColor = CyanVulkan,
                                            unselectedIconColor = TextSecondary,
                                            unselectedTextColor = TextSecondary
                                        )
                                    )
                                    Spacer(modifier = Modifier.weight(1f))
                                    NavigationRailItem(
                                        selected = uiState.inspectorSheet != InspectorSheetType.NONE,
                                        onClick = {
                                            if (uiState.inspectorSheet == InspectorSheetType.NONE) {
                                                viewModel.openInspector(
                                                    when (uiState.currentTab) {
                                                        AppTab.WORKSPACE -> InspectorSheetType.FILES
                                                        AppTab.TRAIN_TEST -> InspectorSheetType.HARDWARE
                                                        AppTab.INFERENCE -> InspectorSheetType.LAYER_TELEMETRY
                                                    }
                                                )
                                            } else {
                                                viewModel.closeInspector()
                                            }
                                        },
                                        icon = { Icon(Icons.Default.Tune, contentDescription = "Toggle Inspector") },
                                        label = { Text("Inspect") },
                                        colors = NavigationRailItemDefaults.colors(
                                            selectedIconColor = ObsidianVoid,
                                            selectedTextColor = CyanVulkan,
                                            indicatorColor = CyanVulkan,
                                            unselectedIconColor = CyanVulkan,
                                            unselectedTextColor = TextSecondary
                                        )
                                    )
                                }

                                Column(
                                    modifier = Modifier
                                        .weight(1f)
                                        .fillMaxHeight(),
                                    horizontalAlignment = Alignment.CenterHorizontally
                                ) {
                                    TopMicroHud(
                                        uiState = uiState,
                                        onToggleFileSlider = { viewModel.toggleFileSlider() },
                                        onOpenProjectsInspector = {
                                            viewModel.openInspector(InspectorSheetType.PROJECTS)
                                        },
                                        onOpenHardwareInspector = {
                                            viewModel.openInspector(InspectorSheetType.HARDWARE)
                                        },
                                        modifier = Modifier.widthIn(max = 860.dp)
                                    )
                                    StudioTabContent(
                                        uiState = uiState,
                                        viewModel = viewModel,
                                        onRequestPublicStorage = requestPublicStorage,
                                        onStartTrainingWithNotification = {
                                            runWithBackgroundNotificationPermission { viewModel.startTraining() }
                                        },
                                        modifier = Modifier
                                            .weight(1f)
                                            .widthIn(max = 860.dp)
                                            .fillMaxWidth()
                                            .windowInsetsPadding(WindowInsets.navigationBars.exclude(WindowInsets.ime))
                                    )
                                }

                                if (uiState.inspectorSheet != InspectorSheetType.NONE) {
                                    Column(
                                        modifier = Modifier
                                            .width(360.dp)
                                            .fillMaxHeight()
                                            .statusBarsPadding()
                                            .windowInsetsPadding(WindowInsets.navigationBars.exclude(WindowInsets.ime))
                                            .padding(top = 6.dp, end = 12.dp, bottom = 12.dp)
                                            .clip(RoundedCornerShape(14.dp))
                                            .background(ObsidianElevated)
                                            .border(1.dp, ObsidianBorder, RoundedCornerShape(14.dp))
                                            .padding(14.dp)
                                            .verticalScroll(rememberScrollState())
                                    ) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.End
                                        ) {
                                            IconButton(onClick = { viewModel.closeInspector() }) {
                                                Icon(Icons.Default.Close, contentDescription = "Close Inspector", tint = TextSecondary)
                                            }
                                        }
                                        InspectorContent(
                                            uiState = uiState,
                                            onSelectSheetType = { viewModel.openInspector(it) },
                                            onSetPreferredBackend = { viewModel.setPreferredBackend(it) },
                                            onUpdateRemoteHost = { viewModel.updateRemoteHost(it) },
                                            onTriggerExport = { viewModel.triggerExport() },
                                            onCreateProject = { viewModel.createNewProject(it) },
                                            onSelectProject = { viewModel.requestSwitchProject(it) },
                                            onRenameProject = { p, n -> viewModel.renameProject(p, n) },
                                            onDeleteProject = { viewModel.deleteProject(it) },
                                            onOpenCrossProjectFile = { viewModel.requestOpenFileAcrossProjects(it) },
                                            onOpenAnyExternalUri = { viewModel.handleIncomingIntentUri(it) },
                                            onRequestPublicStorage = requestPublicStorage,
                                            onCreateFile = { folder, name, template -> viewModel.createNewFile(folder, name, template) },
                                            onSelectFile = { viewModel.selectFile(it) },
                                            onRenameFile = { file, name -> viewModel.renameCurrentFile(file, name) },
                                            onDeleteFile = { viewModel.deleteCurrentFile(it) },
                                            onImportFile = { folder, name, uri -> viewModel.importExternalFile(folder, name, uri) },
                                            onExportFile = { file, uri -> viewModel.exportFile(file, uri) }
                                        )
                                    }
                                }
                            }
                        } else {
                            Column(modifier = Modifier.fillMaxSize()) {
                                TopMicroHud(
                                    uiState = uiState,
                                    onToggleFileSlider = { viewModel.toggleFileSlider() },
                                    onOpenProjectsInspector = {
                                        viewModel.openInspector(InspectorSheetType.PROJECTS)
                                    },
                                    onOpenHardwareInspector = {
                                        viewModel.openInspector(InspectorSheetType.HARDWARE)
                                    }
                                )

                                StudioTabContent(
                                    uiState = uiState,
                                    viewModel = viewModel,
                                    onRequestPublicStorage = requestPublicStorage,
                                    onStartTrainingWithNotification = {
                                        runWithBackgroundNotificationPermission { viewModel.startTraining() }
                                    },
                                    modifier = Modifier
                                        .weight(1f)
                                        .fillMaxWidth()
                                )
                            }

                            if (!isImeVisible) {
                                FloatingCommandPill(
                                    currentTab = uiState.currentTab,
                                    onTabSelected = { viewModel.setTab(it) },
                                    onOpenInspector = { viewModel.openInspector(it) },
                                    modifier = Modifier.align(Alignment.BottomCenter)
                                )
                            }

                            if (uiState.inspectorSheet != InspectorSheetType.NONE) {
                                InspectorBottomSheet(
                                    uiState = uiState,
                                    sheetState = sheetState,
                                    onDismiss = { viewModel.closeInspector() },
                                    onSelectSheetType = { viewModel.openInspector(it) },
                                    onSetPreferredBackend = { viewModel.setPreferredBackend(it) },
                                    onUpdateRemoteHost = { viewModel.updateRemoteHost(it) },
                                    onTriggerExport = { viewModel.triggerExport() },
                                    onCreateProject = { viewModel.createNewProject(it) },
                                    onSelectProject = { viewModel.requestSwitchProject(it) },
                                    onRenameProject = { p, n -> viewModel.renameProject(p, n) },
                                    onDeleteProject = { viewModel.deleteProject(it) },
                                    onOpenCrossProjectFile = { viewModel.requestOpenFileAcrossProjects(it) },
                                    onOpenAnyExternalUri = { viewModel.handleIncomingIntentUri(it) },
                                    onRequestPublicStorage = requestPublicStorage,
                                    onCreateFile = { folder, name, template -> viewModel.createNewFile(folder, name, template) },
                                    onSelectFile = {
                                        viewModel.selectFile(it)
                                        viewModel.closeInspector()
                                    },
                                    onRenameFile = { file, name -> viewModel.renameCurrentFile(file, name) },
                                    onDeleteFile = { viewModel.deleteCurrentFile(it) },
                                    onImportFile = { folder, name, uri -> viewModel.importExternalFile(folder, name, uri) },
                                    onExportFile = { file, uri -> viewModel.exportFile(file, uri) }
                                )
                            }
                        }

                        FileManagerSliderPanel(
                            isOpen = uiState.isFileSliderOpen,
                            uiState = uiState,
                            onDismiss = { viewModel.closeFileSlider() },
                            onRefreshFiles = { viewModel.refreshWorkspaceFiles() },
                            onSelectProject = { viewModel.requestSwitchProject(it) },
                            onCreateProject = { viewModel.createNewProject(it) },
                            onRenameProject = { p, n -> viewModel.renameProject(p, n) },
                            onDeleteProject = { viewModel.deleteProject(it) },
                            onOpenFile = { viewModel.openFileFromSlider(it) },
                            onCreateFile = { folder, name, template -> viewModel.createNewFile(folder, name, template) },
                            onRenameFile = { file, name -> viewModel.renameCurrentFile(file, name) },
                            onDeleteFile = { viewModel.deleteCurrentFile(it) },
                            onImportFile = { folder, name, uri -> viewModel.importExternalFile(folder, name, uri) },
                            onExportFile = { file, uri -> viewModel.exportFile(file, uri) },
                            onOpenExternalUri = { viewModel.handleIncomingIntentUri(it) },
                            onRequestPublicStorage = requestPublicStorage
                        )

                        if (!uiState.isAiOverlayOpen &&
                            !uiState.isFileSliderOpen &&
                            uiState.inspectorSheet == InspectorSheetType.NONE &&
                            !isImeVisible
                        ) {
                            FloatingActionButton(
                                onClick = { viewModel.toggleAiOverlay() },
                                shape = CircleShape,
                                containerColor = PurpleTorch,
                                contentColor = ObsidianVoid,
                                elevation = FloatingActionButtonDefaults.elevation(defaultElevation = 8.dp),
                                modifier = Modifier
                                    .align(Alignment.BottomEnd)
                                    .navigationBarsPadding()
                                    .padding(
                                        end = 14.dp,
                                        bottom = if (isWideScreen) 18.dp else 82.dp
                                    )
                                    .size(52.dp)
                                    .border(1.5.dp, CyanVulkan.copy(alpha = 0.65f), CircleShape)
                                    .testTag("ai_assistant_fab")
                            ) {
                                Icon(
                                    imageVector = Icons.Default.AutoAwesome,
                                    contentDescription = "Open AI ML Assistant",
                                    modifier = Modifier.size(22.dp)
                                )
                            }
                        }

                        AiAssistantOverlay(
                            isOpen = uiState.isAiOverlayOpen,
                            uiState = uiState,
                            onDismiss = { viewModel.closeAiOverlay() },
                            onSendPrompt = { prompt ->
                                runWithBackgroundNotificationPermission { viewModel.sendAiPrompt(prompt) }
                            },
                            onStopAgent = { viewModel.stopAgent() },
                            onClearTodos = { viewModel.clearAgentTodos() },
                            onClearLedger = { viewModel.clearExperimentLedger() },
                            onRetryLastPrompt = { viewModel.retryLastAiPrompt() },
                            onSelectSession = { viewModel.selectChatSession(it) },
                            onCreateSession = { viewModel.createChatSession() },
                            onDeleteSession = { viewModel.deleteChatSession(it) },
                            onLoadOlderMessages = { viewModel.loadOlderChatMessages() },
                            onOpenReferencedFile = { viewModel.openFileFromAiChip(it) },
                            onSaveSnippetToProject = { path, code -> viewModel.saveSnippetToProject(path, code) },
                            onSelectProvider = { viewModel.selectAiProvider(it) },
                            onSaveGeminiApiKeys = { keys, model -> viewModel.saveBuiltInGeminiApiKeys(keys, model) },
                            onSaveCustomProvider = { viewModel.saveCustomAiProvider(it) },
                            onDeleteCustomProvider = { viewModel.deleteCustomAiProvider(it) },
                            onFetchModels = { viewModel.fetchModelsForActiveProvider() },
                            onSelectModel = { viewModel.selectModelForActiveProvider(it) },
                            onUpdateChatSettings = { fontSp, padDp, marginDp ->
                                viewModel.updateChatDisplaySettings(fontSp, padDp, marginDp)
                            },
                            onNotify = { msg -> viewModel.showNotification(msg) }
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun StudioTabContent(
    uiState: ExecuLabUiState,
    viewModel: ExecuLabViewModel,
    onRequestPublicStorage: () -> Unit,
    onStartTrainingWithNotification: () -> Unit,
    modifier: Modifier = Modifier
) {
    Box(modifier = modifier) {
        Crossfade(targetState = uiState.currentTab, label = "tab_fade") { tab ->
            when (tab) {
                AppTab.WORKSPACE -> {
                    WorkspaceScreen(
                        uiState = uiState,
                        onOpenFileSlider = { viewModel.openFileSlider() },
                        onSelectFolder = { viewModel.selectFolder(it) },
                        onSelectFile = { viewModel.selectFile(it) },
                        onEditorTextChanged = { viewModel.onEditorTextChanged(it) },
                        onValidate = { viewModel.validateCurrentFile() },
                        onSave = { viewModel.saveCurrentFile() },
                        onApplyConfig = { viewModel.applyConfigToStudio() },
                        onRunLocalScript = { viewModel.runLocalPythonScript() },
                        onTriggerExport = { viewModel.triggerExport() },
                        onExpandPathConstants = { viewModel.expandPathConstantsInEditor() },
                        onOpenInspector = { viewModel.openInspector(it) },
                        onLoadModelToTrainer = { file ->
                            viewModel.selectTrainingModel(file)
                            viewModel.setTab(AppTab.TRAIN_TEST)
                        },
                        onLoadModelToInference = { file ->
                            viewModel.selectInferenceModel(file)
                            viewModel.setTab(AppTab.INFERENCE)
                        },
                        onRequestPublicStorage = onRequestPublicStorage
                    )
                }
                AppTab.TRAIN_TEST -> {
                    TrainTestScreen(
                        uiState = uiState,
                        onSelectTrainingModel = { viewModel.selectTrainingModel(it) },
                        onSelectTrainModalityDataset = { viewModel.selectTrainModalityDataset(it) },
                        onSelectValModalityDataset = { viewModel.selectValModalityDataset(it) },
                        onImportMediaUris = { uris, dsName, cls, isImg, target ->
                            viewModel.importMediaUrisIntoDataset(uris, dsName, cls, isImg, target)
                        },
                        onImportFolderTree = { treeUri, dsName, fallbackCls, isImg, target ->
                            viewModel.importFolderIntoDataset(treeUri, dsName, fallbackCls, isImg, target)
                        },
                        onSetHyperparams = { ep, lr, bs -> viewModel.setTrainingHyperparams(ep, lr, bs) },
                        onSelectConfig = { viewModel.selectActiveConfigFile(it) },
                        onUpdateConfig = { viewModel.updateInteractiveConfig(it) },
                        onSaveConfig = { viewModel.saveActiveConfigToFile() },
                        onStartTraining = onStartTrainingWithNotification,
                        onStopTraining = { viewModel.stopTraining() },
                        onSaveCheckpoint = { viewModel.saveTrainingCheckpoint() },
                        onRunValidation = { viewModel.evaluateValidationDataset() },
                        onExportTelemetryPng = { viewModel.exportTelemetryPng() }
                    )
                }
                AppTab.INFERENCE -> {
                    InferenceScreen(
                        uiState = uiState,
                        onSelectModel = { viewModel.selectInferenceModel(it) },
                        onSelectConfig = { viewModel.selectActiveConfigFile(it) },
                        onUpdateConfig = { viewModel.updateInteractiveConfig(it) },
                        onSaveConfig = { viewModel.saveActiveConfigToFile() },
                        onSetInputMode = { viewModel.setInferenceInputMode(it) },
                        onUpdatePromptSeed = { viewModel.updateTextPromptSeed(it) },
                        onSetTemperature = { viewModel.setGenerationTemperature(it) },
                        onSetMaxChars = { viewModel.setGenerationMaxChars(it) },
                        onStartTextGeneration = { viewModel.startTextGeneration(singleStepOnly = false) },
                        onStepTextGeneration = { viewModel.startTextGeneration(singleStepOnly = true) },
                        onStopTextGeneration = { viewModel.stopTextGeneration() },
                        onUpdateManualInput = { idx, v -> viewModel.updateManualInput(idx, v) },
                        onRunManualInference = { viewModel.runManualInference() },
                        onSetManualInputsBulk = { values -> viewModel.setManualInputsBulk(values) },
                        onFillManualInputs = { constVal, rand -> viewModel.fillManualInputs(constVal, rand) },
                        onApplyModelSpec = { shape, dtype, outDim, method, softmax, labels ->
                            viewModel.applyModelSpec(shape, dtype, outDim, method, softmax, labels)
                        },
                        onAutoDetectVocab = { tokenListMode -> viewModel.autoDetectVocabFromDataset(tokenListMode) },
                        onSelectInferenceBatchDataset = { viewModel.selectInferenceBatchDataset(it) },
                        onRunModalityBatchInference = { viewModel.runModalityBatchInference(it) },
                        onImportMediaUris = { uris, dsName, cls, isImg, target ->
                            viewModel.importMediaUrisIntoDataset(uris, dsName, cls, isImg, target)
                        },
                        onImportFolderTree = { treeUri, dsName, fallbackCls, isImg, target ->
                            viewModel.importFolderIntoDataset(treeUri, dsName, fallbackCls, isImg, target)
                        },
                        onPickInferenceImageUri = { viewModel.runInferenceOnPickedImageUri(it) },
                        onPickInferenceAudioUri = { viewModel.runInferenceOnPickedAudioUri(it) },
                        onRunSampleFromDataset = { ds, idx -> viewModel.runInferenceOnDatasetClipOrImage(ds, idx) },
                        onFeedSensorTensor = { viewModel.feedSensorTensor(it) },
                        onAudioBandsUpdated = { viewModel.setAudioEnergyBands(it) },
                        onOpenInspector = { viewModel.openInspector(it) }
                    )
                }
            }
        }
    }
}
