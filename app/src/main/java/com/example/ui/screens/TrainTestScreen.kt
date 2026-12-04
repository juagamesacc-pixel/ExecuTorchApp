package com.example.ui.screens

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddPhotoAlternate
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Assessment
import androidx.compose.material.icons.filled.AudioFile
import androidx.compose.material.icons.filled.BookmarkBorder
import androidx.compose.material.icons.filled.CreateNewFolder
import androidx.compose.material.icons.filled.FileDownload
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.engine.ModalityDataset
import com.example.engine.ModalityDatasetCodec
import com.example.engine.ModelTaskType
import com.example.engine.PipelineConfig
import com.example.ui.EpochMetric
import com.example.ui.ExecuLabUiState
import com.example.ui.theme.AmberXNNPACK
import com.example.ui.theme.CrimsonAlert
import com.example.ui.theme.CyanVulkan
import com.example.ui.theme.EmeraldValid
import com.example.ui.theme.ObsidianBorder
import com.example.ui.theme.ObsidianElevated
import com.example.ui.theme.ObsidianSubtle
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.ObsidianVoid
import com.example.ui.theme.PurpleTorch
import com.example.ui.theme.TextMuted
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary
import com.example.workspace.WorkspaceFile
import java.math.BigDecimal
import java.math.RoundingMode
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

private data class PendingMediaImport(
    val isImage: Boolean,
    val assignTarget: String,
    val uris: List<Uri> = emptyList(),
    val treeUri: Uri? = null
)

@Composable
fun TrainTestScreen(
    uiState: ExecuLabUiState,
    onSelectTrainingModel: (WorkspaceFile) -> Unit,
    onSelectTrainModalityDataset: (ModalityDataset) -> Unit,
    onSelectValModalityDataset: (ModalityDataset) -> Unit,
    onImportMediaUris: (List<Uri>, String, String, Boolean, String) -> Unit,
    onImportFolderTree: (Uri, String, String, Boolean, String) -> Unit,
    onSetHyperparams: (Int?, Float?, Int?) -> Unit,
    onSelectConfig: (WorkspaceFile) -> Unit,
    onUpdateConfig: ((PipelineConfig) -> PipelineConfig) -> Unit,
    onSaveConfig: () -> Unit,
    onStartTraining: () -> Unit,
    onStopTraining: () -> Unit,
    onSaveCheckpoint: () -> Unit,
    onRunValidation: () -> Unit,
    onExportTelemetryPng: () -> Unit,
    modifier: Modifier = Modifier
) {
    val focusManager = LocalFocusManager.current
    val cfg = uiState.activeConfig
    val filteredDatasets = remember(uiState.modalityDatasets, cfg.taskType) {
        ModalityDatasetCodec.filterForTask(uiState.modalityDatasets, cfg.taskType)
    }
    var pendingImport by remember { mutableStateOf<PendingMediaImport?>(null) }
    var importAssignTarget by remember { mutableStateOf("train") }
    var importExpectsImage by remember { mutableStateOf(true) }

    val multiPhotoLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 40)
    ) { uris ->
        if (uris.isNotEmpty()) {
            pendingImport = PendingMediaImport(
                isImage = true,
                assignTarget = importAssignTarget,
                uris = uris,
                treeUri = null
            )
        }
    }

    val multiAudioLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenMultipleDocuments()
    ) { uris ->
        if (uris.isNotEmpty()) {
            pendingImport = PendingMediaImport(
                isImage = false,
                assignTarget = importAssignTarget,
                uris = uris,
                treeUri = null
            )
        }
    }

    val folderTreeLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocumentTree()
    ) { treeUri ->
        if (treeUri != null) {
            pendingImport = PendingMediaImport(
                isImage = importExpectsImage,
                assignTarget = importAssignTarget,
                uris = emptyList(),
                treeUri = treeUri
            )
        }
    }

    fun launchMediaImport(target: String, isImage: Boolean) {
        importAssignTarget = target
        importExpectsImage = isImage
        if (isImage) {
            multiPhotoLauncher.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
        } else {
            multiAudioLauncher.launch(arrayOf("audio/*"))
        }
    }

    fun launchFolderImport(target: String, isImage: Boolean) {
        importAssignTarget = target
        importExpectsImage = isImage
        folderTreeLauncher.launch(null)
    }

    var epochsText by remember { mutableStateOf(uiState.epochs.toString()) }
    var lrText by remember { mutableStateOf(formatLearningRate(uiState.learningRate)) }
    var batchText by remember { mutableStateOf(uiState.batchSize.toString()) }
    var targetAccText by remember { mutableStateOf((cfg.valTargetAccuracy * 100f).roundToInt().toString()) }

    var epochsFocused by remember { mutableStateOf(false) }
    var lrFocused by remember { mutableStateOf(false) }
    var batchFocused by remember { mutableStateOf(false) }
    var targetAccFocused by remember { mutableStateOf(false) }

    LaunchedEffect(uiState.epochs) {
        if (!epochsFocused && epochsText.toIntOrNull() != uiState.epochs) {
            epochsText = uiState.epochs.toString()
        }
    }
    LaunchedEffect(uiState.learningRate) {
        val parsed = lrText.toFloatOrNull()
        if (!lrFocused && (parsed == null || abs(parsed - uiState.learningRate) > 1e-6f)) {
            lrText = formatLearningRate(uiState.learningRate)
        }
    }
    LaunchedEffect(uiState.batchSize) {
        if (!batchFocused && batchText.toIntOrNull() != uiState.batchSize) {
            batchText = uiState.batchSize.toString()
        }
    }
    LaunchedEffect(cfg.valTargetAccuracy) {
        val targetPct = (cfg.valTargetAccuracy * 100f).roundToInt()
        if (!targetAccFocused && targetAccText.toIntOrNull() != targetPct) {
            targetAccText = targetPct.toString()
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 14.dp)
    ) {
        // 1. Target & Config Compact Dropdown Selector Dock
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "TARGET & CONFIG",
                            style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                            color = CyanVulkan
                        )
                        Text(
                            text = "${cfg.taskType.label} • ${cfg.architecture} [${cfg.inputDim}→${cfg.hiddenDim}→${cfg.outputDim}]",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextMuted
                        )
                    }

                    Box(
                        modifier = Modifier
                            .testTag("save_training_config_button")
                            .defaultMinSize(minHeight = 36.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(if (uiState.configDirtyFromUi) AmberXNNPACK else ObsidianElevated)
                            .border(
                                1.dp,
                                if (uiState.configDirtyFromUi) AmberXNNPACK else ObsidianBorder,
                                RoundedCornerShape(8.dp)
                            )
                            .clickable(enabled = !uiState.isTraining) { onSaveConfig() }
                            .padding(horizontal = 10.dp, vertical = 6.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                imageVector = Icons.Default.Save,
                                contentDescription = "Save Config",
                                tint = if (uiState.configDirtyFromUi) ObsidianVoid else TextPrimary,
                                modifier = Modifier.size(14.dp)
                            )
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = if (uiState.configDirtyFromUi) "Save*" else "Save",
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                color = if (uiState.configDirtyFromUi) ObsidianVoid else TextPrimary
                            )
                        }
                    }
                }

                // Single horizontal-scroll selector strip with dropdown pickers
                var showModelMenu by remember { mutableStateOf(false) }
                var showTrainMenu by remember { mutableStateOf(false) }
                var showCfgMenu by remember { mutableStateOf(false) }
                var showTaskMenu by remember { mutableStateOf(false) }

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    CompactDropdownPill(
                        label = "Model",
                        value = uiState.selectedTrainingModel?.name ?: "Select",
                        accent = CyanVulkan,
                        enabled = !uiState.isTraining && uiState.modelsList.isNotEmpty(),
                        expanded = showModelMenu,
                        onExpandChange = { showModelMenu = it }
                    ) {
                        uiState.modelsList.forEach { model ->
                            val isSel = model == uiState.selectedTrainingModel
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = model.name,
                                        color = if (isSel) CyanVulkan else TextPrimary,
                                        fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                    )
                                },
                                onClick = {
                                    showModelMenu = false
                                    onSelectTrainingModel(model)
                                }
                            )
                        }
                    }

                    val selectedTrainSummary = uiState.selectedTrainModalityDataset?.summary
                    CompactDropdownPill(
                        label = "Train",
                        value = uiState.selectedTrainModalityDataset?.let { ds ->
                            "${ds.displayName} (${ds.kind.badge})"
                        } ?: when (cfg.taskType) {
                            ModelTaskType.IMAGE_VISION -> "Pick Image Set"
                            ModelTaskType.AUDIO_SPECTRUM -> "Pick Audio Set"
                            else -> "Select"
                        },
                        accent = EmeraldValid,
                        enabled = !uiState.isTraining,
                        expanded = showTrainMenu,
                        onExpandChange = { showTrainMenu = it }
                    ) {
                        if (cfg.taskType == ModelTaskType.IMAGE_VISION) {
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = "+ Pick Images (Gallery)",
                                        color = CyanVulkan,
                                        fontWeight = FontWeight.Bold
                                    )
                                },
                                onClick = {
                                    showTrainMenu = false
                                    launchMediaImport("train", isImage = true)
                                }
                            )
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = "+ Import Image Folder",
                                        color = EmeraldValid,
                                        fontWeight = FontWeight.Bold
                                    )
                                },
                                onClick = {
                                    showTrainMenu = false
                                    launchFolderImport("train", isImage = true)
                                }
                            )
                            if (filteredDatasets.isNotEmpty()) {
                                HorizontalDivider(color = ObsidianBorder)
                            }
                        } else if (cfg.taskType == ModelTaskType.AUDIO_SPECTRUM) {
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = "+ Pick Audio Files",
                                        color = AmberXNNPACK,
                                        fontWeight = FontWeight.Bold
                                    )
                                },
                                onClick = {
                                    showTrainMenu = false
                                    launchMediaImport("train", isImage = false)
                                }
                            )
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = "+ Import Audio Folder",
                                        color = EmeraldValid,
                                        fontWeight = FontWeight.Bold
                                    )
                                },
                                onClick = {
                                    showTrainMenu = false
                                    launchFolderImport("train", isImage = false)
                                }
                            )
                            if (filteredDatasets.isNotEmpty()) {
                                HorizontalDivider(color = ObsidianBorder)
                            }
                        }

                        if (filteredDatasets.isEmpty()) {
                            DropdownMenuItem(
                                text = { Text("No datasets in /datasets", color = TextMuted) },
                                onClick = { showTrainMenu = false }
                            )
                        } else {
                            filteredDatasets.forEach { ds ->
                                val isSel = ds.id == uiState.selectedTrainModalityDataset?.id
                                val isNativeModality = ds.kind.taskType == cfg.taskType
                                DropdownMenuItem(
                                    text = {
                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                                        ) {
                                            DatasetKindTag(ds.kind.badge, isNativeModality)
                                            Column {
                                                Text(
                                                    text = ds.displayName,
                                                    color = when {
                                                        isSel -> EmeraldValid
                                                        isNativeModality -> TextPrimary
                                                        else -> TextMuted
                                                    },
                                                    fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                                )
                                                Text(
                                                    text = if (isNativeModality) ds.summary else "${ds.summary} · other task",
                                                    style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                                                    color = TextMuted
                                                )
                                            }
                                        }
                                    },
                                    onClick = {
                                        showTrainMenu = false
                                        onSelectTrainModalityDataset(ds)
                                    }
                                )
                            }
                        }
                    }

                    if (cfg.taskType == ModelTaskType.IMAGE_VISION || cfg.taskType == ModelTaskType.AUDIO_SPECTRUM) {
                        val isImgTask = cfg.taskType == ModelTaskType.IMAGE_VISION
                        InlineActionPill(
                            text = if (isImgTask) "+ Images" else "+ Audio",
                            icon = if (isImgTask) Icons.Default.AddPhotoAlternate else Icons.Default.AudioFile,
                            accent = if (isImgTask) CyanVulkan else AmberXNNPACK,
                            enabled = !uiState.isTraining,
                            testTag = "import_train_media_button",
                            onClick = { launchMediaImport("train", isImage = isImgTask) }
                        )
                        InlineActionPill(
                            text = "+ Folder",
                            icon = Icons.Default.CreateNewFolder,
                            accent = EmeraldValid,
                            enabled = !uiState.isTraining,
                            testTag = "import_train_folder_button",
                            onClick = { launchFolderImport("train", isImage = isImgTask) }
                        )
                    }

                    if (selectedTrainSummary != null) {
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(6.dp))
                                .background(ObsidianVoid)
                                .border(1.dp, ObsidianBorder, RoundedCornerShape(6.dp))
                                .padding(horizontal = 8.dp, vertical = 6.dp)
                        ) {
                            Text(
                                text = selectedTrainSummary,
                                style = MaterialTheme.typography.labelSmall,
                                color = TextSecondary,
                                maxLines = 1
                            )
                        }
                    }

                    if (uiState.configsList.isNotEmpty()) {
                        CompactDropdownPill(
                            label = "Cfg",
                            value = uiState.selectedConfigFile?.name ?: "Config",
                            accent = PurpleTorch,
                            enabled = !uiState.isTraining,
                            expanded = showCfgMenu,
                            onExpandChange = { showCfgMenu = it }
                        ) {
                            uiState.configsList.forEach { cfgFile ->
                                val isSel = cfgFile.file.absolutePath == uiState.selectedConfigFile?.file?.absolutePath
                                DropdownMenuItem(
                                    text = {
                                        Text(
                                            text = cfgFile.name,
                                            color = if (isSel) PurpleTorch else TextPrimary,
                                            fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                        )
                                    },
                                    onClick = {
                                        showCfgMenu = false
                                        onSelectConfig(cfgFile)
                                    }
                                )
                            }
                        }
                    }

                    CompactDropdownPill(
                        label = "Task",
                        value = cfg.taskType.label,
                        accent = AmberXNNPACK,
                        enabled = !uiState.isTraining,
                        expanded = showTaskMenu,
                        onExpandChange = { showTaskMenu = it }
                    ) {
                        ModelTaskType.entries.forEach { task ->
                            val isSel = cfg.taskType == task
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = task.label,
                                        color = if (isSel) AmberXNNPACK else TextPrimary,
                                        fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                    )
                                },
                                onClick = {
                                    showTaskMenu = false
                                    onUpdateConfig { cur -> cur.copy(taskType = task) }
                                },
                                modifier = Modifier.testTag("task_chip_${task.key}")
                            )
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // 2. Unified 1-Row Multi-Column Hyperparameter Strip (Direct Input + Preset Dropdowns)
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "HYPERPARAMETERS (SGD)",
                        style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                        color = AmberXNNPACK
                    )
                    Text(
                        text = "${uiState.epochs}ep • lr ${formatLearningRate(uiState.learningRate)} • b${uiState.batchSize}",
                        style = MaterialTheme.typography.labelSmall.copy(
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Medium
                        ),
                        color = CyanVulkan
                    )
                }

                val epochsParsed = epochsText.toIntOrNull()
                val epochsInvalid = epochsText.isNotEmpty() && (epochsParsed == null || epochsParsed !in 1..500)
                val lrParsed = lrText.toFloatOrNull()
                val lrInvalid = lrText.isNotEmpty() && (lrParsed == null || lrParsed < 0.00001f || lrParsed > 1.0f)
                val batchParsed = batchText.toIntOrNull()
                val batchInvalid = batchText.isNotEmpty() && (batchParsed == null || batchParsed !in 1..512)

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    CompactHyperparamTile(
                        label = "Epochs",
                        rangeHint = "1-500",
                        presets = listOf(10, 25, 35, 50, 100),
                        presetLabel = { it.toString() },
                        isPresetSelected = { it == uiState.epochs },
                        onSelectPreset = { ep ->
                            epochsText = ep.toString()
                            onSetHyperparams(ep, null, null)
                            focusManager.clearFocus()
                        },
                        textValue = epochsText,
                        onTextChange = { raw ->
                            val filtered = raw.filter { it.isDigit() }.take(4)
                            epochsText = filtered
                            filtered.toIntOrNull()?.let { parsed ->
                                if (parsed in 1..500) onSetHyperparams(parsed, null, null)
                            }
                        },
                        onFocusChanged = { focused ->
                            epochsFocused = focused
                            if (!focused) {
                                val clamped = (epochsText.toIntOrNull() ?: uiState.epochs).coerceIn(1, 500)
                                epochsText = clamped.toString()
                                onSetHyperparams(clamped, null, null)
                            }
                        },
                        isError = epochsInvalid || (epochsFocused && epochsText.isEmpty()),
                        isFocused = epochsFocused,
                        enabled = !uiState.isTraining,
                        keyboardType = KeyboardType.Number,
                        placeholder = "35",
                        testTag = "input_epochs",
                        onDone = { focusManager.clearFocus() },
                        modifier = Modifier.weight(1f)
                    )

                    CompactHyperparamTile(
                        label = "LR",
                        rangeHint = "1e-5..1",
                        presets = listOf(0.005f, 0.01f, 0.05f, 0.08f, 0.1f),
                        presetLabel = { formatLearningRate(it) },
                        isPresetSelected = { abs(uiState.learningRate - it) < 1e-6f },
                        onSelectPreset = { lr ->
                            lrText = formatLearningRate(lr)
                            onSetHyperparams(null, lr, null)
                            focusManager.clearFocus()
                        },
                        textValue = lrText,
                        onTextChange = { raw ->
                            val sanitized = sanitizeDecimalInput(raw)
                            lrText = sanitized
                            sanitized.toFloatOrNull()?.let { parsed ->
                                if (parsed in 0.00001f..1.0f) onSetHyperparams(null, parsed, null)
                            }
                        },
                        onFocusChanged = { focused ->
                            lrFocused = focused
                            if (!focused) {
                                val clamped = (lrText.toFloatOrNull() ?: uiState.learningRate).coerceIn(0.00001f, 1.0f)
                                lrText = formatLearningRate(clamped)
                                onSetHyperparams(null, clamped, null)
                            }
                        },
                        isError = lrInvalid || (lrFocused && lrText.isEmpty()),
                        isFocused = lrFocused,
                        enabled = !uiState.isTraining,
                        keyboardType = KeyboardType.Decimal,
                        placeholder = "0.08",
                        testTag = "input_learning_rate",
                        onDone = { focusManager.clearFocus() },
                        modifier = Modifier.weight(1f)
                    )

                    CompactHyperparamTile(
                        label = "Batch",
                        rangeHint = "1-512",
                        presets = listOf(4, 8, 16, 32, 64),
                        presetLabel = { it.toString() },
                        isPresetSelected = { it == uiState.batchSize },
                        onSelectPreset = { bs ->
                            batchText = bs.toString()
                            onSetHyperparams(null, null, bs)
                            focusManager.clearFocus()
                        },
                        textValue = batchText,
                        onTextChange = { raw ->
                            val filtered = raw.filter { it.isDigit() }.take(4)
                            batchText = filtered
                            filtered.toIntOrNull()?.let { parsed ->
                                if (parsed in 1..512) onSetHyperparams(null, null, parsed)
                            }
                        },
                        onFocusChanged = { focused ->
                            batchFocused = focused
                            if (!focused) {
                                val clamped = (batchText.toIntOrNull() ?: uiState.batchSize).coerceIn(1, 512)
                                batchText = clamped.toString()
                                onSetHyperparams(null, null, clamped)
                            }
                        },
                        isError = batchInvalid || (batchFocused && batchText.isEmpty()),
                        isFocused = batchFocused,
                        enabled = !uiState.isTraining,
                        keyboardType = KeyboardType.Number,
                        placeholder = "16",
                        testTag = "input_batch_size",
                        onDone = { focusManager.clearFocus() },
                        modifier = Modifier.weight(1f)
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // 3. Action Buttons: Start / Stop + Save Checkpoint
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (!uiState.isTraining) {
                Button(
                    onClick = {
                        focusManager.clearFocus()
                        val clampedEp = (epochsText.toIntOrNull() ?: uiState.epochs).coerceIn(1, 500)
                        val clampedLr = (lrText.toFloatOrNull() ?: uiState.learningRate).coerceIn(0.00001f, 1.0f)
                        val clampedBs = (batchText.toIntOrNull() ?: uiState.batchSize).coerceIn(1, 512)
                        epochsText = clampedEp.toString()
                        lrText = formatLearningRate(clampedLr)
                        batchText = clampedBs.toString()
                        onSetHyperparams(clampedEp, clampedLr, clampedBs)
                        onStartTraining()
                    },
                    enabled = uiState.selectedTrainingModel != null && uiState.selectedTrainModalityDataset != null,
                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                    shape = RoundedCornerShape(10.dp),
                    modifier = Modifier
                        .testTag("start_training_button")
                        .weight(1.4f)
                        .height(48.dp)
                ) {
                    Icon(imageVector = Icons.Default.PlayArrow, contentDescription = "Start")
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = "Train On-Device",
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold)
                    )
                }
            } else {
                Button(
                    onClick = onStopTraining,
                    colors = ButtonDefaults.buttonColors(containerColor = CrimsonAlert, contentColor = TextPrimary),
                    shape = RoundedCornerShape(10.dp),
                    modifier = Modifier
                        .testTag("stop_training_button")
                        .weight(1.4f)
                        .height(48.dp)
                ) {
                    Icon(imageVector = Icons.Default.Stop, contentDescription = "Stop")
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = "Stop Training",
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold)
                    )
                }
            }

            Button(
                onClick = onSaveCheckpoint,
                enabled = !uiState.isTraining,
                colors = ButtonDefaults.buttonColors(containerColor = ObsidianSurface, contentColor = TextPrimary),
                border = BorderStroke(1.dp, ObsidianBorder),
                shape = RoundedCornerShape(10.dp),
                modifier = Modifier
                    .testTag("save_checkpoint_button")
                    .weight(1f)
                    .height(48.dp)
            ) {
                Icon(imageVector = Icons.Default.BookmarkBorder, contentDescription = "Save Checkpoint")
                Spacer(modifier = Modifier.width(4.dp))
                Text("Checkpoint", style = MaterialTheme.typography.labelSmall)
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // 4. Live Canvas Training Telemetry Chart (with zero-vertical-space floating PNG export overlay)
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "LIVE SGD TELEMETRY",
                        style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                        color = TextPrimary
                    )

                    val latest = uiState.epochMetrics.lastOrNull()
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(modifier = Modifier.size(8.dp).clip(CircleShape).background(AmberXNNPACK))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text(
                            text = "Loss: ${if (latest != null) String.format(Locale.US, "%.3f", latest.loss) else "--"}",
                            style = MaterialTheme.typography.labelSmall,
                            color = AmberXNNPACK
                        )
                        Spacer(modifier = Modifier.width(10.dp))
                        Box(modifier = Modifier.size(8.dp).clip(CircleShape).background(EmeraldValid))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text(
                            text = "Acc: ${if (latest != null) String.format(Locale.US, "%.1f%%", latest.accuracy * 100) else "--"}",
                            style = MaterialTheme.typography.labelSmall,
                            color = EmeraldValid
                        )
                    }
                }

                Spacer(modifier = Modifier.height(6.dp))

                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(148.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(ObsidianVoid)
                        .border(1.dp, ObsidianSubtle, RoundedCornerShape(8.dp))
                        .padding(10.dp)
                ) {
                    if (uiState.epochMetrics.isEmpty()) {
                        Text(
                            text = "Press 'Train On-Device' to run Vulkan GPU / XNNPACK mini-batch SGD backpropagation and persist updated weights to the selected trainable .pte.",
                            style = MaterialTheme.typography.bodySmall,
                            color = TextMuted,
                            modifier = Modifier.align(Alignment.Center)
                        )
                    } else {
                        TrainingCurvesCanvas(
                            metrics = uiState.epochMetrics,
                            totalEpochs = uiState.epochs
                        )

                        // Zero-vertical-space floating PNG export pill inside telemetry canvas
                        Box(
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .testTag("export_telemetry_png_button")
                                .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                                .clickable { onExportTelemetryPng() },
                            contentAlignment = Alignment.TopEnd
                        ) {
                            Row(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(ObsidianSurface.copy(alpha = 0.88f))
                                    .border(1.dp, CyanVulkan.copy(alpha = 0.6f), RoundedCornerShape(6.dp))
                                    .padding(horizontal = 8.dp, vertical = 5.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(
                                    imageVector = Icons.Default.FileDownload,
                                    contentDescription = "Export Training Telemetry PNG",
                                    tint = CyanVulkan,
                                    modifier = Modifier.size(14.dp)
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text(
                                    text = "PNG",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                    color = CyanVulkan
                                )
                            }
                        }
                    }
                }

                if (uiState.epochMetrics.isNotEmpty()) {
                    val latestMetric = uiState.epochMetrics.last()
                    Spacer(modifier = Modifier.height(6.dp))
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(5.dp))
                                .background(ObsidianVoid)
                                .border(1.dp, ObsidianBorder, RoundedCornerShape(5.dp))
                                .padding(horizontal = 8.dp, vertical = 3.dp)
                        ) {
                            Text(
                                text = "Epoch ${latestMetric.epoch}/${uiState.epochs}",
                                style = MaterialTheme.typography.labelSmall,
                                color = TextSecondary
                            )
                        }
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(5.dp))
                                .background(ObsidianVoid)
                                .border(1.dp, ObsidianBorder, RoundedCornerShape(5.dp))
                                .padding(horizontal = 8.dp, vertical = 3.dp)
                        ) {
                            Text(
                                text = "${latestMetric.samplesPerSec.toInt()} samples/s",
                                style = MaterialTheme.typography.labelSmall,
                                color = CyanVulkan
                            )
                        }
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(5.dp))
                                .background(ObsidianVoid)
                                .border(
                                    1.dp,
                                    if (latestMetric.backend.contains("Vulkan")) CyanVulkan.copy(alpha = 0.45f) else ObsidianBorder,
                                    RoundedCornerShape(5.dp)
                                )
                                .padding(horizontal = 8.dp, vertical = 3.dp)
                        ) {
                            Text(
                                text = latestMetric.backend,
                                style = MaterialTheme.typography.labelSmall,
                                color = if (latestMetric.backend.contains("Vulkan")) EmeraldValid else TextSecondary
                            )
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // 5. Compact Validation Benchmark Card (Single Inline Controls Bar + KPI Row)
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            text = "VALIDATION BENCHMARK",
                            style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                            color = EmeraldValid
                        )
                        uiState.validationSummary?.let { valSummary ->
                            val passed = valSummary.accuracy >= cfg.valTargetAccuracy
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(if (passed) EmeraldValid.copy(alpha = 0.2f) else AmberXNNPACK.copy(alpha = 0.2f))
                                    .padding(horizontal = 6.dp, vertical = 2.dp)
                            ) {
                                Text(
                                    text = if (passed) "TARGET PASS" else "BELOW TARGET",
                                    style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp, fontWeight = FontWeight.Bold),
                                    color = if (passed) EmeraldValid else AmberXNNPACK
                                )
                            }
                        }
                    }

                    Button(
                        onClick = onRunValidation,
                        enabled = !uiState.isTraining && (uiState.selectedValModalityDataset != null || uiState.selectedTrainModalityDataset != null),
                        colors = ButtonDefaults.buttonColors(containerColor = EmeraldValid, contentColor = ObsidianVoid),
                        shape = RoundedCornerShape(8.dp),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                        modifier = Modifier
                            .testTag("run_validation_button")
                            .height(36.dp)
                    ) {
                        Icon(imageVector = Icons.Default.Assessment, contentDescription = "Evaluate", modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("Evaluate Set", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                    }
                }

                // Inline Validation Dataset + Target% + Samples Selector Bar
                var showValDsMenu by remember { mutableStateOf(false) }
                var showSamplesMenu by remember { mutableStateOf(false) }
                var showTargetMenu by remember { mutableStateOf(false) }
                val targetFocusRequester = remember { FocusRequester() }
                val targetPctParsed = targetAccText.toIntOrNull()
                val targetPctInvalid = targetAccText.isNotEmpty() && (targetPctParsed == null || targetPctParsed !in 5..100)

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    CompactDropdownPill(
                        label = "Val",
                        value = uiState.selectedValModalityDataset?.let { ds ->
                            "${ds.displayName} (${ds.kind.badge})"
                        } ?: when (cfg.taskType) {
                            ModelTaskType.IMAGE_VISION -> "Pick Image Set"
                            ModelTaskType.AUDIO_SPECTRUM -> "Pick Audio Set"
                            else -> "Select"
                        },
                        accent = EmeraldValid,
                        enabled = !uiState.isTraining,
                        expanded = showValDsMenu,
                        onExpandChange = { showValDsMenu = it }
                    ) {
                        if (cfg.taskType == ModelTaskType.IMAGE_VISION) {
                            DropdownMenuItem(
                                text = { Text("+ Pick Validation Images", color = CyanVulkan, fontWeight = FontWeight.Bold) },
                                onClick = {
                                    showValDsMenu = false
                                    launchMediaImport("val", isImage = true)
                                }
                            )
                            DropdownMenuItem(
                                text = { Text("+ Import Validation Folder", color = EmeraldValid, fontWeight = FontWeight.Bold) },
                                onClick = {
                                    showValDsMenu = false
                                    launchFolderImport("val", isImage = true)
                                }
                            )
                            if (filteredDatasets.isNotEmpty()) HorizontalDivider(color = ObsidianBorder)
                        } else if (cfg.taskType == ModelTaskType.AUDIO_SPECTRUM) {
                            DropdownMenuItem(
                                text = { Text("+ Pick Validation Audio", color = AmberXNNPACK, fontWeight = FontWeight.Bold) },
                                onClick = {
                                    showValDsMenu = false
                                    launchMediaImport("val", isImage = false)
                                }
                            )
                            DropdownMenuItem(
                                text = { Text("+ Import Validation Folder", color = EmeraldValid, fontWeight = FontWeight.Bold) },
                                onClick = {
                                    showValDsMenu = false
                                    launchFolderImport("val", isImage = false)
                                }
                            )
                            if (filteredDatasets.isNotEmpty()) HorizontalDivider(color = ObsidianBorder)
                        }

                        filteredDatasets.forEach { ds ->
                            val isSel = ds.id == uiState.selectedValModalityDataset?.id
                            val isNativeModality = ds.kind.taskType == cfg.taskType
                            DropdownMenuItem(
                                text = {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                                    ) {
                                        DatasetKindTag(ds.kind.badge, isNativeModality)
                                        Column {
                                            Text(
                                                text = ds.displayName,
                                                color = when {
                                                    isSel -> EmeraldValid
                                                    isNativeModality -> TextPrimary
                                                    else -> TextMuted
                                                },
                                                fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                            )
                                            Text(
                                                text = ds.summary,
                                                style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                                                color = TextMuted
                                            )
                                        }
                                    }
                                },
                                onClick = {
                                    showValDsMenu = false
                                    onSelectValModalityDataset(ds)
                                }
                            )
                        }
                    }

                    if (cfg.taskType == ModelTaskType.IMAGE_VISION || cfg.taskType == ModelTaskType.AUDIO_SPECTRUM) {
                        val isImgTask = cfg.taskType == ModelTaskType.IMAGE_VISION
                        InlineActionPill(
                            text = if (isImgTask) "+ Val Imgs" else "+ Val Aud",
                            icon = if (isImgTask) Icons.Default.AddPhotoAlternate else Icons.Default.AudioFile,
                            accent = if (isImgTask) CyanVulkan else AmberXNNPACK,
                            enabled = !uiState.isTraining,
                            testTag = "import_val_media_button",
                            onClick = { launchMediaImport("val", isImage = isImgTask) }
                        )
                    }

                    // Inline Target% Input + Presets Dropdown
                    Box {
                        Row(
                            modifier = Modifier
                                .defaultMinSize(minHeight = 36.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .background(ObsidianElevated)
                                .border(
                                    1.dp,
                                    if (targetPctInvalid || (targetAccFocused && targetAccText.isEmpty())) CrimsonAlert else ObsidianBorder,
                                    RoundedCornerShape(8.dp)
                                )
                                .padding(start = 8.dp, end = 4.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(text = "Target%:", style = MaterialTheme.typography.labelSmall, color = TextSecondary)
                            Spacer(modifier = Modifier.width(4.dp))
                            Box(
                                modifier = Modifier
                                    .width(44.dp)
                                    .height(28.dp)
                                    .clip(RoundedCornerShape(5.dp))
                                    .background(ObsidianVoid)
                                    .clickable(enabled = !uiState.isTraining) { targetFocusRequester.requestFocus() },
                                contentAlignment = Alignment.Center
                            ) {
                                BasicTextField(
                                    value = targetAccText,
                                    onValueChange = { raw ->
                                        val filtered = raw.filter { it.isDigit() }.take(3)
                                        targetAccText = filtered
                                        filtered.toIntOrNull()?.let { parsed ->
                                            if (parsed in 5..100) {
                                                onUpdateConfig { cur -> cur.copy(valTargetAccuracy = parsed / 100f) }
                                            }
                                        }
                                    },
                                    enabled = !uiState.isTraining,
                                    singleLine = true,
                                    textStyle = MaterialTheme.typography.labelSmall.copy(
                                        fontFamily = FontFamily.Monospace,
                                        fontWeight = FontWeight.Bold,
                                        textAlign = TextAlign.Center,
                                        color = EmeraldValid
                                    ),
                                    cursorBrush = SolidColor(CyanVulkan),
                                    keyboardOptions = KeyboardOptions(
                                        keyboardType = KeyboardType.Number,
                                        imeAction = ImeAction.Done
                                    ),
                                    keyboardActions = KeyboardActions(onDone = { focusManager.clearFocus() }),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .focusRequester(targetFocusRequester)
                                        .onFocusChanged { focusState ->
                                            val focused = focusState.isFocused
                                            targetAccFocused = focused
                                            if (!focused) {
                                                val clamped = (targetAccText.toIntOrNull() ?: (cfg.valTargetAccuracy * 100f).roundToInt()).coerceIn(5, 100)
                                                targetAccText = clamped.toString()
                                                onUpdateConfig { cur -> cur.copy(valTargetAccuracy = clamped / 100f) }
                                            }
                                        }
                                        .testTag("input_val_target_acc")
                                )
                            }
                            Icon(
                                imageVector = Icons.Default.ArrowDropDown,
                                contentDescription = "Target Presets",
                                tint = TextSecondary,
                                modifier = Modifier
                                    .size(22.dp)
                                    .clickable(enabled = !uiState.isTraining) { showTargetMenu = true }
                            )
                        }

                        DropdownMenu(
                            expanded = showTargetMenu,
                            onDismissRequest = { showTargetMenu = false },
                            containerColor = ObsidianElevated
                        ) {
                            listOf(70, 80, 90, 95).forEach { pct ->
                                DropdownMenuItem(
                                    text = {
                                        Text(
                                            text = "$pct%",
                                            color = if ((cfg.valTargetAccuracy * 100f).roundToInt() == pct) EmeraldValid else TextPrimary
                                        )
                                    },
                                    onClick = {
                                        showTargetMenu = false
                                        targetAccText = pct.toString()
                                        onUpdateConfig { cur -> cur.copy(valTargetAccuracy = pct / 100f) }
                                        focusManager.clearFocus()
                                    }
                                )
                            }
                        }
                    }

                    CompactDropdownPill(
                        label = "Samples",
                        value = if (cfg.maxEvalSamples == 0) "All" else "${cfg.maxEvalSamples}",
                        accent = CyanVulkan,
                        enabled = !uiState.isTraining,
                        expanded = showSamplesMenu,
                        onExpandChange = { showSamplesMenu = it }
                    ) {
                        listOf(0 to "All", 50 to "50", 200 to "200", 500 to "500").forEach { (limitVal, lbl) ->
                            val isSel = cfg.maxEvalSamples == limitVal
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = lbl,
                                        color = if (isSel) CyanVulkan else TextPrimary,
                                        fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                    )
                                },
                                onClick = {
                                    showSamplesMenu = false
                                    onUpdateConfig { cur -> cur.copy(maxEvalSamples = limitVal) }
                                }
                            )
                        }
                    }
                }

                uiState.validationSummary?.let { valSummary ->
                    val passed = valSummary.accuracy >= cfg.valTargetAccuracy
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        ValKpiCard(
                            title = "Acc (${valSummary.evaluatedSamples})",
                            value = "${String.format(Locale.US, "%.1f", valSummary.accuracy * 100)}%",
                            accent = if (passed) EmeraldValid else AmberXNNPACK,
                            modifier = Modifier.weight(1f)
                        )
                        ValKpiCard(
                            title = "Avg Loss",
                            value = String.format(Locale.US, "%.3f", valSummary.averageLoss),
                            accent = AmberXNNPACK,
                            modifier = Modifier.weight(1f)
                        )
                        ValKpiCard(
                            title = "Latency",
                            value = "${String.format(Locale.US, "%.2f", valSummary.avgLatencyMs)} ms",
                            accent = CyanVulkan,
                            modifier = Modifier.weight(1f)
                        )
                    }
                } ?: run {
                    val valHint = when (cfg.taskType) {
                        ModelTaskType.IMAGE_VISION -> "Select or import a validation image set & tap 'Evaluate Set' to benchmark accuracy and latency."
                        ModelTaskType.AUDIO_SPECTRUM -> "Select or import validation audio clips & tap 'Evaluate Set' to benchmark accuracy and latency."
                        ModelTaskType.TEXT_GENERATION -> "Select a validation sequence corpus & tap 'Evaluate Set' to benchmark perplexity and latency."
                        ModelTaskType.TABULAR_CLASSIFICATION -> "Select validation CSV & tap 'Evaluate Set' to benchmark accuracy, loss, and latency."
                    }
                    Text(
                        text = valHint,
                        style = MaterialTheme.typography.labelSmall,
                        color = TextMuted
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(78.dp))
    }

    pendingImport?.let { importReq ->
        val existingMatching = remember(uiState.modalityDatasets, importReq.isImage) {
            uiState.modalityDatasets.filter {
                if (importReq.isImage) it.isImage else it.isAudio
            }
        }
        val defaultDsName = remember(importReq) {
            val currentSel = if (importReq.assignTarget == "val") {
                uiState.selectedValModalityDataset
            } else {
                uiState.selectedTrainModalityDataset
            }
            if (currentSel != null && ((importReq.isImage && currentSel.isImage) || (!importReq.isImage && currentSel.isAudio)) && currentSel.rootFile.isDirectory) {
                currentSel.displayName
            } else {
                val base = if (importReq.isImage) "image" else "audio"
                if (importReq.assignTarget == "val") "${base}_val" else "${base}_train"
            }
        }
        val defaultCls = remember(importReq, cfg.classLabels) {
            cfg.classLabels.firstOrNull()?.takeIf { it.isNotBlank() } ?: "class_0"
        }

        var datasetName by remember(importReq) { mutableStateOf(defaultDsName) }
        var classLabel by remember(importReq) { mutableStateOf(defaultCls) }
        val suggestedClasses = remember(cfg.classLabels, existingMatching, datasetName) {
            val fromDs = existingMatching.find { it.displayName == datasetName }?.classLabels.orEmpty()
            (cfg.classLabels + fromDs + listOf("class_0", "class_1"))
                .filter { it.isNotBlank() }
                .distinct()
                .take(8)
        }

        AlertDialog(
            onDismissRequest = { pendingImport = null },
            containerColor = ObsidianSurface,
            title = {
                Text(
                    text = when {
                        importReq.treeUri != null && importReq.isImage -> "Import Image Dataset Folder"
                        importReq.treeUri != null -> "Import Audio Dataset Folder"
                        importReq.isImage -> "Import ${importReq.uris.size} Images"
                        else -> "Import ${importReq.uris.size} Audio Clips"
                    },
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                    color = TextPrimary
                )
            },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(
                        text = if (importReq.treeUri != null) {
                            "Subfolders in the chosen directory become class labels automatically. Loose files use the fallback class below."
                        } else {
                            "Saved to /datasets/<dataset>/<class>/ so you can add multiple classes to the same dataset."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = TextSecondary
                    )

                    OutlinedTextField(
                        value = datasetName,
                        onValueChange = { datasetName = it },
                        label = { Text("Dataset Name", style = MaterialTheme.typography.labelSmall) },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = CyanVulkan,
                            unfocusedBorderColor = ObsidianBorder,
                            focusedTextColor = TextPrimary,
                            unfocusedTextColor = TextPrimary
                        ),
                        modifier = Modifier.fillMaxWidth()
                    )

                    if (existingMatching.isNotEmpty()) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            existingMatching.filter { it.rootFile.isDirectory }.forEach { ds ->
                                val isSel = datasetName == ds.displayName
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .background(if (isSel) CyanVulkan.copy(alpha = 0.2f) else ObsidianElevated)
                                        .border(1.dp, if (isSel) CyanVulkan else ObsidianBorder, RoundedCornerShape(6.dp))
                                        .clickable { datasetName = ds.displayName }
                                        .padding(horizontal = 8.dp, vertical = 4.dp)
                                ) {
                                    Text(
                                        text = ds.displayName,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = if (isSel) CyanVulkan else TextSecondary
                                    )
                                }
                            }
                        }
                    }

                    OutlinedTextField(
                        value = classLabel,
                        onValueChange = { classLabel = it },
                        label = {
                            Text(
                                text = if (importReq.treeUri != null) "Fallback Class Label" else "Class Label",
                                style = MaterialTheme.typography.labelSmall
                            )
                        },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = EmeraldValid,
                            unfocusedBorderColor = ObsidianBorder,
                            focusedTextColor = TextPrimary,
                            unfocusedTextColor = TextPrimary
                        ),
                        modifier = Modifier.fillMaxWidth()
                    )

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        suggestedClasses.forEach { cls ->
                            val isSel = classLabel == cls
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(if (isSel) EmeraldValid.copy(alpha = 0.2f) else ObsidianElevated)
                                    .border(1.dp, if (isSel) EmeraldValid else ObsidianBorder, RoundedCornerShape(6.dp))
                                    .clickable { classLabel = cls }
                                    .padding(horizontal = 8.dp, vertical = 4.dp)
                            ) {
                                Text(
                                    text = cls,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (isSel) EmeraldValid else TextSecondary
                                )
                            }
                        }
                    }
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        val target = importReq.assignTarget
                        val isImg = importReq.isImage
                        val tree = importReq.treeUri
                        val uris = importReq.uris
                        val finalDs = datasetName.ifBlank { if (isImg) "image_train" else "audio_train" }
                        val finalCls = classLabel.ifBlank { "class_0" }
                        pendingImport = null
                        if (tree != null) {
                            onImportFolderTree(tree, finalDs, finalCls, isImg, target)
                        } else {
                            onImportMediaUris(uris, finalDs, finalCls, isImg, target)
                        }
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid)
                ) {
                    Text("Import", fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = { pendingImport = null }) {
                    Text("Cancel", color = TextSecondary)
                }
            }
        )
    }
}

@Composable
private fun DatasetKindTag(badge: String, emphasized: Boolean) {
    val accent = when {
        badge.startsWith("IMG") -> CyanVulkan
        badge.startsWith("AUD") -> AmberXNNPACK
        badge == "TXT" -> PurpleTorch
        else -> EmeraldValid
    }
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(4.dp))
            .background(if (emphasized) accent.copy(alpha = 0.18f) else ObsidianVoid)
            .border(1.dp, if (emphasized) accent.copy(alpha = 0.6f) else ObsidianBorder, RoundedCornerShape(4.dp))
            .padding(horizontal = 5.dp, vertical = 2.dp)
    ) {
        Text(
            text = badge,
            style = MaterialTheme.typography.labelSmall.copy(fontSize = 9.sp, fontWeight = FontWeight.Bold),
            color = if (emphasized) accent else TextMuted
        )
    }
}

@Composable
private fun InlineActionPill(
    text: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    accent: Color,
    enabled: Boolean,
    testTag: String,
    onClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .testTag(testTag)
            .defaultMinSize(minHeight = 36.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(accent.copy(alpha = 0.14f))
            .border(1.dp, accent.copy(alpha = 0.55f), RoundedCornerShape(8.dp))
            .clickable(enabled = enabled) { onClick() }
            .padding(horizontal = 9.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = text,
            tint = if (enabled) accent else TextMuted,
            modifier = Modifier.size(15.dp)
        )
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
            color = if (enabled) accent else TextMuted,
            maxLines = 1
        )
    }
}

@Composable
private fun CompactDropdownPill(
    label: String,
    value: String,
    accent: Color,
    enabled: Boolean,
    expanded: Boolean,
    onExpandChange: (Boolean) -> Unit,
    menuContent: @Composable () -> Unit
) {
    Box {
        Row(
            modifier = Modifier
                .defaultMinSize(minHeight = 36.dp)
                .clip(RoundedCornerShape(8.dp))
                .background(ObsidianElevated)
                .border(1.dp, accent.copy(alpha = 0.45f), RoundedCornerShape(8.dp))
                .clickable(enabled = enabled) { onExpandChange(true) }
                .padding(start = 10.dp, end = 6.dp, top = 6.dp, bottom = 6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "$label:",
                style = MaterialTheme.typography.labelSmall,
                color = TextSecondary
            )
            Spacer(modifier = Modifier.width(4.dp))
            Text(
                text = value,
                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                color = accent,
                maxLines = 1
            )
            Icon(
                imageVector = Icons.Default.ArrowDropDown,
                contentDescription = "Select $label",
                tint = accent,
                modifier = Modifier.size(18.dp)
            )
        }

        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { onExpandChange(false) },
            containerColor = ObsidianElevated
        ) {
            menuContent()
        }
    }
}

@Composable
private fun ValKpiCard(title: String, value: String, accent: Color, modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(ObsidianVoid)
            .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
            .padding(horizontal = 8.dp, vertical = 7.dp),
        contentAlignment = Alignment.Center
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(text = title, style = MaterialTheme.typography.labelSmall, color = TextMuted)
            Text(text = value, style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.Bold), color = accent)
        }
    }
}

@Composable
private fun TrainingCurvesCanvas(metrics: List<EpochMetric>, totalEpochs: Int) {
    Canvas(modifier = Modifier.fillMaxSize()) {
        val w = size.width
        val h = size.height

        val gridLines = 4
        for (i in 0..gridLines) {
            val y = (h / gridLines) * i
            drawLine(
                color = Color(0xFF1E2633),
                start = Offset(0f, y),
                end = Offset(w, y),
                strokeWidth = 1f
            )
        }

        if (metrics.isEmpty()) return@Canvas

        val maxLoss = maxOf(1.5f, metrics.maxOfOrNull { it.loss } ?: 1.5f)
        val n = maxOf(totalEpochs, metrics.size)
        val xStep = w / maxOf(1, n - 1)

        val lossPath = Path()
        val accPath = Path()

        metrics.forEachIndexed { i, m ->
            val x = if (metrics.size == 1 && n == 1) w / 2f else i * xStep
            val normLoss = (m.loss / maxLoss).coerceIn(0f, 1f)
            val yLoss = h - (normLoss * (h - 10f)) - 5f
            val yAcc = h - (m.accuracy.coerceIn(0f, 1f) * (h - 10f)) - 5f

            if (i == 0) {
                lossPath.moveTo(x, yLoss)
                accPath.moveTo(x, yAcc)
            } else {
                lossPath.lineTo(x, yLoss)
                accPath.lineTo(x, yAcc)
            }

            drawCircle(color = AmberXNNPACK, radius = 3.5f, center = Offset(x, yLoss))
            drawCircle(color = EmeraldValid, radius = 3.5f, center = Offset(x, yAcc))
        }

        if (metrics.size > 1) {
            drawPath(lossPath, color = AmberXNNPACK, style = Stroke(width = 3f))
            drawPath(accPath, color = EmeraldValid, style = Stroke(width = 3f))
        }
    }
}

@Composable
private fun <T> CompactHyperparamTile(
    label: String,
    rangeHint: String,
    presets: List<T>,
    presetLabel: (T) -> String,
    isPresetSelected: (T) -> Boolean,
    onSelectPreset: (T) -> Unit,
    textValue: String,
    onTextChange: (String) -> Unit,
    onFocusChanged: (Boolean) -> Unit,
    isError: Boolean,
    isFocused: Boolean,
    enabled: Boolean,
    keyboardType: KeyboardType,
    placeholder: String,
    testTag: String,
    onDone: () -> Unit,
    modifier: Modifier = Modifier
) {
    val fieldFocusRequester = remember { FocusRequester() }
    var showPresetsMenu by remember { mutableStateOf(false) }
    val borderColor = when {
        isError -> CrimsonAlert
        isFocused -> CyanVulkan
        else -> ObsidianBorder
    }

    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.spacedBy(3.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                color = TextPrimary
            )
            Text(
                text = rangeHint,
                style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                color = if (isError) CrimsonAlert else TextMuted
            )
        }

        Box {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(38.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(ObsidianVoid)
                    .border(1.dp, borderColor, RoundedCornerShape(8.dp))
                    .padding(start = 8.dp, end = 2.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .clickable(enabled = enabled) { fieldFocusRequester.requestFocus() },
                    contentAlignment = Alignment.CenterStart
                ) {
                    BasicTextField(
                        value = textValue,
                        onValueChange = onTextChange,
                        enabled = enabled,
                        singleLine = true,
                        textStyle = MaterialTheme.typography.labelMedium.copy(
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                            color = if (enabled) TextPrimary else TextMuted
                        ),
                        cursorBrush = SolidColor(CyanVulkan),
                        keyboardOptions = KeyboardOptions(
                            keyboardType = keyboardType,
                            imeAction = ImeAction.Done
                        ),
                        keyboardActions = KeyboardActions(onDone = { onDone() }),
                        modifier = Modifier
                            .fillMaxWidth()
                            .focusRequester(fieldFocusRequester)
                            .onFocusChanged { onFocusChanged(it.isFocused) }
                            .testTag(testTag),
                        decorationBox = { innerTextField ->
                            if (textValue.isEmpty()) {
                                Text(
                                    text = placeholder,
                                    style = MaterialTheme.typography.labelMedium.copy(
                                        fontFamily = FontFamily.Monospace
                                    ),
                                    color = TextMuted
                                )
                            }
                            innerTextField()
                        }
                    )
                }

                Box(
                    modifier = Modifier
                        .size(28.dp)
                        .clip(RoundedCornerShape(6.dp))
                        .clickable(enabled = enabled) { showPresetsMenu = true },
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Default.ArrowDropDown,
                        contentDescription = "$label presets",
                        tint = CyanVulkan,
                        modifier = Modifier.size(18.dp)
                    )
                }
            }

            DropdownMenu(
                expanded = showPresetsMenu,
                onDismissRequest = { showPresetsMenu = false },
                containerColor = ObsidianElevated
            ) {
                presets.forEach { preset ->
                    val isSel = isPresetSelected(preset)
                    DropdownMenuItem(
                        text = {
                            Text(
                                text = presetLabel(preset),
                                fontFamily = FontFamily.Monospace,
                                color = if (isSel) CyanVulkan else TextPrimary,
                                fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                            )
                        },
                        onClick = {
                            showPresetsMenu = false
                            onSelectPreset(preset)
                        }
                    )
                }
            }
        }
    }
}

private fun sanitizeDecimalInput(raw: String): String {
    val sb = StringBuilder()
    var seenDot = false
    for (ch in raw) {
        if (ch.isDigit()) {
            sb.append(ch)
        } else if (ch == '.' && !seenDot) {
            seenDot = true
            sb.append(ch)
        }
        if (sb.length >= 8) break
    }
    return sb.toString()
}

private fun formatLearningRate(value: Float): String {
    val bd = BigDecimal.valueOf(value.toDouble())
        .setScale(5, RoundingMode.HALF_UP)
    return if (bd.compareTo(BigDecimal.ZERO) == 0) {
        "0"
    } else {
        bd.stripTrailingZeros().toPlainString()
    }
}
