package com.example.ui.screens

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.net.Uri
import android.util.Log
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddPhotoAlternate
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.AudioFile
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.CreateNewFolder
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.ExpandLess
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.engine.CharSequenceCodec
import com.example.engine.ModalityDataset
import com.example.engine.ModalityDatasetCodec
import com.example.engine.ModelTaskType
import com.example.engine.PipelineConfig
import com.example.engine.SequenceEncodingMode
import com.example.engine.TensorDtype
import com.example.ui.ExecuLabUiState
import com.example.ui.InferenceInputMode
import com.example.ui.InspectorSheetType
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
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.sqrt

private data class PendingInfBatchImport(
    val isImage: Boolean,
    val uris: List<Uri> = emptyList(),
    val treeUri: Uri? = null
)

@Composable
fun InferenceScreen(
    uiState: ExecuLabUiState,
    onSelectModel: (WorkspaceFile) -> Unit,
    onSelectConfig: (WorkspaceFile) -> Unit,
    onUpdateConfig: ((PipelineConfig) -> PipelineConfig) -> Unit,
    onSaveConfig: () -> Unit,
    onSetInputMode: (InferenceInputMode) -> Unit,
    onUpdatePromptSeed: (String) -> Unit,
    onSetTemperature: (Float) -> Unit,
    onSetMaxChars: (Int) -> Unit,
    onStartTextGeneration: () -> Unit,
    onStepTextGeneration: () -> Unit,
    onStopTextGeneration: () -> Unit,
    onUpdateManualInput: (Int, Float) -> Unit,
    onRunManualInference: () -> Unit,
    onSetManualInputsBulk: (List<Float>) -> Unit = {},
    onFillManualInputs: (Float?, Boolean) -> Unit = { _, _ -> },
    onApplyModelSpec: (List<Int>, TensorDtype, Int, String, Boolean, List<String>) -> Unit = { _, _, _, _, _, _ -> },
    onAutoDetectVocab: (Boolean) -> Unit = {},
    onSelectInferenceBatchDataset: (ModalityDataset) -> Unit,
    onRunModalityBatchInference: (ModalityDataset) -> Unit,
    onImportMediaUris: (List<Uri>, String, String, Boolean, String) -> Unit,
    onImportFolderTree: (Uri, String, String, Boolean, String) -> Unit,
    onPickInferenceImageUri: (Uri) -> Unit,
    onPickInferenceAudioUri: (Uri) -> Unit,
    onRunSampleFromDataset: (ModalityDataset, Int) -> Unit,
    onFeedSensorTensor: (FloatArray) -> Unit,
    onAudioBandsUpdated: (FloatArray) -> Unit,
    onOpenInspector: (InspectorSheetType) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cfg = uiState.activeConfig
    val filteredDatasets = remember(uiState.modalityDatasets, cfg.taskType) {
        ModalityDatasetCodec.filterForTask(uiState.modalityDatasets, cfg.taskType)
    }

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    var hasAudioPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        )
    }
    var cameraError by remember { mutableStateOf<String?>(null) }
    var audioError by remember { mutableStateOf<String?>(null) }
    var visionSourceMode by remember { mutableStateOf("auto") } // "auto" (live cam if permitted), "image"
    var audioSourceMode by remember { mutableStateOf("file") } // "file" or "mic"
    var sampleCycleIdx by remember { mutableIntStateOf(0) }
    var pendingBatchImport by remember { mutableStateOf<PendingInfBatchImport?>(null) }
    var batchFolderExpectsImage by remember { mutableStateOf(true) }
    var showModelSpecDialog by remember { mutableStateOf(false) }
    var showBulkTensorDialog by remember { mutableStateOf(false) }
    var showCustomRangeDialog by remember { mutableStateOf(false) }

    val latestFeedSensor by rememberUpdatedState(onFeedSensorTensor)
    val latestAudioCallback by rememberUpdatedState(onAudioBandsUpdated)
    val latestAudioGain by rememberUpdatedState(cfg.audioGain)

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        if (granted) {
            cameraError = null
            visionSourceMode = "camera"
        } else {
            cameraError = "Camera permission denied."
        }
    }

    val audioLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasAudioPermission = granted
        if (granted) {
            audioError = null
            audioSourceMode = "mic"
        } else {
            audioError = "Microphone permission denied."
        }
    }

    // Zero-permission Photo Picker for single-image inference (Google Play Policy compliant)
    val photoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        if (uri != null) {
            cameraError = null
            visionSourceMode = "image"
            onPickInferenceImageUri(uri)
        }
    }

    // Zero-permission Audio file picker for single-clip inference
    val audioFilePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            audioError = null
            audioSourceMode = "file"
            onPickInferenceAudioUri(uri)
        }
    }

    // Multi-file & folder dataset importers for batch profiler
    val batchMultiPhotoLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 40)
    ) { uris ->
        if (uris.isNotEmpty()) {
            pendingBatchImport = PendingInfBatchImport(isImage = true, uris = uris)
        }
    }

    val batchMultiAudioLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenMultipleDocuments()
    ) { uris ->
        if (uris.isNotEmpty()) {
            pendingBatchImport = PendingInfBatchImport(isImage = false, uris = uris)
        }
    }

    val batchFolderLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocumentTree()
    ) { treeUri ->
        if (treeUri != null) {
            pendingBatchImport = PendingInfBatchImport(isImage = batchFolderExpectsImage, treeUri = treeUri)
        }
    }

    // Real AudioRecord PCM capture when user activates Live Mic source
    LaunchedEffect(uiState.inputMode, audioSourceMode, hasAudioPermission, cfg.audioSampleRateHz, cfg.audioFrameSize) {
        if (uiState.inputMode != InferenceInputMode.AUDIO || audioSourceMode != "mic" || !hasAudioPermission) {
            return@LaunchedEffect
        }
        audioError = null
        withContext(Dispatchers.IO) {
            val requestedRate = cfg.audioSampleRateHz
            var sampleRate = requestedRate
            var minBuf = AudioRecord.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            if (minBuf <= 0 && sampleRate != 16000) {
                sampleRate = 16000
                minBuf = AudioRecord.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT
                )
            }
            if (minBuf <= 0) {
                audioError = "AudioRecord unavailable on this hardware configuration."
                return@withContext
            }

            val frameSize = cfg.audioFrameSize.coerceIn(256, 4096)
            var recorder: AudioRecord? = null
            try {
                @SuppressLint("MissingPermission")
                val rec = AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    maxOf(minBuf, frameSize * 2)
                )
                if (rec.state != AudioRecord.STATE_INITIALIZED) {
                    audioError = "Microphone failed to initialize (AudioRecord uninitialized)."
                    rec.release()
                    return@withContext
                }
                recorder = rec
                rec.startRecording()
                val buffer = ShortArray(frameSize)
                var lastEmit = 0L

                while (isActive) {
                    val read = rec.read(buffer, 0, buffer.size)
                    if (read > 0) {
                        val now = System.currentTimeMillis()
                        if (now - lastEmit >= 220L) {
                            lastEmit = now
                            val bands = ModalityDatasetCodec.computeAudioBands(buffer, read, latestAudioGain)
                            withContext(Dispatchers.Main) {
                                latestAudioCallback(bands)
                            }
                        }
                    }
                }
            } catch (e: SecurityException) {
                audioError = "Microphone permission revoked: ${e.localizedMessage}"
            } catch (e: Exception) {
                audioError = "Audio capture unavailable: ${e.localizedMessage}"
            } finally {
                try {
                    recorder?.stop()
                } catch (_: Exception) {
                }
                try {
                    recorder?.release()
                } catch (_: Exception) {
                }
            }
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 14.dp)
    ) {
        // Model & Config Compact Dropdown Selector Dock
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
                val meta = uiState.inspectedBinaryMetadata
                val activeShapeLabel = cfg.effectiveInputShapeLabel(meta)
                val activeOutLabel = if (meta != null && !meta.hasKnownDims && cfg.outputDim <= 0) {
                    "Dyn"
                } else {
                    cfg.effectiveOutputDim(meta).toString()
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "EXECUTORCH INFERENCE",
                            style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                            color = CyanVulkan
                        )
                        Text(
                            text = "${cfg.taskType.label} • ${cfg.architecture} • $activeShapeLabel → $activeOutLabel • ${cfg.inputDtype.label}",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextMuted
                        )
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                        Box(
                            modifier = Modifier
                                .testTag("open_model_spec_button")
                                .defaultMinSize(minHeight = 36.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .background(ObsidianElevated)
                                .border(1.dp, CyanVulkan.copy(alpha = 0.55f), RoundedCornerShape(8.dp))
                                .clickable(enabled = !uiState.isTraining) { showModelSpecDialog = true }
                                .padding(horizontal = 9.dp, vertical = 6.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Icon(
                                    imageVector = Icons.Default.Tune,
                                    contentDescription = "Configure Model Spec",
                                    tint = CyanVulkan,
                                    modifier = Modifier.size(14.dp)
                                )
                                Spacer(modifier = Modifier.width(4.dp))
                                Text(
                                    text = "Spec",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                    color = CyanVulkan
                                )
                            }
                        }

                        Box(
                            modifier = Modifier
                                .testTag("save_inference_config_button")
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
                }

                // Single horizontal-scroll selector strip with DropdownMenu pickers
                var showModelMenu by remember { mutableStateOf(false) }
                var showCfgMenu by remember { mutableStateOf(false) }
                var showTaskMenu by remember { mutableStateOf(false) }

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    InfDropdownPill(
                        label = "Model",
                        value = uiState.selectedInferenceModel?.name ?: "Select",
                        accent = CyanVulkan,
                        enabled = uiState.modelsList.isNotEmpty(),
                        expanded = showModelMenu,
                        onExpandChange = { showModelMenu = it }
                    ) {
                        uiState.modelsList.forEach { model ->
                            val isSel = model == uiState.selectedInferenceModel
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
                                    onSelectModel(model)
                                }
                            )
                        }
                    }

                    if (uiState.configsList.isNotEmpty()) {
                        InfDropdownPill(
                            label = "Cfg",
                            value = uiState.selectedConfigFile?.name ?: "Config",
                            accent = PurpleTorch,
                            enabled = true,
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

                    InfDropdownPill(
                        label = "Task",
                        value = cfg.taskType.label,
                        accent = AmberXNNPACK,
                        enabled = true,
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
                                }
                            )
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Config-Driven Input Mode Switcher
        val availableModes = remember(cfg, uiState.inspectedBinaryMetadata) {
            cfg.availableModes(uiState.inspectedBinaryMetadata)
        }
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            availableModes.forEach { mode ->
                val isSelected = uiState.inputMode == mode
                Box(
                    modifier = Modifier
                        .defaultMinSize(minHeight = 42.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (isSelected) CyanVulkan else ObsidianElevated)
                        .border(1.dp, if (isSelected) CyanVulkan else ObsidianBorder, RoundedCornerShape(8.dp))
                        .clickable { onSetInputMode(mode) }
                        .padding(vertical = 8.dp, horizontal = 12.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = mode.displayLabelFor(cfg.taskType),
                        style = MaterialTheme.typography.labelSmall.copy(
                            fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Normal
                        ),
                        maxLines = 1,
                        color = if (isSelected) ObsidianVoid else TextSecondary
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Input Content Card based on InputMode
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                when (uiState.inputMode) {
                    InferenceInputMode.TEXT_GENERATE -> {
                        val meta = uiState.inspectedBinaryMetadata
                        val spec = cfg.tokenizerSpec()
                        val effShape = cfg.effectiveInputShape(meta)
                        val useTokenIds = CharSequenceCodec.resolvedEncodingIsTokenIds(meta, spec, cfg.inputDtype, effShape)
                        val ctxLen = CharSequenceCodec.contextLengthFor(meta, spec, cfg.contextChars, effShape, cfg.inputDtype)
                        var showTokenizerPanel by remember { mutableStateOf(false) }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "SEQUENCE GENERATOR",
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                                color = CyanVulkan
                            )
                            Text(
                                text = "Ctx $ctxLen • ${if (useTokenIds) "IDs" else "1-Hot"} • V=${spec.vocabSize} • ${uiState.generatedCharsCount} tok",
                                style = MaterialTheme.typography.labelSmall,
                                color = EmeraldValid
                            )
                        }

                        if (meta != null && meta.hasKnownDims && meta.outputDim != spec.vocabSize) {
                            Spacer(modifier = Modifier.height(6.dp))
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(AmberXNNPACK.copy(alpha = 0.12f))
                                    .padding(horizontal = 8.dp, vertical = 6.dp),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    text = "Model outputs ${meta.outputDim} dims vs vocab=${spec.vocabSize}. Edit Tokenizer/Vocab or Spec.",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = AmberXNNPACK,
                                    modifier = Modifier.weight(1f)
                                )
                            }
                        }

                        Spacer(modifier = Modifier.height(6.dp))

                        // Expandable Tokenizer & Vocab Configurator
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .testTag("toggle_tokenizer_config")
                                .defaultMinSize(minHeight = 36.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .background(ObsidianElevated)
                                .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                                .clickable { showTokenizerPanel = !showTokenizerPanel }
                                .padding(horizontal = 10.dp, vertical = 6.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "Tokenizer & Vocab (${if (spec.isTokenList) "Token List" else "Char Set"} • ${SequenceEncodingMode.fromKey(cfg.sequenceEncoding).label})",
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                color = TextPrimary
                            )
                            Icon(
                                imageVector = if (showTokenizerPanel) Icons.Default.ExpandLess else Icons.Default.ExpandMore,
                                contentDescription = "Toggle Tokenizer Configuration",
                                tint = CyanVulkan,
                                modifier = Modifier.size(18.dp)
                            )
                        }

                        if (showTokenizerPanel) {
                            var isTokenListUi by remember(cfg.vocabTokens) { mutableStateOf(cfg.vocabTokens.isNotEmpty()) }
                            var vocabEditText by remember(cfg.vocab, cfg.vocabTokens, isTokenListUi) {
                                mutableStateOf(
                                    if (isTokenListUi) {
                                        cfg.vocabTokens.joinToString(", ") { CharSequenceCodec.escapeVocabForDisplay(it) }
                                    } else {
                                        CharSequenceCodec.escapeVocabForDisplay(cfg.effectiveVocab)
                                    }
                                )
                            }
                            var ctxEditText by remember(ctxLen) { mutableStateOf(ctxLen.toString()) }

                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(top = 6.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(ObsidianVoid)
                                    .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                                    .padding(10.dp),
                                verticalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .horizontalScroll(rememberScrollState()),
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text("Encoding:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                                    SequenceEncodingMode.entries.forEach { enc ->
                                        val isSel = SequenceEncodingMode.fromKey(cfg.sequenceEncoding) == enc
                                        Box(
                                            modifier = Modifier
                                                .defaultMinSize(minHeight = 28.dp)
                                                .clip(RoundedCornerShape(5.dp))
                                                .background(if (isSel) CyanVulkan else ObsidianElevated)
                                                .clickable {
                                                    onUpdateConfig { cur -> cur.copy(sequenceEncoding = enc.key) }
                                                }
                                                .padding(horizontal = 8.dp, vertical = 4.dp),
                                            contentAlignment = Alignment.Center
                                        ) {
                                            Text(enc.label, style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                        }
                                    }
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Mode:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                                    listOf(false to "Char Set", true to "Token List").forEach { (tokFlag, lbl) ->
                                        val isSel = isTokenListUi == tokFlag
                                        Box(
                                            modifier = Modifier
                                                .defaultMinSize(minHeight = 28.dp)
                                                .clip(RoundedCornerShape(5.dp))
                                                .background(if (isSel) PurpleTorch else ObsidianElevated)
                                                .clickable { isTokenListUi = tokFlag }
                                                .padding(horizontal = 8.dp, vertical = 4.dp),
                                            contentAlignment = Alignment.Center
                                        ) {
                                            Text(lbl, style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                        }
                                    }
                                }

                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    OutlinedTextField(
                                        value = ctxEditText,
                                        onValueChange = { ctxEditText = it.filter { ch -> ch.isDigit() } },
                                        label = { Text("Context Len", style = MaterialTheme.typography.labelSmall) },
                                        singleLine = true,
                                        colors = OutlinedTextFieldDefaults.colors(
                                            focusedBorderColor = CyanVulkan,
                                            unfocusedBorderColor = ObsidianBorder,
                                            focusedTextColor = TextPrimary,
                                            unfocusedTextColor = TextPrimary
                                        ),
                                        modifier = Modifier.weight(1f)
                                    )
                                    Button(
                                        onClick = {
                                            val newCtx = (ctxEditText.toIntOrNull() ?: ctxLen).coerceIn(1, 2048)
                                            onUpdateConfig { cur ->
                                                val s = cur.tokenizerSpec()
                                                val useIdsNow = CharSequenceCodec.resolvedEncodingIsTokenIds(meta, s, cur.inputDtype, cur.effectiveInputShape(meta))
                                                val nextInDim = if (useIdsNow) newCtx else newCtx * s.vocabSize
                                                cur.copy(
                                                    contextChars = newCtx,
                                                    inputDim = nextInDim,
                                                    inputShape = listOf(1, nextInDim)
                                                )
                                            }
                                        },
                                        colors = ButtonDefaults.buttonColors(containerColor = ObsidianElevated, contentColor = CyanVulkan),
                                        shape = RoundedCornerShape(8.dp),
                                        modifier = Modifier.height(44.dp)
                                    ) {
                                        Text("Set Ctx", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                    }
                                    Button(
                                        onClick = { onAutoDetectVocab(isTokenListUi) },
                                        colors = ButtonDefaults.buttonColors(containerColor = EmeraldValid.copy(alpha = 0.2f), contentColor = EmeraldValid),
                                        shape = RoundedCornerShape(8.dp),
                                        modifier = Modifier
                                            .testTag("detect_vocab_button")
                                            .height(44.dp)
                                    ) {
                                        Text("Detect Dataset", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                    }
                                }

                                OutlinedTextField(
                                    value = vocabEditText,
                                    onValueChange = { vocabEditText = it },
                                    label = {
                                        Text(
                                            if (isTokenListUi) "Token List (comma-separated)" else "Character Vocab (\\n \\t escaped)",
                                            style = MaterialTheme.typography.labelSmall
                                        )
                                    },
                                    maxLines = 3,
                                    colors = OutlinedTextFieldDefaults.colors(
                                        focusedBorderColor = PurpleTorch,
                                        unfocusedBorderColor = ObsidianBorder,
                                        focusedTextColor = TextPrimary,
                                        unfocusedTextColor = TextPrimary
                                    ),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .testTag("vocab_editor_input")
                                )

                                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                                    Button(
                                        onClick = {
                                            if (isTokenListUi) {
                                                val parsed = vocabEditText.split(",")
                                                    .map { CharSequenceCodec.unescapeVocabString(it.trim()) }
                                                    .filter { it.isNotEmpty() }
                                                onUpdateConfig { cur ->
                                                    cur.copy(vocabTokens = parsed, outputDim = parsed.size.coerceAtLeast(1))
                                                }
                                            } else {
                                                val unesc = CharSequenceCodec.unescapeVocabString(vocabEditText)
                                                if (unesc.isNotEmpty()) {
                                                    onUpdateConfig { cur ->
                                                        cur.copy(
                                                            vocab = CharSequenceCodec.escapeVocabForDisplay(unesc),
                                                            vocabTokens = emptyList(),
                                                            outputDim = unesc.length
                                                        )
                                                    }
                                                }
                                            }
                                        },
                                        colors = ButtonDefaults.buttonColors(containerColor = PurpleTorch, contentColor = ObsidianVoid),
                                        shape = RoundedCornerShape(8.dp),
                                        modifier = Modifier
                                            .testTag("apply_vocab_button")
                                            .height(36.dp)
                                    ) {
                                        Text("Apply Vocab", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                    }
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(6.dp))

                        OutlinedTextField(
                            value = uiState.textPromptSeed,
                            onValueChange = onUpdatePromptSeed,
                            label = { Text("Prompt Seed", style = MaterialTheme.typography.labelSmall) },
                            placeholder = { Text("Type starter text or pick a seed", color = TextMuted) },
                            singleLine = true,
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = CyanVulkan,
                                unfocusedBorderColor = ObsidianBorder,
                                focusedTextColor = TextPrimary,
                                unfocusedTextColor = TextPrimary,
                                cursorColor = CyanVulkan,
                                focusedLabelColor = CyanVulkan,
                                unfocusedLabelColor = TextMuted
                            ),
                            modifier = Modifier
                                .fillMaxWidth()
                                .testTag("text_prompt_seed_input")
                        )

                        Spacer(modifier = Modifier.height(8.dp))

                        // Unified Inline Controls Strip: Quick Seeds Dropdown + Temp Dropdown + Max Tokens Dropdown
                        var showSeedsMenu by remember { mutableStateOf(false) }
                        var showTempMenu by remember { mutableStateOf(false) }
                        var showTokensMenu by remember { mutableStateOf(false) }

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            if (cfg.quickPrompts.isNotEmpty()) {
                                InfDropdownPill(
                                    label = "Seeds",
                                    value = "${cfg.quickPrompts.size}",
                                    accent = EmeraldValid,
                                    enabled = true,
                                    expanded = showSeedsMenu,
                                    onExpandChange = { showSeedsMenu = it }
                                ) {
                                    cfg.quickPrompts.forEach { seedPreset ->
                                        val isSame = uiState.textPromptSeed == seedPreset
                                        DropdownMenuItem(
                                            text = {
                                                Text(
                                                    text = "\"${seedPreset.trim()}\"",
                                                    color = if (isSame) EmeraldValid else TextPrimary,
                                                    fontWeight = if (isSame) FontWeight.Bold else FontWeight.Normal
                                                )
                                            },
                                            onClick = {
                                                showSeedsMenu = false
                                                onUpdatePromptSeed(seedPreset)
                                            }
                                        )
                                    }
                                }
                            }

                            InfDropdownPill(
                                label = "Temp",
                                value = String.format(Locale.US, "%.2f", uiState.generationTemperature).trimEnd('0').trimEnd('.').let { if (it.isEmpty()) "0" else it },
                                accent = CyanVulkan,
                                enabled = true,
                                expanded = showTempMenu,
                                onExpandChange = { showTempMenu = it }
                            ) {
                                listOf(0.0f to "0.0 (Greedy)", 0.25f to "0.25", 0.65f to "0.65", 1.0f to "1.0").forEach { (tempVal, lbl) ->
                                    val isSel = abs(uiState.generationTemperature - tempVal) < 0.02f
                                    DropdownMenuItem(
                                        text = {
                                            Text(
                                                text = lbl,
                                                color = if (isSel) CyanVulkan else TextPrimary,
                                                fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                            )
                                        },
                                        onClick = {
                                            showTempMenu = false
                                            onSetTemperature(tempVal)
                                        }
                                    )
                                }
                            }

                            InfDropdownPill(
                                label = "Tokens",
                                value = "${uiState.generationMaxChars}",
                                accent = PurpleTorch,
                                enabled = true,
                                expanded = showTokensMenu,
                                onExpandChange = { showTokensMenu = it }
                            ) {
                                listOf(32, 48, 72, 128, 256, 512).forEach { lenOpt ->
                                    val isSel = uiState.generationMaxChars == lenOpt
                                    DropdownMenuItem(
                                        text = {
                                            Text(
                                                text = "$lenOpt tokens",
                                                color = if (isSel) PurpleTorch else TextPrimary,
                                                fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                            )
                                        },
                                        onClick = {
                                            showTokensMenu = false
                                            onSetMaxChars(lenOpt)
                                        }
                                    )
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(8.dp))

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            val canExecuteModel = uiState.selectedInferenceModel != null && !uiState.isTraining
                            if (!uiState.isGeneratingText) {
                                Button(
                                    onClick = onStartTextGeneration,
                                    enabled = canExecuteModel,
                                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                    shape = RoundedCornerShape(8.dp),
                                    modifier = Modifier
                                        .testTag("start_generation_button")
                                        .weight(1.4f)
                                        .height(44.dp)
                                ) {
                                    Icon(Icons.Default.AutoAwesome, contentDescription = "Generate", modifier = Modifier.size(16.dp))
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text("Generate", style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold))
                                }
                            } else {
                                Button(
                                    onClick = onStopTextGeneration,
                                    colors = ButtonDefaults.buttonColors(containerColor = CrimsonAlert, contentColor = TextPrimary),
                                    shape = RoundedCornerShape(8.dp),
                                    modifier = Modifier
                                        .testTag("stop_generation_button")
                                        .weight(1.4f)
                                        .height(44.dp)
                                ) {
                                    Icon(Icons.Default.Stop, contentDescription = "Stop Generation", modifier = Modifier.size(16.dp))
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text("Stop", style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold))
                                }
                            }

                            Button(
                                onClick = onStepTextGeneration,
                                enabled = canExecuteModel && !uiState.isGeneratingText,
                                colors = ButtonDefaults.buttonColors(containerColor = ObsidianElevated, contentColor = EmeraldValid),
                                border = BorderStroke(1.dp, EmeraldValid.copy(alpha = 0.5f)),
                                shape = RoundedCornerShape(8.dp),
                                modifier = Modifier
                                    .testTag("step_generation_button")
                                    .weight(1f)
                                    .height(44.dp)
                            ) {
                                Text("+1 Token", style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold))
                            }
                        }

                        Spacer(modifier = Modifier.height(8.dp))

                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .defaultMinSize(minHeight = 76.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .background(ObsidianVoid)
                                .border(
                                    1.dp,
                                    if (uiState.isGeneratingText) CyanVulkan else ObsidianBorder,
                                    RoundedCornerShape(8.dp)
                                )
                                .padding(10.dp)
                        ) {
                            if (uiState.generatedTextOutput.isEmpty()) {
                                Column {
                                    Text(
                                        text = buildAnnotatedString {
                                            withStyle(SpanStyle(color = TextSecondary)) { append(uiState.textPromptSeed) }
                                            withStyle(SpanStyle(color = CyanVulkan)) { append("▌") }
                                        },
                                        style = MaterialTheme.typography.bodyMedium.copy(fontFamily = FontFamily.Monospace)
                                    )
                                    Spacer(modifier = Modifier.height(4.dp))
                                    Text(
                                        text = "Tap 'Generate' to sample tokens from the loaded sequence model.",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = TextMuted
                                    )
                                }
                            } else {
                                Text(
                                    text = buildAnnotatedString {
                                        withStyle(SpanStyle(color = TextSecondary)) { append(uiState.textPromptSeed) }
                                        withStyle(SpanStyle(color = EmeraldValid, fontWeight = FontWeight.SemiBold)) {
                                            append(uiState.generatedTextOutput)
                                        }
                                        if (uiState.isGeneratingText) {
                                            withStyle(SpanStyle(color = CyanVulkan)) { append("▌") }
                                        }
                                    },
                                    style = MaterialTheme.typography.bodyMedium.copy(
                                        fontFamily = FontFamily.Monospace,
                                        lineHeight = 20.sp
                                    ),
                                    modifier = Modifier.testTag("generated_text_stream_output")
                                )
                            }
                        }
                    }

                    InferenceInputMode.MANUAL -> {
                        val meta = uiState.inspectedBinaryMetadata
                        val safeMin = cfg.featureMin
                        val safeMax = if (cfg.featureMax > cfg.featureMin) cfg.featureMax else cfg.featureMin + 1.0f
                        var showRangeMenu by remember { mutableStateOf(false) }
                        val currentRangeLabel = when {
                            abs(safeMin) < 0.01f && abs(safeMax - 1f) < 0.01f -> "0..1"
                            abs(safeMin + 1f) < 0.01f && abs(safeMax - 1f) < 0.01f -> "-1..1"
                            abs(safeMin) < 0.01f && abs(safeMax - 10f) < 0.01f -> "0..10"
                            abs(safeMin) < 0.01f && abs(safeMax - 255f) < 0.01f -> "0..255"
                            else -> "${safeMin.toInt()}..${safeMax.toInt()}"
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "TENSOR ${cfg.effectiveInputShapeLabel(meta)} • ${cfg.inputDtype.label}",
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 0.8.sp),
                                color = TextPrimary,
                                modifier = Modifier.weight(1f)
                            )
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                InfDropdownPill(
                                    label = "Range",
                                    value = currentRangeLabel,
                                    accent = AmberXNNPACK,
                                    enabled = true,
                                    expanded = showRangeMenu,
                                    onExpandChange = { showRangeMenu = it }
                                ) {
                                    listOf(
                                        Triple(0f, 1f, "0..1"),
                                        Triple(-1f, 1f, "-1..1"),
                                        Triple(0f, 10f, "0..10"),
                                        Triple(0f, 255f, "0..255"),
                                        Triple(-128f, 127f, "-128..127")
                                    ).forEach { (rMin, rMax, rLabel) ->
                                        val isSel = abs(safeMin - rMin) < 0.01f && abs(safeMax - rMax) < 0.01f
                                        DropdownMenuItem(
                                            text = {
                                                Text(
                                                    text = rLabel,
                                                    color = if (isSel) AmberXNNPACK else TextPrimary,
                                                    fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                                )
                                            },
                                            onClick = {
                                                showRangeMenu = false
                                                onUpdateConfig { cur -> cur.copy(featureMin = rMin, featureMax = rMax) }
                                            }
                                        )
                                    }
                                    HorizontalDivider(color = ObsidianBorder)
                                    DropdownMenuItem(
                                        text = { Text("Custom Range...", color = CyanVulkan, fontWeight = FontWeight.Bold) },
                                        onClick = {
                                            showRangeMenu = false
                                            showCustomRangeDialog = true
                                        }
                                    )
                                }

                                Button(
                                    onClick = onRunManualInference,
                                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                    shape = RoundedCornerShape(8.dp),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                                    modifier = Modifier
                                        .testTag("run_manual_inference_button")
                                        .height(36.dp)
                                ) {
                                    Icon(Icons.Default.PlayArrow, contentDescription = "Run Inference", modifier = Modifier.size(14.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Run", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(6.dp))

                        // Quick fill & Bulk vector controls
                        val pageSize = 16
                        val totalFeatures = uiState.manualInputs.size
                        val pageCount = ((totalFeatures + pageSize - 1) / pageSize).coerceAtLeast(1)
                        var pageIdx by remember(totalFeatures) { mutableIntStateOf(0) }
                        val safePage = pageIdx.coerceIn(0, pageCount - 1)
                        val startIdx = safePage * pageSize
                        val endIdx = minOf(totalFeatures, startIdx + pageSize)

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Fill:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                            listOf(0f to "0", 0.5f to "0.5", 1f to "1").forEach { (fVal, fLbl) ->
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(5.dp))
                                        .background(ObsidianElevated)
                                        .border(1.dp, ObsidianBorder, RoundedCornerShape(5.dp))
                                        .clickable { onFillManualInputs(fVal, false) }
                                        .padding(horizontal = 8.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(fLbl, style = MaterialTheme.typography.labelSmall, color = TextPrimary)
                                }
                            }
                            Box(
                                modifier = Modifier
                                    .defaultMinSize(minHeight = 28.dp)
                                    .clip(RoundedCornerShape(5.dp))
                                    .background(PurpleTorch.copy(alpha = 0.16f))
                                    .border(1.dp, PurpleTorch.copy(alpha = 0.5f), RoundedCornerShape(5.dp))
                                    .clickable { onFillManualInputs(null, true) }
                                    .padding(horizontal = 8.dp, vertical = 4.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text("Rand", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold), color = PurpleTorch)
                            }
                            InfInlineActionPill(
                                text = "Bulk",
                                icon = Icons.Default.Edit,
                                accent = CyanVulkan,
                                enabled = true,
                                testTag = "open_bulk_tensor_button",
                                onClick = { showBulkTensorDialog = true }
                            )

                            if (pageCount > 1) {
                                Spacer(modifier = Modifier.width(6.dp))
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(5.dp))
                                        .background(ObsidianElevated)
                                        .border(1.dp, ObsidianBorder, RoundedCornerShape(5.dp))
                                        .clickable(enabled = safePage > 0) { pageIdx = (safePage - 1).coerceAtLeast(0) }
                                        .padding(horizontal = 8.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text("<", style = MaterialTheme.typography.labelSmall, color = if (safePage > 0) TextPrimary else TextMuted)
                                }
                                Text(
                                    text = "${startIdx + 1}–$endIdx / $totalFeatures",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = CyanVulkan
                                )
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(5.dp))
                                        .background(ObsidianElevated)
                                        .border(1.dp, ObsidianBorder, RoundedCornerShape(5.dp))
                                        .clickable(enabled = safePage + 1 < pageCount) { pageIdx = (safePage + 1).coerceAtMost(pageCount - 1) }
                                        .padding(horizontal = 8.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(">", style = MaterialTheme.typography.labelSmall, color = if (safePage + 1 < pageCount) TextPrimary else TextMuted)
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(8.dp))

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            uiState.manualInputs.subList(startIdx, endIdx).forEachIndexed { localIdx, value ->
                                val idx = startIdx + localIdx
                                val featLabel = cfg.featureNames.getOrNull(idx)?.takeIf { it.isNotBlank() } ?: "F$idx"
                                Column(
                                    modifier = Modifier
                                        .width(164.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(ObsidianVoid)
                                        .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                                        .padding(horizontal = 10.dp, vertical = 6.dp)
                                ) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text(
                                            text = featLabel,
                                            style = MaterialTheme.typography.labelSmall,
                                            color = TextSecondary,
                                            maxLines = 1
                                        )
                                        Text(
                                            text = if (cfg.inputDtype == TensorDtype.FLOAT32) {
                                                String.format(Locale.US, "%.2f", value)
                                            } else {
                                                value.toInt().toString()
                                            },
                                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                            color = CyanVulkan
                                        )
                                    }
                                    Slider(
                                        value = value.coerceIn(safeMin, safeMax),
                                        onValueChange = { rawV ->
                                            val snapped = if (cfg.inputDtype == TensorDtype.FLOAT32) rawV else kotlin.math.round(rawV)
                                            onUpdateManualInput(idx, snapped)
                                        },
                                        valueRange = safeMin..safeMax,
                                        colors = SliderDefaults.colors(
                                            thumbColor = CyanVulkan,
                                            activeTrackColor = CyanVulkan,
                                            inactiveTrackColor = ObsidianSubtle
                                        )
                                    )
                                }
                            }
                        }
                    }

                    InferenceInputMode.CSV_BATCH -> {
                        val batchHeaderTitle = when (cfg.taskType) {
                            ModelTaskType.IMAGE_VISION -> "IMAGE DATASET PROFILER"
                            ModelTaskType.AUDIO_SPECTRUM -> "AUDIO DATASET PROFILER"
                            ModelTaskType.TEXT_GENERATION -> "CORPUS BATCH PROFILER"
                            ModelTaskType.TABULAR_CLASSIFICATION -> "DATASET BATCH PROFILER"
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = batchHeaderTitle,
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                                color = TextPrimary
                            )
                            Row(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically) {
                                Text("Conf≥", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                                listOf(0.0f, 0.25f, 0.50f, 0.75f).forEach { th ->
                                    val isSel = abs(cfg.confidenceThreshold - th) < 0.02f
                                    Box(
                                        modifier = Modifier
                                            .defaultMinSize(minHeight = 26.dp)
                                            .clip(RoundedCornerShape(4.dp))
                                            .background(if (isSel) CyanVulkan else ObsidianElevated)
                                            .clickable { onUpdateConfig { cur -> cur.copy(confidenceThreshold = th) } }
                                            .padding(horizontal = 6.dp, vertical = 3.dp),
                                        contentAlignment = Alignment.Center
                                    ) {
                                        Text(
                                            text = "${(th * 100).toInt()}%",
                                            style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                                            color = if (isSel) ObsidianVoid else TextPrimary
                                        )
                                    }
                                }
                            }
                        }
                        Spacer(modifier = Modifier.height(8.dp))

                        val batchDataset = uiState.selectedInferenceBatchDataset
                            ?: uiState.selectedValModalityDataset
                            ?: uiState.selectedTrainModalityDataset
                        var showBatchDsMenu by remember { mutableStateOf(false) }

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            InfDropdownPill(
                                label = "Set",
                                value = batchDataset?.let { "${it.displayName} (${it.kind.badge})" } ?: when (cfg.taskType) {
                                    ModelTaskType.IMAGE_VISION -> "Pick Image Set"
                                    ModelTaskType.AUDIO_SPECTRUM -> "Pick Audio Set"
                                    else -> "Select"
                                },
                                accent = EmeraldValid,
                                enabled = !uiState.isBatchEvaluating,
                                expanded = showBatchDsMenu,
                                onExpandChange = { showBatchDsMenu = it }
                            ) {
                                if (cfg.taskType == ModelTaskType.IMAGE_VISION) {
                                    DropdownMenuItem(
                                        text = { Text("+ Pick Images", color = CyanVulkan, fontWeight = FontWeight.Bold) },
                                        onClick = {
                                            showBatchDsMenu = false
                                            batchMultiPhotoLauncher.launch(
                                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                            )
                                        }
                                    )
                                    DropdownMenuItem(
                                        text = { Text("+ Import Image Folder", color = EmeraldValid, fontWeight = FontWeight.Bold) },
                                        onClick = {
                                            showBatchDsMenu = false
                                            batchFolderExpectsImage = true
                                            batchFolderLauncher.launch(null)
                                        }
                                    )
                                    if (filteredDatasets.isNotEmpty()) HorizontalDivider(color = ObsidianBorder)
                                } else if (cfg.taskType == ModelTaskType.AUDIO_SPECTRUM) {
                                    DropdownMenuItem(
                                        text = { Text("+ Pick Audio Clips", color = AmberXNNPACK, fontWeight = FontWeight.Bold) },
                                        onClick = {
                                            showBatchDsMenu = false
                                            batchMultiAudioLauncher.launch(arrayOf("audio/*"))
                                        }
                                    )
                                    DropdownMenuItem(
                                        text = { Text("+ Import Audio Folder", color = EmeraldValid, fontWeight = FontWeight.Bold) },
                                        onClick = {
                                            showBatchDsMenu = false
                                            batchFolderExpectsImage = false
                                            batchFolderLauncher.launch(null)
                                        }
                                    )
                                    if (filteredDatasets.isNotEmpty()) HorizontalDivider(color = ObsidianBorder)
                                }

                                if (filteredDatasets.isEmpty()) {
                                    DropdownMenuItem(
                                        text = { Text("No datasets in /datasets", color = TextMuted) },
                                        onClick = { showBatchDsMenu = false }
                                    )
                                } else {
                                    filteredDatasets.forEach { ds ->
                                        val isSel = ds.id == batchDataset?.id
                                        val isNative = ds.kind.taskType == cfg.taskType
                                        DropdownMenuItem(
                                            text = {
                                                Column {
                                                    Text(
                                                        text = "${ds.displayName} [${ds.kind.badge}]",
                                                        color = if (isSel) EmeraldValid else if (isNative) TextPrimary else TextMuted,
                                                        fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                                    )
                                                    Text(
                                                        text = ds.summary,
                                                        style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                                                        color = TextMuted
                                                    )
                                                }
                                            },
                                            onClick = {
                                                showBatchDsMenu = false
                                                onSelectInferenceBatchDataset(ds)
                                            }
                                        )
                                    }
                                }
                            }

                            if (cfg.taskType == ModelTaskType.IMAGE_VISION || cfg.taskType == ModelTaskType.AUDIO_SPECTRUM) {
                                val isImg = cfg.taskType == ModelTaskType.IMAGE_VISION
                                InfInlineActionPill(
                                    text = if (isImg) "+ Imgs" else "+ Audio",
                                    icon = if (isImg) Icons.Default.AddPhotoAlternate else Icons.Default.AudioFile,
                                    accent = if (isImg) CyanVulkan else AmberXNNPACK,
                                    enabled = !uiState.isBatchEvaluating,
                                    testTag = "inf_import_batch_media_button",
                                    onClick = {
                                        if (isImg) {
                                            batchMultiPhotoLauncher.launch(
                                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                            )
                                        } else {
                                            batchMultiAudioLauncher.launch(arrayOf("audio/*"))
                                        }
                                    }
                                )
                                InfInlineActionPill(
                                    text = "+ Folder",
                                    icon = Icons.Default.CreateNewFolder,
                                    accent = EmeraldValid,
                                    enabled = !uiState.isBatchEvaluating,
                                    testTag = "inf_import_batch_folder_button",
                                    onClick = {
                                        batchFolderExpectsImage = isImg
                                        batchFolderLauncher.launch(null)
                                    }
                                )
                            }

                            Button(
                                onClick = { batchDataset?.let { onRunModalityBatchInference(it) } },
                                enabled = batchDataset != null && !uiState.isBatchEvaluating,
                                colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                shape = RoundedCornerShape(8.dp),
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                                modifier = Modifier
                                    .testTag("run_batch_button")
                                    .height(36.dp)
                            ) {
                                Text(
                                    text = if (uiState.isBatchEvaluating) "Running..." else "Run Batch",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold)
                                )
                            }
                        }

                        Spacer(modifier = Modifier.height(10.dp))

                        if (batchDataset != null) {
                            if (uiState.batchResults.isEmpty()) {
                                Text(
                                    text = "Tap 'Run Batch' to evaluate ${batchDataset.displayName} (${batchDataset.summary}) through the native runtime.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextMuted
                                )
                            } else {
                                val avgLat = uiState.batchResults.map { it.latencyMs }.average().toFloat()
                                val isGenCapable = cfg.isGenerativeCapable(uiState.inspectedBinaryMetadata)
                                val passingCount = uiState.batchResults.count { it.confidence >= cfg.confidenceThreshold }
                                val matchCount = uiState.batchResults.count { r -> r.targetClass != null && r.targetClass == r.predictedClass }
                                val labeledCount = uiState.batchResults.count { it.targetClass != null }
                                val accLabel = if (labeledCount > 0) {
                                    " • Acc ${(matchCount * 100f / labeledCount).toInt()}% ($matchCount/$labeledCount)"
                                } else ""

                                Text(
                                    text = "${uiState.batchResults.size} evaluated ($passingCount ≥ ${(cfg.confidenceThreshold * 100).toInt()}%)$accLabel • Avg ${String.format(Locale.US, "%.2f", avgLat)} ms",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = EmeraldValid
                                )
                                Spacer(modifier = Modifier.height(6.dp))
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(150.dp)
                                        .verticalScroll(rememberScrollState())
                                ) {
                                    uiState.batchResults.take(40).forEach { row ->
                                        val classText = resolvePredictionLabel(row.predictedClass, cfg, isGenCapable)
                                        val aboveThreshold = row.confidence >= cfg.confidenceThreshold
                                        val predLabel = "$classText (${(row.confidence * 100).toInt()}%)"
                                        val leftLabel = if (row.targetLabel != null) {
                                            "${row.sampleName} [${row.targetLabel}]"
                                        } else {
                                            val featSummary = "[${row.features.take(3).joinToString(",") { String.format(Locale.US, "%.1f", it) }}]"
                                            "${row.sampleName}: $featSummary"
                                        }
                                        val isMediaBatch = batchDataset.isImage || batchDataset.isAudio
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(vertical = 2.dp)
                                                .background(ObsidianVoid)
                                                .clickable(enabled = isMediaBatch) {
                                                    onRunSampleFromDataset(batchDataset, row.index - 1)
                                                }
                                                .padding(6.dp),
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                            verticalAlignment = Alignment.CenterVertically
                                        ) {
                                            Text(
                                                text = leftLabel,
                                                style = MaterialTheme.typography.labelSmall,
                                                color = TextPrimary,
                                                maxLines = 1,
                                                modifier = Modifier.weight(1f)
                                            )
                                            Spacer(modifier = Modifier.width(6.dp))
                                            Text(
                                                text = predLabel,
                                                style = MaterialTheme.typography.labelSmall,
                                                color = if (aboveThreshold) EmeraldValid else AmberXNNPACK,
                                                maxLines = 1
                                            )
                                            Spacer(modifier = Modifier.width(6.dp))
                                            Text(
                                                text = "${String.format(Locale.US, "%.1f", row.latencyMs)}ms",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = CyanVulkan,
                                                maxLines = 1
                                            )
                                        }
                                    }
                                }
                            }
                        } else {
                            Text(
                                text = when (cfg.taskType) {
                                    ModelTaskType.IMAGE_VISION -> "No image dataset yet. Tap '+ Imgs' or '+ Folder' above to load images for batch inference."
                                    ModelTaskType.AUDIO_SPECTRUM -> "No audio dataset yet. Tap '+ Audio' or '+ Folder' above to load audio clips for batch inference."
                                    else -> "No dataset found in /datasets."
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = TextMuted
                            )
                        }
                    }

                    InferenceInputMode.CAMERA -> {
                        val imageDatasets = remember(uiState.modalityDatasets) {
                            uiState.modalityDatasets.filter { it.isImage }
                        }
                        var showImageSetMenu by remember { mutableStateOf(false) }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "VISION / IMAGE INPUT",
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                                color = TextPrimary
                            )
                            Row(
                                modifier = Modifier.horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                InfInlineActionPill(
                                    text = "Photo",
                                    icon = Icons.Default.Image,
                                    accent = CyanVulkan,
                                    enabled = true,
                                    testTag = "pick_photo_button",
                                    onClick = {
                                        photoPickerLauncher.launch(
                                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                        )
                                    }
                                )
                                if (imageDatasets.isNotEmpty()) {
                                    InfDropdownPill(
                                        label = "Sample",
                                        value = "Dataset",
                                        accent = EmeraldValid,
                                        enabled = true,
                                        expanded = showImageSetMenu,
                                        onExpandChange = { showImageSetMenu = it }
                                    ) {
                                        imageDatasets.forEach { ds ->
                                            DropdownMenuItem(
                                                text = {
                                                    Column {
                                                        Text(ds.displayName, color = EmeraldValid, fontWeight = FontWeight.Bold)
                                                        Text("Cycle next image (${ds.summary})", style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp), color = TextMuted)
                                                    }
                                                },
                                                onClick = {
                                                    showImageSetMenu = false
                                                    visionSourceMode = "image"
                                                    val idx = if (ds.sampleCount > 0) sampleCycleIdx % ds.sampleCount else 0
                                                    sampleCycleIdx++
                                                    onRunSampleFromDataset(ds, idx)
                                                }
                                            )
                                        }
                                    }
                                }
                                InfInlineActionPill(
                                    text = if (visionSourceMode == "camera" && hasCameraPermission) "Cam On" else "Camera",
                                    icon = Icons.Default.CameraAlt,
                                    accent = if (visionSourceMode == "camera" && hasCameraPermission) EmeraldValid else AmberXNNPACK,
                                    enabled = true,
                                    testTag = "toggle_live_camera_button",
                                    onClick = {
                                        if (!hasCameraPermission) {
                                            cameraLauncher.launch(Manifest.permission.CAMERA)
                                        } else {
                                            visionSourceMode = if (visionSourceMode == "camera" && uiState.pickedImagePreviewPath != null) "image" else "camera"
                                        }
                                    }
                                )
                            }
                        }

                        Spacer(modifier = Modifier.height(8.dp))

                        // Config-Driven Vision Controls
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Scale:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                            listOf(0.5f, 1.0f, 2.0f, 5.0f).forEach { sVal ->
                                val isSel = abs(cfg.imageScale - sVal) < 0.05f
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) CyanVulkan else ObsidianElevated)
                                        .clickable { onUpdateConfig { cur -> cur.copy(imageScale = sVal) } }
                                        .padding(horizontal = 7.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text("${sVal}x", style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("Mode:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                            listOf(
                                "luma_quads" to "Quads",
                                "rgb_luma" to "RGB",
                                "patch_grid" to "Grid",
                                "tensor_rgb" to "Tensor RGB",
                                "tensor_gray" to "Tensor Gray",
                                "tensor_signed" to "Signed ±1"
                            ).forEach { (mKey, mLbl) ->
                                val isSel = cfg.imageColorMode == mKey
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) AmberXNNPACK else ObsidianElevated)
                                        .clickable { onUpdateConfig { cur -> cur.copy(imageColorMode = mKey) } }
                                        .padding(horizontal = 7.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(mLbl, style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("Cadence:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                            listOf(120, 260, 500).forEach { ms ->
                                val isSel = cfg.cameraIntervalMs == ms
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) EmeraldValid else ObsidianElevated)
                                        .clickable { onUpdateConfig { cur -> cur.copy(cameraIntervalMs = ms) } }
                                        .padding(horizontal = 7.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text("${ms}ms", style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(8.dp))

                        cameraError?.let { err ->
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(CrimsonAlert.copy(alpha = 0.14f))
                                    .padding(10.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(Icons.Default.Warning, contentDescription = null, tint = CrimsonAlert, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(text = err, style = MaterialTheme.typography.labelSmall, color = CrimsonAlert)
                            }
                            Spacer(modifier = Modifier.height(8.dp))
                        }

                        val previewPath = uiState.pickedImagePreviewPath
                        val showPickedPreview = (visionSourceMode == "image" || !hasCameraPermission) && previewPath != null
                        if (showPickedPreview && previewPath != null) {
                            val previewBitmap = remember(previewPath, uiState.pickedImageSummary) {
                                BitmapFactory.decodeFile(previewPath)
                            }
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(ObsidianVoid)
                                    .border(1.dp, EmeraldValid.copy(alpha = 0.5f), RoundedCornerShape(8.dp))
                                    .padding(10.dp),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                if (previewBitmap != null) {
                                    Image(
                                        bitmap = previewBitmap.asImageBitmap(),
                                        contentDescription = uiState.pickedImageSummary ?: "Selected image preview",
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier
                                            .size(84.dp)
                                            .clip(RoundedCornerShape(6.dp))
                                            .border(1.dp, ObsidianBorder, RoundedCornerShape(6.dp))
                                    )
                                }
                                Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Text(
                                        text = "ACTIVE IMAGE TENSOR",
                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                        color = EmeraldValid
                                    )
                                    Text(
                                        text = uiState.pickedImageSummary ?: "Decoded image tensor",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = TextPrimary
                                    )
                                    Text(
                                        text = "Tap 'Photo' for another image or 'Camera' for live CameraX.",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = TextMuted
                                    )
                                }
                            }
                        } else if (!hasCameraPermission) {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(ObsidianVoid)
                                    .padding(12.dp),
                                horizontalAlignment = Alignment.CenterHorizontally
                            ) {
                                Text(
                                    text = "Pick an image above, run from an image dataset, or enable CameraX for live frame inference.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextSecondary
                                )
                                Spacer(modifier = Modifier.height(8.dp))
                                Button(
                                    onClick = { cameraLauncher.launch(Manifest.permission.CAMERA) },
                                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                    modifier = Modifier.height(42.dp)
                                ) {
                                    Icon(imageVector = Icons.Default.CameraAlt, contentDescription = "Camera")
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text("Enable Live CameraX")
                                }
                            }
                        } else {
                            val meta = uiState.inspectedBinaryMetadata
                            CameraXAnalyzerPreview(
                                lifecycleOwner = lifecycleOwner,
                                imageScale = cfg.imageScale,
                                imageColorMode = cfg.imageColorMode,
                                sampleIntervalMs = cfg.cameraIntervalMs.toLong(),
                                targetDim = cfg.totalInputElements(meta),
                                inputShape = cfg.effectiveInputShape(meta),
                                onFeaturesExtracted = { features -> latestFeedSensor(features) },
                                onError = { msg -> cameraError = msg }
                            )
                        }
                    }

                    InferenceInputMode.AUDIO -> {
                        val audioDatasets = remember(uiState.modalityDatasets) {
                            uiState.modalityDatasets.filter { it.isAudio }
                        }
                        var showAudioSetMenu by remember { mutableStateOf(false) }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "AUDIO / SIGNAL SPECTRUM",
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                                color = TextPrimary
                            )
                            Row(
                                modifier = Modifier.horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                InfInlineActionPill(
                                    text = "Audio File",
                                    icon = Icons.Default.AudioFile,
                                    accent = AmberXNNPACK,
                                    enabled = true,
                                    testTag = "pick_audio_file_button",
                                    onClick = { audioFilePickerLauncher.launch(arrayOf("audio/*")) }
                                )
                                if (audioDatasets.isNotEmpty()) {
                                    InfDropdownPill(
                                        label = "Clip",
                                        value = "Dataset",
                                        accent = EmeraldValid,
                                        enabled = true,
                                        expanded = showAudioSetMenu,
                                        onExpandChange = { showAudioSetMenu = it }
                                    ) {
                                        audioDatasets.forEach { ds ->
                                            DropdownMenuItem(
                                                text = {
                                                    Column {
                                                        Text(ds.displayName, color = EmeraldValid, fontWeight = FontWeight.Bold)
                                                        Text("Cycle next clip (${ds.summary})", style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp), color = TextMuted)
                                                    }
                                                },
                                                onClick = {
                                                    showAudioSetMenu = false
                                                    audioSourceMode = "file"
                                                    val idx = if (ds.sampleCount > 0) sampleCycleIdx % ds.sampleCount else 0
                                                    sampleCycleIdx++
                                                    onRunSampleFromDataset(ds, idx)
                                                }
                                            )
                                        }
                                    }
                                }
                                InfInlineActionPill(
                                    text = if (audioSourceMode == "mic" && hasAudioPermission) "Mic Live" else "Live Mic",
                                    icon = Icons.Default.Mic,
                                    accent = if (audioSourceMode == "mic" && hasAudioPermission) EmeraldValid else CyanVulkan,
                                    enabled = true,
                                    testTag = "toggle_live_mic_button",
                                    onClick = {
                                        if (!hasAudioPermission) {
                                            audioLauncher.launch(Manifest.permission.RECORD_AUDIO)
                                        } else {
                                            audioSourceMode = if (audioSourceMode == "mic") "file" else "mic"
                                        }
                                    }
                                )
                            }
                        }
                        Spacer(modifier = Modifier.height(8.dp))

                        // Config-Driven Audio Controls
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Gain:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                            listOf(0.5f, 1.0f, 2.0f, 4.0f).forEach { gVal ->
                                val isSel = abs(cfg.audioGain - gVal) < 0.05f
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) AmberXNNPACK else ObsidianElevated)
                                        .clickable { onUpdateConfig { cur -> cur.copy(audioGain = gVal) } }
                                        .padding(horizontal = 7.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text("${gVal}x", style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("Rate:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                            listOf(8000 to "8k", 16000 to "16k", 44100 to "44.1k").forEach { (sr, srLbl) ->
                                val isSel = cfg.audioSampleRateHz == sr
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) CyanVulkan else ObsidianElevated)
                                        .clickable { onUpdateConfig { cur -> cur.copy(audioSampleRateHz = sr) } }
                                        .padding(horizontal = 7.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(srLbl, style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                            Spacer(modifier = Modifier.width(4.dp))
                            Text("Frame:", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                            listOf(512, 1024, 2048).forEach { fSz ->
                                val isSel = cfg.audioFrameSize == fSz
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 28.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) EmeraldValid else ObsidianElevated)
                                        .clickable { onUpdateConfig { cur -> cur.copy(audioFrameSize = fSz) } }
                                        .padding(horizontal = 7.dp, vertical = 4.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text("$fSz", style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(8.dp))

                        audioError?.let { err ->
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(CrimsonAlert.copy(alpha = 0.14f))
                                    .padding(10.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(Icons.Default.Warning, contentDescription = null, tint = CrimsonAlert, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(text = err, style = MaterialTheme.typography.labelSmall, color = CrimsonAlert)
                            }
                            Spacer(modifier = Modifier.height(8.dp))
                        }

                        if (audioSourceMode != "mic") {
                            Text(
                                text = uiState.pickedAudioSummary?.let { "Clip: $it" }
                                    ?: "Tap 'Audio File', pick a 'Clip' from your audio dataset, or tap 'Live Mic' for real-time PCM capture.",
                                style = MaterialTheme.typography.labelSmall,
                                color = if (uiState.pickedAudioSummary != null) EmeraldValid else TextMuted
                            )
                            Spacer(modifier = Modifier.height(6.dp))
                        }

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(104.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .background(ObsidianVoid)
                                .padding(12.dp),
                            horizontalArrangement = Arrangement.SpaceEvenly,
                            verticalAlignment = Alignment.Bottom
                        ) {
                            listOf("RMS Energy", "Low Delta", "High ZCR", "Crest").forEachIndexed { idx, name ->
                                val factor = (uiState.audioEnergyBands.getOrNull(idx) ?: 0.1f).coerceIn(0.08f, 1f)
                                val animatedH by animateFloatAsState(targetValue = 60f * factor, label = "audio_bar")
                                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                    Box(
                                        modifier = Modifier
                                            .width(28.dp)
                                            .height(animatedH.dp)
                                            .clip(RoundedCornerShape(4.dp))
                                            .background(AmberXNNPACK)
                                    )
                                    Spacer(modifier = Modifier.height(4.dp))
                                    Text(text = name, style = MaterialTheme.typography.labelSmall, color = TextMuted)
                                }
                            }
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Generalized Config-Driven Inference Output Prediction Card
        uiState.inferenceOutput?.let { out ->
            Card(
                colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
                border = BorderStroke(
                    1.dp,
                    if (out.errorMessage != null) CrimsonAlert.copy(alpha = 0.65f) else CyanVulkan.copy(alpha = 0.5f)
                ),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(12.dp)) {
                    if (out.errorMessage != null) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(8.dp))
                                .background(CrimsonAlert.copy(alpha = 0.14f))
                                .padding(10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Icon(Icons.Default.Warning, contentDescription = "Inference Error", tint = CrimsonAlert, modifier = Modifier.size(18.dp))
                            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                Text(
                                    text = "INFERENCE RUNTIME ERROR",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                    color = CrimsonAlert
                                )
                                Text(
                                    text = out.errorMessage,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextPrimary
                                )
                            }
                            TextButton(onClick = { showModelSpecDialog = true }) {
                                Text("Spec", color = CyanVulkan, fontWeight = FontWeight.Bold)
                            }
                        }
                    } else {
                        val spec = cfg.tokenizerSpec()
                        val isGenOutput = cfg.isGenerativeCapable(uiState.inspectedBinaryMetadata) &&
                            out.probabilities.size == spec.vocabSize
                        val isRawScalarOrLogits = out.rawValues.isNotEmpty() && (!cfg.applySoftmax || out.rawValues.size == 1)
                        val predictedClassIdx = out.probabilities.indices.maxByOrNull { out.probabilities[it] } ?: 0
                        val headlineValue = when {
                            out.rawValues.size == 1 -> String.format(Locale.US, "%.4f", out.rawValues[0])
                            isRawScalarOrLogits -> {
                                val lbl = resolvePredictionLabel(predictedClassIdx, cfg, isGenOutput)
                                "$lbl (${String.format(Locale.US, "%.3f", out.rawValues.getOrElse(predictedClassIdx) { 0f })})"
                            }
                            else -> resolvePredictionLabel(predictedClassIdx, cfg, isGenOutput)
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = when {
                                        out.rawValues.size == 1 -> "SCALAR OUTPUT"
                                        !cfg.applySoftmax -> "RAW LOGITS (${out.rawValues.size})"
                                        isGenOutput -> "NEXT SEQUENCE TOKEN"
                                        else -> "PREDICTED OUTPUT"
                                    },
                                    style = MaterialTheme.typography.labelSmall,
                                    color = TextMuted
                                )
                                Text(
                                    text = headlineValue,
                                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                                    color = EmeraldValid
                                )
                            }

                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .background(CyanVulkan.copy(alpha = 0.15f))
                                        .border(1.dp, CyanVulkan.copy(alpha = 0.4f), RoundedCornerShape(6.dp))
                                        .padding(horizontal = 8.dp, vertical = 4.dp)
                                ) {
                                    Text(
                                        text = "${String.format(Locale.US, "%.2f", out.latencyMs)} ms",
                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                        color = CyanVulkan
                                    )
                                }
                                Spacer(modifier = Modifier.width(6.dp))
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .background(if (out.activeBackend.contains("Vulkan")) CyanVulkan else AmberXNNPACK)
                                        .padding(horizontal = 6.dp, vertical = 4.dp)
                                ) {
                                    Text(
                                        text = if (out.activeBackend.contains("Vulkan")) "⚡ Vulkan" else "XNNPACK",
                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                        color = ObsidianVoid
                                    )
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(8.dp))

                        var showTopKMenu by remember { mutableStateOf(false) }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = when {
                                    isRawScalarOrLogits -> "Raw Tensor Outputs (Top ${cfg.topK})"
                                    isGenOutput -> "Top-${cfg.topK} Tokens"
                                    else -> "Distribution (Top ${cfg.topK})"
                                },
                                style = MaterialTheme.typography.labelSmall,
                                color = TextSecondary
                            )
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                InfDropdownPill(
                                    label = "Top",
                                    value = if (cfg.topK >= 32) "All" else "${cfg.topK}",
                                    accent = CyanVulkan,
                                    enabled = true,
                                    expanded = showTopKMenu,
                                    onExpandChange = { showTopKMenu = it }
                                ) {
                                    listOf(3 to "3", 6 to "6", 10 to "10", 32 to "All").forEach { (kVal, kLbl) ->
                                        val isSel = cfg.topK == kVal
                                        DropdownMenuItem(
                                            text = {
                                                Text(
                                                    text = "Top $kLbl",
                                                    color = if (isSel) CyanVulkan else TextPrimary,
                                                    fontWeight = if (isSel) FontWeight.Bold else FontWeight.Normal
                                                )
                                            },
                                            onClick = {
                                                showTopKMenu = false
                                                onUpdateConfig { cur -> cur.copy(topK = kVal) }
                                            }
                                        )
                                    }
                                }

                                Row(
                                    modifier = Modifier
                                        .testTag("inspect_layers_button")
                                        .defaultMinSize(minHeight = 36.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(ObsidianElevated)
                                        .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                                        .clickable { onOpenInspector(InspectorSheetType.LAYER_TELEMETRY) }
                                        .padding(horizontal = 10.dp, vertical = 6.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(imageVector = Icons.Default.Tune, contentDescription = "Inspect Layers", tint = CyanVulkan, modifier = Modifier.size(14.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Layers", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold), color = TextPrimary)
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(6.dp))

                        val scoresToRank = if (isRawScalarOrLogits) out.rawValues else out.probabilities
                        val rawMin = scoresToRank.minOrNull() ?: 0f
                        val rawMax = scoresToRank.maxOrNull() ?: 1f
                        val rawSpan = (rawMax - rawMin).let { if (it > 1e-6f) it else 1f }
                        val itemsToShow: List<Pair<Int, Float>> = CharSequenceCodec.topTokenCandidates(
                            scoresToRank,
                            topK = cfg.topK.coerceIn(1, scoresToRank.size.coerceAtLeast(1))
                        )

                        // Horizontal-scroll distribution / logit cards (constant height regardless of Top-K)
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            itemsToShow.forEach { (idx, score) ->
                                val name = if (out.rawValues.size == 1) "Out[0]" else resolvePredictionLabel(idx, cfg, isGenOutput)
                                val barFraction = if (isRawScalarOrLogits) {
                                    ((score - rawMin) / rawSpan).coerceIn(0.08f, 1f)
                                } else {
                                    score.coerceIn(0f, 1f)
                                }
                                val animatedProb by animateFloatAsState(targetValue = barFraction, label = "prob_bar")
                                val isWinner = idx == predictedClassIdx
                                val meetsConf = if (isRawScalarOrLogits) true else score >= cfg.confidenceThreshold
                                val barColor = when {
                                    isWinner && meetsConf -> EmeraldValid
                                    isWinner -> AmberXNNPACK
                                    else -> CyanVulkan
                                }
                                Column(
                                    modifier = Modifier
                                        .width(108.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(ObsidianVoid)
                                        .border(
                                            1.dp,
                                            if (isWinner) barColor.copy(alpha = 0.6f) else ObsidianBorder,
                                            RoundedCornerShape(8.dp)
                                        )
                                        .padding(horizontal = 8.dp, vertical = 6.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text(
                                            text = name,
                                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                            color = TextPrimary,
                                            maxLines = 1,
                                            modifier = Modifier.weight(1f)
                                        )
                                        Spacer(modifier = Modifier.width(4.dp))
                                        Text(
                                            text = if (isRawScalarOrLogits) {
                                                String.format(Locale.US, "%.2f", score)
                                            } else {
                                                "${String.format(Locale.US, "%.0f", score * 100)}%"
                                            },
                                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                            color = barColor
                                        )
                                    }
                                    LinearProgressIndicator(
                                        progress = { animatedProb },
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .height(5.dp)
                                            .clip(RoundedCornerShape(3.dp)),
                                        color = barColor,
                                        trackColor = ObsidianSurface
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(78.dp))
    }

    pendingBatchImport?.let { importReq ->
        val existingMatching = remember(uiState.modalityDatasets, importReq.isImage) {
            uiState.modalityDatasets.filter { if (importReq.isImage) it.isImage else it.isAudio }
        }
        val defaultDsName = remember(importReq) {
            val cur = uiState.selectedInferenceBatchDataset
            if (cur != null && ((importReq.isImage && cur.isImage) || (!importReq.isImage && cur.isAudio)) && cur.rootFile.isDirectory) {
                cur.displayName
            } else {
                if (importReq.isImage) "image_eval" else "audio_eval"
            }
        }
        var datasetName by remember(importReq) { mutableStateOf(defaultDsName) }
        var classLabel by remember(importReq) { mutableStateOf(cfg.classLabels.firstOrNull()?.takeIf { it.isNotBlank() } ?: "class_0") }

        AlertDialog(
            onDismissRequest = { pendingBatchImport = null },
            containerColor = ObsidianSurface,
            title = {
                Text(
                    text = when {
                        importReq.treeUri != null && importReq.isImage -> "Import Image Eval Folder"
                        importReq.treeUri != null -> "Import Audio Eval Folder"
                        importReq.isImage -> "Import ${importReq.uris.size} Images for Eval"
                        else -> "Import ${importReq.uris.size} Audio Clips for Eval"
                    },
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                    color = TextPrimary
                )
            },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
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
                                    Text(ds.displayName, style = MaterialTheme.typography.labelSmall, color = if (isSel) CyanVulkan else TextSecondary)
                                }
                            }
                        }
                    }
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        val isImg = importReq.isImage
                        val tree = importReq.treeUri
                        val uris = importReq.uris
                        val finalDs = datasetName.ifBlank { if (isImg) "image_eval" else "audio_eval" }
                        val finalCls = classLabel.ifBlank { "class_0" }
                        pendingBatchImport = null
                        if (tree != null) {
                            onImportFolderTree(tree, finalDs, finalCls, isImg, "batch")
                        } else {
                            onImportMediaUris(uris, finalDs, finalCls, isImg, "batch")
                        }
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid)
                ) {
                    Text("Import", fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = { pendingBatchImport = null }) {
                    Text("Cancel", color = TextSecondary)
                }
            }
        )
    }

    if (showModelSpecDialog) {
        val meta = uiState.inspectedBinaryMetadata
        val initialShape = cfg.effectiveInputShape(meta)
        var shapeText by remember(showModelSpecDialog) { mutableStateOf(initialShape.joinToString(", ")) }
        var selectedDtype by remember(showModelSpecDialog) { mutableStateOf(cfg.inputDtype) }
        var methodText by remember(showModelSpecDialog) { mutableStateOf(cfg.inputMethodName) }
        var outDimText by remember(showModelSpecDialog) { mutableStateOf(cfg.effectiveOutputDim(meta).toString()) }
        var applySoftmaxChecked by remember(showModelSpecDialog) { mutableStateOf(cfg.applySoftmax) }
        var labelsText by remember(showModelSpecDialog) { mutableStateOf(cfg.classLabels.joinToString(", ")) }

        AlertDialog(
            onDismissRequest = { showModelSpecDialog = false },
            containerColor = ObsidianSurface,
            title = {
                Text(
                    text = "Model Spec & Tensor Config",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                    color = TextPrimary
                )
            },
            text = {
                Column(
                    modifier = Modifier.verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedTextField(
                        value = shapeText,
                        onValueChange = { shapeText = it },
                        label = { Text("Input Shape (e.g. 1, 16 or 1, 3, 32, 32)", style = MaterialTheme.typography.labelSmall) },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = CyanVulkan,
                            unfocusedBorderColor = ObsidianBorder,
                            focusedTextColor = TextPrimary,
                            unfocusedTextColor = TextPrimary
                        ),
                        modifier = Modifier
                            .fillMaxWidth()
                            .testTag("spec_input_shape_field")
                    )

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        listOf("1, 4", "1, 16", "1, 32", "1, 120", "1, 1, 28, 28", "1, 3, 32, 32").forEach { preset ->
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(ObsidianElevated)
                                    .border(1.dp, ObsidianBorder, RoundedCornerShape(6.dp))
                                    .clickable { shapeText = preset }
                                    .padding(horizontal = 8.dp, vertical = 4.dp)
                            ) {
                                Text("[$preset]", style = MaterialTheme.typography.labelSmall, color = CyanVulkan)
                            }
                        }
                    }

                    Text("Input Tensor DType", style = MaterialTheme.typography.labelSmall, color = TextSecondary)
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        TensorDtype.entries.forEach { dt ->
                            val isSel = selectedDtype == dt
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(if (isSel) CyanVulkan else ObsidianElevated)
                                    .border(1.dp, if (isSel) CyanVulkan else ObsidianBorder, RoundedCornerShape(6.dp))
                                    .clickable { selectedDtype = dt }
                                    .padding(horizontal = 8.dp, vertical = 5.dp)
                            ) {
                                Text(dt.label, style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold), color = if (isSel) ObsidianVoid else TextPrimary)
                            }
                        }
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        OutlinedTextField(
                            value = methodText,
                            onValueChange = { methodText = it },
                            label = { Text("Method", style = MaterialTheme.typography.labelSmall) },
                            singleLine = true,
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = PurpleTorch,
                                unfocusedBorderColor = ObsidianBorder,
                                focusedTextColor = TextPrimary,
                                unfocusedTextColor = TextPrimary
                            ),
                            modifier = Modifier.weight(1.2f)
                        )
                        OutlinedTextField(
                            value = outDimText,
                            onValueChange = { outDimText = it.filter { ch -> ch.isDigit() } },
                            label = { Text("Output Dim", style = MaterialTheme.typography.labelSmall) },
                            singleLine = true,
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = EmeraldValid,
                                unfocusedBorderColor = ObsidianBorder,
                                focusedTextColor = TextPrimary,
                                unfocusedTextColor = TextPrimary
                            ),
                            modifier = Modifier.weight(1f)
                        )
                    }

                    if (meta != null && meta.entryMethods.isNotEmpty()) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            meta.entryMethods.forEach { m ->
                                val isSel = methodText == m
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .background(if (isSel) PurpleTorch.copy(alpha = 0.2f) else ObsidianElevated)
                                        .border(1.dp, if (isSel) PurpleTorch else ObsidianBorder, RoundedCornerShape(6.dp))
                                        .clickable { methodText = m }
                                        .padding(horizontal = 8.dp, vertical = 4.dp)
                                ) {
                                    Text("$m()", style = MaterialTheme.typography.labelSmall, color = if (isSel) PurpleTorch else TextSecondary)
                                }
                            }
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("Apply Softmax", style = MaterialTheme.typography.bodySmall, color = TextPrimary)
                            Text("Turn off for regression / raw logits", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                        }
                        Switch(
                            checked = applySoftmaxChecked,
                            onCheckedChange = { applySoftmaxChecked = it },
                            colors = SwitchDefaults.colors(checkedThumbColor = ObsidianVoid, checkedTrackColor = EmeraldValid)
                        )
                    }

                    OutlinedTextField(
                        value = labelsText,
                        onValueChange = { labelsText = it },
                        label = { Text("Class Labels (comma-separated, optional)", style = MaterialTheme.typography.labelSmall) },
                        maxLines = 2,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = AmberXNNPACK,
                            unfocusedBorderColor = ObsidianBorder,
                            focusedTextColor = TextPrimary,
                            unfocusedTextColor = TextPrimary
                        ),
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        val parsedShape = shapeText.split(",", "x", "×", " ")
                            .mapNotNull { it.trim().toIntOrNull() }
                            .filter { it > 0 }
                            .ifEmpty { initialShape }
                        val parsedOut = (outDimText.toIntOrNull() ?: cfg.outputDim).coerceIn(1, 65536)
                        val parsedMethod = methodText.trim().ifEmpty { "forward" }
                        val parsedLabels = labelsText.split(",").map { it.trim() }.filter { it.isNotEmpty() }
                        showModelSpecDialog = false
                        onApplyModelSpec(parsedShape, selectedDtype, parsedOut, parsedMethod, applySoftmaxChecked, parsedLabels)
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid)
                ) {
                    Text("Apply Spec", fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = { showModelSpecDialog = false }) {
                    Text("Cancel", color = TextSecondary)
                }
            }
        )
    }

    if (showBulkTensorDialog) {
        var bulkText by remember(showBulkTensorDialog) {
            mutableStateOf(
                uiState.manualInputs.take(256).joinToString(", ") {
                    if (cfg.inputDtype == TensorDtype.FLOAT32) String.format(Locale.US, "%.3f", it) else it.toInt().toString()
                }
            )
        }
        AlertDialog(
            onDismissRequest = { showBulkTensorDialog = false },
            containerColor = ObsidianSurface,
            title = {
                Text(
                    text = "Bulk Input Tensor (${uiState.manualInputs.size} values)",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                    color = TextPrimary
                )
            },
            text = {
                OutlinedTextField(
                    value = bulkText,
                    onValueChange = { bulkText = it },
                    label = { Text("Comma or space separated numbers", style = MaterialTheme.typography.labelSmall) },
                    maxLines = 6,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = CyanVulkan,
                        unfocusedBorderColor = ObsidianBorder,
                        focusedTextColor = TextPrimary,
                        unfocusedTextColor = TextPrimary
                    ),
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                Button(
                    onClick = {
                        val parsed = bulkText.split(Regex("[,\\s;]+"))
                            .mapNotNull { it.trim().toFloatOrNull() }
                        showBulkTensorDialog = false
                        if (parsed.isNotEmpty()) {
                            onSetManualInputsBulk(parsed)
                        }
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid)
                ) {
                    Text("Apply Tensor", fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = { showBulkTensorDialog = false }) {
                    Text("Cancel", color = TextSecondary)
                }
            }
        )
    }

    if (showCustomRangeDialog) {
        var minStr by remember(showCustomRangeDialog) { mutableStateOf(cfg.featureMin.toString()) }
        var maxStr by remember(showCustomRangeDialog) { mutableStateOf(cfg.featureMax.toString()) }
        AlertDialog(
            onDismissRequest = { showCustomRangeDialog = false },
            containerColor = ObsidianSurface,
            title = {
                Text(
                    text = "Custom Slider Range",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                    color = TextPrimary
                )
            },
            text = {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(
                        value = minStr,
                        onValueChange = { minStr = it },
                        label = { Text("Min", style = MaterialTheme.typography.labelSmall) },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = AmberXNNPACK,
                            unfocusedBorderColor = ObsidianBorder,
                            focusedTextColor = TextPrimary,
                            unfocusedTextColor = TextPrimary
                        ),
                        modifier = Modifier.weight(1f)
                    )
                    OutlinedTextField(
                        value = maxStr,
                        onValueChange = { maxStr = it },
                        label = { Text("Max", style = MaterialTheme.typography.labelSmall) },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = AmberXNNPACK,
                            unfocusedBorderColor = ObsidianBorder,
                            focusedTextColor = TextPrimary,
                            unfocusedTextColor = TextPrimary
                        ),
                        modifier = Modifier.weight(1f)
                    )
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        val lo = minStr.toFloatOrNull() ?: cfg.featureMin
                        val hi = (maxStr.toFloatOrNull() ?: cfg.featureMax).let { if (it > lo) it else lo + 1f }
                        showCustomRangeDialog = false
                        onUpdateConfig { cur -> cur.copy(featureMin = lo, featureMax = hi) }
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = AmberXNNPACK, contentColor = ObsidianVoid)
                ) {
                    Text("Set Range", fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = { showCustomRangeDialog = false }) {
                    Text("Cancel", color = TextSecondary)
                }
            }
        )
    }
}

@Composable
private fun InfInlineActionPill(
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
            modifier = Modifier.size(14.dp)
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
private fun InfDropdownPill(
    label: String,
    value: String,
    accent: androidx.compose.ui.graphics.Color,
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

private fun resolvePredictionLabel(
    classIndex: Int,
    config: PipelineConfig,
    isGenerativeOutput: Boolean
): String {
    config.classLabels.getOrNull(classIndex)?.takeIf { it.isNotBlank() }?.let { return it }
    if (isGenerativeOutput) {
        return config.tokenizerSpec().displayToken(classIndex)
    }
    return "Class $classIndex"
}

@Composable
private fun CameraXAnalyzerPreview(
    lifecycleOwner: androidx.lifecycle.LifecycleOwner,
    imageScale: Float,
    imageColorMode: String,
    sampleIntervalMs: Long,
    targetDim: Int = 4,
    inputShape: List<Int> = emptyList(),
    onFeaturesExtracted: (FloatArray) -> Unit,
    onError: (String) -> Unit
) {
    val context = LocalContext.current
    val previewView = remember {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    val curScale by rememberUpdatedState(imageScale)
    val curColorMode by rememberUpdatedState(imageColorMode)
    val curIntervalMs by rememberUpdatedState(sampleIntervalMs)
    val curTargetDim by rememberUpdatedState(targetDim.coerceIn(1, 262144))
    val curShape by rememberUpdatedState(inputShape)

    DisposableEffect(lifecycleOwner) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        var lastAnalyzeMs = 0L

        providerFuture.addListener({
            try {
                val cameraProvider = providerFuture.get()
                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = previewView.surfaceProvider
                }
                val analyzer = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                    .also { analysis ->
                        analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                            try {
                                val now = System.currentTimeMillis()
                                if (now - lastAnalyzeMs >= curIntervalMs && imageProxy.planes.isNotEmpty()) {
                                    lastAnalyzeMs = now
                                    val yPlane = imageProxy.planes[0]
                                    val buffer = yPlane.buffer
                                    val bytes = ByteArray(buffer.remaining())
                                    buffer.get(bytes)

                                    val w = imageProxy.width.coerceAtLeast(1)
                                    val h = imageProxy.height.coerceAtLeast(1)
                                    val rowStride = yPlane.rowStride
                                    val desiredDim = curTargetDim
                                    val shape = curShape
                                    val scale = curScale
                                    val mode = curColorMode

                                    if (desiredDim > 6 || shape.size >= 3 || mode.startsWith("tensor_")) {
                                        val uPlane = imageProxy.planes.getOrNull(1)
                                        val vPlane = imageProxy.planes.getOrNull(2)
                                        val uBytes = uPlane?.let { p ->
                                            ByteArray(p.buffer.remaining()).also { p.buffer.get(it) }
                                        }
                                        val vBytes = vPlane?.let { p ->
                                            ByteArray(p.buffer.remaining()).also { p.buffer.get(it) }
                                        }
                                        val uRowStride = uPlane?.rowStride ?: 0
                                        val uPixStride = uPlane?.pixelStride ?: 1
                                        val vRowStride = vPlane?.rowStride ?: 0
                                        val vPixStride = vPlane?.pixelStride ?: 1

                                        var channels = 1
                                        var outH = 1
                                        var outW = desiredDim
                                        var isNchw = true

                                        when {
                                            shape.size == 4 && (shape[1] == 1 || shape[1] == 3 || shape[1] == 4) -> {
                                                channels = shape[1].coerceAtLeast(1)
                                                outH = shape[2].coerceAtLeast(1)
                                                outW = shape[3].coerceAtLeast(1)
                                                isNchw = true
                                            }
                                            shape.size == 4 && (shape[3] == 1 || shape[3] == 3 || shape[3] == 4) -> {
                                                outH = shape[1].coerceAtLeast(1)
                                                outW = shape[2].coerceAtLeast(1)
                                                channels = shape[3].coerceAtLeast(1)
                                                isNchw = false
                                            }
                                            shape.size == 3 && (shape[0] == 1 || shape[0] == 3) -> {
                                                channels = shape[0].coerceAtLeast(1)
                                                outH = shape[1].coerceAtLeast(1)
                                                outW = shape[2].coerceAtLeast(1)
                                                isNchw = true
                                            }
                                            shape.size == 3 && (shape[2] == 1 || shape[2] == 3) -> {
                                                outH = shape[0].coerceAtLeast(1)
                                                outW = shape[1].coerceAtLeast(1)
                                                channels = shape[2].coerceAtLeast(1)
                                                isNchw = false
                                            }
                                            mode == "tensor_rgb" && desiredDim % 3 == 0 -> {
                                                channels = 3
                                                val perCh = desiredDim / 3
                                                val side = sqrt(perCh.toDouble()).toInt().coerceAtLeast(1)
                                                outH = side
                                                outW = (perCh / side).coerceAtLeast(1)
                                                isNchw = true
                                            }
                                            else -> {
                                                channels = 1
                                                val side = sqrt(desiredDim.toDouble()).toInt().coerceAtLeast(1)
                                                outH = side
                                                outW = (desiredDim / side).coerceAtLeast(1)
                                                isNchw = true
                                            }
                                        }

                                        val out = FloatArray(desiredDim)
                                        val hw = (outH * outW).coerceAtLeast(1)
                                        val signed = mode == "tensor_signed"
                                        for (oy in 0 until outH) {
                                            val sy = ((oy * h) / outH).coerceIn(0, h - 1)
                                            for (ox in 0 until outW) {
                                                val sx = ((ox * w) / outW).coerceIn(0, w - 1)
                                                val yIdx = sy * rowStride + sx
                                                val yVal = if (yIdx in bytes.indices) (bytes[yIdx].toInt() and 0xFF).toFloat() else 0f
                                                val rNorm: Float
                                                val gNorm: Float
                                                val bNorm: Float
                                                if (channels >= 3 && uBytes != null && vBytes != null) {
                                                    val uIdx = (sy / 2) * uRowStride + (sx / 2) * uPixStride
                                                    val vIdx = (sy / 2) * vRowStride + (sx / 2) * vPixStride
                                                    val uVal = (if (uIdx in uBytes.indices) (uBytes[uIdx].toInt() and 0xFF) else 128) - 128f
                                                    val vVal = (if (vIdx in vBytes.indices) (vBytes[vIdx].toInt() and 0xFF) else 128) - 128f
                                                    val r = ((yVal + 1.402f * vVal) / 255f).coerceIn(0f, 1f)
                                                    val g = ((yVal - 0.344136f * uVal - 0.714136f * vVal) / 255f).coerceIn(0f, 1f)
                                                    val b = ((yVal + 1.772f * uVal) / 255f).coerceIn(0f, 1f)
                                                    rNorm = if (signed) (r * 2f - 1f) * scale else r * scale
                                                    gNorm = if (signed) (g * 2f - 1f) * scale else g * scale
                                                    bNorm = if (signed) (b * 2f - 1f) * scale else b * scale
                                                } else {
                                                    val l = (yVal / 255f).coerceIn(0f, 1f)
                                                    val v = if (signed) (l * 2f - 1f) * scale else l * scale
                                                    rNorm = v; gNorm = v; bNorm = v
                                                }
                                                val pixIdx = oy * outW + ox
                                                if (channels == 1) {
                                                    if (pixIdx < desiredDim) out[pixIdx] = rNorm
                                                } else if (isNchw) {
                                                    if (pixIdx < desiredDim) out[pixIdx] = rNorm
                                                    if (hw + pixIdx < desiredDim) out[hw + pixIdx] = gNorm
                                                    if (2 * hw + pixIdx < desiredDim) out[2 * hw + pixIdx] = bNorm
                                                } else {
                                                    val base = pixIdx * channels
                                                    if (base < desiredDim) out[base] = rNorm
                                                    if (base + 1 < desiredDim) out[base + 1] = gNorm
                                                    if (base + 2 < desiredDim) out[base + 2] = bNorm
                                                }
                                            }
                                        }
                                        onFeaturesExtracted(out)
                                    } else {
                                        var q0 = 0L
                                        var q1 = 0L
                                        var q2 = 0L
                                        var q3 = 0L
                                        var c0 = 0
                                        var c1 = 0
                                        var c2 = 0
                                        var c3 = 0
                                        var lumaMin = 255
                                        var lumaMax = 0
                                        var lumaSqSum = 0.0
                                        var centerSum = 0L
                                        var centerCnt = 0

                                        val stepY = maxOf(1, h / 24)
                                        val stepX = maxOf(1, w / 24)
                                        for (y in 0 until h step stepY) {
                                            val rowOffset = y * rowStride
                                            for (x in 0 until w step stepX) {
                                                val idx = rowOffset + x
                                                if (idx < bytes.size) {
                                                    val luma = bytes[idx].toInt() and 0xFF
                                                    if (luma < lumaMin) lumaMin = luma
                                                    if (luma > lumaMax) lumaMax = luma
                                                    val norm = luma / 255.0
                                                    lumaSqSum += norm * norm
                                                    if (x in (w / 4)..(3 * w / 4) && y in (h / 4)..(3 * h / 4)) {
                                                        centerSum += luma
                                                        centerCnt++
                                                    }
                                                    when {
                                                        y < h / 2 && x < w / 2 -> { q0 += luma; c0++ }
                                                        y < h / 2 && x >= w / 2 -> { q1 += luma; c1++ }
                                                        y >= h / 2 && x < w / 2 -> { q2 += luma; c2++ }
                                                        else -> { q3 += luma; c3++ }
                                                    }
                                                }
                                            }
                                        }

                                        val totalCnt = maxOf(1, c0 + c1 + c2 + c3)
                                        val baseFeatures = when (mode) {
                                            "rgb_luma" -> {
                                                val meanLuma = ((q0 + q1 + q2 + q3).toFloat() / totalCnt) / 255f
                                                val contrast = ((lumaMax - lumaMin) / 255f).coerceIn(0f, 1f)
                                                val centerBias = ((centerSum.toFloat() / maxOf(1, centerCnt)) / 255f)
                                                val rms = sqrt(lumaSqSum / totalCnt).toFloat()
                                                floatArrayOf(meanLuma * scale, contrast * scale, centerBias * scale, rms * scale)
                                            }
                                            "patch_grid" -> {
                                                val f0 = ((q0.toFloat() / maxOf(1, c0)) / 255f) * scale
                                                val f1 = ((q1.toFloat() / maxOf(1, c1)) / 255f) * scale
                                                val f2 = ((q2.toFloat() / maxOf(1, c2)) / 255f) * scale
                                                val f3 = ((q3.toFloat() / maxOf(1, c3)) / 255f) * scale
                                                val center = ((centerSum.toFloat() / maxOf(1, centerCnt)) / 255f) * scale
                                                val contrast = ((lumaMax - lumaMin) / 255f) * scale
                                                floatArrayOf(f0, f1, f2, f3, center, contrast)
                                            }
                                            else -> floatArrayOf(
                                                ((q0.toFloat() / maxOf(1, c0)) / 255f) * scale,
                                                ((q1.toFloat() / maxOf(1, c1)) / 255f) * scale,
                                                ((q2.toFloat() / maxOf(1, c2)) / 255f) * scale,
                                                ((q3.toFloat() / maxOf(1, c3)) / 255f) * scale
                                            )
                                        }
                                        val features = if (baseFeatures.size == desiredDim) {
                                            baseFeatures
                                        } else {
                                            FloatArray(desiredDim) { i -> baseFeatures[i % baseFeatures.size] }
                                        }
                                        onFeaturesExtracted(features)
                                    }
                                }
                            } finally {
                                imageProxy.close()
                            }
                        }
                    }

                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analyzer
                )
            } catch (e: Exception) {
                Log.w("ExecuLabCamera", "CameraX bind failed", e)
                onError("CameraX unavailable: ${e.localizedMessage ?: "No hardware camera found"}")
            }
        }, ContextCompat.getMainExecutor(context))

        onDispose {
            try {
                if (providerFuture.isDone) {
                    providerFuture.get().unbindAll()
                }
            } catch (_: Exception) {
            }
            analysisExecutor.shutdown()
        }
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(170.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(ObsidianVoid)
            .border(1.dp, CyanVulkan.copy(alpha = 0.5f), RoundedCornerShape(8.dp))
    ) {
        AndroidView(
            factory = { previewView },
            modifier = Modifier.fillMaxSize()
        )
        Text(
            text = "CAMERAX (${imageColorMode.uppercase(Locale.US)}) -> EXECUTORCH",
            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
            color = CyanVulkan,
            modifier = Modifier
                .align(Alignment.BottomStart)
                .padding(8.dp)
                .background(ObsidianVoid.copy(alpha = 0.75f), RoundedCornerShape(4.dp))
                .padding(horizontal = 6.dp, vertical = 2.dp)
        )
    }
}
