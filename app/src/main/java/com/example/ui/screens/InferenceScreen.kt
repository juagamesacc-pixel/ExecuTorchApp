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
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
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
import com.example.engine.ModelTaskType
import com.example.engine.PipelineConfig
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
    onRunBatchInference: (WorkspaceFile) -> Unit,
    onFeedSensorTensor: (FloatArray) -> Unit,
    onAudioBandsUpdated: (FloatArray) -> Unit,
    onOpenInspector: (InspectorSheetType) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cfg = uiState.activeConfig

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
    var lastImageLabel by remember { mutableStateOf<String?>(null) }

    val latestFeedSensor by rememberUpdatedState(onFeedSensorTensor)
    val latestAudioCallback by rememberUpdatedState(onAudioBandsUpdated)
    val latestImageScale by rememberUpdatedState(cfg.imageScale)
    val latestImageColorMode by rememberUpdatedState(cfg.imageColorMode)
    val latestAudioGain by rememberUpdatedState(cfg.audioGain)

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        if (!granted) cameraError = "Camera permission denied."
    }

    val audioLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasAudioPermission = granted
        if (!granted) audioError = "Microphone permission denied."
    }

    // Zero-permission Photo Picker for image tensor extraction (Google Play Policy compliant)
    val photoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        if (uri != null) {
            try {
                val opts = BitmapFactory.Options().apply { inSampleSize = 8 }
                val bmp = context.contentResolver.openInputStream(uri)?.use { stream ->
                    BitmapFactory.decodeStream(stream, null, opts)
                }
                if (bmp != null) {
                    val features = extractBitmapFeatures(bmp, latestImageScale, latestImageColorMode)
                    bmp.recycle()
                    lastImageLabel = "Sampled Image (${latestImageColorMode}) -> [${features.joinToString(", ") { String.format(Locale.US, "%.2f", it) }}]"
                    latestFeedSensor(features)
                }
            } catch (e: Exception) {
                cameraError = "Image decode error: ${e.localizedMessage}"
            }
        }
    }

    // Real AudioRecord PCM capture & config-driven spectral/energy feature extraction
    LaunchedEffect(uiState.inputMode, hasAudioPermission, cfg.audioSampleRateHz, cfg.audioFrameSize) {
        if (uiState.inputMode != InferenceInputMode.AUDIO || !hasAudioPermission) return@LaunchedEffect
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
                            val bands = computeAudioBands(buffer, read, latestAudioGain)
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
                val activeInDim = uiState.inspectedBinaryMetadata?.inputDim ?: cfg.inputDim
                val activeOutDim = uiState.inspectedBinaryMetadata?.outputDim ?: cfg.outputDim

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
                            text = "${cfg.taskType.label} • ${cfg.architecture} • [$activeInDim → $activeOutDim]",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextMuted
                        )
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
                        text = mode.label,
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
                        val vocab = cfg.effectiveVocab
                        val ctxLen = CharSequenceCodec.contextLengthFor(uiState.inspectedBinaryMetadata, vocab)
                        val isGenCapable = cfg.isGenerativeCapable(uiState.inspectedBinaryMetadata)

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "AUTOREGRESSIVE SEQUENCE GENERATOR",
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                                color = CyanVulkan
                            )
                            Text(
                                text = "Ctx $ctxLen • Vocab ${vocab.length} • ${uiState.generatedCharsCount} tok",
                                style = MaterialTheme.typography.labelSmall,
                                color = EmeraldValid
                            )
                        }

                        if (!isGenCapable && uiState.inspectedBinaryMetadata != null) {
                            Spacer(modifier = Modifier.height(6.dp))
                            Text(
                                text = "Loaded model outputs ${uiState.inspectedBinaryMetadata.outputDim} dims (configured vocab expects ${vocab.length}).",
                                style = MaterialTheme.typography.labelSmall,
                                color = AmberXNNPACK
                            )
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
                                listOf(48, 72, 128, 256).forEach { lenOpt ->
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
                            if (!uiState.isGeneratingText) {
                                Button(
                                    onClick = onStartTextGeneration,
                                    enabled = isGenCapable && !uiState.isTraining,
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
                                enabled = isGenCapable && !uiState.isGeneratingText && !uiState.isTraining,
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
                        val safeMin = cfg.featureMin
                        val safeMax = if (cfg.featureMax > cfg.featureMin) cfg.featureMax else cfg.featureMin + 1.0f
                        var showRangeMenu by remember { mutableStateOf(false) }
                        val currentRangeLabel = when {
                            abs(safeMin) < 0.01f && abs(safeMax - 1f) < 0.01f -> "0..1"
                            abs(safeMin + 1f) < 0.01f && abs(safeMax - 1f) < 0.01f -> "-1..1"
                            abs(safeMin) < 0.01f && abs(safeMax - 10f) < 0.01f -> "0..10"
                            else -> "${safeMin.toInt()}..${safeMax.toInt()}"
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "TENSOR [1, ${uiState.manualInputs.size}]",
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 0.8.sp),
                                color = TextPrimary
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
                                        Triple(0f, 10f, "0..10")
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

                        Spacer(modifier = Modifier.height(8.dp))

                        if (uiState.manualInputs.size > 16) {
                            Text(
                                text = "Swipe horizontally • showing first 16 of ${uiState.manualInputs.size} features",
                                style = MaterialTheme.typography.labelSmall,
                                color = TextMuted
                            )
                            Spacer(modifier = Modifier.height(6.dp))
                        }

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            uiState.manualInputs.take(16).forEachIndexed { idx, value ->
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
                                            text = String.format(Locale.US, "%.2f", value),
                                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                            color = CyanVulkan
                                        )
                                    }
                                    Slider(
                                        value = value.coerceIn(safeMin, safeMax),
                                        onValueChange = { onUpdateManualInput(idx, it) },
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
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "DATASET BATCH PROFILER",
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

                        val valDataset = uiState.selectedValDataset ?: uiState.selectedDataset
                        if (valDataset != null) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(text = "Dataset: ${valDataset.name}", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                                Button(
                                    onClick = { onRunBatchInference(valDataset) },
                                    enabled = !uiState.isBatchEvaluating,
                                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                    shape = RoundedCornerShape(8.dp),
                                    modifier = Modifier.testTag("run_batch_button").height(36.dp)
                                ) {
                                    Text("Run Batch", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                }
                            }

                            Spacer(modifier = Modifier.height(10.dp))

                            if (uiState.batchResults.isEmpty()) {
                                Text(
                                    text = "Tap 'Run Batch' to profile samples in ${valDataset.name} through the native runtime.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextMuted
                                )
                            } else {
                                val avgLat = uiState.batchResults.map { it.latencyMs }.average().toFloat()
                                val isGenCapable = cfg.isGenerativeCapable(uiState.inspectedBinaryMetadata)
                                val passingCount = uiState.batchResults.count { it.confidence >= cfg.confidenceThreshold }
                                Text(
                                    text = "${uiState.batchResults.size} evaluated ($passingCount ≥ ${(cfg.confidenceThreshold * 100).toInt()}%) • Avg ${String.format(Locale.US, "%.2f", avgLat)} ms",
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
                                    uiState.batchResults.take(25).forEach { row ->
                                        val featSummary = if (row.features.size > 4) {
                                            "[${row.features.take(4).joinToString(", ") { String.format(Locale.US, "%.1f", it) }}, …(${row.features.size}d)]"
                                        } else {
                                            "[${row.features.joinToString(", ") { String.format(Locale.US, "%.1f", it) }}]"
                                        }
                                        val classText = resolvePredictionLabel(row.predictedClass, cfg, isGenCapable)
                                        val aboveThreshold = row.confidence >= cfg.confidenceThreshold
                                        val predLabel = "$classText (${(row.confidence * 100).toInt()}%)"
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(vertical = 2.dp)
                                                .background(ObsidianVoid)
                                                .padding(6.dp),
                                            horizontalArrangement = Arrangement.SpaceBetween
                                        ) {
                                            Text(
                                                text = "#${row.index}: $featSummary",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = TextPrimary
                                            )
                                            Text(
                                                text = predLabel,
                                                style = MaterialTheme.typography.labelSmall,
                                                color = if (aboveThreshold) EmeraldValid else AmberXNNPACK
                                            )
                                            Text(
                                                text = "${String.format(Locale.US, "%.2f", row.latencyMs)} ms",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = CyanVulkan
                                            )
                                        }
                                    }
                                }
                            }
                        } else {
                            Text(
                                text = "No dataset found in /datasets.",
                                style = MaterialTheme.typography.bodySmall,
                                color = TextMuted
                            )
                        }
                    }

                    InferenceInputMode.CAMERA -> {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "VISION / CAMERA TENSOR INPUT",
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                                color = TextPrimary
                            )
                            Button(
                                onClick = {
                                    photoPickerLauncher.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                    )
                                },
                                colors = ButtonDefaults.buttonColors(containerColor = ObsidianElevated, contentColor = CyanVulkan),
                                border = BorderStroke(1.dp, ObsidianBorder),
                                shape = RoundedCornerShape(6.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                modifier = Modifier
                                    .testTag("pick_photo_button")
                                    .height(34.dp)
                            ) {
                                Icon(Icons.Default.Image, contentDescription = "Pick Photo", modifier = Modifier.size(14.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("Photo Picker", style = MaterialTheme.typography.labelSmall)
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
                            listOf("luma_quads" to "Quads", "rgb_luma" to "RGB", "patch_grid" to "Grid").forEach { (mKey, mLbl) ->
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

                        lastImageLabel?.let { label ->
                            Text(text = label, style = MaterialTheme.typography.labelSmall, color = EmeraldValid)
                            Spacer(modifier = Modifier.height(6.dp))
                        }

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

                        if (!hasCameraPermission) {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(12.dp),
                                horizontalAlignment = Alignment.CenterHorizontally
                            ) {
                                Text(
                                    text = "Grant Camera permission for live CameraX frame analysis, or use Photo Picker above.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextSecondary
                                )
                                Spacer(modifier = Modifier.height(10.dp))
                                Button(
                                    onClick = { cameraLauncher.launch(Manifest.permission.CAMERA) },
                                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                    modifier = Modifier.height(48.dp)
                                ) {
                                    Icon(imageVector = Icons.Default.CameraAlt, contentDescription = "Camera")
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text("Enable Live CameraX")
                                }
                            }
                        } else {
                            CameraXAnalyzerPreview(
                                lifecycleOwner = lifecycleOwner,
                                imageScale = cfg.imageScale,
                                imageColorMode = cfg.imageColorMode,
                                sampleIntervalMs = cfg.cameraIntervalMs.toLong(),
                                onFeaturesExtracted = { features -> latestFeedSensor(features) },
                                onError = { msg -> cameraError = msg }
                            )
                        }
                    }

                    InferenceInputMode.AUDIO -> {
                        Text(
                            text = "AUDIO / SIGNAL PCM ENERGY SPECTRUM",
                            style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                            color = TextPrimary
                        )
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

                        if (!hasAudioPermission) {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(12.dp),
                                horizontalAlignment = Alignment.CenterHorizontally
                            ) {
                                Text(
                                    text = "Microphone permission required to capture ${cfg.audioSampleRateHz / 1000}kHz PCM frames via AudioRecord.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextSecondary
                                )
                                Spacer(modifier = Modifier.height(10.dp))
                                Button(
                                    onClick = { audioLauncher.launch(Manifest.permission.RECORD_AUDIO) },
                                    colors = ButtonDefaults.buttonColors(containerColor = AmberXNNPACK, contentColor = ObsidianVoid),
                                    modifier = Modifier.height(48.dp)
                                ) {
                                    Icon(imageVector = Icons.Default.GraphicEq, contentDescription = "Mic")
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text("Enable Microphone")
                                }
                            }
                        } else {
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
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Generalized Config-Driven Inference Output Prediction Card
        uiState.inferenceOutput?.let { out ->
            Card(
                colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
                border = BorderStroke(1.dp, CyanVulkan.copy(alpha = 0.5f)),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(12.dp)) {
                    val isGenOutput = cfg.isGenerativeCapable(uiState.inspectedBinaryMetadata) &&
                        out.probabilities.size == cfg.effectiveVocab.length
                    val predictedClassIdx = out.probabilities.indices.maxByOrNull { out.probabilities[it] } ?: 0
                    val headlineValue = resolvePredictionLabel(predictedClassIdx, cfg, isGenOutput)

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column {
                            Text(
                                text = if (isGenOutput) "NEXT SEQUENCE TOKEN" else "PREDICTED OUTPUT",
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
                            text = if (isGenOutput) "Top-${cfg.topK} Tokens" else "Distribution (Top ${cfg.topK})",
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

                    val itemsToShow: List<Pair<Int, Float>> = CharSequenceCodec.topTokenCandidates(
                        out.probabilities,
                        topK = cfg.topK.coerceIn(1, out.probabilities.size.coerceAtLeast(1))
                    )

                    // Horizontal-scroll probability distribution cards (constant height regardless of Top-K)
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        itemsToShow.forEach { (idx, prob) ->
                            val name = resolvePredictionLabel(idx, cfg, isGenOutput)
                            val animatedProb by animateFloatAsState(targetValue = prob, label = "prob_bar")
                            val isWinner = idx == predictedClassIdx
                            val meetsConf = prob >= cfg.confidenceThreshold
                            val barColor = when {
                                isWinner && meetsConf -> EmeraldValid
                                isWinner -> AmberXNNPACK
                                else -> CyanVulkan
                            }
                            Column(
                                modifier = Modifier
                                    .width(104.dp)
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
                                        maxLines = 1
                                    )
                                    Text(
                                        text = "${String.format(Locale.US, "%.0f", prob * 100)}%",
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

        Spacer(modifier = Modifier.height(78.dp))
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
        return CharSequenceCodec.displayToken(classIndex, config.effectiveVocab)
    }
    return "Class $classIndex"
}

@Composable
private fun CameraXAnalyzerPreview(
    lifecycleOwner: androidx.lifecycle.LifecycleOwner,
    imageScale: Float,
    imageColorMode: String,
    sampleIntervalMs: Long,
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

                                    val scale = curScale
                                    val totalCnt = maxOf(1, c0 + c1 + c2 + c3)
                                    val features = when (curColorMode) {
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
                                    onFeaturesExtracted(features)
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

private fun extractBitmapFeatures(
    bitmap: Bitmap,
    scale: Float = 1.0f,
    colorMode: String = "luma_quads"
): FloatArray {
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

    val w = bitmap.width
    val h = bitmap.height
    val stepX = maxOf(1, w / 32)
    val stepY = maxOf(1, h / 32)
    for (y in 0 until h step stepY) {
        for (x in 0 until w step stepX) {
            val px = bitmap.getPixel(x, y)
            val r = ((px shr 16) and 0xFF) / 255.0
            val g = ((px shr 8) and 0xFF) / 255.0
            val b = (px and 0xFF) / 255.0
            val luma = 0.299 * r + 0.587 * g + 0.114 * b
            rSum += r
            gSum += g
            bSum += b
            lumaSqSum += luma * luma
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
    return when (colorMode) {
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
}

private fun computeAudioBands(samples: ShortArray, count: Int, gain: Float = 1.0f): FloatArray {
    if (count <= 1) return floatArrayOf(0.08f, 0.08f, 0.08f, 0.08f)

    var sqSum = 0.0
    var lowDiffSum = 0.0
    var zeroCrossings = 0
    var peak = 0

    var prev = samples[0].toInt()
    for (i in 0 until count) {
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

    val rms = sqrt(sqSum / count).toFloat()
    val avgDelta = (lowDiffSum / count).toFloat()
    val zcr = (zeroCrossings.toFloat() / count).coerceIn(0f, 1f)
    val peakNorm = (peak / 32768f).coerceIn(0f, 1f)
    val g = gain.coerceIn(0.2f, 10.0f)

    return floatArrayOf(
        (rms * 4.5f * g).coerceIn(0.05f, 1.0f),
        (avgDelta * 5.0f * g).coerceIn(0.05f, 1.0f),
        (zcr * 2.5f * g).coerceIn(0.05f, 1.0f),
        (peakNorm * g).coerceIn(0.05f, 1.0f)
    )
}
