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
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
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
    onSetInputMode: (InferenceInputMode) -> Unit,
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
                    val features = extractBitmapFeatures(bmp)
                    bmp.recycle()
                    lastImageLabel = "Sampled Image -> [${features.joinToString(", ") { String.format(Locale.US, "%.2f", it) }}]"
                    latestFeedSensor(features)
                }
            } catch (e: Exception) {
                cameraError = "Image decode error: ${e.localizedMessage}"
            }
        }
    }

    // Real AudioRecord PCM capture & spectral/energy feature extraction
    LaunchedEffect(uiState.inputMode, hasAudioPermission) {
        if (uiState.inputMode != InferenceInputMode.AUDIO || !hasAudioPermission) return@LaunchedEffect
        audioError = null
        withContext(Dispatchers.IO) {
            val sampleRate = 16000
            val minBuf = AudioRecord.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            if (minBuf <= 0) {
                audioError = "AudioRecord unavailable on this hardware configuration."
                return@withContext
            }

            var recorder: AudioRecord? = null
            try {
                @SuppressLint("MissingPermission")
                val rec = AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    maxOf(minBuf, 2048)
                )
                if (rec.state != AudioRecord.STATE_INITIALIZED) {
                    audioError = "Microphone failed to initialize (AudioRecord uninitialized)."
                    rec.release()
                    return@withContext
                }
                recorder = rec
                rec.startRecording()
                val buffer = ShortArray(1024)
                var lastEmit = 0L

                while (isActive) {
                    val read = rec.read(buffer, 0, buffer.size)
                    if (read > 0) {
                        val now = System.currentTimeMillis()
                        if (now - lastEmit >= 220L) {
                            lastEmit = now
                            val bands = computeAudioBands(buffer, read)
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
        // Model Selection Banner
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "ACTIVE EXECUTORCH MODEL",
                        style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                        color = CyanVulkan
                    )
                    val activeInDim = uiState.inspectedBinaryMetadata?.inputDim ?: uiState.manualInputs.size
                    val activeOutDim = uiState.inspectedBinaryMetadata?.outputDim ?: 3
                    Text(
                        text = "Tensor: [1, $activeInDim] -> [$activeOutDim]",
                        style = MaterialTheme.typography.labelSmall,
                        color = TextMuted
                    )
                }

                Spacer(modifier = Modifier.height(8.dp))

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    uiState.modelsList.forEach { model ->
                        val isSelected = model == uiState.selectedInferenceModel
                        Box(
                            modifier = Modifier
                                .defaultMinSize(minHeight = 36.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(if (isSelected) CyanVulkan.copy(alpha = 0.2f) else ObsidianElevated)
                                .border(1.dp, if (isSelected) CyanVulkan else ObsidianBorder, RoundedCornerShape(6.dp))
                                .clickable { onSelectModel(model) }
                                .padding(horizontal = 10.dp, vertical = 6.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = model.name,
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                                color = if (isSelected) CyanVulkan else TextPrimary
                            )
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(10.dp))

        // Input Mode Switcher
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            InferenceInputMode.values().forEach { mode ->
                val isSelected = uiState.inputMode == mode
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 44.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (isSelected) CyanVulkan else ObsidianElevated)
                        .border(1.dp, if (isSelected) CyanVulkan else ObsidianBorder, RoundedCornerShape(8.dp))
                        .clickable { onSetInputMode(mode) }
                        .padding(vertical = 8.dp, horizontal = 4.dp),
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

        Spacer(modifier = Modifier.height(10.dp))

        // Input Content Card based on InputMode
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                when (uiState.inputMode) {
                    InferenceInputMode.MANUAL -> {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "MANUAL INPUT TENSOR [1, ${uiState.manualInputs.size}]",
                                style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                                color = TextPrimary
                            )
                            Button(
                                onClick = onRunManualInference,
                                colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                shape = RoundedCornerShape(6.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                modifier = Modifier
                                    .testTag("run_manual_inference_button")
                                    .height(34.dp)
                            ) {
                                Icon(Icons.Default.PlayArrow, contentDescription = "Run Inference", modifier = Modifier.size(14.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("Run", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                            }
                        }

                        if (uiState.manualInputs.size == 4) {
                            Spacer(modifier = Modifier.height(8.dp))

                            // Iris 4-feature preset chips
                            Row(
                                modifier = Modifier.horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                listOf(
                                    "Iris Setosa" to listOf(5.1f, 3.5f, 1.4f, 0.2f),
                                    "Versicolor" to listOf(5.9f, 2.8f, 4.2f, 1.3f),
                                    "Virginica" to listOf(6.5f, 3.0f, 5.5f, 1.8f)
                                ).forEach { (name, vals) ->
                                    Box(
                                        modifier = Modifier
                                            .defaultMinSize(minHeight = 34.dp)
                                            .clip(RoundedCornerShape(6.dp))
                                            .background(ObsidianVoid)
                                            .border(1.dp, ObsidianBorder, RoundedCornerShape(6.dp))
                                            .clickable {
                                                vals.forEachIndexed { idx, v -> onUpdateManualInput(idx, v) }
                                            }
                                            .padding(horizontal = 10.dp, vertical = 6.dp),
                                        contentAlignment = Alignment.Center
                                    ) {
                                        Text(text = name, style = MaterialTheme.typography.labelSmall, color = CyanVulkan)
                                    }
                                }
                            }
                        }

                        Spacer(modifier = Modifier.height(10.dp))

                        val labels = if (uiState.manualInputs.size == 4) {
                            listOf("Sepal Length", "Sepal Width", "Petal Length", "Petal Width")
                        } else {
                            emptyList()
                        }
                        uiState.manualInputs.forEachIndexed { idx, value ->
                            val label = labels.getOrNull(idx) ?: "Feature $idx"
                            Column(modifier = Modifier.padding(vertical = 2.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(text = label, style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                                    Text(
                                        text = String.format(Locale.US, "%.2f", value),
                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                        color = CyanVulkan
                                    )
                                }
                                Slider(
                                    value = value,
                                    onValueChange = { onUpdateManualInput(idx, it) },
                                    valueRange = 0.0f..8.0f,
                                    colors = SliderDefaults.colors(
                                        thumbColor = CyanVulkan,
                                        activeTrackColor = CyanVulkan,
                                        inactiveTrackColor = ObsidianSubtle
                                    )
                                )
                            }
                        }
                    }

                    InferenceInputMode.CSV_BATCH -> {
                        Text(
                            text = "CSV DATASET BATCH PROFILER",
                            style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                            color = TextPrimary
                        )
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
                                    text = "Tap 'Run Batch' to profile all rows in ${valDataset.name} through the native runtime.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextMuted
                                )
                            } else {
                                val avgLat = uiState.batchResults.map { it.latencyMs }.average().toFloat()
                                Text(
                                    text = "${uiState.batchResults.size} rows evaluated • Avg ${String.format(Locale.US, "%.2f", avgLat)} ms/sample",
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
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(vertical = 2.dp)
                                                .background(ObsidianVoid)
                                                .padding(6.dp),
                                            horizontalArrangement = Arrangement.SpaceBetween
                                        ) {
                                            Text(
                                                text = "#${row.index}: [${row.features.joinToString(", ") { String.format(Locale.US, "%.1f", it) }}]",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = TextPrimary
                                            )
                                            Text(
                                                text = "C${row.predictedClass} (${(row.confidence * 100).toInt()}%)",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = EmeraldValid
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
                                text = "No CSV dataset found in /datasets.",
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
                                text = "CAMERAX + PHOTO TENSOR INPUT",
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
                                    text = "Grant Camera permission for live CameraX YUV frame analysis, or use Photo Picker above.",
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
                                onFeaturesExtracted = { features -> latestFeedSensor(features) },
                                onError = { msg -> cameraError = msg }
                            )
                        }
                    }

                    InferenceInputMode.AUDIO -> {
                        Text(
                            text = "LIVE MICROPHONE PCM ENERGY SPECTRUM",
                            style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                            color = TextPrimary
                        )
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
                                    text = "Microphone permission required to capture 16kHz PCM frames via AudioRecord.",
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

        Spacer(modifier = Modifier.height(12.dp))

        // Real-Time Inference Output Prediction Card
        uiState.inferenceOutput?.let { out ->
            Card(
                colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
                border = BorderStroke(1.dp, CyanVulkan.copy(alpha = 0.5f)),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp)) {
                    val predictedClassIdx = out.probabilities.indices.maxByOrNull { out.probabilities[it] } ?: 0
                    val classNames = listOf("Iris-Setosa (Class 0)", "Iris-Versicolor (Class 1)", "Iris-Virginica (Class 2)")
                    val className = classNames.getOrNull(predictedClassIdx) ?: "Class $predictedClassIdx"

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column {
                            Text(text = "PREDICTED OUTPUT", style = MaterialTheme.typography.labelSmall, color = TextMuted)
                            Text(
                                text = className,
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

                    Spacer(modifier = Modifier.height(12.dp))

                    Text(text = "Softmax Probability Distribution", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                    Spacer(modifier = Modifier.height(6.dp))

                    out.probabilities.forEachIndexed { idx, prob ->
                        val name = classNames.getOrNull(idx) ?: "Class $idx"
                        val animatedProb by animateFloatAsState(targetValue = prob, label = "prob_bar")
                        Column(modifier = Modifier.padding(vertical = 3.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(text = name, style = MaterialTheme.typography.labelSmall, color = TextPrimary)
                                Text(
                                    text = "${String.format(Locale.US, "%.1f", prob * 100)}%",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (idx == predictedClassIdx) EmeraldValid else TextSecondary
                                )
                            }
                            Spacer(modifier = Modifier.height(2.dp))
                            LinearProgressIndicator(
                                progress = { animatedProb },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                                    .clip(RoundedCornerShape(3.dp)),
                                color = if (idx == predictedClassIdx) EmeraldValid else CyanVulkan,
                                trackColor = ObsidianVoid
                            )
                        }
                    }

                    Spacer(modifier = Modifier.height(12.dp))

                    Button(
                        onClick = { onOpenInspector(InspectorSheetType.LAYER_TELEMETRY) },
                        colors = ButtonDefaults.buttonColors(containerColor = ObsidianElevated, contentColor = TextPrimary),
                        shape = RoundedCornerShape(8.dp),
                        modifier = Modifier
                            .testTag("inspect_layers_button")
                            .fillMaxWidth()
                            .height(48.dp)
                    ) {
                        Icon(imageVector = Icons.Default.Tune, contentDescription = "Layers", modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Inspect Per-Layer Latency & Operators", style = MaterialTheme.typography.labelSmall)
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(78.dp))
    }
}

@Composable
private fun CameraXAnalyzerPreview(
    lifecycleOwner: androidx.lifecycle.LifecycleOwner,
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
                                if (now - lastAnalyzeMs >= 260L && imageProxy.planes.isNotEmpty()) {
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

                                    val stepY = maxOf(1, h / 24)
                                    val stepX = maxOf(1, w / 24)
                                    for (y in 0 until h step stepY) {
                                        val rowOffset = y * rowStride
                                        for (x in 0 until w step stepX) {
                                            val idx = rowOffset + x
                                            if (idx < bytes.size) {
                                                val luma = bytes[idx].toInt() and 0xFF
                                                when {
                                                    y < h / 2 && x < w / 2 -> { q0 += luma; c0++ }
                                                    y < h / 2 && x >= w / 2 -> { q1 += luma; c1++ }
                                                    y >= h / 2 && x < w / 2 -> { q2 += luma; c2++ }
                                                    else -> { q3 += luma; c3++ }
                                                }
                                            }
                                        }
                                    }

                                    // Map normalized luminance quadrants into [0..7.5] feature space
                                    val features = floatArrayOf(
                                        ((q0.toFloat() / maxOf(1, c0)) / 255f) * 7.5f,
                                        ((q1.toFloat() / maxOf(1, c1)) / 255f) * 5.0f,
                                        ((q2.toFloat() / maxOf(1, c2)) / 255f) * 6.5f,
                                        ((q3.toFloat() / maxOf(1, c3)) / 255f) * 2.8f
                                    )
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
            text = "CAMERAX Y-PLANE -> EXECUTORCH",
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

private fun extractBitmapFeatures(bitmap: Bitmap): FloatArray {
    var rSum = 0.0
    var gSum = 0.0
    var bSum = 0.0
    var lumaSqSum = 0.0
    var count = 0

    val stepX = maxOf(1, bitmap.width / 32)
    val stepY = maxOf(1, bitmap.height / 32)
    for (y in 0 until bitmap.height step stepY) {
        for (x in 0 until bitmap.width step stepX) {
            val px = bitmap.getPixel(x, y)
            val r = ((px shr 16) and 0xFF) / 255.0
            val g = ((px shr 8) and 0xFF) / 255.0
            val b = (px and 0xFF) / 255.0
            val luma = 0.299 * r + 0.587 * g + 0.114 * b
            rSum += r
            gSum += g
            bSum += b
            lumaSqSum += luma * luma
            count++
        }
    }
    val n = maxOf(1, count)
    return floatArrayOf(
        ((rSum / n) * 7.5).toFloat(),
        ((gSum / n) * 5.0).toFloat(),
        ((bSum / n) * 6.5).toFloat(),
        (sqrt(lumaSqSum / n) * 3.0).toFloat()
    )
}

private fun computeAudioBands(samples: ShortArray, count: Int): FloatArray {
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

    return floatArrayOf(
        (rms * 4.5f).coerceIn(0.08f, 1.0f),
        (avgDelta * 5.0f).coerceIn(0.08f, 1.0f),
        (zcr * 2.5f).coerceIn(0.08f, 1.0f),
        peakNorm.coerceIn(0.08f, 1.0f)
    )
}
