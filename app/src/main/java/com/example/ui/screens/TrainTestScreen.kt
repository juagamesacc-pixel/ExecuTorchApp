package com.example.ui.screens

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
import androidx.compose.material.icons.filled.Assessment
import androidx.compose.material.icons.filled.BookmarkBorder
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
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

@Composable
fun TrainTestScreen(
    uiState: ExecuLabUiState,
    onSelectTrainingModel: (WorkspaceFile) -> Unit,
    onSelectDataset: (WorkspaceFile) -> Unit,
    onSelectValDataset: (WorkspaceFile) -> Unit,
    onSetHyperparams: (Int?, Float?, Int?) -> Unit,
    onSelectConfig: (WorkspaceFile) -> Unit,
    onUpdateConfig: ((PipelineConfig) -> PipelineConfig) -> Unit,
    onSaveConfig: () -> Unit,
    onStartTraining: () -> Unit,
    onStopTraining: () -> Unit,
    onSaveCheckpoint: () -> Unit,
    onRunValidation: () -> Unit,
    modifier: Modifier = Modifier
) {
    val focusManager = LocalFocusManager.current
    val cfg = uiState.activeConfig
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
        // Config, Task Modality, Model & Dataset Selectors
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
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "TRAINING TARGET & CONFIG",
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
                            .background(
                                if (uiState.configDirtyFromUi) AmberXNNPACK else ObsidianElevated
                            )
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
                                text = if (uiState.configDirtyFromUi) "Save Config*" else "Save Config",
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                color = if (uiState.configDirtyFromUi) ObsidianVoid else TextPrimary
                            )
                        }
                    }
                }

                if (uiState.configsList.isNotEmpty()) {
                    Spacer(modifier = Modifier.height(8.dp))
                    Text(text = "Active Config:", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                    Spacer(modifier = Modifier.height(4.dp))
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        uiState.configsList.forEach { cfgFile ->
                            val isSelected = cfgFile.file.absolutePath == uiState.selectedConfigFile?.file?.absolutePath
                            Box(
                                modifier = Modifier
                                    .defaultMinSize(minHeight = 34.dp)
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(if (isSelected) PurpleTorch.copy(alpha = 0.22f) else ObsidianElevated)
                                    .border(1.dp, if (isSelected) PurpleTorch else ObsidianBorder, RoundedCornerShape(6.dp))
                                    .clickable(enabled = !uiState.isTraining) { onSelectConfig(cfgFile) }
                                    .padding(horizontal = 10.dp, vertical = 5.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text(
                                    text = cfgFile.name,
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                                    color = if (isSelected) PurpleTorch else TextPrimary
                                )
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))
                Text(text = "Task Modality:", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                Spacer(modifier = Modifier.height(4.dp))
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    ModelTaskType.entries.forEach { task ->
                        val isSelected = cfg.taskType == task
                        Box(
                            modifier = Modifier
                                .testTag("task_chip_${task.key}")
                                .defaultMinSize(minHeight = 34.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(if (isSelected) AmberXNNPACK.copy(alpha = 0.2f) else ObsidianElevated)
                                .border(1.dp, if (isSelected) AmberXNNPACK else ObsidianBorder, RoundedCornerShape(6.dp))
                                .clickable(enabled = !uiState.isTraining) {
                                    onUpdateConfig { cur -> cur.copy(taskType = task) }
                                }
                                .padding(horizontal = 10.dp, vertical = 5.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = task.label,
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                                color = if (isSelected) AmberXNNPACK else TextPrimary
                            )
                        }
                    }
                }

                Spacer(modifier = Modifier.height(10.dp))

                Text(text = "Target ExecuTorch Graph:", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                Spacer(modifier = Modifier.height(4.dp))
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    uiState.modelsList.forEach { model ->
                        val isSelected = model == uiState.selectedTrainingModel
                        Box(
                            modifier = Modifier
                                .defaultMinSize(minHeight = 36.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(if (isSelected) CyanVulkan.copy(alpha = 0.2f) else ObsidianElevated)
                                .border(1.dp, if (isSelected) CyanVulkan else ObsidianBorder, RoundedCornerShape(6.dp))
                                .clickable(enabled = !uiState.isTraining) { onSelectTrainingModel(model) }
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

                Spacer(modifier = Modifier.height(10.dp))

                Text(text = "Training Dataset:", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                Spacer(modifier = Modifier.height(4.dp))
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    uiState.datasetsList.forEach { dataset ->
                        val isSelected = dataset == uiState.selectedDataset
                        Box(
                            modifier = Modifier
                                .defaultMinSize(minHeight = 36.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(if (isSelected) EmeraldValid.copy(alpha = 0.2f) else ObsidianElevated)
                                .border(1.dp, if (isSelected) EmeraldValid else ObsidianBorder, RoundedCornerShape(6.dp))
                                .clickable(enabled = !uiState.isTraining) { onSelectDataset(dataset) }
                                .padding(horizontal = 10.dp, vertical = 6.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = dataset.name,
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                                color = if (isSelected) EmeraldValid else TextPrimary
                            )
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(10.dp))

        // Hyperparameter Strip (Presets + Custom Numeric Inputs)
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(14.dp),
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
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(6.dp))
                            .background(ObsidianVoid)
                            .border(1.dp, ObsidianBorder, RoundedCornerShape(6.dp))
                            .padding(horizontal = 8.dp, vertical = 3.dp)
                    ) {
                        Text(
                            text = "${uiState.epochs}ep • lr ${formatLearningRate(uiState.learningRate)} • b${uiState.batchSize}",
                            style = MaterialTheme.typography.labelSmall.copy(
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.Medium
                            ),
                            color = CyanVulkan
                        )
                    }
                }

                // Epochs Row (1..500)
                val epochsParsed = epochsText.toIntOrNull()
                val epochsInvalid = epochsText.isNotEmpty() && (epochsParsed == null || epochsParsed !in 1..500)
                HyperparamInputRow(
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
                            if (parsed in 1..500) {
                                onSetHyperparams(parsed, null, null)
                            }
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
                    onDone = { focusManager.clearFocus() }
                )

                // Learning Rate Row (0.00001..1.0)
                val lrParsed = lrText.toFloatOrNull()
                val lrInvalid = lrText.isNotEmpty() && (lrParsed == null || lrParsed < 0.00001f || lrParsed > 1.0f)
                HyperparamInputRow(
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
                            if (parsed in 0.00001f..1.0f) {
                                onSetHyperparams(null, parsed, null)
                            }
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
                    onDone = { focusManager.clearFocus() }
                )

                // Batch Size Row (1..512)
                val batchParsed = batchText.toIntOrNull()
                val batchInvalid = batchText.isNotEmpty() && (batchParsed == null || batchParsed !in 1..512)
                HyperparamInputRow(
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
                            if (parsed in 1..512) {
                                onSetHyperparams(null, null, parsed)
                            }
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
                    onDone = { focusManager.clearFocus() }
                )
            }
        }

        Spacer(modifier = Modifier.height(10.dp))

        // Live Canvas Training Telemetry Chart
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

                Spacer(modifier = Modifier.height(10.dp))

                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(170.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(ObsidianVoid)
                        .border(1.dp, ObsidianSubtle, RoundedCornerShape(8.dp))
                        .padding(10.dp)
                ) {
                    if (uiState.epochMetrics.isEmpty()) {
                        Text(
                            text = "Press 'Train On-Device' to run C++17 mini-batch SGD backpropagation and persist updated weights to the selected trainable .pte.",
                            style = MaterialTheme.typography.bodySmall,
                            color = TextMuted,
                            modifier = Modifier.align(Alignment.Center)
                        )
                    } else {
                        TrainingCurvesCanvas(
                            metrics = uiState.epochMetrics,
                            totalEpochs = uiState.epochs
                        )
                    }
                }

                if (uiState.epochMetrics.isNotEmpty()) {
                    val latestMetric = uiState.epochMetrics.last()
                    Spacer(modifier = Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "Epoch ${latestMetric.epoch}/${uiState.epochs}",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextSecondary
                        )
                        Text(
                            text = "${latestMetric.samplesPerSec.toInt()} samples/s",
                            style = MaterialTheme.typography.labelSmall,
                            color = CyanVulkan
                        )
                        Text(
                            text = latestMetric.backend.take(18),
                            style = MaterialTheme.typography.labelSmall,
                            color = TextMuted
                        )
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        // Action Buttons: Start / Stop + Save Checkpoint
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
                    enabled = uiState.selectedTrainingModel != null && uiState.selectedDataset != null,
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

        Spacer(modifier = Modifier.height(12.dp))

        // Validation Benchmark Card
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
                        enabled = !uiState.isTraining && uiState.datasetsList.isNotEmpty(),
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

                Spacer(modifier = Modifier.height(8.dp))

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    uiState.datasetsList.forEach { ds ->
                        val isSel = ds == uiState.selectedValDataset
                        Box(
                            modifier = Modifier
                                .defaultMinSize(minHeight = 32.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(if (isSel) EmeraldValid.copy(alpha = 0.16f) else ObsidianElevated)
                                .border(1.dp, if (isSel) EmeraldValid else ObsidianBorder, RoundedCornerShape(6.dp))
                                .clickable { onSelectValDataset(ds) }
                                .padding(horizontal = 8.dp, vertical = 4.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(ds.name, style = MaterialTheme.typography.labelSmall, color = if (isSel) EmeraldValid else TextSecondary)
                        }
                    }
                }

                Spacer(modifier = Modifier.height(10.dp))

                // Interactive Validation Config Controls
                val targetPctParsed = targetAccText.toIntOrNull()
                val targetPctInvalid = targetAccText.isNotEmpty() && (targetPctParsed == null || targetPctParsed !in 5..100)
                HyperparamInputRow(
                    label = "Target%",
                    rangeHint = "5-100",
                    presets = listOf(70, 80, 90, 95),
                    presetLabel = { "$it%" },
                    isPresetSelected = { (cfg.valTargetAccuracy * 100f).roundToInt() == it },
                    onSelectPreset = { pct ->
                        targetAccText = pct.toString()
                        onUpdateConfig { cur -> cur.copy(valTargetAccuracy = pct / 100f) }
                        focusManager.clearFocus()
                    },
                    textValue = targetAccText,
                    onTextChange = { raw ->
                        val filtered = raw.filter { it.isDigit() }.take(3)
                        targetAccText = filtered
                        filtered.toIntOrNull()?.let { parsed ->
                            if (parsed in 5..100) {
                                onUpdateConfig { cur -> cur.copy(valTargetAccuracy = parsed / 100f) }
                            }
                        }
                    },
                    onFocusChanged = { focused ->
                        targetAccFocused = focused
                        if (!focused) {
                            val clamped = (targetAccText.toIntOrNull() ?: (cfg.valTargetAccuracy * 100f).roundToInt()).coerceIn(5, 100)
                            targetAccText = clamped.toString()
                            onUpdateConfig { cur -> cur.copy(valTargetAccuracy = clamped / 100f) }
                        }
                    },
                    isError = targetPctInvalid || (targetAccFocused && targetAccText.isEmpty()),
                    isFocused = targetAccFocused,
                    enabled = !uiState.isTraining,
                    keyboardType = KeyboardType.Number,
                    placeholder = "80",
                    testTag = "input_val_target_acc",
                    onDone = { focusManager.clearFocus() }
                )

                Spacer(modifier = Modifier.height(6.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(text = "Eval Samples:", style = MaterialTheme.typography.labelMedium, color = TextSecondary)
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        listOf(0 to "All", 50 to "50", 200 to "200", 500 to "500").forEach { (limitVal, lbl) ->
                            val isSel = cfg.maxEvalSamples == limitVal
                            Box(
                                modifier = Modifier
                                    .defaultMinSize(minHeight = 32.dp)
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(if (isSel) EmeraldValid else ObsidianElevated)
                                    .border(1.dp, if (isSel) EmeraldValid else ObsidianBorder, RoundedCornerShape(6.dp))
                                    .clickable(enabled = !uiState.isTraining) {
                                        onUpdateConfig { cur -> cur.copy(maxEvalSamples = limitVal) }
                                    }
                                    .padding(horizontal = 8.dp, vertical = 4.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text(
                                    text = lbl,
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = if (isSel) FontWeight.Bold else FontWeight.Medium),
                                    color = if (isSel) ObsidianVoid else TextPrimary
                                )
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(10.dp))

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
                    Text(
                        text = "Select a validation dataset above and tap 'Evaluate Set' to benchmark accuracy, loss, and latency.",
                        style = MaterialTheme.typography.bodySmall,
                        color = TextMuted
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(78.dp))
    }
}

@Composable
private fun ValKpiCard(title: String, value: String, accent: Color, modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(ObsidianVoid)
            .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
            .padding(10.dp),
        contentAlignment = Alignment.Center
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(text = title, style = MaterialTheme.typography.labelSmall, color = TextMuted)
            Spacer(modifier = Modifier.height(2.dp))
            Text(text = value, style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold), color = accent)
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
private fun <T> HyperparamInputRow(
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
    onDone: () -> Unit
) {
    val fieldFocusRequester = remember { FocusRequester() }
    val borderColor = when {
        isError -> CrimsonAlert
        isFocused -> CyanVulkan
        else -> ObsidianBorder
    }

    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Column(modifier = Modifier.width(54.dp)) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                color = TextPrimary
            )
            Text(
                text = rangeHint,
                style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                color = if (isError) CrimsonAlert else TextMuted
            )
        }

        Row(
            modifier = Modifier
                .weight(1f)
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            presets.forEach { preset ->
                val isSel = isPresetSelected(preset)
                Box(
                    modifier = Modifier
                        .defaultMinSize(minHeight = 36.dp)
                        .clip(RoundedCornerShape(6.dp))
                        .background(if (isSel) CyanVulkan else ObsidianElevated)
                        .border(
                            1.dp,
                            if (isSel) CyanVulkan else ObsidianBorder,
                            RoundedCornerShape(6.dp)
                        )
                        .clickable(enabled = enabled) { onSelectPreset(preset) }
                        .padding(horizontal = 8.dp, vertical = 6.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = presetLabel(preset),
                        style = MaterialTheme.typography.labelSmall.copy(
                            fontWeight = if (isSel) FontWeight.Bold else FontWeight.Medium
                        ),
                        color = if (isSel) ObsidianVoid else TextPrimary
                    )
                }
            }
        }

        Box(
            modifier = Modifier
                .width(78.dp)
                .minimumInteractiveComponentSize()
                .clip(RoundedCornerShape(8.dp))
                .clickable(enabled = enabled) { fieldFocusRequester.requestFocus() },
            contentAlignment = Alignment.Center
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(38.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(ObsidianVoid)
                    .border(1.dp, borderColor, RoundedCornerShape(8.dp))
                    .padding(horizontal = 8.dp),
                contentAlignment = Alignment.Center
            ) {
                BasicTextField(
                    value = textValue,
                    onValueChange = onTextChange,
                    enabled = enabled,
                    singleLine = true,
                    textStyle = MaterialTheme.typography.labelMedium.copy(
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        textAlign = TextAlign.Center,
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
                        Box(
                            modifier = Modifier.fillMaxWidth(),
                            contentAlignment = Alignment.Center
                        ) {
                            if (textValue.isEmpty()) {
                                Text(
                                    text = placeholder,
                                    style = MaterialTheme.typography.labelMedium.copy(
                                        fontFamily = FontFamily.Monospace,
                                        textAlign = TextAlign.Center
                                    ),
                                    color = TextMuted
                                )
                            }
                            innerTextField()
                        }
                    }
                )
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
