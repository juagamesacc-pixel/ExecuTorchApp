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
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Assessment
import androidx.compose.material.icons.filled.BookmarkBorder
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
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
import com.example.ui.theme.TextMuted
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary
import com.example.workspace.WorkspaceFile
import java.util.Locale

@Composable
fun TrainTestScreen(
    uiState: ExecuLabUiState,
    onSelectTrainingModel: (WorkspaceFile) -> Unit,
    onSelectDataset: (WorkspaceFile) -> Unit,
    onSelectValDataset: (WorkspaceFile) -> Unit,
    onSetHyperparams: (Int?, Float?, Int?) -> Unit,
    onStartTraining: () -> Unit,
    onStopTraining: () -> Unit,
    onSaveCheckpoint: () -> Unit,
    onRunValidation: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 14.dp)
    ) {
        // Model & Dataset Selectors
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Text(
                    text = "TRAINING TARGET & DATASETS",
                    style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                    color = CyanVulkan
                )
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

                Text(text = "Training Dataset (CSV):", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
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

        // Hyperparameter Strip
        Card(
            colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
            border = BorderStroke(1.dp, ObsidianBorder),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Text(
                    text = "HYPERPARAMETERS (MINI-BATCH MOMENTUM SGD)",
                    style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                    color = AmberXNNPACK
                )
                Spacer(modifier = Modifier.height(10.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column {
                        Text(text = "Epochs", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                        Spacer(modifier = Modifier.height(4.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            listOf(10, 25, 35, 50).forEach { ep ->
                                val isSel = uiState.epochs == ep
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 32.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) CyanVulkan else ObsidianElevated)
                                        .clickable(enabled = !uiState.isTraining) { onSetHyperparams(ep, null, null) }
                                        .padding(horizontal = 8.dp, vertical = 6.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(text = "$ep", style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                        }
                    }

                    Column {
                        Text(text = "LR", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                        Spacer(modifier = Modifier.height(4.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            listOf(0.01f, 0.05f, 0.08f, 0.1f).forEach { lr ->
                                val isSel = uiState.learningRate == lr
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 32.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) CyanVulkan else ObsidianElevated)
                                        .clickable(enabled = !uiState.isTraining) { onSetHyperparams(null, lr, null) }
                                        .padding(horizontal = 8.dp, vertical = 6.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(text = "$lr", style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                        }
                    }

                    Column {
                        Text(text = "Batch", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                        Spacer(modifier = Modifier.height(4.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            listOf(8, 16, 32).forEach { bs ->
                                val isSel = uiState.batchSize == bs
                                Box(
                                    modifier = Modifier
                                        .defaultMinSize(minHeight = 32.dp)
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(if (isSel) CyanVulkan else ObsidianElevated)
                                        .clickable(enabled = !uiState.isTraining) { onSetHyperparams(null, null, bs) }
                                        .padding(horizontal = 8.dp, vertical = 6.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(text = "$bs", style = MaterialTheme.typography.labelSmall, color = if (isSel) ObsidianVoid else TextPrimary)
                                }
                            }
                        }
                    }
                }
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
                            text = "Press 'Train On-Device' to run C++17 mini-batch SGD backpropagation and persist updated weights to the selected ET12 .pte.",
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
                    onClick = onStartTraining,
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
                    Text(
                        text = "VALIDATION BENCHMARK",
                        style = MaterialTheme.typography.labelSmall.copy(letterSpacing = 1.sp),
                        color = EmeraldValid
                    )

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
                                .clip(RoundedCornerShape(6.dp))
                                .background(if (isSel) EmeraldValid.copy(alpha = 0.16f) else ObsidianElevated)
                                .border(1.dp, if (isSel) EmeraldValid else ObsidianBorder, RoundedCornerShape(6.dp))
                                .clickable { onSelectValDataset(ds) }
                                .padding(horizontal = 8.dp, vertical = 4.dp)
                        ) {
                            Text(ds.name, style = MaterialTheme.typography.labelSmall, color = if (isSel) EmeraldValid else TextSecondary)
                        }
                    }
                }

                Spacer(modifier = Modifier.height(10.dp))

                uiState.validationSummary?.let { valSummary ->
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        ValKpiCard(
                            title = "Accuracy",
                            value = "${String.format(Locale.US, "%.1f", valSummary.accuracy * 100)}%",
                            accent = EmeraldValid,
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
                        text = "Select a validation CSV above and tap 'Evaluate Set' to benchmark accuracy and latency.",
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
