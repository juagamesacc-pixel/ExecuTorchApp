package com.example.ui.screens

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.widget.Toast
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AccountTree
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CloudUpload
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Folder
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material.icons.filled.LockOpen
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Timeline
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.OffsetMapping
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.input.TransformedText
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.ui.ExecuLabUiState
import com.example.ui.InspectorSheetType
import com.example.ui.components.MarkdownMessageContent
import com.example.ui.theme.AmberXNNPACK
import com.example.ui.theme.CodeGutter
import com.example.ui.theme.CrimsonAlert
import com.example.ui.theme.CyanVulkan
import com.example.ui.theme.EmeraldValid
import com.example.ui.theme.JetBrainsMonoFontFamily
import com.example.ui.theme.ObsidianBorder
import com.example.ui.theme.ObsidianElevated
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.ObsidianVoid
import com.example.ui.theme.PurpleTorch
import com.example.ui.theme.TextMuted
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary
import com.example.workspace.WorkspaceFile
import com.example.workspace.WorkspaceFolder

private class CodeSyntaxVisualTransformation(private val fileName: String) : VisualTransformation {
    override fun filter(text: AnnotatedString): TransformedText {
        val raw = text.text
        val lower = fileName.lowercase()
        val highlighted = buildAnnotatedString {
            append(raw)
            when {
                lower.endsWith(".py") -> highlightPython(raw)
                lower.endsWith(".json") -> highlightJson(raw)
                lower.endsWith(".yaml") || lower.endsWith(".yml") -> highlightYaml(raw)
                lower.endsWith(".csv") -> highlightCsv(raw)
            }
        }
        return TransformedText(highlighted, OffsetMapping.Identity)
    }

    private fun AnnotatedString.Builder.highlightPython(raw: String) {
        val keywords = Regex("\\b(import|from|as|class|def|return|if|elif|else|for|in|while|try|except|with|open|print|True|False|None|self|super|not|and|or)\\b")
        keywords.findAll(raw).forEach {
            addStyle(SpanStyle(color = PurpleTorch, fontWeight = FontWeight.SemiBold), it.range.first, it.range.last + 1)
        }
        Regex("\\b(torch|nn|Linear|ReLU|Sequential|VulkanPartitioner|to_edge_transform_and_lower|export)\\b").findAll(raw).forEach {
            addStyle(SpanStyle(color = CyanVulkan, fontWeight = FontWeight.Medium), it.range.first, it.range.last + 1)
        }
        Regex("\\b\\d+(\\.\\d+)?\\b").findAll(raw).forEach {
            addStyle(SpanStyle(color = AmberXNNPACK), it.range.first, it.range.last + 1)
        }
        Regex("(\"\"\".*?\"\"\"|\"[^\"\\n]*\"|'[^'\\n]*')", RegexOption.DOT_MATCHES_ALL).findAll(raw).forEach {
            addStyle(SpanStyle(color = EmeraldValid), it.range.first, it.range.last + 1)
        }
        Regex("#[^\\n]*").findAll(raw).forEach {
            addStyle(SpanStyle(color = CodeGutter), it.range.first, it.range.last + 1)
        }
    }

    private fun AnnotatedString.Builder.highlightJson(raw: String) {
        Regex("\"([^\"\\\\]|\\\\.)*\"\\s*:").findAll(raw).forEach {
            addStyle(SpanStyle(color = CyanVulkan, fontWeight = FontWeight.Medium), it.range.first, it.range.last)
        }
        Regex(":\\s*(\"([^\"\\\\]|\\\\.)*\")").findAll(raw).forEach { m ->
            m.groups[1]?.let { g ->
                addStyle(SpanStyle(color = EmeraldValid), g.range.first, g.range.last + 1)
            }
        }
        Regex(":\\s*(-?\\d+(\\.\\d+)?|true|false|null)").findAll(raw).forEach { m ->
            m.groups[1]?.let { g ->
                addStyle(SpanStyle(color = AmberXNNPACK), g.range.first, g.range.last + 1)
            }
        }
    }

    private fun AnnotatedString.Builder.highlightYaml(raw: String) {
        Regex("^\\s*[a-zA-Z0-9_.-]+:", RegexOption.MULTILINE).findAll(raw).forEach {
            addStyle(SpanStyle(color = CyanVulkan, fontWeight = FontWeight.Medium), it.range.first, it.range.last + 1)
        }
        Regex("#[^\\n]*").findAll(raw).forEach {
            addStyle(SpanStyle(color = CodeGutter), it.range.first, it.range.last + 1)
        }
    }

    private fun AnnotatedString.Builder.highlightCsv(raw: String) {
        val firstNewline = raw.indexOf('\n')
        if (firstNewline > 0) {
            addStyle(SpanStyle(color = CyanVulkan, fontWeight = FontWeight.Bold), 0, firstNewline)
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun WorkspaceScreen(
    uiState: ExecuLabUiState,
    onOpenFileSlider: () -> Unit,
    onSelectFolder: (WorkspaceFolder) -> Unit,
    onSelectFile: (WorkspaceFile) -> Unit,
    onEditorTextChanged: (String) -> Unit,
    onValidate: () -> Unit,
    onSave: () -> Unit,
    onApplyConfig: () -> Unit,
    onRunLocalScript: () -> Unit,
    onTriggerExport: () -> Unit,
    onExpandPathConstants: () -> Unit,
    onOpenInspector: (InspectorSheetType) -> Unit,
    onLoadModelToTrainer: (WorkspaceFile) -> Unit,
    onLoadModelToInference: (WorkspaceFile) -> Unit,
    onRequestPublicStorage: () -> Unit,
    modifier: Modifier = Modifier
) {
    val density = LocalDensity.current
    val imeBottomPx = WindowInsets.ime.getBottom(density)
    val isImeVisible = imeBottomPx > 0

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(horizontal = 14.dp)
    ) {
        // Unified Workspace Project, Storage, Explorer & Folder Ribbon (single inline horizontal-scroll strip)
        val proj = uiState.activeProject
        val projLabel = proj?.name ?: "project1"
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                modifier = Modifier
                    .then(
                        if (uiState.hasPublicStorageAccess) {
                            Modifier.testTag("workspace_projects_button")
                        } else {
                            Modifier
                        }
                    )
                    .defaultMinSize(minHeight = 38.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(ObsidianElevated)
                    .border(
                        1.dp,
                        if (uiState.hasPublicStorageAccess) EmeraldValid.copy(alpha = 0.45f) else AmberXNNPACK.copy(alpha = 0.6f),
                        RoundedCornerShape(8.dp)
                    )
                    .clickable { onOpenInspector(InspectorSheetType.PROJECTS) }
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(
                    imageVector = Icons.Default.FolderOpen,
                    contentDescription = "Project: ${proj?.dir?.absolutePath ?: projLabel}",
                    tint = if (uiState.hasPublicStorageAccess) EmeraldValid else AmberXNNPACK,
                    modifier = Modifier.size(15.dp)
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                    text = projLabel,
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold),
                    color = if (uiState.hasPublicStorageAccess) TextPrimary else AmberXNNPACK,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            if (!uiState.hasPublicStorageAccess) {
                Row(
                    modifier = Modifier
                        .testTag("grant_storage_button")
                        .defaultMinSize(minHeight = 38.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(AmberXNNPACK.copy(alpha = 0.2f))
                        .border(1.dp, AmberXNNPACK, RoundedCornerShape(8.dp))
                        .clickable { onRequestPublicStorage() }
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(Icons.Default.LockOpen, contentDescription = "Enable Public Storage", tint = AmberXNNPACK, modifier = Modifier.size(14.dp))
                    Spacer(modifier = Modifier.width(4.dp))
                    Text("Use /0/ExecuLab", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold), color = AmberXNNPACK)
                }
            }

            Row(
                modifier = Modifier
                    .testTag("workspace_file_slider_button")
                    .defaultMinSize(minHeight = 38.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(CyanVulkan.copy(alpha = 0.14f))
                    .border(1.dp, CyanVulkan.copy(alpha = 0.55f), RoundedCornerShape(8.dp))
                    .clickable { onOpenFileSlider() }
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(
                    imageVector = Icons.Default.AccountTree,
                    contentDescription = "Open File Slider",
                    tint = CyanVulkan,
                    modifier = Modifier.size(15.dp)
                )
                Spacer(modifier = Modifier.width(5.dp))
                Text(
                    text = "Explorer",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold),
                    color = CyanVulkan
                )
            }

            Box(
                modifier = Modifier
                    .width(1.dp)
                    .height(22.dp)
                    .background(ObsidianBorder)
            )

            WorkspaceFolder.values().forEach { folder ->
                val isSelected = uiState.activeFolder == folder
                Row(
                    modifier = Modifier
                        .testTag("folder_chip_${folder.dirName}")
                        .defaultMinSize(minHeight = 38.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (isSelected) CyanVulkan.copy(alpha = 0.16f) else ObsidianElevated)
                        .border(1.dp, if (isSelected) CyanVulkan else ObsidianBorder, RoundedCornerShape(8.dp))
                        .clickable { onSelectFolder(folder) }
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Default.Folder,
                        contentDescription = folder.displayName,
                        tint = if (isSelected) CyanVulkan else TextSecondary,
                        modifier = Modifier.size(15.dp)
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = folder.displayName,
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
                        color = if (isSelected) CyanVulkan else TextPrimary
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(6.dp))

        // File list chips row + Manage Files chip
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            uiState.folderFiles.forEach { file ->
                val isSelected = file == uiState.selectedFile
                Box(
                    modifier = Modifier
                        .testTag("file_chip_${file.name}")
                        .defaultMinSize(minHeight = 36.dp)
                        .clip(RoundedCornerShape(6.dp))
                        .background(if (isSelected) ObsidianSurface else ObsidianVoid)
                        .border(1.dp, if (isSelected) CyanVulkan.copy(alpha = 0.6f) else ObsidianBorder, RoundedCornerShape(6.dp))
                        .clickable { onSelectFile(file) }
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = file.name,
                        style = MaterialTheme.typography.labelSmall,
                        color = if (isSelected) CyanVulkan else TextSecondary
                    )
                }
            }

            Row(
                modifier = Modifier
                    .testTag("open_file_manager_chip")
                    .defaultMinSize(minHeight = 36.dp)
                    .clip(RoundedCornerShape(6.dp))
                    .background(ObsidianElevated)
                    .border(1.dp, ObsidianBorder, RoundedCornerShape(6.dp))
                    .clickable { onOpenInspector(InspectorSheetType.FILES) }
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(Icons.Default.Tune, contentDescription = "Manage Files", tint = CyanVulkan, modifier = Modifier.size(13.dp))
                Spacer(modifier = Modifier.width(4.dp))
                Text("Files...", style = MaterialTheme.typography.labelSmall, color = CyanVulkan)
            }
        }

        Spacer(modifier = Modifier.height(6.dp))

        val selectedFile = uiState.selectedFile

        // Empty State or Binary Inspector or Syntax-Highlighted Editor
        if (selectedFile == null) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .clip(RoundedCornerShape(12.dp))
                    .background(ObsidianSurface)
                    .border(1.dp, ObsidianBorder, RoundedCornerShape(12.dp))
                    .padding(24.dp),
                contentAlignment = Alignment.Center
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Icon(Icons.Default.Folder, contentDescription = null, tint = TextMuted, modifier = Modifier.size(36.dp))
                    Spacer(modifier = Modifier.height(10.dp))
                    Text(
                        text = "No files in /${uiState.activeFolder.dirName}",
                        style = MaterialTheme.typography.titleMedium,
                        color = TextPrimary
                    )
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        text = "Create a template or import a file from the Files inspector.",
                        style = MaterialTheme.typography.bodySmall,
                        color = TextMuted
                    )
                    Spacer(modifier = Modifier.height(14.dp))
                    Button(
                        onClick = { onOpenInspector(InspectorSheetType.FILES) },
                        colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                        shape = RoundedCornerShape(8.dp)
                    ) {
                        Text("Open File Manager", style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
        } else if (selectedFile.isBinary) {
            BinaryPteInspectorCard(
                file = selectedFile,
                uiState = uiState,
                onLoadToTrainer = { onLoadModelToTrainer(selectedFile) },
                onLoadToInference = { onLoadModelToInference(selectedFile) },
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
            )
        } else {
            // Syntax-Highlighted Code & Config Editor (plus Markdown Preview for reports/.md)
            val context = LocalContext.current
            val isPy = selectedFile.name.endsWith(".py", ignoreCase = true)
            val isMarkdown = selectedFile.name.endsWith(".md", ignoreCase = true)
            val isConfigFile = selectedFile.name.endsWith(".json", ignoreCase = true) ||
                selectedFile.name.endsWith(".yaml", ignoreCase = true) ||
                selectedFile.name.endsWith(".yml", ignoreCase = true)
            val syntaxTransformation = remember(selectedFile.name) {
                CodeSyntaxVisualTransformation(selectedFile.name)
            }
            val fileKey = selectedFile.file.absolutePath
            var previewMarkdown by remember(fileKey) {
                mutableStateOf(selectedFile.folder == WorkspaceFolder.REPORTS)
            }
            var textFieldValue by remember(fileKey) {
                mutableStateOf(
                    TextFieldValue(
                        text = uiState.editorText,
                        selection = TextRange(0)
                    )
                )
            }
            LaunchedEffect(fileKey, uiState.editorText) {
                if (textFieldValue.text != uiState.editorText) {
                    val clampedStart = textFieldValue.selection.start.coerceIn(0, uiState.editorText.length)
                    val clampedEnd = textFieldValue.selection.end.coerceIn(0, uiState.editorText.length)
                    textFieldValue = TextFieldValue(
                        text = uiState.editorText,
                        selection = TextRange(clampedStart, clampedEnd)
                    )
                }
            }
            val focusRequester = remember(fileKey) { FocusRequester() }
            var showPathConstantsBar by remember { mutableStateOf(false) }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .clip(RoundedCornerShape(12.dp))
                    .background(ObsidianSurface)
                    .border(1.dp, ObsidianBorder, RoundedCornerShape(12.dp))
            ) {
                Column(modifier = Modifier.fillMaxSize()) {
                    // Editor Top Action Bar
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(ObsidianElevated)
                            .border(width = 0.5.dp, color = ObsidianBorder)
                            .padding(horizontal = 10.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.weight(1f, fill = false)
                        ) {
                            Text(
                                text = selectedFile.name,
                                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold),
                                color = TextPrimary,
                                maxLines = 1
                            )
                            if (uiState.isDirty) {
                                Spacer(modifier = Modifier.width(6.dp))
                                Box(
                                    modifier = Modifier
                                        .size(7.dp)
                                        .clip(CircleShape)
                                        .background(AmberXNNPACK)
                                )
                            }
                        }

                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Button(
                                onClick = onValidate,
                                colors = ButtonDefaults.buttonColors(containerColor = ObsidianVoid, contentColor = CyanVulkan),
                                shape = RoundedCornerShape(6.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                modifier = Modifier
                                    .testTag("validate_button")
                                    .height(34.dp)
                            ) {
                                Icon(Icons.Default.Check, contentDescription = "Validate", modifier = Modifier.size(14.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("Validate", style = MaterialTheme.typography.labelSmall)
                            }

                            Button(
                                onClick = onSave,
                                enabled = uiState.isDirty,
                                colors = ButtonDefaults.buttonColors(containerColor = EmeraldValid, contentColor = ObsidianVoid),
                                shape = RoundedCornerShape(6.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                modifier = Modifier
                                    .testTag("save_button")
                                    .height(34.dp)
                            ) {
                                Icon(Icons.Default.Save, contentDescription = "Save", modifier = Modifier.size(14.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("Save", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                            }

                            Button(
                                onClick = { showPathConstantsBar = !showPathConstantsBar },
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = if (showPathConstantsBar) PurpleTorch.copy(alpha = 0.25f) else ObsidianVoid,
                                    contentColor = PurpleTorch
                                ),
                                shape = RoundedCornerShape(6.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                modifier = Modifier
                                    .testTag("path_constants_toggle")
                                    .height(34.dp)
                            ) {
                                Icon(Icons.Default.Folder, contentDescription = "Path Constants", modifier = Modifier.size(14.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("Paths", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                            }

                            if (isConfigFile) {
                                Button(
                                    onClick = onApplyConfig,
                                    colors = ButtonDefaults.buttonColors(containerColor = AmberXNNPACK, contentColor = ObsidianVoid),
                                    shape = RoundedCornerShape(6.dp),
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                    modifier = Modifier
                                        .testTag("apply_config_button")
                                        .height(34.dp)
                                ) {
                                    Icon(Icons.Default.Settings, contentDescription = "Apply Config", modifier = Modifier.size(14.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Apply", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                }
                            }

                            if (isMarkdown) {
                                Button(
                                    onClick = { previewMarkdown = !previewMarkdown },
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = if (previewMarkdown) CyanVulkan else ObsidianVoid,
                                        contentColor = if (previewMarkdown) ObsidianVoid else CyanVulkan
                                    ),
                                    shape = RoundedCornerShape(6.dp),
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                    modifier = Modifier
                                        .testTag("toggle_markdown_preview_button")
                                        .height(34.dp)
                                ) {
                                    Icon(
                                        imageVector = if (previewMarkdown) Icons.Default.Edit else Icons.Default.Visibility,
                                        contentDescription = if (previewMarkdown) "Switch to Markdown Editor" else "Preview Markdown",
                                        modifier = Modifier.size(14.dp)
                                    )
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text(
                                        text = if (previewMarkdown) "Edit" else "Preview",
                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold)
                                    )
                                }
                            }

                            if (isPy) {
                                Button(
                                    onClick = onRunLocalScript,
                                    colors = ButtonDefaults.buttonColors(containerColor = ObsidianVoid, contentColor = EmeraldValid),
                                    shape = RoundedCornerShape(6.dp),
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                    modifier = Modifier
                                        .testTag("run_python_button")
                                        .height(34.dp)
                                ) {
                                    Icon(Icons.Default.PlayArrow, contentDescription = "Run Python", modifier = Modifier.size(14.dp))
                                    Spacer(modifier = Modifier.width(3.dp))
                                    Text("Run", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                }

                                Button(
                                    onClick = onTriggerExport,
                                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                    shape = RoundedCornerShape(6.dp),
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                    modifier = Modifier
                                        .testTag("export_pte_button")
                                        .height(34.dp)
                                ) {
                                    Icon(Icons.Default.CloudUpload, contentDescription = "Export .pte", modifier = Modifier.size(14.dp))
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Export .pte", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                }
                            }
                        }
                    }

                    // Compact Short Path Constants Strip (tap to insert constant at cursor or expand inline)
                    if (showPathConstantsBar) {
                        val activeProjAlias = "/${uiState.activeProject?.name ?: "project1"}/"
                        val constants = remember(activeProjAlias) {
                            listOf("/sdcard/", "/ex/", activeProjAlias, "../")
                        }
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(ObsidianVoid)
                                .border(width = 0.5.dp, color = ObsidianBorder)
                                .horizontalScroll(rememberScrollState())
                                .padding(horizontal = 10.dp, vertical = 5.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            constants.forEach { alias ->
                                Box(
                                    modifier = Modifier
                                        .testTag("insert_path_${alias.trim('/')}")
                                        .clip(RoundedCornerShape(5.dp))
                                        .background(ObsidianElevated)
                                        .border(1.dp, PurpleTorch.copy(alpha = 0.5f), RoundedCornerShape(5.dp))
                                        .clickable {
                                            val start = minOf(textFieldValue.selection.start, textFieldValue.selection.end)
                                                .coerceIn(0, textFieldValue.text.length)
                                            val end = maxOf(textFieldValue.selection.start, textFieldValue.selection.end)
                                                .coerceIn(0, textFieldValue.text.length)
                                            val newText = textFieldValue.text.substring(0, start) +
                                                alias + textFieldValue.text.substring(end)
                                            val newCursor = start + alias.length
                                            textFieldValue = TextFieldValue(
                                                text = newText,
                                                selection = TextRange(newCursor)
                                            )
                                            onEditorTextChanged(newText)
                                            focusRequester.requestFocus()
                                        }
                                        .padding(horizontal = 8.dp, vertical = 4.dp)
                                ) {
                                    Text(
                                        text = alias,
                                        style = MaterialTheme.typography.labelSmall.copy(
                                            fontFamily = JetBrainsMonoFontFamily,
                                            fontWeight = FontWeight.Bold,
                                            fontSize = 11.sp
                                        ),
                                        color = PurpleTorch
                                    )
                                }
                            }

                            Box(
                                modifier = Modifier
                                    .testTag("expand_paths_button")
                                    .clip(RoundedCornerShape(5.dp))
                                    .background(EmeraldValid.copy(alpha = 0.16f))
                                    .border(1.dp, EmeraldValid, RoundedCornerShape(5.dp))
                                    .clickable { onExpandPathConstants() }
                                    .padding(horizontal = 8.dp, vertical = 4.dp)
                            ) {
                                Text(
                                    text = "Expand",
                                    style = MaterialTheme.typography.labelSmall.copy(
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 11.sp
                                    ),
                                    color = EmeraldValid
                                )
                            }
                        }
                    }

                    // Diagnostics banner if validation ran
                    uiState.validationResult?.let { diag ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(if (diag.isValid) EmeraldValid.copy(alpha = 0.15f) else CrimsonAlert.copy(alpha = 0.15f))
                                .padding(horizontal = 12.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = if (diag.isValid) Icons.Default.Check else Icons.Default.Warning,
                                contentDescription = "Validation Status",
                                tint = if (diag.isValid) EmeraldValid else CrimsonAlert,
                                modifier = Modifier.size(14.dp)
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = diag.message,
                                style = MaterialTheme.typography.labelSmall,
                                color = if (diag.isValid) EmeraldValid else CrimsonAlert
                            )
                        }
                    }

                    if (isMarkdown && previewMarkdown) {
                        Column(
                            modifier = Modifier
                                .fillMaxSize()
                                .verticalScroll(rememberScrollState())
                                .padding(horizontal = 14.dp, vertical = 12.dp)
                                .testTag("markdown_report_preview")
                        ) {
                            MarkdownMessageContent(
                                markdown = uiState.editorText,
                                onCopyCode = { code ->
                                    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                    cm.setPrimaryClip(ClipData.newPlainText("ExecuLab Snippet", code))
                                    Toast.makeText(context, "Copied snippet to clipboard", Toast.LENGTH_SHORT).show()
                                },
                                baseFontSizeSp = 13f,
                                modifier = Modifier.fillMaxWidth()
                            )
                            Spacer(modifier = Modifier.height(64.dp))
                        }
                    } else {
                        // Editor Text Area with synchronized Line Number Gutter, cursor bring-into-view, and horizontal scroll
                        val vScrollState = rememberScrollState()
                        val hScrollState = rememberScrollState()
                        val bringIntoViewRequester = remember(fileKey) { BringIntoViewRequester() }
                        var textLayoutResult by remember(fileKey) { mutableStateOf<TextLayoutResult?>(null) }
                        var isEditorFocused by remember(fileKey) { mutableStateOf(false) }
                        var editorViewportHeightPx by remember { mutableIntStateOf(0) }

                        LaunchedEffect(
                            textFieldValue.selection,
                            textFieldValue.text,
                            imeBottomPx,
                            editorViewportHeightPx,
                            isEditorFocused,
                            textLayoutResult
                        ) {
                            val layout = textLayoutResult ?: return@LaunchedEffect
                            if (!isEditorFocused) return@LaunchedEffect
                            if (layout.layoutInput.text.text != textFieldValue.text) return@LaunchedEffect

                            val safeOffset = textFieldValue.selection.end.coerceIn(0, layout.layoutInput.text.length)
                            val cursorRect = layout.getCursorRect(safeOffset)
                            val extraBottomPx = with(density) { 56.dp.toPx() }
                            val extraSidePx = with(density) { 40.dp.toPx() }
                            val targetRect = Rect(
                                left = (cursorRect.left - extraSidePx).coerceAtLeast(0f),
                                top = (cursorRect.top - 16f).coerceAtLeast(0f),
                                right = cursorRect.right + extraSidePx,
                                bottom = cursorRect.bottom + extraBottomPx
                            )
                            bringIntoViewRequester.bringIntoView(targetRect)
                        }

                        val lineCount = maxOf(1, textFieldValue.text.lines().size)

                        Row(
                            modifier = Modifier
                                .fillMaxSize()
                                .onSizeChanged { editorViewportHeightPx = it.height }
                                .verticalScroll(vScrollState)
                                .clickable(
                                    interactionSource = remember { MutableInteractionSource() },
                                    indication = null
                                ) {
                                    textFieldValue = textFieldValue.copy(
                                        selection = TextRange(textFieldValue.text.length)
                                    )
                                    focusRequester.requestFocus()
                                }
                                .padding(horizontal = 8.dp, vertical = 8.dp)
                        ) {
                            Column(
                                modifier = Modifier
                                    .width(36.dp)
                                    .padding(end = 8.dp, bottom = 96.dp),
                                horizontalAlignment = Alignment.End
                            ) {
                                for (i in 1..lineCount) {
                                    Text(
                                        text = "$i",
                                        style = TextStyle(
                                            fontFamily = JetBrainsMonoFontFamily,
                                            fontSize = 12.sp,
                                            lineHeight = 19.sp,
                                            color = CodeGutter
                                        )
                                    )
                                }
                            }

                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .horizontalScroll(hScrollState)
                            ) {
                                BasicTextField(
                                    value = textFieldValue,
                                    onValueChange = { updated ->
                                        val textChanged = updated.text != textFieldValue.text
                                        textFieldValue = updated
                                        if (textChanged) {
                                            onEditorTextChanged(updated.text)
                                        }
                                    },
                                    onTextLayout = { textLayoutResult = it },
                                    visualTransformation = syntaxTransformation,
                                    textStyle = TextStyle(
                                        fontFamily = JetBrainsMonoFontFamily,
                                        fontSize = 12.sp,
                                        lineHeight = 19.sp,
                                        color = TextPrimary
                                    ),
                                    cursorBrush = SolidColor(CyanVulkan),
                                    modifier = Modifier
                                        .testTag("code_editor_field")
                                        .focusRequester(focusRequester)
                                        .onFocusChanged { isEditorFocused = it.isFocused }
                                        .bringIntoViewRequester(bringIntoViewRequester)
                                        .defaultMinSize(minWidth = 600.dp, minHeight = 180.dp),
                                    decorationBox = { innerTextField ->
                                        Box(
                                            modifier = Modifier.padding(end = 48.dp, bottom = 96.dp)
                                        ) {
                                            innerTextField()
                                        }
                                    }
                                )
                            }
                        }
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(if (isImeVisible) 4.dp else 78.dp))
    }
}

@Composable
private fun BinaryPteInspectorCard(
    file: WorkspaceFile,
    uiState: ExecuLabUiState,
    onLoadToTrainer: () -> Unit,
    onLoadToInference: () -> Unit,
    modifier: Modifier = Modifier
) {
    val meta = uiState.inspectedBinaryMetadata
    Card(
        colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
        border = BorderStroke(1.dp, ObsidianBorder),
        shape = RoundedCornerShape(12.dp),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(14.dp),
            verticalArrangement = Arrangement.SpaceBetween
        ) {
            Column(
                modifier = Modifier
                    .weight(1f)
                    .verticalScroll(rememberScrollState())
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        modifier = Modifier
                            .size(34.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(CyanVulkan.copy(alpha = 0.14f))
                            .border(1.dp, CyanVulkan.copy(alpha = 0.4f), RoundedCornerShape(8.dp)),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(Icons.Default.Memory, contentDescription = null, tint = CyanVulkan, modifier = Modifier.size(19.dp))
                    }
                    Spacer(modifier = Modifier.width(10.dp))
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = file.name,
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                            color = TextPrimary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "${file.projectName}/${file.folder.dirName} • Binary Model Metadata",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextMuted
                        )
                    }
                }

                Spacer(modifier = Modifier.height(10.dp))

                // Horizontal-Scroll Container Metadata Tiles (eliminates vertical bloat)
                val formatLabel = meta?.containerFormat ?: if (meta?.isFlatBufferPte == true) {
                    "FlatBuffer (.pte)"
                } else {
                    "Trainable ET12"
                }
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    BinaryKpiChip("FORMAT", formatLabel, CyanVulkan)
                    BinaryKpiChip("SIZE", "${file.sizeBytes} B", TextPrimary)
                    if (file.isModelContainer) {
                        val topologyText = when {
                            meta == null -> "Inspecting..."
                            meta.hasKnownDims && meta.hiddenDim > 0 ->
                                "${meta.inputShape.joinToString("×", "[", "]")}→${meta.hiddenDim}→[${meta.outputDim}]"
                            meta.hasKnownDims ->
                                "${meta.inputShape.joinToString("×", "[", "]")}→[${meta.outputDim}]"
                            else -> "Configurable Tensor"
                        }
                        BinaryKpiChip(
                            "TOPOLOGY",
                            topologyText,
                            EmeraldValid
                        )
                        BinaryKpiChip("PARAMS", if ((meta?.totalParameters ?: 0) > 0) "${meta?.totalParameters} f32" else "AOT Graph", TextPrimary)
                        BinaryKpiChip(
                            "SGD",
                            if (meta?.isTrainable == true) "Trainable (GPU/CPU)" else "AOT Inference",
                            if (meta?.isTrainable == true) EmeraldValid else AmberXNNPACK
                        )
                    }
                }

                Spacer(modifier = Modifier.height(6.dp))

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState())
                        .clip(RoundedCornerShape(8.dp))
                        .background(ObsidianVoid)
                        .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    if (meta != null && meta.magicHeaderHex.isNotBlank()) {
                        Text(
                            text = "Magic: ${meta.magicHeaderHex.take(17)}",
                            style = MaterialTheme.typography.labelSmall.copy(fontFamily = JetBrainsMonoFontFamily),
                            color = TextSecondary
                        )
                    }
                    if (file.isModelContainer) {
                        Text(
                            text = "Methods: ${meta?.entryMethods?.joinToString(", ") ?: "forward"}",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextPrimary
                        )
                        Text(
                            text = "Delegates: ${meta?.detectedDelegates?.joinToString(", ") ?: "Vulkan / XNNPACK"}",
                            style = MaterialTheme.typography.labelSmall,
                            color = CyanVulkan
                        )
                    }
                }

                // Model Architecture & Layer Breakdown Section
                if (file.isModelContainer && meta != null) {
                    Spacer(modifier = Modifier.height(12.dp))
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            imageVector = Icons.Default.Layers,
                            contentDescription = null,
                            tint = PurpleTorch,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = "MODEL ARCHITECTURE",
                            style = MaterialTheme.typography.labelSmall.copy(
                                fontWeight = FontWeight.Bold,
                                letterSpacing = 0.9.sp
                            ),
                            color = PurpleTorch
                        )
                    }

                    if (meta.architectureSummary.isNotBlank()) {
                        Spacer(modifier = Modifier.height(6.dp))
                        Text(
                            text = meta.architectureSummary,
                            style = MaterialTheme.typography.labelSmall.copy(
                                fontFamily = JetBrainsMonoFontFamily
                            ),
                            color = TextPrimary,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(8.dp))
                                .background(ObsidianVoid)
                                .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                                .padding(10.dp)
                        )
                    }

                    if (meta.layers.isNotEmpty()) {
                        Spacer(modifier = Modifier.height(8.dp))
                        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            meta.layers.forEachIndexed { idx, layer ->
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(ObsidianElevated)
                                        .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                                        .padding(horizontal = 10.dp, vertical = 8.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(
                                            text = "${idx + 1}. ${layer.name} (${layer.opType})",
                                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                            color = TextPrimary
                                        )
                                        Text(
                                            text = "${layer.inputShape} -> ${layer.outputShape} • ${layer.delegate}",
                                            style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                                            color = TextSecondary
                                        )
                                    }
                                    if (layer.paramCount > 0) {
                                        Text(
                                            text = "${layer.paramCount}p",
                                            style = MaterialTheme.typography.labelSmall.copy(
                                                fontFamily = JetBrainsMonoFontFamily,
                                                fontWeight = FontWeight.Bold
                                            ),
                                            color = CyanVulkan
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (file.isModelContainer) {
                Spacer(modifier = Modifier.height(10.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Button(
                        onClick = onLoadToTrainer,
                        colors = ButtonDefaults.buttonColors(containerColor = ObsidianElevated, contentColor = TextPrimary),
                        border = BorderStroke(1.dp, ObsidianBorder),
                        shape = RoundedCornerShape(10.dp),
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                    ) {
                        Icon(Icons.Default.Timeline, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Open in Trainer", style = MaterialTheme.typography.labelLarge)
                    }

                    Button(
                        onClick = onLoadToInference,
                        colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                        shape = RoundedCornerShape(10.dp),
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Run Inference", style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
        }
    }
}

@Composable
private fun BinaryKpiChip(label: String, value: String, color: androidx.compose.ui.graphics.Color) {
    Column(
        modifier = Modifier
            .clip(RoundedCornerShape(8.dp))
            .background(ObsidianVoid)
            .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
            .padding(horizontal = 10.dp, vertical = 6.dp)
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp, letterSpacing = 0.6.sp),
            color = TextMuted
        )
        Text(
            text = value,
            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
            color = color,
            maxLines = 1
        )
    }
}
