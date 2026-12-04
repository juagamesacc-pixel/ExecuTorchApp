package com.example.ui.components

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.CloudUpload
import androidx.compose.material.icons.filled.CreateNewFolder
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.FileDownload
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.FileUpload
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.LockOpen
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.SheetState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.ui.ExecuLabUiState
import com.example.ui.InspectorSheetType
import com.example.ui.theme.AmberXNNPACK
import com.example.ui.theme.CrimsonAlert
import com.example.ui.theme.CyanVulkan
import com.example.ui.theme.EmeraldValid
import com.example.ui.theme.ObsidianBorder
import com.example.ui.theme.ObsidianElevated
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.ObsidianVoid
import com.example.ui.theme.TextMuted
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary
import com.example.workspace.WorkspaceFile
import com.example.workspace.WorkspaceFolder
import com.example.workspace.WorkspaceProject
import java.util.Locale

private fun queryDisplayName(context: Context, uri: Uri): String {
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
        if (cursor.moveToFirst()) {
            val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0) {
                val name = cursor.getString(idx)
                if (!name.isNullOrBlank()) return name
            }
        }
    }
    return uri.lastPathSegment?.substringAfterLast("/")?.substringAfterLast(":") ?: "imported_file"
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun InspectorBottomSheet(
    uiState: ExecuLabUiState,
    sheetState: SheetState,
    onDismiss: () -> Unit,
    onSelectSheetType: (InspectorSheetType) -> Unit,
    onSetPreferredBackend: (String) -> Unit,
    onUpdateRemoteHost: (String) -> Unit,
    onTriggerExport: () -> Unit,
    onCreateProject: (String) -> Unit,
    onSelectProject: (WorkspaceProject) -> Unit,
    onRenameProject: (WorkspaceProject, String) -> Unit,
    onDeleteProject: (WorkspaceProject) -> Unit,
    onOpenCrossProjectFile: (WorkspaceFile) -> Unit,
    onOpenAnyExternalUri: (Uri) -> Unit,
    onRequestPublicStorage: () -> Unit,
    onCreateFile: (WorkspaceFolder, String, String) -> Unit,
    onSelectFile: (WorkspaceFile) -> Unit,
    onRenameFile: (WorkspaceFile, String) -> Unit,
    onDeleteFile: (WorkspaceFile) -> Unit,
    onImportFile: (WorkspaceFolder, String, Uri) -> Unit,
    onExportFile: (WorkspaceFile, Uri) -> Unit,
    modifier: Modifier = Modifier
) {
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = ObsidianElevated,
        contentColor = TextPrimary,
        tonalElevation = 8.dp,
        modifier = modifier
    ) {
        InspectorContent(
            uiState = uiState,
            onSelectSheetType = onSelectSheetType,
            onSetPreferredBackend = onSetPreferredBackend,
            onUpdateRemoteHost = onUpdateRemoteHost,
            onTriggerExport = onTriggerExport,
            onCreateProject = onCreateProject,
            onSelectProject = onSelectProject,
            onRenameProject = onRenameProject,
            onDeleteProject = onDeleteProject,
            onOpenCrossProjectFile = onOpenCrossProjectFile,
            onOpenAnyExternalUri = onOpenAnyExternalUri,
            onRequestPublicStorage = onRequestPublicStorage,
            onCreateFile = onCreateFile,
            onSelectFile = onSelectFile,
            onRenameFile = onRenameFile,
            onDeleteFile = onDeleteFile,
            onImportFile = onImportFile,
            onExportFile = onExportFile,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp)
                .padding(bottom = 32.dp)
        )
    }
}

@Composable
fun InspectorContent(
    uiState: ExecuLabUiState,
    onSelectSheetType: (InspectorSheetType) -> Unit,
    onSetPreferredBackend: (String) -> Unit,
    onUpdateRemoteHost: (String) -> Unit,
    onTriggerExport: () -> Unit,
    onCreateProject: (String) -> Unit,
    onSelectProject: (WorkspaceProject) -> Unit,
    onRenameProject: (WorkspaceProject, String) -> Unit,
    onDeleteProject: (WorkspaceProject) -> Unit,
    onOpenCrossProjectFile: (WorkspaceFile) -> Unit,
    onOpenAnyExternalUri: (Uri) -> Unit,
    onRequestPublicStorage: () -> Unit,
    onCreateFile: (WorkspaceFolder, String, String) -> Unit,
    onSelectFile: (WorkspaceFile) -> Unit,
    onRenameFile: (WorkspaceFile, String) -> Unit,
    onDeleteFile: (WorkspaceFile) -> Unit,
    onImportFile: (WorkspaceFolder, String, Uri) -> Unit,
    onExportFile: (WorkspaceFile, Uri) -> Unit,
    modifier: Modifier = Modifier
) {
    Column(modifier = modifier) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = "INSPECTOR",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 1.sp
                ),
                color = CyanVulkan
            )

            Row(
                modifier = Modifier.horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                InspectorTypeChip(
                    label = "Projects",
                    isSelected = uiState.inspectorSheet == InspectorSheetType.PROJECTS,
                    onClick = { onSelectSheetType(InspectorSheetType.PROJECTS) }
                )
                InspectorTypeChip(
                    label = "Files",
                    isSelected = uiState.inspectorSheet == InspectorSheetType.FILES,
                    onClick = { onSelectSheetType(InspectorSheetType.FILES) }
                )
                InspectorTypeChip(
                    label = "GPU",
                    isSelected = uiState.inspectorSheet == InspectorSheetType.HARDWARE,
                    onClick = { onSelectSheetType(InspectorSheetType.HARDWARE) }
                )
                InspectorTypeChip(
                    label = "Export",
                    isSelected = uiState.inspectorSheet == InspectorSheetType.EXPORT_BRIDGE,
                    onClick = { onSelectSheetType(InspectorSheetType.EXPORT_BRIDGE) }
                )
                InspectorTypeChip(
                    label = "Layers",
                    isSelected = uiState.inspectorSheet == InspectorSheetType.LAYER_TELEMETRY,
                    onClick = { onSelectSheetType(InspectorSheetType.LAYER_TELEMETRY) }
                )
            }
        }

        Spacer(modifier = Modifier.height(14.dp))

        when (uiState.inspectorSheet) {
            InspectorSheetType.PROJECTS -> {
                ProjectManagerInspector(
                    uiState = uiState,
                    onCreateProject = onCreateProject,
                    onSelectProject = onSelectProject,
                    onRenameProject = onRenameProject,
                    onDeleteProject = onDeleteProject,
                    onOpenCrossProjectFile = onOpenCrossProjectFile,
                    onOpenAnyExternalUri = onOpenAnyExternalUri,
                    onRequestPublicStorage = onRequestPublicStorage
                )
            }
            InspectorSheetType.FILES -> {
                FileManagerInspector(
                    uiState = uiState,
                    onCreateFile = onCreateFile,
                    onSelectFile = onSelectFile,
                    onRenameFile = onRenameFile,
                    onDeleteFile = onDeleteFile,
                    onImportFile = onImportFile,
                    onExportFile = onExportFile
                )
            }
            InspectorSheetType.HARDWARE -> {
                HardwareInspector(
                    uiState = uiState,
                    onSetPreferredBackend = onSetPreferredBackend
                )
            }
            InspectorSheetType.EXPORT_BRIDGE -> {
                ExportBridgeInspector(
                    uiState = uiState,
                    onUpdateRemoteHost = onUpdateRemoteHost,
                    onTriggerExport = onTriggerExport
                )
            }
            InspectorSheetType.LAYER_TELEMETRY -> {
                LayerTelemetryInspector(uiState = uiState)
            }
            else -> {}
        }
    }
}

@Composable
private fun InspectorTypeChip(
    label: String,
    isSelected: Boolean,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .defaultMinSize(minHeight = 32.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(if (isSelected) CyanVulkan else ObsidianSurface)
            .clickable(onClick = onClick)
            .padding(horizontal = 9.dp, vertical = 6.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
            color = if (isSelected) ObsidianVoid else TextSecondary
        )
    }
}

@Composable
private fun ProjectManagerInspector(
    uiState: ExecuLabUiState,
    onCreateProject: (String) -> Unit,
    onSelectProject: (WorkspaceProject) -> Unit,
    onRenameProject: (WorkspaceProject, String) -> Unit,
    onDeleteProject: (WorkspaceProject) -> Unit,
    onOpenCrossProjectFile: (WorkspaceFile) -> Unit,
    onOpenAnyExternalUri: (Uri) -> Unit,
    onRequestPublicStorage: () -> Unit
) {
    var isCreating by remember { mutableStateOf(false) }
    var newProjectName by remember { mutableStateOf("project${uiState.projectsList.size + 1}") }
    var renamingProject by remember { mutableStateOf<WorkspaceProject?>(null) }
    var renameProjectText by remember { mutableStateOf("") }
    var pendingDeleteProject by remember { mutableStateOf<WorkspaceProject?>(null) }

    val openAnyFileLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        uri?.let { onOpenAnyExternalUri(it) }
    }

    Column {
        // Storage root indicator + access button
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp))
                .background(ObsidianVoid)
                .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                .padding(10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = if (uiState.hasPublicStorageAccess) "PUBLIC STORAGE ACTIVE" else "SANDBOX FALLBACK ACTIVE",
                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                    color = if (uiState.hasPublicStorageAccess) EmeraldValid else AmberXNNPACK
                )
                Text(
                    text = uiState.workspaceRootPath.ifEmpty { "/storage/emulated/0/ExecuLab" },
                    style = MaterialTheme.typography.labelSmall,
                    color = TextSecondary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            if (!uiState.hasPublicStorageAccess) {
                Spacer(modifier = Modifier.width(8.dp))
                Button(
                    onClick = onRequestPublicStorage,
                    colors = ButtonDefaults.buttonColors(containerColor = AmberXNNPACK, contentColor = ObsidianVoid),
                    shape = RoundedCornerShape(6.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                    modifier = Modifier.height(34.dp)
                ) {
                    Icon(Icons.Default.LockOpen, contentDescription = null, modifier = Modifier.size(14.dp))
                    Spacer(modifier = Modifier.width(4.dp))
                    Text("Enable", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        Text(
            text = "Single-Project Lock: Opening a project or any dataset/config/script closes the current project to prevent cross-project misedits.",
            style = MaterialTheme.typography.labelSmall,
            color = TextMuted
        )

        Spacer(modifier = Modifier.height(10.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Button(
                onClick = {
                    newProjectName = "project${uiState.projectsList.size + 1}"
                    isCreating = !isCreating
                },
                colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                shape = RoundedCornerShape(8.dp),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                modifier = Modifier
                    .testTag("new_project_button")
                    .weight(1f)
                    .height(38.dp)
            ) {
                Icon(Icons.Default.CreateNewFolder, contentDescription = "New Project", modifier = Modifier.size(16.dp))
                Spacer(modifier = Modifier.width(6.dp))
                Text("New Project", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
            }

            Button(
                onClick = { openAnyFileLauncher.launch(arrayOf("*/*")) },
                colors = ButtonDefaults.buttonColors(containerColor = ObsidianSurface, contentColor = TextPrimary),
                shape = RoundedCornerShape(8.dp),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                modifier = Modifier
                    .testTag("open_external_project_file_button")
                    .weight(1f)
                    .height(38.dp)
            ) {
                Icon(Icons.Default.FileOpen, contentDescription = "Open File", modifier = Modifier.size(16.dp))
                Spacer(modifier = Modifier.width(6.dp))
                Text("Open External File", style = MaterialTheme.typography.labelSmall)
            }
        }

        if (isCreating) {
            Spacer(modifier = Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    value = newProjectName,
                    onValueChange = { newProjectName = it },
                    placeholder = { Text("project2", style = MaterialTheme.typography.bodySmall) },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = CyanVulkan,
                        unfocusedBorderColor = ObsidianBorder
                    ),
                    modifier = Modifier
                        .testTag("new_project_input")
                        .weight(1f)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Button(
                    onClick = {
                        if (newProjectName.isNotBlank()) {
                            onCreateProject(newProjectName)
                            isCreating = false
                        }
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = EmeraldValid, contentColor = ObsidianVoid),
                    modifier = Modifier.height(48.dp)
                ) {
                    Text("Create", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                }
            }
        }

        Spacer(modifier = Modifier.height(10.dp))

        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 280.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            items(uiState.projectsList) { project ->
                val isActive = project.name == uiState.activeProject?.name
                val isConfirmingDelete = pendingDeleteProject == project
                val projFiles = uiState.projectFilesMap[project.name].orEmpty()

                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (isActive) ObsidianSurface else ObsidianVoid.copy(alpha = 0.55f))
                        .border(1.dp, if (isActive) CyanVulkan else ObsidianBorder, RoundedCornerShape(10.dp))
                        .clickable { onSelectProject(project) }
                        .padding(10.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.weight(1f)
                        ) {
                            Icon(
                                imageVector = Icons.Default.FolderOpen,
                                contentDescription = null,
                                tint = if (isActive) CyanVulkan else TextSecondary,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Column {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Text(
                                        text = project.name,
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold),
                                        color = if (isActive) CyanVulkan else TextPrimary
                                    )
                                    if (isActive) {
                                        Spacer(modifier = Modifier.width(6.dp))
                                        Text(
                                            text = "OPEN",
                                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                            color = ObsidianVoid,
                                            modifier = Modifier
                                                .background(EmeraldValid, RoundedCornerShape(4.dp))
                                                .padding(horizontal = 5.dp, vertical = 1.dp)
                                        )
                                    }
                                }
                                Text(
                                    text = "${projFiles.size} file(s) • ${project.dir.name}/",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = TextMuted
                                )
                            }
                        }

                        Row(verticalAlignment = Alignment.CenterVertically) {
                            if (isConfirmingDelete) {
                                IconButton(
                                    onClick = {
                                        onDeleteProject(project)
                                        pendingDeleteProject = null
                                    },
                                    modifier = Modifier.size(36.dp)
                                ) {
                                    Icon(Icons.Default.Check, contentDescription = "Confirm Delete Project", tint = CrimsonAlert, modifier = Modifier.size(17.dp))
                                }
                                IconButton(
                                    onClick = { pendingDeleteProject = null },
                                    modifier = Modifier.size(36.dp)
                                ) {
                                    Icon(Icons.Default.Close, contentDescription = "Cancel", tint = TextSecondary, modifier = Modifier.size(17.dp))
                                }
                            } else {
                                IconButton(
                                    onClick = {
                                        renamingProject = project
                                        renameProjectText = project.name
                                    },
                                    modifier = Modifier.size(36.dp)
                                ) {
                                    Icon(Icons.Default.Edit, contentDescription = "Rename Project", tint = TextSecondary, modifier = Modifier.size(16.dp))
                                }
                                if (uiState.projectsList.size > 1) {
                                    IconButton(
                                        onClick = { pendingDeleteProject = project },
                                        modifier = Modifier.size(36.dp)
                                    ) {
                                        Icon(Icons.Default.Delete, contentDescription = "Delete Project", tint = AmberXNNPACK, modifier = Modifier.size(16.dp))
                                    }
                                }
                            }
                        }
                    }

                    if (projFiles.isNotEmpty()) {
                        Spacer(modifier = Modifier.height(6.dp))
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            projFiles.forEach { wf ->
                                Text(
                                    text = "${wf.folder.dirName}/${wf.name}",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (isActive) CyanVulkan else TextSecondary,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(5.dp))
                                        .background(ObsidianElevated)
                                        .border(1.dp, ObsidianBorder, RoundedCornerShape(5.dp))
                                        .clickable { onOpenCrossProjectFile(wf) }
                                        .padding(horizontal = 7.dp, vertical = 3.dp)
                                )
                            }
                        }
                    }
                }
            }
        }

        if (renamingProject != null) {
            Spacer(modifier = Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    value = renameProjectText,
                    onValueChange = { renameProjectText = it },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = CyanVulkan,
                        unfocusedBorderColor = ObsidianBorder
                    ),
                    modifier = Modifier.weight(1f)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Button(
                    onClick = {
                        renamingProject?.let { onRenameProject(it, renameProjectText) }
                        renamingProject = null
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                    modifier = Modifier.height(48.dp)
                ) {
                    Text("Rename", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                }
            }
        }
    }
}

@Composable
private fun FileManagerInspector(
    uiState: ExecuLabUiState,
    onCreateFile: (WorkspaceFolder, String, String) -> Unit,
    onSelectFile: (WorkspaceFile) -> Unit,
    onRenameFile: (WorkspaceFile, String) -> Unit,
    onDeleteFile: (WorkspaceFile) -> Unit,
    onImportFile: (WorkspaceFolder, String, Uri) -> Unit,
    onExportFile: (WorkspaceFile, Uri) -> Unit
) {
    val context = LocalContext.current
    var isCreating by remember { mutableStateOf(false) }
    var newFileName by remember { mutableStateOf("") }
    var renamingFile by remember { mutableStateOf<WorkspaceFile?>(null) }
    var renameText by remember { mutableStateOf("") }
    var pendingDeleteFile by remember { mutableStateOf<WorkspaceFile?>(null) }
    var pendingExportFile by remember { mutableStateOf<WorkspaceFile?>(null) }

    val importLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        uri?.let {
            val fileName = queryDisplayName(context, it)
            onImportFile(uiState.activeFolder, fileName, it)
        }
    }

    val exportLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("*/*")
    ) { uri ->
        val fileToExport = pendingExportFile
        pendingExportFile = null
        if (uri != null && fileToExport != null) {
            onExportFile(fileToExport, uri)
        }
    }

    val projName = uiState.activeProject?.name ?: "project1"

    Column {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "$projName/${uiState.activeFolder.dirName} (${uiState.folderFiles.size})",
                style = MaterialTheme.typography.labelMedium,
                color = TextSecondary
            )

            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Button(
                    onClick = { isCreating = !isCreating },
                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                    shape = RoundedCornerShape(8.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                    modifier = Modifier
                        .testTag("new_file_button")
                        .height(36.dp)
                ) {
                    Icon(imageVector = Icons.Default.Add, contentDescription = "New File", modifier = Modifier.size(16.dp))
                    Spacer(modifier = Modifier.width(4.dp))
                    Text(text = "New", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                }

                Button(
                    onClick = { importLauncher.launch(arrayOf("*/*")) },
                    colors = ButtonDefaults.buttonColors(containerColor = ObsidianSurface, contentColor = TextPrimary),
                    shape = RoundedCornerShape(8.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                    modifier = Modifier
                        .testTag("import_file_button")
                        .height(36.dp)
                ) {
                    Icon(imageVector = Icons.Default.FileUpload, contentDescription = "Import", modifier = Modifier.size(16.dp))
                    Spacer(modifier = Modifier.width(4.dp))
                    Text(text = "Import", style = MaterialTheme.typography.labelSmall)
                }
            }
        }

        if (isCreating) {
            Spacer(modifier = Modifier.height(10.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                OutlinedTextField(
                    value = newFileName,
                    onValueChange = { newFileName = it },
                    placeholder = { Text("name${uiState.activeFolder.defaultExt}", style = MaterialTheme.typography.bodySmall) },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = CyanVulkan,
                        unfocusedBorderColor = ObsidianBorder
                    ),
                    modifier = Modifier
                        .testTag("new_file_input")
                        .weight(1f)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Button(
                    onClick = {
                        if (newFileName.isNotBlank()) {
                            onCreateFile(uiState.activeFolder, newFileName, "")
                            newFileName = ""
                            isCreating = false
                        }
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = EmeraldValid, contentColor = ObsidianVoid),
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier.height(48.dp)
                ) {
                    Text("Create", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                }
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 260.dp)
        ) {
            items(uiState.folderFiles) { file ->
                val isSelected = file == uiState.selectedFile
                val isConfirmingDelete = pendingDeleteFile == file

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 3.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (isSelected) ObsidianSurface else ObsidianVoid.copy(alpha = 0.4f))
                        .border(1.dp, if (isSelected) CyanVulkan.copy(alpha = 0.5f) else ObsidianBorder, RoundedCornerShape(8.dp))
                        .clickable { onSelectFile(file) }
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = file.name,
                            style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
                            color = if (isSelected) CyanVulkan else TextPrimary
                        )
                        Text(
                            text = "${file.sizeBytes} bytes • ${file.folder.displayName}",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextMuted
                        )
                    }

                    Row(verticalAlignment = Alignment.CenterVertically) {
                        if (isConfirmingDelete) {
                            IconButton(
                                onClick = {
                                    onDeleteFile(file)
                                    pendingDeleteFile = null
                                },
                                modifier = Modifier.size(40.dp)
                            ) {
                                Icon(imageVector = Icons.Default.Check, contentDescription = "Confirm Delete", tint = CrimsonAlert, modifier = Modifier.size(18.dp))
                            }
                            IconButton(
                                onClick = { pendingDeleteFile = null },
                                modifier = Modifier.size(40.dp)
                            ) {
                                Icon(imageVector = Icons.Default.Close, contentDescription = "Cancel Delete", tint = TextSecondary, modifier = Modifier.size(18.dp))
                            }
                        } else {
                            IconButton(
                                onClick = {
                                    pendingExportFile = file
                                    exportLauncher.launch(file.name)
                                },
                                modifier = Modifier.size(40.dp)
                            ) {
                                Icon(imageVector = Icons.Default.FileDownload, contentDescription = "Export File", tint = CyanVulkan, modifier = Modifier.size(17.dp))
                            }
                            IconButton(
                                onClick = {
                                    renamingFile = file
                                    renameText = file.name
                                },
                                modifier = Modifier.size(40.dp)
                            ) {
                                Icon(imageVector = Icons.Default.Edit, contentDescription = "Rename", tint = TextSecondary, modifier = Modifier.size(17.dp))
                            }
                            IconButton(
                                onClick = { pendingDeleteFile = file },
                                modifier = Modifier.size(40.dp)
                            ) {
                                Icon(imageVector = Icons.Default.Delete, contentDescription = "Delete", tint = AmberXNNPACK, modifier = Modifier.size(17.dp))
                            }
                        }
                    }
                }
            }
        }

        if (renamingFile != null) {
            Spacer(modifier = Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    value = renameText,
                    onValueChange = { renameText = it },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = CyanVulkan,
                        unfocusedBorderColor = ObsidianBorder
                    ),
                    modifier = Modifier.weight(1f)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Button(
                    onClick = {
                        renamingFile?.let { onRenameFile(it, renameText) }
                        renamingFile = null
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                    modifier = Modifier.height(48.dp)
                ) {
                    Text("Save", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                }
            }
        }
    }
}

@Composable
private fun HardwareInspector(
    uiState: ExecuLabUiState,
    onSetPreferredBackend: (String) -> Unit
) {
    val hw = uiState.hardwareTelemetry

    Column {
        Text(
            text = "HARDWARE RUNTIME TELEMETRY",
            style = MaterialTheme.typography.labelMedium,
            color = TextSecondary
        )
        Spacer(modifier = Modifier.height(10.dp))

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(10.dp))
                .background(ObsidianVoid)
                .border(1.dp, ObsidianBorder, RoundedCornerShape(10.dp))
                .padding(14.dp)
        ) {
            Column {
                TelemetryRow("Vulkan Acceleration", if (hw.vulkanSupported) "Supported & Online" else "Unavailable (XNNPACK CPU Active)", if (hw.vulkanSupported) CyanVulkan else AmberXNNPACK)
                TelemetryRow("Physical GPU Device", hw.deviceName, TextPrimary)
                TelemetryRow("Device Architecture", hw.deviceType, TextSecondary)
                TelemetryRow("Vulkan API Version", hw.apiVersion, TextPrimary)
                TelemetryRow("Compute Queue Family", if (hw.hasComputeQueue) "Present (Async)" else "Fallback CPU", EmeraldValid)
                TelemetryRow("SPIR-V Compute Pipelines", if (hw.computePipelineReady) "6 Kernels Compiled" else "Inactive (CPU Fallback)", if (hw.computePipelineReady) EmeraldValid else TextMuted)
                TelemetryRow("GPU Timestamp Queries", if (hw.supportsTimestampQueries) "Hardware Timer" else "Wall-Clock Fallback", if (hw.supportsTimestampQueries) CyanVulkan else TextSecondary)
                TelemetryRow("Default Execution Provider", hw.defaultBackend, CyanVulkan)
            }
        }

        Spacer(modifier = Modifier.height(16.dp))

        Text(
            text = "EXECUTION PROVIDER OVERRIDE",
            style = MaterialTheme.typography.labelMedium,
            color = TextSecondary
        )
        Spacer(modifier = Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            listOf("auto" to "Auto-Select", "vulkan" to "Force Vulkan GPU", "xnnpack" to "Force XNNPACK").forEach { (key, label) ->
                val isSelected = uiState.preferredBackend == key
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 44.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (isSelected) CyanVulkan else ObsidianSurface)
                        .border(1.dp, if (isSelected) CyanVulkan else ObsidianBorder, RoundedCornerShape(8.dp))
                        .clickable { onSetPreferredBackend(key) }
                        .padding(vertical = 10.dp, horizontal = 4.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = label,
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                        color = if (isSelected) ObsidianVoid else TextPrimary
                    )
                }
            }
        }
    }
}

@Composable
private fun ExportBridgeInspector(
    uiState: ExecuLabUiState,
    onUpdateRemoteHost: (String) -> Unit,
    onTriggerExport: () -> Unit
) {
    var hostInput by remember(uiState.remoteHost) { mutableStateOf(uiState.remoteHost) }

    Column {
        Text(
            text = "CHAQUOPY PYTHON + REMOTE TORCH.EXPORT BRIDGE",
            style = MaterialTheme.typography.labelMedium,
            color = TextSecondary
        )
        Spacer(modifier = Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically
        ) {
            OutlinedTextField(
                value = hostInput,
                onValueChange = {
                    hostInput = it
                    onUpdateRemoteHost(it)
                },
                label = { Text("Remote Export Host URL", style = MaterialTheme.typography.labelSmall) },
                singleLine = true,
                colors = OutlinedTextFieldDefaults.colors(
                    focusedBorderColor = CyanVulkan,
                    unfocusedBorderColor = ObsidianBorder
                ),
                modifier = Modifier.weight(1f)
            )
            Spacer(modifier = Modifier.width(8.dp))
            Button(
                onClick = onTriggerExport,
                enabled = !uiState.isExporting,
                colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier
                    .testTag("trigger_remote_export_button")
                    .height(52.dp)
            ) {
                Icon(imageVector = Icons.Default.CloudUpload, contentDescription = "Export")
                Spacer(modifier = Modifier.width(4.dp))
                Text("Compile .pte", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
            }
        }

        Spacer(modifier = Modifier.height(14.dp))

        Text(
            text = "PYTHON & COMPILER TELEMETRY CONSOLE",
            style = MaterialTheme.typography.labelMedium,
            color = TextSecondary
        )
        Spacer(modifier = Modifier.height(6.dp))

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(190.dp)
                .clip(RoundedCornerShape(8.dp))
                .background(ObsidianVoid)
                .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                .padding(10.dp)
        ) {
            LazyColumn {
                if (uiState.exportLogs.isEmpty()) {
                    item {
                        Text(
                            text = "[Console Idle] Tap 'Run' or 'Export .pte' in the Workspace editor.",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextMuted
                        )
                    }
                } else {
                    items(uiState.exportLogs) { log ->
                        Text(
                            text = log,
                            style = MaterialTheme.typography.labelSmall,
                            color = if (log.contains("error", ignoreCase = true) || log.contains("stderr")) AmberXNNPACK else CyanVulkan
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun LayerTelemetryInspector(uiState: ExecuLabUiState) {
    val out = uiState.inferenceOutput

    Column {
        Text(
            text = "PER-LAYER VULKAN / XNNPACK EXECUTION BREAKDOWN",
            style = MaterialTheme.typography.labelMedium,
            color = TextSecondary
        )
        Spacer(modifier = Modifier.height(10.dp))

        if (out == null) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(24.dp),
                contentAlignment = Alignment.Center
            ) {
                Text("No inference metrics collected yet. Run inference in Playground.", style = MaterialTheme.typography.bodySmall, color = TextMuted)
            }
        } else {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(ObsidianVoid)
                    .padding(12.dp),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("Total Latency: ${String.format(Locale.US, "%.2f", out.latencyMs)} ms", style = MaterialTheme.typography.labelMedium, color = CyanVulkan)
                Text("Active: ${out.activeBackend}", style = MaterialTheme.typography.labelMedium, color = EmeraldValid)
            }

            Spacer(modifier = Modifier.height(12.dp))

            val layerNames = listOf("Layer 1 (Linear + ReLU)", "Layer 2 (Linear Projection)", "Layer 3 (Softmax)")
            out.layerLatencies.forEachIndexed { idx, lat ->
                val name = layerNames.getOrNull(idx) ?: "Operator ${idx + 1}"
                val isVulkan = out.activeBackend.contains("Vulkan")
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 4.dp)
                        .clip(RoundedCornerShape(6.dp))
                        .background(ObsidianSurface)
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column {
                        Text(text = name, style = MaterialTheme.typography.bodySmall, color = TextPrimary)
                        Text(text = if (isVulkan) "Vulkan GPU Delegate" else "XNNPACK CPU", style = MaterialTheme.typography.labelSmall, color = if (isVulkan) CyanVulkan else AmberXNNPACK)
                    }
                    Text(
                        text = "${String.format(Locale.US, "%.3f", lat)} ms",
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold),
                        color = TextPrimary
                    )
                }
            }
        }
    }
}

@Composable
private fun TelemetryRow(label: String, value: String, valueColor: Color) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(text = label, style = MaterialTheme.typography.bodySmall, color = TextSecondary)
        Text(text = value, style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium), color = valueColor)
    }
}
