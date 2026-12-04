package com.example.ui.components

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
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
import androidx.compose.foundation.layout.exclude
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.CreateNewFolder
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Description
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.FileDownload
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.FileUpload
import androidx.compose.material.icons.filled.Folder
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.LockOpen
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Storage
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.ui.ExecuLabUiState
import com.example.ui.theme.AmberXNNPACK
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
import com.example.workspace.WorkspaceProject
import java.util.Locale
import kotlin.math.roundToInt

private fun querySliderFileDisplayName(context: Context, uri: Uri): String {
    try {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) {
                    val name = cursor.getString(idx)
                    if (!name.isNullOrBlank()) return name
                }
            }
        }
    } catch (_: Exception) {
    }
    return uri.lastPathSegment?.substringAfterLast("/")?.substringAfterLast(":") ?: "imported_file"
}

private fun formatCompactFileSize(bytes: Long): String {
    return when {
        bytes < 1024L -> "${bytes}B"
        bytes < 1024L * 1024L -> "${(bytes / 1024.0).let { if (it < 10) String.format(Locale.US, "%.1f", it) else "${it.toInt()}" }}KB"
        else -> "${String.format(Locale.US, "%.1f", bytes / (1024.0 * 1024.0))}MB"
    }
}

private fun folderAccentColor(folder: WorkspaceFolder): Color {
    return when (folder) {
        WorkspaceFolder.SCRIPTS -> PurpleTorch
        WorkspaceFolder.CONFIGS -> AmberXNNPACK
        WorkspaceFolder.DATASETS -> EmeraldValid
        WorkspaceFolder.MODELS -> CyanVulkan
        WorkspaceFolder.CHECKPOINTS -> CyanVulkan
        WorkspaceFolder.REPORTS -> PurpleTorch
    }
}

@Composable
fun FileManagerSliderPanel(
    isOpen: Boolean,
    uiState: ExecuLabUiState,
    onDismiss: () -> Unit,
    onRefreshFiles: () -> Unit,
    onSelectProject: (WorkspaceProject) -> Unit,
    onCreateProject: (String) -> Unit,
    onRenameProject: (WorkspaceProject, String) -> Unit,
    onDeleteProject: (WorkspaceProject) -> Unit,
    onOpenFile: (WorkspaceFile) -> Unit,
    onCreateFile: (WorkspaceFolder, String, String) -> Unit,
    onRenameFile: (WorkspaceFile, String) -> Unit,
    onDeleteFile: (WorkspaceFile) -> Unit,
    onImportFile: (WorkspaceFolder, String, Uri) -> Unit,
    onExportFile: (WorkspaceFile, Uri) -> Unit,
    onOpenExternalUri: (Uri) -> Unit,
    onRequestPublicStorage: () -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val density = LocalDensity.current

    var dragOffsetPx by remember { mutableFloatStateOf(0f) }
    LaunchedEffect(isOpen) {
        dragOffsetPx = 0f
    }

    var searchQuery by remember { mutableStateOf("") }
    var isCreatingProject by remember { mutableStateOf(false) }
    var newProjectName by remember { mutableStateOf("") }
    var managingActiveProject by remember { mutableStateOf(false) }
    var renamingActiveProject by remember { mutableStateOf(false) }
    var renameProjectText by remember { mutableStateOf("") }
    var confirmingDeleteProject by remember { mutableStateOf(false) }

    var creatingInFolder by remember { mutableStateOf<WorkspaceFolder?>(null) }
    var newFileName by remember { mutableStateOf("") }

    var activeFileMenuPath by remember { mutableStateOf<String?>(null) }
    var renamingFile by remember { mutableStateOf<WorkspaceFile?>(null) }
    var renameFileText by remember { mutableStateOf("") }
    var confirmingDeleteFilePath by remember { mutableStateOf<String?>(null) }

    var pendingImportFolder by remember { mutableStateOf<WorkspaceFolder?>(null) }
    var pendingExportFile by remember { mutableStateOf<WorkspaceFile?>(null) }

    val expandedFolders = remember(uiState.activeProject?.name) {
        mutableStateMapOf<WorkspaceFolder, Boolean>().apply {
            WorkspaceFolder.values().forEach { folder ->
                put(
                    folder,
                    folder == uiState.activeFolder ||
                        folder == WorkspaceFolder.SCRIPTS ||
                        folder == WorkspaceFolder.CONFIGS ||
                        folder == WorkspaceFolder.DATASETS ||
                        folder == WorkspaceFolder.MODELS
                )
            }
        }
    }
    val expandedOtherProjects = remember { mutableStateMapOf<String, Boolean>() }

    LaunchedEffect(uiState.activeFolder) {
        expandedFolders[uiState.activeFolder] = true
    }

    val importToFolderLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        val folder = pendingImportFolder
        pendingImportFolder = null
        if (uri != null && folder != null) {
            val fileName = querySliderFileDisplayName(context, uri)
            onImportFile(folder, fileName, uri)
        }
    }

    val openAnyExternalLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        uri?.let { onOpenExternalUri(it) }
    }

    val exportFileLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("*/*")
    ) { uri ->
        val target = pendingExportFile
        pendingExportFile = null
        if (uri != null && target != null) {
            onExportFile(target, uri)
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
        // Dimming scrim
        AnimatedVisibility(
            visible = isOpen,
            enter = fadeIn(tween(200)),
            exit = fadeOut(tween(180))
        ) {
            Box(
                modifier = Modifier
                    .testTag("file_slider_scrim")
                    .fillMaxSize()
                    .background(ObsidianVoid.copy(alpha = 0.68f))
                    .clickable(
                        indication = null,
                        interactionSource = remember { MutableInteractionSource() }
                    ) { onDismiss() }
            )
        }

        // Slide-in Left Explorer Panel
        AnimatedVisibility(
            visible = isOpen,
            enter = slideInHorizontally(tween(230)) { -it } + fadeIn(tween(180)),
            exit = slideOutHorizontally(tween(190)) { -it } + fadeOut(tween(150)),
            modifier = Modifier.align(Alignment.CenterStart)
        ) {
            val activeProject = uiState.activeProject
            val activeProjectName = activeProject?.name ?: "project1"
            val allProjectFiles = uiState.projectFilesMap[activeProjectName].orEmpty()
            val normalizedQuery = searchQuery.trim().lowercase()

            Column(
                modifier = Modifier
                    .testTag("file_manager_slider_panel")
                    .offset { IntOffset(dragOffsetPx.roundToInt().coerceAtMost(0), 0) }
                    .pointerInput(isOpen) {
                        val thresholdPx = with(density) { 80.dp.toPx() }
                        detectHorizontalDragGestures(
                            onDragEnd = {
                                if (dragOffsetPx < -thresholdPx) {
                                    onDismiss()
                                }
                                dragOffsetPx = 0f
                            },
                            onDragCancel = { dragOffsetPx = 0f },
                            onHorizontalDrag = { change, dragAmount ->
                                if (dragAmount < 0f || dragOffsetPx < 0f) {
                                    change.consume()
                                    dragOffsetPx = (dragOffsetPx + dragAmount).coerceAtMost(0f)
                                }
                            }
                        )
                    }
                    .fillMaxHeight()
                    .fillMaxWidth(0.84f)
                    .widthIn(min = 264.dp, max = 332.dp)
                    .shadow(18.dp, RoundedCornerShape(topEnd = 16.dp, bottomEnd = 16.dp))
                    .clip(RoundedCornerShape(topEnd = 16.dp, bottomEnd = 16.dp))
                    .background(ObsidianSurface)
                    .border(
                        width = 1.dp,
                        color = ObsidianBorder,
                        shape = RoundedCornerShape(topEnd = 16.dp, bottomEnd = 16.dp)
                    )
                    .clickable(
                        indication = null,
                        interactionSource = remember { MutableInteractionSource() }
                    ) {}
                    .statusBarsPadding()
                    .windowInsetsPadding(WindowInsets.navigationBars.exclude(WindowInsets.ime))
                    .padding(horizontal = 12.dp, vertical = 10.dp)
            ) {
                // 1. Slider Header
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(
                            modifier = Modifier
                                .size(28.dp)
                                .clip(RoundedCornerShape(7.dp))
                                .background(CyanVulkan.copy(alpha = 0.14f))
                                .border(1.dp, CyanVulkan.copy(alpha = 0.45f), RoundedCornerShape(7.dp)),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.Default.FolderOpen,
                                contentDescription = null,
                                tint = CyanVulkan,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                        Spacer(modifier = Modifier.width(8.dp))
                        Column {
                            Text(
                                text = "FILE MANAGER",
                                style = MaterialTheme.typography.labelMedium.copy(
                                    fontWeight = FontWeight.Bold,
                                    letterSpacing = 1.1.sp
                                ),
                                color = TextPrimary
                            )
                            Text(
                                text = "${activeProjectName}/ (${allProjectFiles.size} files)",
                                style = MaterialTheme.typography.labelSmall,
                                color = CyanVulkan,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }

                    Row(verticalAlignment = Alignment.CenterVertically) {
                        IconButton(
                            onClick = onRefreshFiles,
                            modifier = Modifier
                                .testTag("slider_refresh_button")
                                .minimumInteractiveComponentSize()
                        ) {
                            Icon(
                                imageVector = Icons.Default.Refresh,
                                contentDescription = "Refresh Files",
                                tint = TextSecondary,
                                modifier = Modifier.size(18.dp)
                            )
                        }
                        IconButton(
                            onClick = onDismiss,
                            modifier = Modifier
                                .testTag("slider_close_button")
                                .minimumInteractiveComponentSize()
                        ) {
                            Icon(
                                imageVector = Icons.Default.Close,
                                contentDescription = "Close File Manager",
                                tint = TextSecondary,
                                modifier = Modifier.size(19.dp)
                            )
                        }
                    }
                }

                // 2. Public Storage Status Strip
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(7.dp))
                        .background(ObsidianVoid)
                        .border(1.dp, ObsidianBorder, RoundedCornerShape(7.dp))
                        .padding(horizontal = 8.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = activeProject?.dir?.absolutePath ?: "${uiState.workspaceRootPath}/$activeProjectName",
                        style = MaterialTheme.typography.labelSmall.copy(
                            fontFamily = JetBrainsMonoFontFamily,
                            fontSize = 10.sp
                        ),
                        color = if (uiState.hasPublicStorageAccess) EmeraldValid else AmberXNNPACK,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    if (!uiState.hasPublicStorageAccess) {
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = "Enable",
                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                            color = ObsidianVoid,
                            modifier = Modifier
                                .testTag("slider_enable_storage_button")
                                .clip(RoundedCornerShape(5.dp))
                                .background(AmberXNNPACK)
                                .clickable { onRequestPublicStorage() }
                                .padding(horizontal = 7.dp, vertical = 2.dp)
                        )
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))

                // 3. Compact Search Filter
                OutlinedTextField(
                    value = searchQuery,
                    onValueChange = { searchQuery = it },
                    placeholder = {
                        Text(
                            text = "Filter files across projects...",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextMuted
                        )
                    },
                    leadingIcon = {
                        Icon(
                            imageVector = Icons.Default.Search,
                            contentDescription = null,
                            tint = TextMuted,
                            modifier = Modifier.size(16.dp)
                        )
                    },
                    trailingIcon = {
                        if (searchQuery.isNotEmpty()) {
                            IconButton(
                                onClick = { searchQuery = "" },
                                modifier = Modifier.size(32.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Default.Close,
                                    contentDescription = "Clear Search",
                                    tint = TextSecondary,
                                    modifier = Modifier.size(15.dp)
                                )
                            }
                        }
                    },
                    singleLine = true,
                    textStyle = MaterialTheme.typography.labelMedium.copy(color = TextPrimary),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = CyanVulkan,
                        unfocusedBorderColor = ObsidianBorder,
                        focusedContainerColor = ObsidianVoid,
                        unfocusedContainerColor = ObsidianVoid
                    ),
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier
                        .testTag("slider_search_input")
                        .fillMaxWidth()
                )

                Spacer(modifier = Modifier.height(8.dp))

                // 4. Exclusive Projects Switcher Strip
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = "PROJECTS",
                        style = MaterialTheme.typography.labelSmall.copy(
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 0.9.sp
                        ),
                        color = TextMuted
                    )

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Row(
                            modifier = Modifier
                                .testTag("slider_open_external_button")
                                .defaultMinSize(minHeight = 28.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(ObsidianElevated)
                                .border(1.dp, ObsidianBorder, RoundedCornerShape(6.dp))
                                .clickable { openAnyExternalLauncher.launch(arrayOf("*/*")) }
                                .padding(horizontal = 7.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = Icons.Default.FileOpen,
                                contentDescription = "Open External File",
                                tint = TextSecondary,
                                modifier = Modifier.size(12.dp)
                            )
                            Spacer(modifier = Modifier.width(3.dp))
                            Text(
                                text = "External",
                                style = MaterialTheme.typography.labelSmall,
                                color = TextSecondary
                            )
                        }

                        Row(
                            modifier = Modifier
                                .testTag("slider_new_project_button")
                                .defaultMinSize(minHeight = 28.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(CyanVulkan.copy(alpha = 0.16f))
                                .border(1.dp, CyanVulkan.copy(alpha = 0.5f), RoundedCornerShape(6.dp))
                                .clickable {
                                    newProjectName = "project${uiState.projectsList.size + 1}"
                                    isCreatingProject = !isCreatingProject
                                }
                                .padding(horizontal = 7.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = Icons.Default.CreateNewFolder,
                                contentDescription = "New Project",
                                tint = CyanVulkan,
                                modifier = Modifier.size(12.dp)
                            )
                            Spacer(modifier = Modifier.width(3.dp))
                            Text(
                                text = "+ Project",
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                color = CyanVulkan
                            )
                        }
                    }
                }

                if (isCreatingProject) {
                    Spacer(modifier = Modifier.height(6.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        OutlinedTextField(
                            value = newProjectName,
                            onValueChange = { newProjectName = it },
                            placeholder = { Text("project2", style = MaterialTheme.typography.labelSmall) },
                            singleLine = true,
                            textStyle = MaterialTheme.typography.labelMedium.copy(color = TextPrimary),
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = CyanVulkan,
                                unfocusedBorderColor = ObsidianBorder
                            ),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .testTag("slider_new_project_input")
                                .weight(1f)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Button(
                            onClick = {
                                if (newProjectName.isNotBlank()) {
                                    onCreateProject(newProjectName)
                                    isCreatingProject = false
                                }
                            },
                            colors = ButtonDefaults.buttonColors(
                                containerColor = EmeraldValid,
                                contentColor = ObsidianVoid
                            ),
                            shape = RoundedCornerShape(8.dp),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                            modifier = Modifier.height(44.dp)
                        ) {
                            Text("Create", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                        }
                    }
                }

                Spacer(modifier = Modifier.height(6.dp))

                // Project Switcher Pills
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    uiState.projectsList.forEach { project ->
                        val isActive = project.name == activeProjectName
                        val fileCount = uiState.projectFilesMap[project.name]?.size
                        Row(
                            modifier = Modifier
                                .testTag("slider_project_chip_${project.name}")
                                .defaultMinSize(minHeight = 34.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .background(if (isActive) ObsidianElevated else ObsidianVoid)
                                .border(
                                    1.dp,
                                    if (isActive) CyanVulkan else ObsidianBorder,
                                    RoundedCornerShape(8.dp)
                                )
                                .clickable {
                                    if (isActive) {
                                        managingActiveProject = !managingActiveProject
                                        renamingActiveProject = false
                                        confirmingDeleteProject = false
                                    } else {
                                        managingActiveProject = false
                                        onSelectProject(project)
                                    }
                                }
                                .padding(horizontal = 9.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(6.dp)
                                    .clip(CircleShape)
                                    .background(if (isActive) EmeraldValid else TextMuted)
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = if (fileCount != null) "${project.name} ($fileCount)" else project.name,
                                style = MaterialTheme.typography.labelSmall.copy(
                                    fontWeight = if (isActive) FontWeight.Bold else FontWeight.Medium
                                ),
                                color = if (isActive) CyanVulkan else TextSecondary,
                                maxLines = 1
                            )
                        }
                    }
                }

                // Active project quick rename/delete strip when active project chip is tapped again
                if (managingActiveProject && activeProject != null) {
                    Spacer(modifier = Modifier.height(6.dp))
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .background(ObsidianElevated)
                            .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                            .padding(horizontal = 8.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "Active: ${activeProject.name}",
                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                            color = TextPrimary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f)
                        )
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            IconButton(
                                onClick = {
                                    renameProjectText = activeProject.name
                                    renamingActiveProject = !renamingActiveProject
                                    confirmingDeleteProject = false
                                },
                                modifier = Modifier.size(34.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Default.Edit,
                                    contentDescription = "Rename Active Project",
                                    tint = CyanVulkan,
                                    modifier = Modifier.size(15.dp)
                                )
                            }
                            if (uiState.projectsList.size > 1) {
                                if (confirmingDeleteProject) {
                                    IconButton(
                                        onClick = {
                                            onDeleteProject(activeProject)
                                            confirmingDeleteProject = false
                                            managingActiveProject = false
                                        },
                                        modifier = Modifier.size(34.dp)
                                    ) {
                                        Icon(
                                            imageVector = Icons.Default.Check,
                                            contentDescription = "Confirm Delete Project",
                                            tint = CrimsonAlert,
                                            modifier = Modifier.size(16.dp)
                                        )
                                    }
                                    IconButton(
                                        onClick = { confirmingDeleteProject = false },
                                        modifier = Modifier.size(34.dp)
                                    ) {
                                        Icon(
                                            imageVector = Icons.Default.Close,
                                            contentDescription = "Cancel Delete Project",
                                            tint = TextSecondary,
                                            modifier = Modifier.size(16.dp)
                                        )
                                    }
                                } else {
                                    IconButton(
                                        onClick = { confirmingDeleteProject = true },
                                        modifier = Modifier.size(34.dp)
                                    ) {
                                        Icon(
                                            imageVector = Icons.Default.Delete,
                                            contentDescription = "Delete Active Project",
                                            tint = AmberXNNPACK,
                                            modifier = Modifier.size(15.dp)
                                        )
                                    }
                                }
                            }
                        }
                    }

                    if (renamingActiveProject) {
                        Spacer(modifier = Modifier.height(6.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            OutlinedTextField(
                                value = renameProjectText,
                                onValueChange = { renameProjectText = it },
                                singleLine = true,
                                textStyle = MaterialTheme.typography.labelMedium.copy(color = TextPrimary),
                                colors = OutlinedTextFieldDefaults.colors(
                                    focusedBorderColor = CyanVulkan,
                                    unfocusedBorderColor = ObsidianBorder
                                ),
                                shape = RoundedCornerShape(8.dp),
                                modifier = Modifier.weight(1f)
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Button(
                                onClick = {
                                    if (renameProjectText.isNotBlank()) {
                                        onRenameProject(activeProject, renameProjectText)
                                        renamingActiveProject = false
                                        managingActiveProject = false
                                    }
                                },
                                colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                shape = RoundedCornerShape(8.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                modifier = Modifier.height(44.dp)
                            ) {
                                Text("Save", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))
                HorizontalDivider(color = ObsidianBorder, thickness = 1.dp)
                Spacer(modifier = Modifier.height(6.dp))

                // 5. Hierarchical Folder & File Tree for Active Project ONLY
                LazyColumn(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    WorkspaceFolder.values().forEach { folder ->
                        val rawFilesInFolder = allProjectFiles.filter { it.folder == folder }.ifEmpty {
                            if (folder == uiState.activeFolder) uiState.folderFiles else emptyList()
                        }
                        val matchingFiles = if (normalizedQuery.isEmpty()) {
                            rawFilesInFolder
                        } else {
                            rawFilesInFolder.filter {
                                it.name.lowercase().contains(normalizedQuery) ||
                                    folder.displayName.lowercase().contains(normalizedQuery)
                            }
                        }

                        val isExpanded = if (normalizedQuery.isNotEmpty()) {
                            matchingFiles.isNotEmpty()
                        } else {
                            expandedFolders[folder] == true
                        }
                        val accent = folderAccentColor(folder)
                        val isActiveFolder = uiState.activeFolder == folder

                        item(key = "folder_${folder.dirName}") {
                            Column {
                                Row(
                                    modifier = Modifier
                                        .testTag("slider_folder_row_${folder.dirName}")
                                        .fillMaxWidth()
                                        .defaultMinSize(minHeight = 40.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(if (isActiveFolder) ObsidianElevated.copy(alpha = 0.85f) else Color.Transparent)
                                        .clickable {
                                            expandedFolders[folder] = !(expandedFolders[folder] ?: false)
                                        }
                                        .padding(start = 4.dp, end = 2.dp, top = 2.dp, bottom = 2.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        modifier = Modifier.weight(1f)
                                    ) {
                                        Icon(
                                            imageVector = if (isExpanded) Icons.Default.KeyboardArrowDown else Icons.Default.KeyboardArrowRight,
                                            contentDescription = if (isExpanded) "Collapse ${folder.displayName}" else "Expand ${folder.displayName}",
                                            tint = TextMuted,
                                            modifier = Modifier.size(18.dp)
                                        )
                                        Spacer(modifier = Modifier.width(2.dp))
                                        Icon(
                                            imageVector = Icons.Default.Folder,
                                            contentDescription = null,
                                            tint = accent,
                                            modifier = Modifier.size(16.dp)
                                        )
                                        Spacer(modifier = Modifier.width(7.dp))
                                        Text(
                                            text = folder.displayName,
                                            style = MaterialTheme.typography.labelMedium.copy(
                                                fontWeight = if (isActiveFolder) FontWeight.Bold else FontWeight.SemiBold
                                            ),
                                            color = if (isActiveFolder) TextPrimary else TextSecondary
                                        )
                                        Spacer(modifier = Modifier.width(6.dp))
                                        Text(
                                            text = "${rawFilesInFolder.size}",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = TextMuted,
                                            modifier = Modifier
                                                .clip(RoundedCornerShape(4.dp))
                                                .background(ObsidianVoid)
                                                .padding(horizontal = 5.dp, vertical = 1.dp)
                                        )
                                    }

                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        IconButton(
                                            onClick = {
                                                expandedFolders[folder] = true
                                                creatingInFolder = if (creatingInFolder == folder) null else folder
                                                newFileName = ""
                                            },
                                            modifier = Modifier
                                                .testTag("slider_new_file_${folder.dirName}")
                                                .size(36.dp)
                                        ) {
                                            Icon(
                                                imageVector = Icons.Default.Add,
                                                contentDescription = "New file in ${folder.displayName}",
                                                tint = CyanVulkan,
                                                modifier = Modifier.size(16.dp)
                                            )
                                        }
                                        IconButton(
                                            onClick = {
                                                pendingImportFolder = folder
                                                importToFolderLauncher.launch(arrayOf("*/*"))
                                            },
                                            modifier = Modifier
                                                .testTag("slider_import_file_${folder.dirName}")
                                                .size(36.dp)
                                        ) {
                                            Icon(
                                                imageVector = Icons.Default.FileUpload,
                                                contentDescription = "Import into ${folder.displayName}",
                                                tint = TextSecondary,
                                                modifier = Modifier.size(15.dp)
                                            )
                                        }
                                    }
                                }

                                // Inline file creator for this folder
                                AnimatedVisibility(
                                    visible = creatingInFolder == folder,
                                    enter = expandVertically() + fadeIn(),
                                    exit = shrinkVertically() + fadeOut()
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(start = 22.dp, top = 4.dp, bottom = 6.dp),
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        OutlinedTextField(
                                            value = newFileName,
                                            onValueChange = { newFileName = it },
                                            placeholder = {
                                                Text(
                                                    text = "name${folder.defaultExt}",
                                                    style = MaterialTheme.typography.labelSmall,
                                                    color = TextMuted
                                                )
                                            },
                                            singleLine = true,
                                            textStyle = MaterialTheme.typography.labelMedium.copy(color = TextPrimary),
                                            colors = OutlinedTextFieldDefaults.colors(
                                                focusedBorderColor = CyanVulkan,
                                                unfocusedBorderColor = ObsidianBorder
                                            ),
                                            shape = RoundedCornerShape(8.dp),
                                            modifier = Modifier
                                                .testTag("slider_new_file_input_${folder.dirName}")
                                                .weight(1f)
                                        )
                                        Spacer(modifier = Modifier.width(6.dp))
                                        Button(
                                            onClick = {
                                                if (newFileName.isNotBlank()) {
                                                    onCreateFile(folder, newFileName, "")
                                                    newFileName = ""
                                                    creatingInFolder = null
                                                }
                                            },
                                            colors = ButtonDefaults.buttonColors(
                                                containerColor = EmeraldValid,
                                                contentColor = ObsidianVoid
                                            ),
                                            shape = RoundedCornerShape(8.dp),
                                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                            modifier = Modifier.height(44.dp)
                                        ) {
                                            Text("Add", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                        }
                                    }
                                }
                            }
                        }

                        if (isExpanded) {
                            if (matchingFiles.isEmpty()) {
                                item(key = "empty_${folder.dirName}") {
                                    Text(
                                        text = if (normalizedQuery.isNotEmpty()) "No matches" else "Empty folder",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = TextMuted,
                                        modifier = Modifier.padding(start = 32.dp, top = 2.dp, bottom = 4.dp)
                                    )
                                }
                            } else {
                                items(
                                    items = matchingFiles,
                                    key = { wf -> "${wf.projectName}_${wf.file.absolutePath}" }
                                ) { file ->
                                    val isSelected = uiState.selectedFile?.file?.absolutePath == file.file.absolutePath
                                    val filePathKey = file.file.absolutePath
                                    val isMenuOpen = activeFileMenuPath == filePathKey
                                    val isRenaming = renamingFile?.file?.absolutePath == filePathKey
                                    val isConfirmingDelete = confirmingDeleteFilePath == filePathKey

                                    Column(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(start = 16.dp)
                                    ) {
                                        Row(
                                            modifier = Modifier
                                                .testTag("slider_file_row_${file.name}")
                                                .fillMaxWidth()
                                                .defaultMinSize(minHeight = 42.dp)
                                                .clip(RoundedCornerShape(8.dp))
                                                .background(if (isSelected) ObsidianElevated else ObsidianVoid.copy(alpha = 0.45f))
                                                .border(
                                                    width = 1.dp,
                                                    color = if (isSelected) CyanVulkan.copy(alpha = 0.65f) else ObsidianBorder.copy(alpha = 0.65f),
                                                    shape = RoundedCornerShape(8.dp)
                                                )
                                                .clickable { onOpenFile(file) }
                                                .padding(start = 9.dp, end = 2.dp, top = 5.dp, bottom = 5.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.SpaceBetween
                                        ) {
                                            Row(
                                                verticalAlignment = Alignment.CenterVertically,
                                                modifier = Modifier.weight(1f)
                                            ) {
                                                Icon(
                                                    imageVector = when {
                                                        file.isBinary -> Icons.Default.Memory
                                                        file.name.endsWith(".py", ignoreCase = true) -> Icons.Default.Code
                                                        file.name.endsWith(".csv", ignoreCase = true) -> Icons.Default.Storage
                                                        else -> Icons.Default.Description
                                                    },
                                                    contentDescription = null,
                                                    tint = if (isSelected) CyanVulkan else accent,
                                                    modifier = Modifier.size(15.dp)
                                                )
                                                Spacer(modifier = Modifier.width(8.dp))
                                                Column(modifier = Modifier.weight(1f)) {
                                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                                        Text(
                                                            text = file.name,
                                                            style = MaterialTheme.typography.labelMedium.copy(
                                                                fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium
                                                            ),
                                                            color = if (isSelected) CyanVulkan else TextPrimary,
                                                            maxLines = 1,
                                                            overflow = TextOverflow.Ellipsis,
                                                            modifier = Modifier.weight(1f, fill = false)
                                                        )
                                                        if (isSelected && uiState.isDirty) {
                                                            Spacer(modifier = Modifier.width(5.dp))
                                                            Box(
                                                                modifier = Modifier
                                                                    .size(6.dp)
                                                                    .clip(CircleShape)
                                                                    .background(AmberXNNPACK)
                                                            )
                                                        }
                                                    }
                                                    Text(
                                                        text = formatCompactFileSize(file.sizeBytes),
                                                        style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                                                        color = TextMuted
                                                    )
                                                }
                                            }

                                            IconButton(
                                                onClick = {
                                                    activeFileMenuPath = if (isMenuOpen) null else filePathKey
                                                    confirmingDeleteFilePath = null
                                                },
                                                modifier = Modifier
                                                    .testTag("slider_file_more_${file.name}")
                                                    .size(36.dp)
                                            ) {
                                                Icon(
                                                    imageVector = Icons.Default.MoreVert,
                                                    contentDescription = "File options for ${file.name}",
                                                    tint = if (isMenuOpen) CyanVulkan else TextMuted,
                                                    modifier = Modifier.size(16.dp)
                                                )
                                            }
                                        }

                                        // Compact file action strip
                                        AnimatedVisibility(visible = isMenuOpen) {
                                            Row(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(top = 4.dp, bottom = 2.dp)
                                                    .clip(RoundedCornerShape(7.dp))
                                                    .background(ObsidianVoid)
                                                    .border(1.dp, ObsidianBorder, RoundedCornerShape(7.dp))
                                                    .padding(horizontal = 6.dp, vertical = 4.dp),
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.SpaceEvenly
                                            ) {
                                                if (isConfirmingDelete) {
                                                    Text(
                                                        text = "Delete?",
                                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                                        color = CrimsonAlert
                                                    )
                                                    Row(
                                                        modifier = Modifier
                                                            .clip(RoundedCornerShape(5.dp))
                                                            .background(CrimsonAlert.copy(alpha = 0.2f))
                                                            .clickable {
                                                                onDeleteFile(file)
                                                                confirmingDeleteFilePath = null
                                                                activeFileMenuPath = null
                                                            }
                                                            .padding(horizontal = 8.dp, vertical = 4.dp),
                                                        verticalAlignment = Alignment.CenterVertically
                                                    ) {
                                                        Icon(Icons.Default.Check, contentDescription = "Confirm Delete", tint = CrimsonAlert, modifier = Modifier.size(13.dp))
                                                        Spacer(modifier = Modifier.width(3.dp))
                                                        Text("Confirm", style = MaterialTheme.typography.labelSmall, color = CrimsonAlert)
                                                    }
                                                    Row(
                                                        modifier = Modifier
                                                            .clip(RoundedCornerShape(5.dp))
                                                            .clickable { confirmingDeleteFilePath = null }
                                                            .padding(horizontal = 8.dp, vertical = 4.dp),
                                                        verticalAlignment = Alignment.CenterVertically
                                                    ) {
                                                        Icon(Icons.Default.Close, contentDescription = "Cancel Delete", tint = TextSecondary, modifier = Modifier.size(13.dp))
                                                        Spacer(modifier = Modifier.width(3.dp))
                                                        Text("Cancel", style = MaterialTheme.typography.labelSmall, color = TextSecondary)
                                                    }
                                                } else {
                                                    SliderFileActionPill(
                                                        icon = Icons.Default.FileDownload,
                                                        label = "Export",
                                                        tint = CyanVulkan,
                                                        onClick = {
                                                            pendingExportFile = file
                                                            exportFileLauncher.launch(file.name)
                                                            activeFileMenuPath = null
                                                        }
                                                    )
                                                    SliderFileActionPill(
                                                        icon = Icons.Default.Edit,
                                                        label = "Rename",
                                                        tint = TextPrimary,
                                                        onClick = {
                                                            renamingFile = file
                                                            renameFileText = file.name
                                                            activeFileMenuPath = null
                                                        }
                                                    )
                                                    SliderFileActionPill(
                                                        icon = Icons.Default.Delete,
                                                        label = "Delete",
                                                        tint = AmberXNNPACK,
                                                        onClick = { confirmingDeleteFilePath = filePathKey }
                                                    )
                                                }
                                            }
                                        }

                                        // Inline file rename box
                                        if (isRenaming) {
                                            Row(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(top = 4.dp, bottom = 4.dp),
                                                verticalAlignment = Alignment.CenterVertically
                                            ) {
                                                OutlinedTextField(
                                                    value = renameFileText,
                                                    onValueChange = { renameFileText = it },
                                                    singleLine = true,
                                                    textStyle = MaterialTheme.typography.labelMedium.copy(color = TextPrimary),
                                                    colors = OutlinedTextFieldDefaults.colors(
                                                        focusedBorderColor = CyanVulkan,
                                                        unfocusedBorderColor = ObsidianBorder
                                                    ),
                                                    shape = RoundedCornerShape(8.dp),
                                                    modifier = Modifier.weight(1f)
                                                )
                                                Spacer(modifier = Modifier.width(6.dp))
                                                Button(
                                                    onClick = {
                                                        if (renameFileText.isNotBlank()) {
                                                            onRenameFile(file, renameFileText)
                                                        }
                                                        renamingFile = null
                                                    },
                                                    colors = ButtonDefaults.buttonColors(containerColor = CyanVulkan, contentColor = ObsidianVoid),
                                                    shape = RoundedCornerShape(8.dp),
                                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                                    modifier = Modifier.height(44.dp)
                                                ) {
                                                    Text("Save", style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 6. Other Projects Tree (clicking any file switches whole app to that project exclusively)
                    val otherProjects = uiState.projectsList.filter { it.name != activeProjectName }
                    if (otherProjects.isNotEmpty()) {
                        item(key = "other_projects_header") {
                            Column(modifier = Modifier.padding(top = 10.dp, bottom = 4.dp)) {
                                HorizontalDivider(color = ObsidianBorder, thickness = 1.dp)
                                Spacer(modifier = Modifier.height(8.dp))
                                Text(
                                    text = "OTHER PROJECTS (OPENS PROJECT)",
                                    style = MaterialTheme.typography.labelSmall.copy(
                                        fontWeight = FontWeight.Bold,
                                        letterSpacing = 0.8.sp,
                                        fontSize = 10.sp
                                    ),
                                    color = TextMuted
                                )
                            }
                        }

                        otherProjects.forEach { otherProj ->
                            val rawOtherFiles = uiState.projectFilesMap[otherProj.name].orEmpty()
                            val filteredOtherFiles = if (normalizedQuery.isEmpty()) {
                                rawOtherFiles
                            } else {
                                rawOtherFiles.filter {
                                    it.name.lowercase().contains(normalizedQuery) ||
                                        it.folder.displayName.lowercase().contains(normalizedQuery) ||
                                        otherProj.name.lowercase().contains(normalizedQuery)
                                }
                            }
                            val isProjExpanded = if (normalizedQuery.isNotEmpty()) {
                                filteredOtherFiles.isNotEmpty()
                            } else {
                                expandedOtherProjects[otherProj.name] == true
                            }

                            item(key = "other_proj_${otherProj.name}") {
                                Row(
                                    modifier = Modifier
                                        .testTag("slider_other_project_${otherProj.name}")
                                        .fillMaxWidth()
                                        .defaultMinSize(minHeight = 38.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(ObsidianVoid.copy(alpha = 0.35f))
                                        .border(1.dp, ObsidianBorder.copy(alpha = 0.5f), RoundedCornerShape(8.dp))
                                        .clickable {
                                            expandedOtherProjects[otherProj.name] = !(expandedOtherProjects[otherProj.name] ?: false)
                                        }
                                        .padding(horizontal = 6.dp, vertical = 6.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        modifier = Modifier.weight(1f)
                                    ) {
                                        Icon(
                                            imageVector = if (isProjExpanded) Icons.Default.KeyboardArrowDown else Icons.Default.KeyboardArrowRight,
                                            contentDescription = "Expand ${otherProj.name}",
                                            tint = TextMuted,
                                            modifier = Modifier.size(17.dp)
                                        )
                                        Spacer(modifier = Modifier.width(3.dp))
                                        Icon(
                                            imageVector = Icons.Default.FolderOpen,
                                            contentDescription = null,
                                            tint = TextSecondary,
                                            modifier = Modifier.size(15.dp)
                                        )
                                        Spacer(modifier = Modifier.width(6.dp))
                                        Text(
                                            text = otherProj.name,
                                            style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                            color = TextPrimary,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                        Spacer(modifier = Modifier.width(6.dp))
                                        Text(
                                            text = "${rawOtherFiles.size}",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = TextMuted
                                        )
                                    }
                                    Text(
                                        text = "Switch",
                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                        color = CyanVulkan,
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(5.dp))
                                            .background(CyanVulkan.copy(alpha = 0.14f))
                                            .clickable { onSelectProject(otherProj) }
                                            .padding(horizontal = 7.dp, vertical = 2.dp)
                                    )
                                }
                            }

                            if (isProjExpanded) {
                                items(
                                    items = filteredOtherFiles,
                                    key = { wf -> "other_${otherProj.name}_${wf.file.absolutePath}" }
                                ) { wf ->
                                    val accent = folderAccentColor(wf.folder)
                                    Row(
                                        modifier = Modifier
                                            .testTag("slider_other_file_${otherProj.name}_${wf.name}")
                                            .fillMaxWidth()
                                            .padding(start = 16.dp)
                                            .defaultMinSize(minHeight = 38.dp)
                                            .clip(RoundedCornerShape(7.dp))
                                            .background(ObsidianVoid.copy(alpha = 0.45f))
                                            .border(1.dp, ObsidianBorder.copy(alpha = 0.45f), RoundedCornerShape(7.dp))
                                            .clickable { onOpenFile(wf) }
                                            .padding(horizontal = 8.dp, vertical = 5.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.SpaceBetween
                                    ) {
                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            modifier = Modifier.weight(1f)
                                        ) {
                                            Icon(
                                                imageVector = when {
                                                    wf.isBinary -> Icons.Default.Memory
                                                    wf.name.endsWith(".py", ignoreCase = true) -> Icons.Default.Code
                                                    wf.name.endsWith(".csv", ignoreCase = true) -> Icons.Default.Storage
                                                    else -> Icons.Default.Description
                                                },
                                                contentDescription = null,
                                                tint = accent,
                                                modifier = Modifier.size(14.dp)
                                            )
                                            Spacer(modifier = Modifier.width(6.dp))
                                            Column(modifier = Modifier.weight(1f)) {
                                                Text(
                                                    text = wf.name,
                                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                                                    color = TextPrimary,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis
                                                )
                                                Text(
                                                    text = "${wf.folder.dirName}/ • ${formatCompactFileSize(wf.sizeBytes)}",
                                                    style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                                                    color = TextMuted
                                                )
                                            }
                                        }
                                        Text(
                                            text = "Open",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = CyanVulkan
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(6.dp))

                // Footer isolation hint
                Text(
                    text = "Single-project isolation active • Swipe left to close",
                    style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                    color = TextMuted,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@Composable
private fun SliderFileActionPill(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    tint: Color,
    onClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .clip(RoundedCornerShape(5.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 7.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(imageVector = icon, contentDescription = label, tint = tint, modifier = Modifier.size(13.dp))
        Spacer(modifier = Modifier.width(4.dp))
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = tint)
    }
}
