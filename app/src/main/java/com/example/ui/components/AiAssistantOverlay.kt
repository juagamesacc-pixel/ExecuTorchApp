package com.example.ui.components

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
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
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Checklist
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.CloudDownload
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Description
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.Hub
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material.icons.filled.Key
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Science
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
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
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.ai.AiProviderStore
import com.example.ai.AiWireFormat
import com.example.ai.CustomAiProviderConfig
import com.example.ai.ProviderModelOption
import com.example.ai.sortProviderModelsFreeFirst
import com.example.ai.db.AgentTodoEntity
import com.example.ai.db.ChatMessageEntity
import com.example.ai.db.ExperimentLedgerEntity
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
import java.util.Locale
import java.util.UUID
import kotlin.math.roundToInt

@Composable
fun AiAssistantOverlay(
    isOpen: Boolean,
    uiState: ExecuLabUiState,
    onDismiss: () -> Unit,
    onSendPrompt: (String) -> Unit,
    onStopAgent: () -> Unit,
    onClearTodos: () -> Unit,
    onClearLedger: () -> Unit,
    onRetryLastPrompt: () -> Unit,
    onSelectSession: (String) -> Unit,
    onCreateSession: () -> Unit,
    onDeleteSession: (String) -> Unit,
    onLoadOlderMessages: () -> Unit,
    onOpenReferencedFile: (String) -> Unit,
    onSaveSnippetToProject: (String?, String) -> Unit,
    onSelectProvider: (String) -> Unit,
    onSaveGeminiApiKeys: (List<String>, String?) -> Unit,
    onSaveCustomProvider: (CustomAiProviderConfig) -> Unit,
    onDeleteCustomProvider: (String) -> Unit,
    onFetchModels: () -> Unit,
    onSelectModel: (String) -> Unit,
    onUpdateChatSettings: (Float, Float, Float) -> Unit,
    onNotify: (String) -> Unit
) {
    AnimatedVisibility(
        visible = isOpen,
        enter = fadeIn(),
        exit = fadeOut()
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(ObsidianVoid.copy(alpha = 0.72f))
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = onDismiss
                )
        )
    }

    AnimatedVisibility(
        visible = isOpen,
        enter = slideInVertically(initialOffsetY = { it / 2 }) + fadeIn(),
        exit = slideOutVertically(targetOffsetY = { it / 2 }) + fadeOut(),
        modifier = Modifier.fillMaxSize()
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .imePadding()
                .padding(horizontal = 10.dp, vertical = 10.dp),
            contentAlignment = Alignment.BottomCenter
        ) {
            var promptDraft by remember { mutableStateOf("") }
            var showProviderSetup by remember { mutableStateOf(false) }
            var showChatSettings by remember { mutableStateOf(false) }
            var showLedgerPanel by remember { mutableStateOf(false) }
            var showTodosExpanded by remember { mutableStateOf(true) }
            var editingProvider by remember { mutableStateOf<CustomAiProviderConfig?>(null) }
            var editingGeminiKeys by remember { mutableStateOf(false) }
            var showModelPicker by remember { mutableStateOf(false) }
            var modelSearchQuery by remember { mutableStateOf("") }

            val listState = rememberLazyListState()
            val context = LocalContext.current

            // Auto-scroll to bottom when new message arrives
            LaunchedEffect(uiState.chatMessages.size) {
                if (uiState.chatMessages.isNotEmpty() && !uiState.isLoadingOlderMessages) {
                    listState.animateScrollToItem(uiState.chatMessages.lastIndex)
                }
            }

            // Lazy-load older DB page when user scrolls near the top
            val shouldLoadOlder by remember(uiState.hasMoreChatMessages, uiState.isLoadingOlderMessages) {
                derivedStateOf {
                    uiState.hasMoreChatMessages &&
                        !uiState.isLoadingOlderMessages &&
                        listState.firstVisibleItemIndex <= 1 &&
                        uiState.chatMessages.isNotEmpty()
                }
            }
            LaunchedEffect(shouldLoadOlder) {
                if (shouldLoadOlder) {
                    onLoadOlderMessages()
                }
            }

            val activeCustomProvider = uiState.customProviders.find { it.id == uiState.activeProviderId }
            val activeProviderBadge = when {
                activeCustomProvider != null ->
                    "${activeCustomProvider.name} • ${activeCustomProvider.apiKeys.size} keys (RR)"
                uiState.builtInGeminiApiKeys.isNotEmpty() ->
                    "Gemini • ${uiState.builtInGeminiApiKeys.size} key(s) (RR)"
                else -> "Gemini 4 (Firebase)"
            }

            Column(
                modifier = Modifier
                    .widthIn(max = 680.dp)
                    .fillMaxWidth()
                    .fillMaxHeight(0.92f)
                    .clip(RoundedCornerShape(16.dp))
                    .background(ObsidianSurface)
                    .border(1.dp, ObsidianBorder, RoundedCornerShape(16.dp))
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = {}
                    )
            ) {
                // Header
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(ObsidianElevated)
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.weight(1f)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(30.dp)
                                .clip(CircleShape)
                                .background(PurpleTorch.copy(alpha = 0.18f))
                                .border(1.dp, PurpleTorch.copy(alpha = 0.55f), CircleShape),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.Default.AutoAwesome,
                                contentDescription = null,
                                tint = PurpleTorch,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                        Spacer(modifier = Modifier.width(8.dp))
                        Column(modifier = Modifier.weight(1f)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    text = "ExecuLab AI Agent",
                                    style = MaterialTheme.typography.titleMedium,
                                    color = TextPrimary,
                                    fontWeight = FontWeight.SemiBold,
                                    maxLines = 1
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    text = uiState.activeProject?.name ?: "project",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = CyanVulkan,
                                    fontFamily = FontFamily.Monospace,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(5.dp))
                                        .background(CyanVulkan.copy(alpha = 0.12f))
                                        .padding(horizontal = 5.dp, vertical = 1.dp)
                                )
                            }
                            Text(
                                text = "Selective project context • SQLite lazy chat",
                                style = MaterialTheme.typography.labelSmall,
                                color = TextMuted,
                                fontSize = 10.sp
                            )
                        }
                    }

                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Row(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .background(if (showProviderSetup) CyanVulkan.copy(alpha = 0.18f) else ObsidianVoid)
                                .border(
                                    1.dp,
                                    if (showProviderSetup) CyanVulkan else ObsidianBorder,
                                    RoundedCornerShape(8.dp)
                                )
                                .clickable {
                                    showProviderSetup = !showProviderSetup
                                    if (showProviderSetup) showChatSettings = false
                                }
                                .padding(horizontal = 8.dp, vertical = 5.dp)
                                .testTag("ai_provider_setup_toggle"),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = Icons.Default.Hub,
                                contentDescription = "Provider Setup",
                                tint = CyanVulkan,
                                modifier = Modifier.size(13.dp)
                            )
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = activeProviderBadge,
                                style = MaterialTheme.typography.labelSmall,
                                color = CyanVulkan,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.widthIn(max = 120.dp)
                            )
                        }
                        Spacer(modifier = Modifier.width(4.dp))
                        IconButton(
                            onClick = {
                                showChatSettings = !showChatSettings
                                if (showChatSettings) showProviderSetup = false
                            },
                            modifier = Modifier
                                .size(34.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .background(if (showChatSettings) PurpleTorch.copy(alpha = 0.18f) else ObsidianVoid)
                                .border(
                                    1.dp,
                                    if (showChatSettings) PurpleTorch else ObsidianBorder,
                                    RoundedCornerShape(8.dp)
                                )
                                .testTag("chat_display_settings_toggle")
                        ) {
                            Icon(
                                imageVector = Icons.Default.Tune,
                                contentDescription = "Chat Display Settings",
                                tint = if (showChatSettings) PurpleTorch else TextSecondary,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                        Spacer(modifier = Modifier.width(4.dp))
                        IconButton(
                            onClick = onDismiss,
                            modifier = Modifier
                                .size(34.dp)
                                .testTag("close_ai_overlay_button")
                        ) {
                            Icon(
                                imageVector = Icons.Default.Close,
                                contentDescription = "Close AI Assistant",
                                tint = TextSecondary,
                                modifier = Modifier.size(18.dp)
                            )
                        }
                    }
                }

                // Provider Setup Panel (built-in Gemini + Custom Providers with Round-Robin Keys)
                if (showProviderSetup) {
                    ProviderConfigPanel(
                        activeProviderId = uiState.activeProviderId,
                        geminiApiKeys = uiState.builtInGeminiApiKeys,
                        activeGeminiModel = uiState.activeGeminiModel,
                        editingGeminiKeys = editingGeminiKeys,
                        onEditGeminiKeys = { open ->
                            editingGeminiKeys = open
                            if (open) editingProvider = null
                        },
                        onSaveGeminiKeys = { keys, model ->
                            onSaveGeminiApiKeys(keys, model)
                            editingGeminiKeys = false
                        },
                        providers = uiState.customProviders,
                        editingProvider = editingProvider,
                        onEditProvider = { cfg ->
                            editingProvider = cfg
                            if (cfg != null) editingGeminiKeys = false
                        },
                        onSelectProvider = { id ->
                            onSelectProvider(id)
                            editingProvider = null
                            editingGeminiKeys = false
                        },
                        onSaveProvider = { cfg ->
                            onSaveCustomProvider(cfg)
                            editingProvider = null
                        },
                        onDeleteProvider = { id ->
                            onDeleteCustomProvider(id)
                            if (editingProvider?.id == id) editingProvider = null
                        },
                        onClosePanel = { showProviderSetup = false },
                        modifier = Modifier.weight(1f, fill = false)
                    )
                } else {
                    // Compact Session Strip
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(ObsidianVoid.copy(alpha = 0.65f))
                            .border(0.5.dp, ObsidianBorder)
                            .horizontalScroll(rememberScrollState())
                            .padding(horizontal = 10.dp, vertical = 6.dp),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(
                            modifier = Modifier
                                .clip(RoundedCornerShape(7.dp))
                                .background(EmeraldValid.copy(alpha = 0.14f))
                                .border(1.dp, EmeraldValid.copy(alpha = 0.45f), RoundedCornerShape(7.dp))
                                .clickable { onCreateSession() }
                                .padding(horizontal = 8.dp, vertical = 4.dp)
                                .testTag("new_chat_session_button"),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(Icons.Default.Add, contentDescription = null, tint = EmeraldValid, modifier = Modifier.size(13.dp))
                            Spacer(modifier = Modifier.width(3.dp))
                            Text("New Chat", style = MaterialTheme.typography.labelSmall, color = EmeraldValid)
                        }

                        Row(
                            modifier = Modifier
                                .clip(RoundedCornerShape(7.dp))
                                .background(if (showLedgerPanel) CyanVulkan.copy(alpha = 0.18f) else ObsidianElevated)
                                .border(
                                    1.dp,
                                    if (showLedgerPanel) CyanVulkan else ObsidianBorder,
                                    RoundedCornerShape(7.dp)
                                )
                                .clickable { showLedgerPanel = !showLedgerPanel }
                                .padding(horizontal = 8.dp, vertical = 4.dp)
                                .testTag("ledger_toggle_button"),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = Icons.Default.Science,
                                contentDescription = "Toggle Experiment Ledger",
                                tint = CyanVulkan,
                                modifier = Modifier.size(13.dp)
                            )
                            Spacer(modifier = Modifier.width(3.dp))
                            Text(
                                text = "Ledger (${uiState.experimentLedger.size})",
                                style = MaterialTheme.typography.labelSmall,
                                color = if (showLedgerPanel) CyanVulkan else TextPrimary
                            )
                        }

                        uiState.chatSessions.forEach { session ->
                            val selected = session.id == uiState.activeChatSessionId
                            Row(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(7.dp))
                                    .background(if (selected) PurpleTorch.copy(alpha = 0.18f) else ObsidianElevated)
                                    .border(
                                        1.dp,
                                        if (selected) PurpleTorch else ObsidianBorder,
                                        RoundedCornerShape(7.dp)
                                    )
                                    .clickable { onSelectSession(session.id) }
                                    .padding(start = 8.dp, end = if (uiState.chatSessions.size > 1) 4.dp else 8.dp, top = 4.dp, bottom = 4.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    text = "${session.title} (${session.messageCount})",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (selected) TextPrimary else TextSecondary,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.widthIn(max = 150.dp)
                                )
                                if (uiState.chatSessions.size > 1) {
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Icon(
                                        imageVector = Icons.Default.Close,
                                        contentDescription = "Delete Session",
                                        tint = TextMuted,
                                        modifier = Modifier
                                            .size(13.dp)
                                            .clickable { onDeleteSession(session.id) }
                                    )
                                }
                            }
                        }
                    }

                    // Compact Chat Display Settings (Font Size, Bubble Padding, Bubble Margins only)
                    AnimatedVisibility(visible = showChatSettings) {
                        ChatDisplaySettingsPanel(
                            fontSizeSp = uiState.chatFontSizeSp,
                            bubblePaddingDp = uiState.chatBubblePaddingDp,
                            bubbleMarginDp = uiState.chatBubbleMarginDp,
                            onUpdate = onUpdateChatSettings,
                            onClose = { showChatSettings = false }
                        )
                    }

                    // Collapsible Experiment Ledger Panel (from SQLite experiment_ledger table)
                    AnimatedVisibility(visible = showLedgerPanel) {
                        ExperimentLedgerPanel(
                            entries = uiState.experimentLedger,
                            onClearLedger = onClearLedger,
                            onClose = { showLedgerPanel = false }
                        )
                    }

                    // Persistent Active Todos Card (from SQLite agent_todos table)
                    if (uiState.agentTodos.isNotEmpty()) {
                        ActiveTodosCard(
                            todos = uiState.agentTodos,
                            expanded = showTodosExpanded,
                            onToggleExpand = { showTodosExpanded = !showTodosExpanded },
                            onClearTodos = onClearTodos
                        )
                    }

                    // Messages List with Lazy Pagination
                    LazyColumn(
                        state = listState,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth(),
                        contentPadding = PaddingValues(vertical = 10.dp, horizontal = 2.dp),
                        verticalArrangement = Arrangement.spacedBy(uiState.chatBubbleMarginDp.dp)
                    ) {
                        if (uiState.hasMoreChatMessages) {
                            item(key = "load_older_header") {
                                Box(
                                    modifier = Modifier.fillMaxWidth(),
                                    contentAlignment = Alignment.Center
                                ) {
                                    if (uiState.isLoadingOlderMessages) {
                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            modifier = Modifier.padding(6.dp)
                                        ) {
                                            CircularProgressIndicator(
                                                modifier = Modifier.size(14.dp),
                                                strokeWidth = 2.dp,
                                                color = CyanVulkan
                                            )
                                            Spacer(modifier = Modifier.width(6.dp))
                                            Text(
                                                "Loading older page from SQLite...",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = TextSecondary
                                            )
                                        }
                                    } else {
                                        TextButton(onClick = onLoadOlderMessages) {
                                            Text(
                                                "Load earlier messages",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = CyanVulkan
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        if (uiState.chatMessages.isEmpty() && !uiState.isAgentRunning) {
                            item(key = "empty_welcome") {
                                EmptyAgentPromptStarters(
                                    projectName = uiState.activeProject?.name ?: "project",
                                    activeFileName = uiState.selectedFile?.name,
                                    onPickPrompt = { starter ->
                                        promptDraft = starter
                                    }
                                )
                            }
                        }

                        items(
                            items = uiState.chatMessages,
                            key = { msg -> msg.id }
                        ) { msg ->
                            ChatMessageBubble(
                                msg = msg,
                                fontSizeSp = uiState.chatFontSizeSp,
                                bubblePaddingDp = uiState.chatBubblePaddingDp,
                                bubbleMarginDp = uiState.chatBubbleMarginDp,
                                onOpenReferencedFile = onOpenReferencedFile,
                                onCopyCode = { code ->
                                    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                    cm.setPrimaryClip(ClipData.newPlainText("ExecuLab Snippet", code))
                                    onNotify("Copied snippet to clipboard")
                                },
                                onSaveSnippet = { path, code ->
                                    onSaveSnippetToProject(path, code)
                                }
                            )
                        }

                        if (uiState.isAgentRunning) {
                            item(key = "agent_typing_status") {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(10.dp))
                                        .background(ObsidianElevated)
                                        .border(1.dp, PurpleTorch.copy(alpha = 0.45f), RoundedCornerShape(10.dp))
                                        .padding(10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        modifier = Modifier.weight(1f)
                                    ) {
                                        CircularProgressIndicator(
                                            modifier = Modifier.size(16.dp),
                                            strokeWidth = 2.dp,
                                            color = PurpleTorch
                                        )
                                        Spacer(modifier = Modifier.width(8.dp))
                                        Text(
                                            text = uiState.agentStatusText ?: "Agent working...",
                                            style = MaterialTheme.typography.labelMedium,
                                            color = TextPrimary
                                        )
                                    }
                                    Spacer(modifier = Modifier.width(8.dp))
                                    Row(
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(7.dp))
                                            .background(CrimsonAlert.copy(alpha = 0.16f))
                                            .border(1.dp, CrimsonAlert.copy(alpha = 0.6f), RoundedCornerShape(7.dp))
                                            .clickable { onStopAgent() }
                                            .padding(horizontal = 9.dp, vertical = 5.dp)
                                            .testTag("stop_agent_banner_button"),
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Icon(
                                            imageVector = Icons.Default.Stop,
                                            contentDescription = "Stop Autonomous Agent",
                                            tint = CrimsonAlert,
                                            modifier = Modifier.size(14.dp)
                                        )
                                        Spacer(modifier = Modifier.width(3.dp))
                                        Text(
                                            text = "Stop",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = CrimsonAlert,
                                            fontWeight = FontWeight.SemiBold
                                        )
                                    }
                                }
                            }
                        }

                        uiState.chatError?.let { err ->
                            item(key = "agent_error_banner") {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(10.dp))
                                        .background(CrimsonAlert.copy(alpha = 0.14f))
                                        .border(1.dp, CrimsonAlert.copy(alpha = 0.55f), RoundedCornerShape(10.dp))
                                        .padding(10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        modifier = Modifier.weight(1f)
                                    ) {
                                        Icon(
                                            Icons.Default.ErrorOutline,
                                            contentDescription = null,
                                            tint = CrimsonAlert,
                                            modifier = Modifier.size(16.dp)
                                        )
                                        Spacer(modifier = Modifier.width(6.dp))
                                        Text(
                                            text = err,
                                            style = MaterialTheme.typography.labelSmall,
                                            color = CrimsonAlert
                                        )
                                    }
                                    TextButton(onClick = onRetryLastPrompt) {
                                        Icon(Icons.Default.Refresh, contentDescription = null, tint = TextPrimary, modifier = Modifier.size(14.dp))
                                        Spacer(modifier = Modifier.width(3.dp))
                                        Text("Retry", color = TextPrimary, style = MaterialTheme.typography.labelSmall)
                                    }
                                }
                            }
                        }
                    }

                    val activeModelName = activeCustomProvider?.modelName ?: uiState.activeGeminiModel
                    val rawCatalog = uiState.fetchedModelsByProvider[uiState.activeProviderId].orEmpty()
                    val sortedCatalog = remember(rawCatalog, activeModelName) {
                        val base = if (rawCatalog.any { it.id == activeModelName }) {
                            rawCatalog
                        } else if (activeModelName.isNotBlank()) {
                            rawCatalog + ProviderModelOption(id = activeModelName, displayName = activeModelName)
                        } else {
                            rawCatalog
                        }
                        sortProviderModelsFreeFirst(base)
                    }
                    val filteredModels = remember(sortedCatalog, modelSearchQuery) {
                        val q = modelSearchQuery.trim()
                        val matching = if (q.isEmpty()) {
                            sortedCatalog
                        } else {
                            sortedCatalog.filter {
                                it.id.contains(q, ignoreCase = true) ||
                                    it.displayName.contains(q, ignoreCase = true)
                            }
                        }
                        sortProviderModelsFreeFirst(matching)
                    }

                    // Expandable Model Picker Panel (Free models always listed first)
                    AnimatedVisibility(visible = showModelPicker) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(ObsidianSurface)
                                .border(0.5.dp, ObsidianBorder)
                                .padding(horizontal = 10.dp, vertical = 8.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    text = "${activeCustomProvider?.name ?: "Gemini"} Models (${filteredModels.size}) • Free First",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = CyanVulkan,
                                    fontWeight = FontWeight.SemiBold
                                )
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Text(
                                        text = if (uiState.isFetchingModels) "Fetching..." else "Refresh",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = EmeraldValid,
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(5.dp))
                                            .background(EmeraldValid.copy(alpha = 0.14f))
                                            .clickable(enabled = !uiState.isFetchingModels) { onFetchModels() }
                                            .padding(horizontal = 7.dp, vertical = 3.dp)
                                    )
                                    Icon(
                                        imageVector = Icons.Default.Close,
                                        contentDescription = "Close Model Picker",
                                        tint = TextSecondary,
                                        modifier = Modifier
                                            .size(18.dp)
                                            .clickable { showModelPicker = false }
                                    )
                                }
                            }

                            // Compact Search Bar
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(ObsidianVoid)
                                    .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                                    .padding(horizontal = 8.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(
                                    imageVector = Icons.Default.Search,
                                    contentDescription = null,
                                    tint = TextMuted,
                                    modifier = Modifier.size(14.dp)
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Box(modifier = Modifier.weight(1f)) {
                                    if (modelSearchQuery.isEmpty()) {
                                        Text(
                                            text = "Filter models (type 'free', 'llama', 'qwen'...)",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = TextMuted
                                        )
                                    }
                                    BasicTextField(
                                        value = modelSearchQuery,
                                        onValueChange = { modelSearchQuery = it },
                                        singleLine = true,
                                        textStyle = MaterialTheme.typography.bodySmall.copy(
                                            color = TextPrimary,
                                            fontFamily = FontFamily.Monospace
                                        ),
                                        cursorBrush = SolidColor(CyanVulkan),
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .testTag("model_search_input")
                                    )
                                }
                                if (modelSearchQuery.isNotEmpty()) {
                                    Icon(
                                        imageVector = Icons.Default.Close,
                                        contentDescription = "Clear Search",
                                        tint = TextMuted,
                                        modifier = Modifier
                                            .size(14.dp)
                                            .clickable { modelSearchQuery = "" }
                                    )
                                }
                            }

                            uiState.modelFetchError?.let { fetchErr ->
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(7.dp))
                                        .background(CrimsonAlert.copy(alpha = 0.14f))
                                        .border(1.dp, CrimsonAlert.copy(alpha = 0.45f), RoundedCornerShape(7.dp))
                                        .padding(horizontal = 8.dp, vertical = 5.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(
                                        imageVector = Icons.Default.ErrorOutline,
                                        contentDescription = null,
                                        tint = CrimsonAlert,
                                        modifier = Modifier.size(14.dp)
                                    )
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text(
                                        text = fetchErr,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = CrimsonAlert
                                    )
                                }
                            }

                            if (rawCatalog.isEmpty() && !uiState.isFetchingModels) {
                                Text(
                                    text = "Tap Fetch to load live models from ${activeCustomProvider?.modelsEndpointUrl() ?: "provider"}.",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = TextSecondary,
                                    modifier = Modifier.padding(vertical = 4.dp)
                                )
                            }

                            LazyColumn(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 210.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                items(
                                    items = filteredModels,
                                    key = { it.id }
                                ) { option ->
                                    val isSelected = option.id == activeModelName
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .clip(RoundedCornerShape(7.dp))
                                            .background(if (isSelected) CyanVulkan.copy(alpha = 0.14f) else ObsidianElevated)
                                            .border(
                                                1.dp,
                                                if (isSelected) CyanVulkan else ObsidianBorder,
                                                RoundedCornerShape(7.dp)
                                            )
                                            .clickable {
                                                onSelectModel(option.id)
                                                showModelPicker = false
                                            }
                                            .padding(horizontal = 9.dp, vertical = 7.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.SpaceBetween
                                    ) {
                                        Column(modifier = Modifier.weight(1f)) {
                                            Row(verticalAlignment = Alignment.CenterVertically) {
                                                if (option.isFree) {
                                                    Text(
                                                        text = "FREE",
                                                        style = MaterialTheme.typography.labelSmall,
                                                        color = ObsidianVoid,
                                                        fontWeight = FontWeight.Bold,
                                                        fontSize = 9.sp,
                                                        modifier = Modifier
                                                            .padding(end = 6.dp)
                                                            .clip(RoundedCornerShape(4.dp))
                                                            .background(EmeraldValid)
                                                            .padding(horizontal = 5.dp, vertical = 1.dp)
                                                    )
                                                }
                                                Text(
                                                    text = option.id,
                                                    style = MaterialTheme.typography.labelMedium,
                                                    color = if (isSelected) CyanVulkan else TextPrimary,
                                                    fontFamily = FontFamily.Monospace,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis
                                                )
                                            }
                                            if (option.displayName != option.id || option.contextLength != null) {
                                                val ctxSuffix = option.contextLength?.let { " • ${it / 1000}K ctx" } ?: ""
                                                Text(
                                                    text = "${option.displayName}$ctxSuffix",
                                                    style = MaterialTheme.typography.labelSmall,
                                                    color = TextSecondary,
                                                    fontSize = 10.sp,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis
                                                )
                                            }
                                        }
                                        if (isSelected) {
                                            Icon(
                                                imageVector = Icons.Default.CheckCircle,
                                                contentDescription = "Selected Model",
                                                tint = CyanVulkan,
                                                modifier = Modifier.size(15.dp)
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Compact Model Selector + Live Fetch Bar above Prompt Input
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(ObsidianVoid.copy(alpha = 0.9f))
                            .border(0.5.dp, ObsidianBorder)
                            .padding(horizontal = 10.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        val isActiveFree = activeModelName.contains("free", ignoreCase = true)
                        Row(
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(8.dp))
                                .background(ObsidianElevated)
                                .border(
                                    1.dp,
                                    if (showModelPicker) CyanVulkan else ObsidianBorder,
                                    RoundedCornerShape(8.dp)
                                )
                                .clickable {
                                    val opening = !showModelPicker
                                    showModelPicker = opening
                                    if (opening && rawCatalog.isEmpty() && !uiState.isFetchingModels) {
                                        onFetchModels()
                                    }
                                }
                                .padding(horizontal = 8.dp, vertical = 6.dp)
                                .testTag("chat_model_selector_pill"),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.weight(1f)
                            ) {
                                Text(
                                    text = "Model:",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = TextMuted,
                                    fontSize = 10.sp
                                )
                                Spacer(modifier = Modifier.width(5.dp))
                                if (isActiveFree) {
                                    Text(
                                        text = "FREE",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = ObsidianVoid,
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 8.sp,
                                        modifier = Modifier
                                            .padding(end = 4.dp)
                                            .clip(RoundedCornerShape(3.dp))
                                            .background(EmeraldValid)
                                            .padding(horizontal = 4.dp, vertical = 0.5.dp)
                                    )
                                }
                                Text(
                                    text = activeModelName,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = CyanVulkan,
                                    fontFamily = FontFamily.Monospace,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            Icon(
                                imageVector = if (showModelPicker) Icons.Default.KeyboardArrowDown else Icons.Default.KeyboardArrowUp,
                                contentDescription = "Toggle Model List",
                                tint = TextSecondary,
                                modifier = Modifier.size(16.dp)
                            )
                        }

                        Row(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .background(EmeraldValid.copy(alpha = 0.14f))
                                .border(1.dp, EmeraldValid.copy(alpha = 0.5f), RoundedCornerShape(8.dp))
                                .clickable(enabled = !uiState.isFetchingModels) {
                                    showModelPicker = true
                                    onFetchModels()
                                }
                                .padding(horizontal = 9.dp, vertical = 6.dp)
                                .testTag("fetch_models_button"),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            if (uiState.isFetchingModels) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(13.dp),
                                    strokeWidth = 2.dp,
                                    color = EmeraldValid
                                )
                            } else {
                                Icon(
                                    imageVector = Icons.Default.CloudDownload,
                                    contentDescription = "Fetch Models",
                                    tint = EmeraldValid,
                                    modifier = Modifier.size(14.dp)
                                )
                            }
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = if (uiState.isFetchingModels) "Fetching" else "Fetch Models",
                                style = MaterialTheme.typography.labelSmall,
                                color = EmeraldValid,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }

                    // Bottom Prompt Input Bar
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(ObsidianElevated)
                            .border(0.5.dp, ObsidianBorder)
                            .padding(horizontal = 10.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.Bottom,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        OutlinedTextField(
                            value = promptDraft,
                            onValueChange = { promptDraft = it },
                            placeholder = {
                                Text(
                                    "Ask to generate datasets, add rows, explain code...",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = TextMuted
                                )
                            },
                            maxLines = 4,
                            textStyle = MaterialTheme.typography.bodySmall.copy(color = TextPrimary),
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedBorderColor = PurpleTorch,
                                unfocusedBorderColor = ObsidianBorder,
                                focusedContainerColor = ObsidianVoid,
                                unfocusedContainerColor = ObsidianVoid
                            ),
                            modifier = Modifier
                                .weight(1f)
                                .testTag("ai_prompt_input")
                        )

                        val canSend = promptDraft.isNotBlank() && !uiState.isAgentRunning
                        if (uiState.isAgentRunning) {
                            Box(
                                modifier = Modifier
                                    .size(48.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(CrimsonAlert)
                                    .clickable { onStopAgent() }
                                    .testTag("stop_agent_button"),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Default.Stop,
                                    contentDescription = "Stop Agent",
                                    tint = ObsidianVoid,
                                    modifier = Modifier.size(22.dp)
                                )
                            }
                        } else {
                            Box(
                                modifier = Modifier
                                    .size(48.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(if (canSend) PurpleTorch else ObsidianSubtle)
                                    .clickable(enabled = canSend) {
                                        val sending = promptDraft.trim()
                                        promptDraft = ""
                                        onSendPrompt(sending)
                                    }
                                    .testTag("send_ai_prompt_button"),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.AutoMirrored.Filled.Send,
                                    contentDescription = "Send Prompt",
                                    tint = if (canSend) ObsidianVoid else TextMuted,
                                    modifier = Modifier.size(20.dp)
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun EmptyAgentPromptStarters(
    projectName: String,
    activeFileName: String?,
    onPickPrompt: (String) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(ObsidianElevated)
            .border(1.dp, ObsidianBorder, RoundedCornerShape(12.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text(
            text = "Selective ML Copilot for $projectName",
            style = MaterialTheme.typography.labelLarge,
            color = TextPrimary,
            fontWeight = FontWeight.SemiBold
        )
        Text(
            text = "Inspects only strictly needed files inside $projectName (datasets, configs, or scripts) and stores history inside .execulab/chat_assistant.db.",
            style = MaterialTheme.typography.bodySmall,
            color = TextSecondary
        )
        val starters = listOf(
            "Generate a balanced 15-row validation dataset in datasets/val_split.csv",
            "Add 10 synthetic rows to the training CSV dataset",
            activeFileName?.let { "Explain $it step by step" } ?: "Explain preprocess_data.py",
            "Write a PyTorch residual MLP + Vulkan export script using /proj/ constants"
        )
        starters.forEach { prompt ->
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(ObsidianVoid)
                    .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                    .clickable { onPickPrompt(prompt) }
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(Icons.Default.AutoAwesome, contentDescription = null, tint = CyanVulkan, modifier = Modifier.size(13.dp))
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = prompt,
                    style = MaterialTheme.typography.labelMedium,
                    color = TextPrimary
                )
            }
        }
    }
}

@Composable
private fun ChatDisplaySettingsPanel(
    fontSizeSp: Float,
    bubblePaddingDp: Float,
    bubbleMarginDp: Float,
    onUpdate: (Float, Float, Float) -> Unit,
    onClose: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(ObsidianElevated)
            .border(0.5.dp, ObsidianBorder)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Chat Settings",
                style = MaterialTheme.typography.labelLarge,
                color = PurpleTorch,
                fontWeight = FontWeight.SemiBold
            )
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = "Reset",
                    style = MaterialTheme.typography.labelSmall,
                    color = TextSecondary,
                    modifier = Modifier
                        .clip(RoundedCornerShape(5.dp))
                        .background(ObsidianVoid)
                        .border(1.dp, ObsidianBorder, RoundedCornerShape(5.dp))
                        .clickable { onUpdate(12.5f, 10f, 8f) }
                        .padding(horizontal = 7.dp, vertical = 3.dp)
                        .testTag("reset_chat_settings_button")
                )
                Text(
                    text = "Done",
                    style = MaterialTheme.typography.labelSmall,
                    color = CyanVulkan,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .clickable(onClick = onClose)
                        .padding(horizontal = 4.dp, vertical = 3.dp)
                )
            }
        }

        ChatSettingSliderRow(
            label = "Font Size",
            valueText = "${String.format(Locale.US, "%.1f", fontSizeSp)} sp",
            value = fontSizeSp,
            valueRange = 10f..20f,
            accent = CyanVulkan,
            testTag = "chat_font_size_slider",
            onValueChange = { next ->
                val snapped = (next * 2f).roundToInt() / 2f
                onUpdate(snapped, bubblePaddingDp, bubbleMarginDp)
            }
        )

        ChatSettingSliderRow(
            label = "Bubble Padding",
            valueText = "${bubblePaddingDp.roundToInt()} dp",
            value = bubblePaddingDp,
            valueRange = 4f..22f,
            accent = EmeraldValid,
            testTag = "chat_bubble_padding_slider",
            onValueChange = { next ->
                onUpdate(fontSizeSp, next.roundToInt().toFloat(), bubbleMarginDp)
            }
        )

        ChatSettingSliderRow(
            label = "Bubble Margins",
            valueText = "${bubbleMarginDp.roundToInt()} dp",
            value = bubbleMarginDp,
            valueRange = 0f..24f,
            accent = PurpleTorch,
            testTag = "chat_bubble_margin_slider",
            onValueChange = { next ->
                onUpdate(fontSizeSp, bubblePaddingDp, next.roundToInt().toFloat())
            }
        )
    }
}

@Composable
private fun ChatSettingSliderRow(
    label: String,
    valueText: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    accent: androidx.compose.ui.graphics.Color,
    testTag: String,
    onValueChange: (Float) -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = TextPrimary,
            modifier = Modifier.width(96.dp)
        )
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = valueRange,
            colors = SliderDefaults.colors(
                thumbColor = accent,
                activeTrackColor = accent,
                inactiveTrackColor = ObsidianVoid
            ),
            modifier = Modifier
                .weight(1f)
                .height(28.dp)
                .testTag(testTag)
        )
        Text(
            text = valueText,
            style = MaterialTheme.typography.labelSmall,
            color = accent,
            fontFamily = FontFamily.Monospace,
            modifier = Modifier.width(48.dp)
        )
    }
}

@Composable
private fun ChatMessageBubble(
    msg: ChatMessageEntity,
    fontSizeSp: Float,
    bubblePaddingDp: Float,
    bubbleMarginDp: Float,
    onOpenReferencedFile: (String) -> Unit,
    onCopyCode: (String) -> Unit,
    onSaveSnippet: (String?, String) -> Unit
) {
    val isUser = msg.role == "user"
    val referenced = remember(msg.referencedFilesCsv) {
        msg.referencedFilesCsv.split(",").map { it.trim() }.filter { it.isNotEmpty() }
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = bubbleMarginDp.dp),
        horizontalAlignment = if (isUser) Alignment.End else Alignment.Start
    ) {
        Column(
            modifier = Modifier
                .widthIn(max = 560.dp)
                .then(if (!isUser) Modifier.fillMaxWidth() else Modifier)
                .clip(
                    RoundedCornerShape(
                        topStart = 12.dp,
                        topEnd = 12.dp,
                        bottomStart = if (isUser) 12.dp else 3.dp,
                        bottomEnd = if (isUser) 3.dp else 12.dp
                    )
                )
                .background(if (isUser) CyanVulkan.copy(alpha = 0.14f) else ObsidianElevated)
                .border(
                    1.dp,
                    if (isUser) CyanVulkan.copy(alpha = 0.4f) else ObsidianBorder,
                    RoundedCornerShape(
                        topStart = 12.dp,
                        topEnd = 12.dp,
                        bottomStart = if (isUser) 12.dp else 3.dp,
                        bottomEnd = if (isUser) 3.dp else 12.dp
                    )
                )
                .padding(bubblePaddingDp.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            if (!isUser && msg.providerLabel.isNotBlank()) {
                Text(
                    text = msg.providerLabel,
                    style = MaterialTheme.typography.labelSmall,
                    color = PurpleTorch,
                    fontSize = 10.sp
                )
            }

            if (isUser) {
                val userInlineCodeSp = (fontSizeSp - 1.5f).coerceAtLeast(9.5f)
                val userAnnotated = remember(msg.content, userInlineCodeSp) {
                    parseInlineMarkdown(
                        rawText = msg.content,
                        codeBgColor = ObsidianVoid,
                        codeTextColor = CyanVulkan,
                        linkColor = CyanVulkan,
                        boldColor = TextPrimary,
                        codeFontSizeSp = userInlineCodeSp
                    )
                }
                Text(
                    text = userAnnotated,
                    style = MaterialTheme.typography.bodyMedium.copy(
                        fontSize = fontSizeSp.sp,
                        lineHeight = (fontSizeSp * 1.44f).sp
                    ),
                    color = TextPrimary
                )
            } else {
                MarkdownMessageContent(
                    markdown = msg.content,
                    onCopyCode = onCopyCode,
                    baseFontSizeSp = fontSizeSp,
                    modifier = Modifier.fillMaxWidth()
                )
            }

            // Referenced files chips (only files agent actually touched/read)
            if (referenced.isNotEmpty()) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                ) {
                    referenced.forEach { rel ->
                        Row(
                            modifier = Modifier
                                .clip(RoundedCornerShape(6.dp))
                                .background(ObsidianVoid)
                                .border(1.dp, CyanVulkan.copy(alpha = 0.45f), RoundedCornerShape(6.dp))
                                .clickable { onOpenReferencedFile(rel) }
                                .padding(horizontal = 6.dp, vertical = 3.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = if (msg.actionApplied && rel == msg.targetPath) Icons.Default.CheckCircle else Icons.Default.Description,
                                contentDescription = "Open $rel",
                                tint = if (msg.actionApplied && rel == msg.targetPath) EmeraldValid else CyanVulkan,
                                modifier = Modifier.size(11.dp)
                            )
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = rel,
                                style = MaterialTheme.typography.labelSmall,
                                color = TextPrimary,
                                fontFamily = FontFamily.Monospace,
                                fontSize = 10.sp
                            )
                        }
                    }
                }
            }

            // Action status badge when agent wrote or appended to a project file
            if (msg.actionApplied && !msg.targetPath.isNullOrBlank()) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(7.dp))
                        .background(EmeraldValid.copy(alpha = 0.12f))
                        .border(1.dp, EmeraldValid.copy(alpha = 0.45f), RoundedCornerShape(7.dp))
                        .clickable { onOpenReferencedFile(msg.targetPath) }
                        .padding(horizontal = 8.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.weight(1f)) {
                        Icon(Icons.Default.CheckCircle, contentDescription = null, tint = EmeraldValid, modifier = Modifier.size(14.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        val actionLabel = when (msg.actionType) {
                            "SAVE_REPORT" -> "Saved Report: ${msg.targetPath}"
                            "APPEND_FILE" -> "Appended to ${msg.targetPath}"
                            else -> "Saved ${msg.targetPath}"
                        }
                        Text(
                            text = actionLabel,
                            style = MaterialTheme.typography.labelSmall,
                            color = EmeraldValid,
                            fontFamily = FontFamily.Monospace
                        )
                    }
                    Text(
                        text = "Open",
                        style = MaterialTheme.typography.labelSmall,
                        color = CyanVulkan,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }

            // Payload preview card for CODE_SNIPPET or generated payload
            if (!msg.payloadContent.isNullOrBlank()) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(ObsidianVoid)
                        .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
                        .padding(8.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Default.Code, contentDescription = null, tint = AmberXNNPACK, modifier = Modifier.size(13.dp))
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = msg.targetPath ?: "Generated Payload",
                                style = MaterialTheme.typography.labelSmall,
                                color = AmberXNNPACK,
                                fontFamily = FontFamily.Monospace
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            Row(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(5.dp))
                                    .background(ObsidianElevated)
                                    .clickable { onCopyCode(msg.payloadContent) }
                                    .padding(horizontal = 6.dp, vertical = 3.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(Icons.Default.ContentCopy, contentDescription = "Copy", tint = TextSecondary, modifier = Modifier.size(12.dp))
                                Spacer(modifier = Modifier.width(3.dp))
                                Text("Copy", style = MaterialTheme.typography.labelSmall, color = TextSecondary, fontSize = 10.sp)
                            }
                            if (!msg.actionApplied) {
                                Row(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(5.dp))
                                        .background(EmeraldValid.copy(alpha = 0.16f))
                                        .clickable { onSaveSnippet(msg.targetPath, msg.payloadContent) }
                                        .padding(horizontal = 6.dp, vertical = 3.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(Icons.Default.Save, contentDescription = "Save to Project", tint = EmeraldValid, modifier = Modifier.size(12.dp))
                                    Spacer(modifier = Modifier.width(3.dp))
                                    Text("Save File", style = MaterialTheme.typography.labelSmall, color = EmeraldValid, fontSize = 10.sp)
                                }
                            }
                        }
                    }

                    val snippetCodeSp = (fontSizeSp - 2f).coerceAtLeast(9f)
                    Text(
                        text = msg.payloadContent.lines().take(24).joinToString("\n") +
                            if (msg.payloadContent.lines().size > 24) "\n... (${msg.payloadContent.lines().size} lines)" else "",
                        style = MaterialTheme.typography.bodySmall.copy(
                            fontFamily = FontFamily.Monospace,
                            fontSize = snippetCodeSp.sp,
                            lineHeight = (snippetCodeSp * 1.4f).sp
                        ),
                        color = TextPrimary,
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState())
                    )
                }
            }
        }
    }
}

@Composable
private fun ProviderConfigPanel(
    activeProviderId: String,
    geminiApiKeys: List<String>,
    activeGeminiModel: String,
    editingGeminiKeys: Boolean,
    onEditGeminiKeys: (Boolean) -> Unit,
    onSaveGeminiKeys: (List<String>, String?) -> Unit,
    providers: List<CustomAiProviderConfig>,
    editingProvider: CustomAiProviderConfig?,
    onEditProvider: (CustomAiProviderConfig?) -> Unit,
    onSelectProvider: (String) -> Unit,
    onSaveProvider: (CustomAiProviderConfig) -> Unit,
    onDeleteProvider: (String) -> Unit,
    onClosePanel: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "AI Providers & Round-Robin Keys",
                style = MaterialTheme.typography.titleSmall,
                color = TextPrimary,
                fontWeight = FontWeight.SemiBold
            )
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                TextButton(
                    onClick = {
                        onEditProvider(
                            CustomAiProviderConfig(
                                id = UUID.randomUUID().toString(),
                                name = "Custom OpenAI",
                                wireFormat = AiWireFormat.OPENAI,
                                baseUrl = "https://api.openai.com",
                                endpointPath = "/v1/chat/completions",
                                modelName = "gpt-4o-mini",
                                authHeaderName = "Authorization",
                                useBearerPrefix = true,
                                apiKeys = emptyList()
                            )
                        )
                    }
                ) {
                    Icon(Icons.Default.Add, contentDescription = null, tint = EmeraldValid, modifier = Modifier.size(14.dp))
                    Spacer(modifier = Modifier.width(3.dp))
                    Text("Add Provider", color = EmeraldValid, style = MaterialTheme.typography.labelSmall)
                }
                TextButton(onClick = onClosePanel) {
                    Text("Done", color = CyanVulkan, style = MaterialTheme.typography.labelSmall)
                }
            }
        }

        // Built-in Gemini card (Supports Direct Gemini API key(s) + Firebase AI Logic fallback)
        val isGeminiActive = activeProviderId == AiProviderStore.FIREBASE_GEMINI_ID
        val hasGeminiKeys = geminiApiKeys.isNotEmpty()
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(10.dp))
                .background(if (isGeminiActive) PurpleTorch.copy(alpha = 0.14f) else ObsidianElevated)
                .border(1.dp, if (isGeminiActive) PurpleTorch else ObsidianBorder, RoundedCornerShape(10.dp))
                .clickable { onSelectProvider(AiProviderStore.FIREBASE_GEMINI_ID) }
                .padding(10.dp)
                .testTag("built_in_gemini_card"),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        "Gemini",
                        style = MaterialTheme.typography.labelLarge,
                        color = TextPrimary
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = "BUILT-IN",
                        style = MaterialTheme.typography.labelSmall,
                        color = PurpleTorch,
                        fontSize = 9.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(4.dp))
                            .background(PurpleTorch.copy(alpha = 0.16f))
                            .padding(horizontal = 5.dp, vertical = 1.dp)
                    )
                }
                Text(
                    text = "model=$activeGeminiModel • ${if (hasGeminiKeys) "Direct Gemini API + Firebase fallback" else "Firebase AI Logic"}",
                    style = MaterialTheme.typography.labelSmall,
                    color = TextSecondary,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = if (hasGeminiKeys) {
                        "${geminiApiKeys.size} Gemini API key(s) (Round-Robin) • Ready on standalone phone"
                    } else {
                        "No API key added yet • Tap Edit to add Gemini API key for phone install"
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = if (hasGeminiKeys) EmeraldValid else AmberXNNPACK,
                    fontSize = 10.sp
                )
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (isGeminiActive) {
                    Icon(
                        imageVector = Icons.Default.CheckCircle,
                        contentDescription = "Active Gemini Provider",
                        tint = PurpleTorch,
                        modifier = Modifier
                            .padding(end = 4.dp)
                            .size(16.dp)
                    )
                }
                IconButton(
                    onClick = { onEditGeminiKeys(!editingGeminiKeys) },
                    modifier = Modifier
                        .size(32.dp)
                        .testTag("edit_gemini_keys_button")
                ) {
                    Icon(
                        imageVector = Icons.Default.Key,
                        contentDescription = "Configure Gemini API Key",
                        tint = if (hasGeminiKeys) EmeraldValid else CyanVulkan,
                        modifier = Modifier.size(16.dp)
                    )
                }
                if (hasGeminiKeys) {
                    IconButton(
                        onClick = { onSaveGeminiKeys(emptyList(), null) },
                        modifier = Modifier
                            .size(32.dp)
                            .testTag("reset_gemini_keys_button")
                    ) {
                        Icon(
                            imageVector = Icons.Default.Refresh,
                            contentDescription = "Clear Gemini API Keys",
                            tint = TextSecondary,
                            modifier = Modifier.size(16.dp)
                        )
                    }
                }
            }
        }

        // Built-in Gemini API Key Editor Form (right below Built-in Gemini card)
        if (editingGeminiKeys && editingProvider == null) {
            BuiltInGeminiKeyEditorForm(
                initialKeys = geminiApiKeys,
                initialModel = if (activeGeminiModel in AiProviderStore.FIREBASE_PREVIEW_GEMINI_MODELS && geminiApiKeys.isEmpty()) {
                    AiProviderStore.DEFAULT_GEMINI_API_KEY_MODEL
                } else {
                    activeGeminiModel
                },
                onSave = onSaveGeminiKeys,
                onCancel = { onEditGeminiKeys(false) }
            )
        }

        // Configured Custom & Built-in Providers
        providers.forEach { p ->
            val isActive = p.id == activeProviderId
            val hasKeys = p.apiKeys.isNotEmpty()
            val currentSlot = if (!hasKeys) 0 else (p.nextKeyIndex % p.apiKeys.size) + 1
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(if (isActive) CyanVulkan.copy(alpha = 0.13f) else ObsidianElevated)
                    .border(1.dp, if (isActive) CyanVulkan else ObsidianBorder, RoundedCornerShape(10.dp))
                    .clickable {
                        if (hasKeys) {
                            onSelectProvider(p.id)
                        } else {
                            onEditProvider(p)
                        }
                    }
                    .padding(10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(p.name, style = MaterialTheme.typography.labelLarge, color = TextPrimary)
                        if (p.isBuiltIn) {
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = "BUILT-IN",
                                style = MaterialTheme.typography.labelSmall,
                                color = CyanVulkan,
                                fontSize = 9.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(CyanVulkan.copy(alpha = 0.14f))
                                    .padding(horizontal = 5.dp, vertical = 1.dp)
                            )
                        }
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = p.wireFormat.name,
                            style = MaterialTheme.typography.labelSmall,
                            color = AmberXNNPACK,
                            fontSize = 10.sp
                        )
                    }
                    Text(
                        text = "${p.fullEndpointUrl()} • model=${p.modelName}",
                        style = MaterialTheme.typography.labelSmall,
                        color = TextSecondary,
                        fontFamily = FontFamily.Monospace,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = if (hasKeys) {
                            "${p.apiKeys.size} API key(s) • Next RR slot: #$currentSlot"
                        } else {
                            "API key required • Tap to add key(s)"
                        },
                        style = MaterialTheme.typography.labelSmall,
                        color = if (hasKeys) EmeraldValid else AmberXNNPACK,
                        fontSize = 10.sp
                    )
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    if (isActive) {
                        Icon(
                            imageVector = Icons.Default.CheckCircle,
                            contentDescription = "Active Provider",
                            tint = CyanVulkan,
                            modifier = Modifier
                                .padding(end = 4.dp)
                                .size(16.dp)
                        )
                    }
                    IconButton(onClick = { onEditProvider(p) }, modifier = Modifier.size(32.dp)) {
                        Icon(Icons.Default.Edit, contentDescription = "Edit Provider", tint = CyanVulkan, modifier = Modifier.size(16.dp))
                    }
                    if (p.isBuiltIn) {
                        if (hasKeys) {
                            IconButton(onClick = { onDeleteProvider(p.id) }, modifier = Modifier.size(32.dp)) {
                                Icon(Icons.Default.Refresh, contentDescription = "Reset Built-in Provider", tint = TextSecondary, modifier = Modifier.size(16.dp))
                            }
                        }
                    } else {
                        IconButton(onClick = { onDeleteProvider(p.id) }, modifier = Modifier.size(32.dp)) {
                            Icon(Icons.Default.Delete, contentDescription = "Delete Provider", tint = CrimsonAlert, modifier = Modifier.size(16.dp))
                        }
                    }
                }
            }
        }

        // Provider Editor Form
        editingProvider?.let { draft ->
            CustomProviderEditorForm(
                initial = draft,
                onSave = onSaveProvider,
                onCancel = { onEditProvider(null) }
            )
        }
    }
}

@Composable
private fun BuiltInGeminiKeyEditorForm(
    initialKeys: List<String>,
    initialModel: String,
    onSave: (List<String>, String?) -> Unit,
    onCancel: () -> Unit
) {
    var keysText by remember(initialKeys) { mutableStateOf(initialKeys.joinToString("\n")) }
    var modelName by remember(initialModel) { mutableStateOf(initialModel) }

    val fieldColors = OutlinedTextFieldDefaults.colors(
        focusedBorderColor = PurpleTorch,
        unfocusedBorderColor = ObsidianBorder,
        focusedContainerColor = ObsidianVoid,
        unfocusedContainerColor = ObsidianVoid,
        focusedTextColor = TextPrimary,
        unfocusedTextColor = TextPrimary
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(ObsidianElevated)
            .border(1.dp, PurpleTorch.copy(alpha = 0.55f), RoundedCornerShape(12.dp))
            .padding(12.dp)
            .testTag("gemini_key_editor_form"),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text(
            text = "Configure Built-in Gemini API Key(s)",
            style = MaterialTheme.typography.labelLarge,
            color = PurpleTorch
        )
        Text(
            text = "Keys are stored locally on your device and rotated round-robin against Google's Gemini API (generativelanguage.googleapis.com) so Gemini works standalone on your phone.",
            style = MaterialTheme.typography.labelSmall,
            color = TextSecondary
        )

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            AiProviderStore.directGeminiApiModels().forEach { opt ->
                val selected = modelName.equals(opt.id, ignoreCase = true)
                Text(
                    text = opt.id,
                    style = MaterialTheme.typography.labelSmall,
                    color = if (selected) ObsidianVoid else CyanVulkan,
                    fontFamily = FontFamily.Monospace,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(if (selected) CyanVulkan else ObsidianVoid)
                        .border(1.dp, CyanVulkan.copy(alpha = 0.55f), RoundedCornerShape(6.dp))
                        .clickable { modelName = opt.id }
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                )
            }
        }

        OutlinedTextField(
            value = modelName,
            onValueChange = { modelName = it },
            label = { Text("Gemini Model ID") },
            singleLine = true,
            colors = fieldColors,
            textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
            modifier = Modifier
                .fillMaxWidth()
                .testTag("gemini_model_id_input")
        )

        OutlinedTextField(
            value = keysText,
            onValueChange = { keysText = it },
            label = { Text("Gemini API Key(s) (Round-Robin)") },
            placeholder = {
                Text(
                    "AIza... (one key per line or comma-separated)",
                    color = TextMuted,
                    style = MaterialTheme.typography.bodySmall
                )
            },
            minLines = 2,
            maxLines = 5,
            colors = fieldColors,
            textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
            modifier = Modifier
                .fillMaxWidth()
                .testTag("gemini_api_keys_input")
        )

        val parsedKeys = keysText.split('\n', ',')
            .map { it.trim() }
            .filter { it.isNotEmpty() }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = if (parsedKeys.isNotEmpty()) {
                    "${parsedKeys.size} key(s) queued for round-robin"
                } else {
                    "Leave empty to use Firebase AI Logic"
                },
                style = MaterialTheme.typography.labelSmall,
                color = if (parsedKeys.isNotEmpty()) EmeraldValid else AmberXNNPACK
            )
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                if (initialKeys.isNotEmpty()) {
                    TextButton(
                        onClick = { onSave(emptyList(), null) },
                        modifier = Modifier.testTag("clear_gemini_keys_button")
                    ) {
                        Text("Clear", color = CrimsonAlert)
                    }
                }
                TextButton(onClick = onCancel) {
                    Text("Cancel", color = TextSecondary)
                }
                Button(
                    onClick = {
                        onSave(
                            parsedKeys,
                            modelName.trim().ifBlank { null }
                        )
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = EmeraldValid, contentColor = ObsidianVoid),
                    modifier = Modifier.testTag("save_gemini_keys_button")
                ) {
                    Text("Save & Activate")
                }
            }
        }
    }
}

@Composable
private fun CustomProviderEditorForm(
    initial: CustomAiProviderConfig,
    onSave: (CustomAiProviderConfig) -> Unit,
    onCancel: () -> Unit
) {
    var name by remember(initial.id) { mutableStateOf(initial.name) }
    var wireFormat by remember(initial.id) { mutableStateOf(initial.wireFormat) }
    var baseUrl by remember(initial.id) { mutableStateOf(initial.baseUrl) }
    var endpointPath by remember(initial.id) { mutableStateOf(initial.endpointPath) }
    var modelName by remember(initial.id) { mutableStateOf(initial.modelName) }
    var authHeader by remember(initial.id) { mutableStateOf(initial.authHeaderName) }
    var useBearer by remember(initial.id) { mutableStateOf(initial.useBearerPrefix) }
    var keysText by remember(initial.id) { mutableStateOf(initial.apiKeys.joinToString("\n")) }

    val fieldColors = OutlinedTextFieldDefaults.colors(
        focusedBorderColor = CyanVulkan,
        unfocusedBorderColor = ObsidianBorder,
        focusedContainerColor = ObsidianVoid,
        unfocusedContainerColor = ObsidianVoid,
        focusedTextColor = TextPrimary,
        unfocusedTextColor = TextPrimary
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(ObsidianElevated)
            .border(1.dp, CyanVulkan.copy(alpha = 0.5f), RoundedCornerShape(12.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text(
            text = if (initial.isBuiltIn) "Configure ${initial.name} & Round-Robin Keys" else "Configure Custom Endpoint & Round-Robin Keys",
            style = MaterialTheme.typography.labelLarge,
            color = CyanVulkan
        )

        // Quick Provider Templates (for custom providers) + Endpoint Spec Presets
        if (!initial.isBuiltIn) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                val templates = listOf(
                    "OpenRouter" to AiProviderStore.openRouterDefaultConfig(),
                    "NVIDIA NIM" to AiProviderStore.nvidiaDefaultConfig(),
                    "OpenAI" to CustomAiProviderConfig(
                        name = "OpenAI",
                        wireFormat = AiWireFormat.OPENAI,
                        baseUrl = "https://api.openai.com",
                        endpointPath = "/v1/chat/completions",
                        modelName = "gpt-4o-mini",
                        authHeaderName = "Authorization",
                        useBearerPrefix = true,
                        apiKeys = emptyList()
                    ),
                    "Anthropic" to CustomAiProviderConfig(
                        name = "Anthropic",
                        wireFormat = AiWireFormat.ANTHROPIC,
                        baseUrl = "https://api.anthropic.com",
                        endpointPath = "/v1/messages",
                        modelName = "claude-3-7-sonnet-latest",
                        authHeaderName = "x-api-key",
                        useBearerPrefix = false,
                        apiKeys = emptyList()
                    )
                )
                templates.forEach { (label, tpl) ->
                    val selected = baseUrl.equals(tpl.baseUrl, ignoreCase = true)
                    Text(
                        text = label,
                        style = MaterialTheme.typography.labelSmall,
                        color = if (selected) ObsidianVoid else PurpleTorch,
                        modifier = Modifier
                            .clip(RoundedCornerShape(7.dp))
                            .background(if (selected) PurpleTorch else ObsidianVoid)
                            .border(1.dp, if (selected) PurpleTorch else PurpleTorch.copy(alpha = 0.45f), RoundedCornerShape(7.dp))
                            .clickable {
                                name = tpl.name
                                wireFormat = tpl.wireFormat
                                baseUrl = tpl.baseUrl
                                endpointPath = tpl.endpointPath
                                modelName = tpl.modelName
                                authHeader = tpl.authHeaderName
                                useBearer = tpl.useBearerPrefix
                            }
                            .padding(horizontal = 8.dp, vertical = 5.dp)
                    )
                }
            }
        }

        // Endpoint Spec Presets
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            AiWireFormat.values().forEach { fmt ->
                val selected = wireFormat == fmt
                Text(
                    text = "${fmt.displayName} (${fmt.defaultEndpoint})",
                    style = MaterialTheme.typography.labelSmall,
                    color = if (selected) ObsidianVoid else TextSecondary,
                    modifier = Modifier
                        .clip(RoundedCornerShape(7.dp))
                        .background(if (selected) CyanVulkan else ObsidianVoid)
                        .border(1.dp, if (selected) CyanVulkan else ObsidianBorder, RoundedCornerShape(7.dp))
                        .clickable {
                            wireFormat = fmt
                            endpointPath = fmt.defaultEndpoint
                            authHeader = fmt.defaultAuthHeader
                            useBearer = fmt != AiWireFormat.ANTHROPIC
                            if (fmt == AiWireFormat.ANTHROPIC && baseUrl.contains("openai.com")) {
                                baseUrl = "https://api.anthropic.com"
                                modelName = "claude-3-7-sonnet-latest"
                            } else if (fmt == AiWireFormat.OPENAI && baseUrl.contains("anthropic.com")) {
                                baseUrl = "https://api.openai.com"
                                modelName = "gpt-4o-mini"
                            }
                        }
                        .padding(horizontal = 8.dp, vertical = 5.dp)
                )
            }
        }

        OutlinedTextField(
            value = name,
            onValueChange = { name = it },
            label = { Text("Provider Name") },
            singleLine = true,
            colors = fieldColors,
            modifier = Modifier.fillMaxWidth()
        )
        OutlinedTextField(
            value = baseUrl,
            onValueChange = { baseUrl = it },
            label = { Text("Base URL (e.g. https://openrouter.ai/api)") },
            singleLine = true,
            colors = fieldColors,
            modifier = Modifier.fillMaxWidth()
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            OutlinedTextField(
                value = endpointPath,
                onValueChange = { endpointPath = it },
                label = { Text("Endpoint (/v1/chat/completions, /v1/messages, /messages)") },
                singleLine = true,
                colors = fieldColors,
                modifier = Modifier.weight(1f)
            )
            OutlinedTextField(
                value = modelName,
                onValueChange = { modelName = it },
                label = { Text("Model ID") },
                singleLine = true,
                colors = fieldColors,
                modifier = Modifier.weight(0.9f)
            )
        }
        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth()
        ) {
            OutlinedTextField(
                value = authHeader,
                onValueChange = { authHeader = it },
                label = { Text("Auth Header (Authorization / x-api-key)") },
                singleLine = true,
                colors = fieldColors,
                modifier = Modifier.weight(1f)
            )
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("Bearer", style = MaterialTheme.typography.labelSmall, color = TextSecondary)
                Switch(
                    checked = useBearer,
                    onCheckedChange = { useBearer = it },
                    colors = SwitchDefaults.colors(checkedThumbColor = ObsidianVoid, checkedTrackColor = CyanVulkan)
                )
            }
        }
        val keyHint = when {
            baseUrl.contains("openrouter.ai", ignoreCase = true) -> "sk-or-v1-... (one per line or comma-separated)"
            baseUrl.contains("nvidia.com", ignoreCase = true) -> "nvapi-... (one per line or comma-separated)"
            else -> "One key per line or comma-separated"
        }
        OutlinedTextField(
            value = keysText,
            onValueChange = { keysText = it },
            label = { Text("API Keys (Round-Robin)") },
            placeholder = { Text(keyHint, color = TextMuted, style = MaterialTheme.typography.bodySmall) },
            minLines = 2,
            maxLines = 5,
            colors = fieldColors,
            textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
            modifier = Modifier.fillMaxWidth()
        )

        val parsedKeys = keysText.split('\n', ',')
            .map { it.trim() }
            .filter { it.isNotEmpty() }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "${parsedKeys.size} key(s) queued for round-robin",
                style = MaterialTheme.typography.labelSmall,
                color = if (parsedKeys.isNotEmpty()) EmeraldValid else AmberXNNPACK
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextButton(onClick = onCancel) {
                    Text("Cancel", color = TextSecondary)
                }
                Button(
                    onClick = {
                        onSave(
                            initial.copy(
                                name = name,
                                wireFormat = wireFormat,
                                baseUrl = baseUrl,
                                endpointPath = endpointPath,
                                modelName = modelName,
                                authHeaderName = authHeader,
                                useBearerPrefix = useBearer,
                                apiKeys = parsedKeys
                            )
                        )
                    },
                    enabled = baseUrl.isNotBlank() && modelName.isNotBlank() && parsedKeys.isNotEmpty(),
                    colors = ButtonDefaults.buttonColors(containerColor = EmeraldValid, contentColor = ObsidianVoid)
                ) {
                    Text("Save & Activate")
                }
            }
        }
    }
}

@Composable
private fun ActiveTodosCard(
    todos: List<AgentTodoEntity>,
    expanded: Boolean,
    onToggleExpand: () -> Unit,
    onClearTodos: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(ObsidianElevated)
            .border(0.5.dp, PurpleTorch.copy(alpha = 0.45f))
            .padding(horizontal = 10.dp, vertical = 6.dp)
            .testTag("active_todos_card"),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .weight(1f)
                    .clickable { onToggleExpand() }
                    .testTag("toggle_todos_expand_button")
            ) {
                Icon(
                    imageVector = Icons.Default.Checklist,
                    contentDescription = "Active Tasks",
                    tint = PurpleTorch,
                    modifier = Modifier.size(14.dp)
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                    text = "Active Tasks (${todos.size})",
                    style = MaterialTheme.typography.labelSmall,
                    color = PurpleTorch,
                    fontWeight = FontWeight.SemiBold
                )
                Spacer(modifier = Modifier.width(4.dp))
                Icon(
                    imageVector = if (expanded) Icons.Default.KeyboardArrowUp else Icons.Default.KeyboardArrowDown,
                    contentDescription = if (expanded) "Collapse Tasks" else "Expand Tasks",
                    tint = TextSecondary,
                    modifier = Modifier.size(14.dp)
                )
            }
            Text(
                text = "Clear",
                style = MaterialTheme.typography.labelSmall,
                color = CrimsonAlert,
                modifier = Modifier
                    .clip(RoundedCornerShape(5.dp))
                    .background(CrimsonAlert.copy(alpha = 0.14f))
                    .clickable { onClearTodos() }
                    .padding(horizontal = 7.dp, vertical = 2.dp)
                    .testTag("clear_todos_button")
            )
        }

        AnimatedVisibility(visible = expanded) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 120.dp)
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                todos.forEach { todo ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(6.dp))
                            .background(ObsidianVoid)
                            .border(0.5.dp, ObsidianBorder, RoundedCornerShape(6.dp))
                            .padding(horizontal = 8.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "[#${todo.id}]",
                            style = MaterialTheme.typography.labelSmall,
                            color = CyanVulkan,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = todo.taskText,
                            style = MaterialTheme.typography.labelSmall,
                            color = TextPrimary,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ExperimentLedgerPanel(
    entries: List<ExperimentLedgerEntity>,
    onClearLedger: () -> Unit,
    onClose: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(ObsidianElevated)
            .border(0.5.dp, CyanVulkan.copy(alpha = 0.45f))
            .padding(horizontal = 10.dp, vertical = 8.dp)
            .testTag("experiment_ledger_panel"),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    imageVector = Icons.Default.Science,
                    contentDescription = "Experiment Ledger",
                    tint = CyanVulkan,
                    modifier = Modifier.size(14.dp)
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                    text = "Experiment Ledger (${entries.size})",
                    style = MaterialTheme.typography.labelMedium,
                    color = CyanVulkan,
                    fontWeight = FontWeight.SemiBold
                )
            }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (entries.isNotEmpty()) {
                    Text(
                        text = "Clear",
                        style = MaterialTheme.typography.labelSmall,
                        color = CrimsonAlert,
                        modifier = Modifier
                            .clip(RoundedCornerShape(5.dp))
                            .background(CrimsonAlert.copy(alpha = 0.14f))
                            .clickable { onClearLedger() }
                            .padding(horizontal = 7.dp, vertical = 3.dp)
                            .testTag("clear_ledger_button")
                    )
                }
                Text(
                    text = "Done",
                    style = MaterialTheme.typography.labelSmall,
                    color = CyanVulkan,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .clickable { onClose() }
                        .padding(horizontal = 4.dp, vertical = 3.dp)
                )
            }
        }

        if (entries.isEmpty()) {
            Text(
                text = "No experiment runs recorded yet. Autonomous training trials are logged here to prevent duplicate configs.",
                style = MaterialTheme.typography.labelSmall,
                color = TextSecondary
            )
        } else {
            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 180.dp),
                verticalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                items(
                    items = entries,
                    key = { it.id }
                ) { entry ->
                    val statusColor = when (entry.status.uppercase(Locale.US)) {
                        "BEST" -> EmeraldValid
                        "FAILED" -> CrimsonAlert
                        else -> CyanVulkan
                    }
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .background(ObsidianVoid)
                            .border(1.dp, statusColor.copy(alpha = 0.45f), RoundedCornerShape(8.dp))
                            .padding(8.dp),
                        verticalArrangement = Arrangement.spacedBy(3.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.weight(1f)
                            ) {
                                Text(
                                    text = entry.status,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = ObsidianVoid,
                                    fontWeight = FontWeight.Bold,
                                    fontSize = 9.sp,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(statusColor)
                                        .padding(horizontal = 5.dp, vertical = 1.dp)
                                )
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    text = "[${entry.inputDim}->${entry.hiddenDim}->${entry.outputDim}] • ${entry.taskType}",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = TextPrimary,
                                    fontFamily = FontFamily.Monospace,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            Text(
                                text = "ep=${entry.epochs} lr=${entry.learningRate} bs=${entry.batchSize}",
                                style = MaterialTheme.typography.labelSmall,
                                color = TextSecondary,
                                fontFamily = FontFamily.Monospace,
                                fontSize = 10.sp
                            )
                        }
                        val trainAccPct = String.format(Locale.US, "%.1f%%", entry.finalTrainAccuracy * 100f)
                        val trainLossStr = String.format(Locale.US, "%.4f", entry.finalTrainLoss)
                        val valText = entry.valAccuracy?.let { va ->
                            val vl = entry.valLoss?.let { String.format(Locale.US, "%.4f", it) } ?: "-"
                            " • valAcc=${String.format(Locale.US, "%.1f%%", va * 100f)} valLoss=$vl"
                        } ?: ""
                        val latText = entry.avgLatencyMs?.let { String.format(Locale.US, " • %.2fms", it) } ?: ""
                        Text(
                            text = "trainAcc=$trainAccPct loss=$trainLossStr$valText$latText",
                            style = MaterialTheme.typography.labelSmall,
                            color = statusColor,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp
                        )
                        if (entry.notes.isNotBlank()) {
                            Text(
                                text = entry.notes,
                                style = MaterialTheme.typography.labelSmall,
                                color = TextMuted,
                                fontSize = 10.sp,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
            }
        }
    }
}

