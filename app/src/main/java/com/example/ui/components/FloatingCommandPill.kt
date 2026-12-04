package com.example.ui.components

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Timeline
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.ui.AppTab
import com.example.ui.InspectorSheetType
import com.example.ui.theme.CyanVulkan
import com.example.ui.theme.CyanVulkanDark
import com.example.ui.theme.ObsidianBorder
import com.example.ui.theme.ObsidianElevated
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.ObsidianVoid
import com.example.ui.theme.TextSecondary

@Composable
fun FloatingCommandPill(
    currentTab: AppTab,
    onTabSelected: (AppTab) -> Unit,
    onOpenInspector: (InspectorSheetType) -> Unit,
    modifier: Modifier = Modifier
) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(horizontal = 16.dp, vertical = 10.dp),
        contentAlignment = Alignment.Center
    ) {
        Row(
            modifier = Modifier
                .shadow(elevation = 16.dp, shape = CircleShape, ambientColor = CyanVulkanDark.copy(alpha = 0.3f))
                .clip(CircleShape)
                .background(
                    brush = Brush.verticalGradient(
                        colors = listOf(ObsidianElevated, ObsidianSurface)
                    )
                )
                .border(
                    width = 1.dp,
                    brush = Brush.horizontalGradient(
                        colors = listOf(CyanVulkan.copy(alpha = 0.5f), ObsidianBorder, CyanVulkan.copy(alpha = 0.3f))
                    ),
                    shape = CircleShape
                )
                .padding(horizontal = 6.dp, vertical = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            CommandTabItem(
                title = "Workspace",
                icon = Icons.Default.Code,
                isSelected = currentTab == AppTab.WORKSPACE,
                onClick = { onTabSelected(AppTab.WORKSPACE) },
                testTag = "tab_workspace"
            )

            CommandTabItem(
                title = "Train & Test",
                icon = Icons.Default.Timeline,
                isSelected = currentTab == AppTab.TRAIN_TEST,
                onClick = { onTabSelected(AppTab.TRAIN_TEST) },
                testTag = "tab_train"
            )

            CommandTabItem(
                title = "Inference",
                icon = Icons.Default.PlayArrow,
                isSelected = currentTab == AppTab.INFERENCE,
                onClick = { onTabSelected(AppTab.INFERENCE) },
                testTag = "tab_inference"
            )

            Spacer(modifier = Modifier.width(4.dp))

            Box(
                modifier = Modifier
                    .width(1.dp)
                    .height(24.dp)
                    .background(ObsidianBorder)
            )

            Spacer(modifier = Modifier.width(4.dp))

            Box(
                modifier = Modifier
                    .testTag("command_pill_inspector_button")
                    .size(48.dp)
                    .clip(CircleShape)
                    .background(ObsidianVoid.copy(alpha = 0.7f))
                    .clickable {
                        when (currentTab) {
                            AppTab.WORKSPACE -> onOpenInspector(InspectorSheetType.FILES)
                            AppTab.TRAIN_TEST -> onOpenInspector(InspectorSheetType.HARDWARE)
                            AppTab.INFERENCE -> onOpenInspector(InspectorSheetType.LAYER_TELEMETRY)
                        }
                    },
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Default.Tune,
                    contentDescription = "Inspector Tools",
                    tint = CyanVulkan,
                    modifier = Modifier.size(20.dp)
                )
            }
        }
    }
}

@Composable
private fun CommandTabItem(
    title: String,
    icon: ImageVector,
    isSelected: Boolean,
    onClick: () -> Unit,
    testTag: String
) {
    val backgroundColor by animateColorAsState(
        targetValue = if (isSelected) CyanVulkan else Color.Transparent,
        animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
        label = "tab_bg"
    )

    val contentColor by animateColorAsState(
        targetValue = if (isSelected) ObsidianVoid else TextSecondary,
        label = "tab_content_color"
    )

    Row(
        modifier = Modifier
            .testTag(testTag)
            .height(48.dp)
            .clip(CircleShape)
            .background(backgroundColor)
            .clickable(onClick = onClick)
            .padding(horizontal = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center
    ) {
        Icon(
            imageVector = icon,
            contentDescription = title,
            tint = contentColor,
            modifier = Modifier.size(17.dp)
        )
        if (isSelected) {
            Spacer(modifier = Modifier.width(6.dp))
            Text(
                text = title,
                style = MaterialTheme.typography.labelMedium.copy(
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.3.sp
                ),
                color = contentColor
            )
        }
    }
}
