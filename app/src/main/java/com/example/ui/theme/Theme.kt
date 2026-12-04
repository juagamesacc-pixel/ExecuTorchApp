package com.example.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable

private val ObsidianColorScheme = darkColorScheme(
    primary = CyanVulkan,
    onPrimary = ObsidianVoid,
    primaryContainer = CyanVulkanDark,
    onPrimaryContainer = TextPrimary,
    secondary = AmberXNNPACK,
    onSecondary = ObsidianVoid,
    secondaryContainer = AmberXNNPACKDark,
    onSecondaryContainer = TextPrimary,
    tertiary = EmeraldValid,
    onTertiary = ObsidianVoid,
    background = ObsidianVoid,
    onBackground = TextPrimary,
    surface = ObsidianSurface,
    onSurface = TextPrimary,
    surfaceVariant = ObsidianElevated,
    onSurfaceVariant = TextSecondary,
    outline = ObsidianBorder,
    outlineVariant = ObsidianSubtle,
    error = CrimsonAlert,
    onError = TextPrimary
)

@Composable
fun ExecuLabTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = ObsidianColorScheme,
        typography = AppTypography,
        content = content
    )
}
