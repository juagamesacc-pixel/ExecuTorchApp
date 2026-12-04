package com.example.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckBox
import androidx.compose.material.icons.filled.CheckBoxOutlineBlank
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.ui.theme.AmberXNNPACK
import com.example.ui.theme.CyanVulkan
import com.example.ui.theme.EmeraldValid
import com.example.ui.theme.InterFontFamily
import com.example.ui.theme.JetBrainsMonoFontFamily
import com.example.ui.theme.ObsidianBorder
import com.example.ui.theme.ObsidianElevated
import com.example.ui.theme.ObsidianSubtle
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.ObsidianVoid
import com.example.ui.theme.PurpleTorch
import com.example.ui.theme.SpaceGroteskFontFamily
import com.example.ui.theme.TextMuted
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary

@Composable
fun MarkdownMessageContent(
    markdown: String,
    onCopyCode: (String) -> Unit,
    modifier: Modifier = Modifier,
    baseTextColor: Color = TextPrimary
) {
    val blocks = remember(markdown) { parseMarkdownBlocks(markdown) }
    SelectionContainer(modifier = modifier) {
        MarkdownBlockColumn(
            blocks = blocks,
            onCopyCode = onCopyCode,
            baseTextColor = baseTextColor,
            modifier = Modifier.fillMaxWidth()
        )
    }
}

@Composable
private fun MarkdownBlockColumn(
    blocks: List<MarkdownBlock>,
    onCopyCode: (String) -> Unit,
    baseTextColor: Color,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.spacedBy(7.dp)
    ) {
        blocks.forEach { block ->
            when (block) {
                is MarkdownBlock.Heading -> MarkdownHeadingView(
                    block = block,
                    onCopyCode = onCopyCode
                )
                is MarkdownBlock.Paragraph -> MarkdownParagraphView(
                    text = block.text,
                    textColor = baseTextColor
                )
                is MarkdownBlock.CodeBlock -> MarkdownCodeBlockView(
                    block = block,
                    onCopyCode = onCopyCode
                )
                is MarkdownBlock.Blockquote -> MarkdownBlockquoteView(
                    block = block,
                    onCopyCode = onCopyCode
                )
                is MarkdownBlock.Table -> MarkdownTableView(block = block)
                is MarkdownBlock.BulletList -> MarkdownListView(
                    items = block.items,
                    ordered = false,
                    textColor = baseTextColor
                )
                is MarkdownBlock.OrderedList -> MarkdownListView(
                    items = block.items,
                    ordered = true,
                    textColor = baseTextColor
                )
                MarkdownBlock.HorizontalRule -> {
                    HorizontalDivider(
                        modifier = Modifier.padding(vertical = 3.dp),
                        thickness = 1.dp,
                        color = ObsidianBorder
                    )
                }
            }
        }
    }
}

@Composable
private fun MarkdownHeadingView(
    block: MarkdownBlock.Heading,
    @Suppress("UNUSED_PARAMETER") onCopyCode: (String) -> Unit
) {
    val (style, color, showDivider) = when (block.level) {
        1 -> Triple(
            TextStyle(
                fontFamily = SpaceGroteskFontFamily,
                fontWeight = FontWeight.Bold,
                fontSize = 18.sp,
                lineHeight = 24.sp
            ),
            TextPrimary,
            true
        )
        2 -> Triple(
            TextStyle(
                fontFamily = SpaceGroteskFontFamily,
                fontWeight = FontWeight.SemiBold,
                fontSize = 16.sp,
                lineHeight = 22.sp
            ),
            CyanVulkan,
            true
        )
        3 -> Triple(
            TextStyle(
                fontFamily = SpaceGroteskFontFamily,
                fontWeight = FontWeight.SemiBold,
                fontSize = 14.5.sp,
                lineHeight = 20.sp
            ),
            TextPrimary,
            false
        )
        4 -> Triple(
            TextStyle(
                fontFamily = InterFontFamily,
                fontWeight = FontWeight.SemiBold,
                fontSize = 13.5.sp,
                lineHeight = 18.sp
            ),
            PurpleTorch,
            false
        )
        5 -> Triple(
            TextStyle(
                fontFamily = InterFontFamily,
                fontWeight = FontWeight.SemiBold,
                fontSize = 12.5.sp,
                lineHeight = 17.sp
            ),
            TextSecondary,
            false
        )
        else -> Triple(
            TextStyle(
                fontFamily = JetBrainsMonoFontFamily,
                fontWeight = FontWeight.Medium,
                fontSize = 11.5.sp,
                lineHeight = 16.sp
            ),
            TextMuted,
            false
        )
    }

    val annotated = remember(block.text, color) {
        parseInlineMarkdown(
            rawText = block.text,
            codeBgColor = ObsidianVoid,
            codeTextColor = CyanVulkan,
            linkColor = CyanVulkan,
            boldColor = color,
            codeFontFamily = JetBrainsMonoFontFamily
        )
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 2.dp),
        verticalArrangement = Arrangement.spacedBy(3.dp)
    ) {
        Text(
            text = annotated,
            style = style,
            color = color
        )
        if (showDivider) {
            HorizontalDivider(
                thickness = 1.dp,
                color = if (block.level == 1) ObsidianSubtle else ObsidianBorder
            )
        }
    }
}

@Composable
private fun MarkdownParagraphView(
    text: String,
    textColor: Color
) {
    val annotated = remember(text, textColor) {
        parseInlineMarkdown(
            rawText = text,
            codeBgColor = ObsidianVoid,
            codeTextColor = CyanVulkan,
            linkColor = CyanVulkan,
            boldColor = TextPrimary,
            codeFontFamily = JetBrainsMonoFontFamily
        )
    }
    Text(
        text = annotated,
        style = MaterialTheme.typography.bodyMedium.copy(
            fontFamily = InterFontFamily,
            fontSize = 12.5.sp,
            lineHeight = 18.sp
        ),
        color = textColor
    )
}

@Composable
private fun MarkdownCodeBlockView(
    block: MarkdownBlock.CodeBlock,
    onCopyCode: (String) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(ObsidianVoid)
            .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(ObsidianSurface)
                .padding(horizontal = 8.dp, vertical = 5.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    imageVector = Icons.Default.Code,
                    contentDescription = null,
                    tint = AmberXNNPACK,
                    modifier = Modifier.size(13.dp)
                )
                Spacer(modifier = Modifier.width(5.dp))
                Text(
                    text = block.language.ifBlank { "code" },
                    style = MaterialTheme.typography.labelSmall,
                    color = AmberXNNPACK,
                    fontFamily = JetBrainsMonoFontFamily
                )
            }
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(5.dp))
                    .background(ObsidianElevated)
                    .clickable { onCopyCode(block.code) }
                    .padding(horizontal = 7.dp, vertical = 3.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(
                    imageVector = Icons.Default.ContentCopy,
                    contentDescription = "Copy Code",
                    tint = TextSecondary,
                    modifier = Modifier.size(12.dp)
                )
                Spacer(modifier = Modifier.width(4.dp))
                Text(
                    text = "Copy",
                    style = MaterialTheme.typography.labelSmall,
                    color = TextSecondary,
                    fontSize = 10.sp
                )
            }
        }
        HorizontalDivider(thickness = 1.dp, color = ObsidianBorder)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 10.dp, vertical = 8.dp)
        ) {
            Text(
                text = block.code,
                style = TextStyle(
                    fontFamily = JetBrainsMonoFontFamily,
                    fontSize = 11.sp,
                    lineHeight = 16.sp,
                    color = TextPrimary
                )
            )
        }
    }
}

@Composable
private fun MarkdownBlockquoteView(
    block: MarkdownBlock.Blockquote,
    onCopyCode: (String) -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(IntrinsicSize.Min)
            .clip(RoundedCornerShape(8.dp))
            .background(PurpleTorch.copy(alpha = 0.08f))
            .border(1.dp, PurpleTorch.copy(alpha = 0.25f), RoundedCornerShape(8.dp))
            .padding(end = 10.dp, top = 7.dp, bottom = 7.dp)
    ) {
        Box(
            modifier = Modifier
                .width(3.5.dp)
                .fillMaxHeight()
                .background(PurpleTorch)
        )
        Spacer(modifier = Modifier.width(9.dp))
        MarkdownBlockColumn(
            blocks = block.children,
            onCopyCode = onCopyCode,
            baseTextColor = TextSecondary,
            modifier = Modifier.weight(1f)
        )
    }
}

@Composable
private fun MarkdownListView(
    items: List<MarkdownListItem>,
    ordered: Boolean,
    textColor: Color
) {
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        items.forEach { item ->
            val indentDp: Dp = (item.indentLevel * 12).dp
            val annotated = remember(item.text, textColor) {
                parseInlineMarkdown(
                    rawText = item.text,
                    codeBgColor = ObsidianVoid,
                    codeTextColor = CyanVulkan,
                    linkColor = CyanVulkan,
                    boldColor = TextPrimary,
                    codeFontFamily = JetBrainsMonoFontFamily
                )
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = indentDp),
                verticalAlignment = Alignment.Top
            ) {
                when {
                    item.checked != null -> {
                        Icon(
                            imageVector = if (item.checked) Icons.Default.CheckBox else Icons.Default.CheckBoxOutlineBlank,
                            contentDescription = if (item.checked) "Checked" else "Unchecked",
                            tint = if (item.checked) EmeraldValid else TextMuted,
                            modifier = Modifier
                                .padding(top = 2.dp, end = 6.dp)
                                .size(14.dp)
                        )
                    }
                    ordered -> {
                        Text(
                            text = item.marker,
                            style = TextStyle(
                                fontFamily = JetBrainsMonoFontFamily,
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 11.5.sp,
                                lineHeight = 18.sp,
                                color = PurpleTorch
                            ),
                            modifier = Modifier.padding(end = 6.dp)
                        )
                    }
                    else -> {
                        Text(
                            text = if (item.indentLevel % 2 == 0) "•" else "◦",
                            style = TextStyle(
                                fontWeight = FontWeight.Bold,
                                fontSize = 13.sp,
                                lineHeight = 18.sp,
                                color = CyanVulkan
                            ),
                            modifier = Modifier.padding(end = 7.dp)
                        )
                    }
                }
                Text(
                    text = annotated,
                    style = MaterialTheme.typography.bodyMedium.copy(
                        fontFamily = InterFontFamily,
                        fontSize = 12.5.sp,
                        lineHeight = 18.sp
                    ),
                    color = textColor,
                    modifier = Modifier.weight(1f)
                )
            }
        }
    }
}

@Composable
private fun MarkdownTableView(block: MarkdownBlock.Table) {
    val colCount = block.headers.size
    if (colCount == 0) return

    val colWidths: List<Dp> = remember(block) {
        List(colCount) { colIdx ->
            val maxChars = maxOf(
                block.headers.getOrNull(colIdx)?.length ?: 0,
                block.rows.maxOfOrNull { row -> row.getOrNull(colIdx)?.length ?: 0 } ?: 0
            )
            // Compute balanced column width so multi-column tables scroll horizontally without squishing
            (maxChars * 7 + 26).coerceIn(84, 210).dp
        }
    }

    val totalTableWidth: Dp = remember(colWidths) {
        var sum = 0.dp
        colWidths.forEach { w -> sum += w }
        if (colCount > 1) sum += ((colCount - 1).dp)
        sum
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(ObsidianVoid)
            .border(1.dp, ObsidianBorder, RoundedCornerShape(8.dp))
            .horizontalScroll(rememberScrollState())
    ) {
        Column(modifier = Modifier.width(totalTableWidth)) {
            // Header Row
            Row(
                modifier = Modifier
                    .background(ObsidianElevated)
                    .height(IntrinsicSize.Min)
            ) {
                block.headers.forEachIndexed { colIdx, headerText ->
                    val align = block.alignments.getOrElse(colIdx) { TableCellAlign.LEFT }
                    val annotatedHeader = remember(headerText) {
                        parseInlineMarkdown(
                            rawText = headerText,
                            codeBgColor = ObsidianSurface,
                            codeTextColor = AmberXNNPACK,
                            linkColor = CyanVulkan,
                            boldColor = CyanVulkan,
                            codeFontFamily = JetBrainsMonoFontFamily
                        )
                    }
                    Box(
                        modifier = Modifier
                            .width(colWidths[colIdx])
                            .fillMaxHeight()
                            .padding(horizontal = 9.dp, vertical = 7.dp),
                        contentAlignment = align.toBoxAlignment()
                    ) {
                        Text(
                            text = annotatedHeader,
                            style = TextStyle(
                                fontFamily = SpaceGroteskFontFamily,
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 11.5.sp,
                                lineHeight = 15.sp,
                                color = CyanVulkan
                            ),
                            textAlign = align.toTextAlign()
                        )
                    }
                    if (colIdx < colCount - 1) {
                        Box(
                            modifier = Modifier
                                .width(1.dp)
                                .fillMaxHeight()
                                .background(ObsidianBorder)
                        )
                    }
                }
            }

            HorizontalDivider(thickness = 1.dp, color = ObsidianBorder)

            // Body Rows
            block.rows.forEachIndexed { rowIdx, rowCells ->
                val rowBg = if (rowIdx % 2 == 0) ObsidianVoid else ObsidianSurface.copy(alpha = 0.55f)
                Row(
                    modifier = Modifier
                        .background(rowBg)
                        .height(IntrinsicSize.Min)
                ) {
                    rowCells.forEachIndexed { colIdx, cellText ->
                        val align = block.alignments.getOrElse(colIdx) { TableCellAlign.LEFT }
                        val annotatedCell = remember(cellText) {
                            parseInlineMarkdown(
                                rawText = cellText,
                                codeBgColor = ObsidianElevated,
                                codeTextColor = CyanVulkan,
                                linkColor = CyanVulkan,
                                boldColor = TextPrimary,
                                codeFontFamily = JetBrainsMonoFontFamily
                            )
                        }
                        Box(
                            modifier = Modifier
                                .width(colWidths[colIdx])
                                .fillMaxHeight()
                                .padding(horizontal = 9.dp, vertical = 6.dp),
                            contentAlignment = align.toBoxAlignment()
                        ) {
                            Text(
                                text = annotatedCell,
                                style = TextStyle(
                                    fontFamily = InterFontFamily,
                                    fontSize = 11.5.sp,
                                    lineHeight = 16.sp,
                                    color = TextPrimary
                                ),
                                textAlign = align.toTextAlign()
                            )
                        }
                        if (colIdx < colCount - 1) {
                            Box(
                                modifier = Modifier
                                    .width(1.dp)
                                    .fillMaxHeight()
                                    .background(ObsidianBorder.copy(alpha = 0.7f))
                            )
                        }
                    }
                }
                if (rowIdx < block.rows.lastIndex) {
                    HorizontalDivider(thickness = 0.5.dp, color = ObsidianBorder.copy(alpha = 0.7f))
                }
            }
        }
    }
}

private fun TableCellAlign.toTextAlign(): TextAlign = when (this) {
    TableCellAlign.LEFT -> TextAlign.Start
    TableCellAlign.CENTER -> TextAlign.Center
    TableCellAlign.RIGHT -> TextAlign.End
}

private fun TableCellAlign.toBoxAlignment(): Alignment = when (this) {
    TableCellAlign.LEFT -> Alignment.CenterStart
    TableCellAlign.CENTER -> Alignment.Center
    TableCellAlign.RIGHT -> Alignment.CenterEnd
}
