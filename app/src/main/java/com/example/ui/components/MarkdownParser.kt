package com.example.ui.components

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.sp

enum class TableCellAlign {
    LEFT,
    CENTER,
    RIGHT
}

sealed interface MarkdownBlock {
    data class Heading(val level: Int, val text: String) : MarkdownBlock
    data class Paragraph(val text: String) : MarkdownBlock
    data class CodeBlock(val language: String, val code: String) : MarkdownBlock
    data class Blockquote(val children: List<MarkdownBlock>) : MarkdownBlock
    data class Table(
        val headers: List<String>,
        val alignments: List<TableCellAlign>,
        val rows: List<List<String>>
    ) : MarkdownBlock

    data class BulletList(val items: List<MarkdownListItem>) : MarkdownBlock
    data class OrderedList(val items: List<MarkdownListItem>) : MarkdownBlock
    data object HorizontalRule : MarkdownBlock
}

data class MarkdownListItem(
    val marker: String,
    val indentLevel: Int,
    val text: String,
    val checked: Boolean? = null
)

private val ATX_HEADING_REGEX = Regex("""^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$""")
private val SETEXT_H1_REGEX = Regex("""^\s{0,3}=+\s*$""")
private val SETEXT_H2_REGEX = Regex("""^\s{0,3}-+\s*$""")
private val HR_REGEX = Regex("""^\s{0,3}(?:([-*_])(?:\s*\1){2,}|—{2,})\s*$""")
private val FENCE_START_REGEX = Regex("""^\s{0,3}(`{3,}|~{3,})(.*)$""")
private val BLOCKQUOTE_REGEX = Regex("""^\s{0,3}>\s?(.*)$""")
private val BULLET_REGEX = Regex("""^(\s*)([-*+])\s+(.*)$""")
private val ORDERED_REGEX = Regex("""^(\s*)(\d{1,9})[.)]\s+(.*)$""")
private val TASK_PREFIX_REGEX = Regex("""^\[([ xX])\]\s+(.*)$""")
private val TABLE_DELIM_CELL_REGEX = Regex("""^:?-{2,}:?$""")

fun parseMarkdownBlocks(rawMarkdown: String): List<MarkdownBlock> {
    val lines = rawMarkdown
        .replace("\r\n", "\n")
        .replace('\r', '\n')
        .lines()

    val blocks = mutableListOf<MarkdownBlock>()
    var i = 0

    while (i < lines.size) {
        val line = lines[i]
        val trimmed = line.trim()

        if (trimmed.isEmpty()) {
            i++
            continue
        }

        // 1. Fenced code block (``` or ~~~)
        val fenceMatch = FENCE_START_REGEX.matchEntire(line)
        if (fenceMatch != null) {
            val fence = fenceMatch.groupValues[1]
            val fenceChar = fence.first()
            val fenceLen = fence.length
            val lang = fenceMatch.groupValues[2].trim().substringBefore(' ').trim()
            val codeLines = mutableListOf<String>()
            i++
            while (i < lines.size) {
                val closeTrim = lines[i].trim()
                if (closeTrim.length >= fenceLen &&
                    closeTrim.all { it == fenceChar }
                ) {
                    i++
                    break
                }
                codeLines.add(lines[i])
                i++
            }
            blocks.add(MarkdownBlock.CodeBlock(language = lang, code = codeLines.joinToString("\n")))
            continue
        }

        // 2. ATX Heading (# .. ######)
        val headingMatch = ATX_HEADING_REGEX.matchEntire(line)
        if (headingMatch != null) {
            blocks.add(
                MarkdownBlock.Heading(
                    level = headingMatch.groupValues[1].length.coerceIn(1, 6),
                    text = headingMatch.groupValues[2].trim()
                )
            )
            i++
            continue
        }

        // 3. Horizontal Rule (---, ***, ___)
        if (HR_REGEX.matches(line)) {
            blocks.add(MarkdownBlock.HorizontalRule)
            i++
            continue
        }

        // 4. Table (Header row + | --- | delimiter row)
        if (i + 1 < lines.size && looksLikeTableRow(line)) {
            val delimAlignments = parseTableDelimiterRow(lines[i + 1])
            if (delimAlignments != null) {
                val headers = splitTableCells(line)
                val colCount = maxOf(headers.size, delimAlignments.size)
                val normalizedHeaders = normalizeRow(headers, colCount)
                val normalizedAlign = List(colCount) { idx ->
                    delimAlignments.getOrElse(idx) { TableCellAlign.LEFT }
                }
                val rows = mutableListOf<List<String>>()
                i += 2
                while (i < lines.size) {
                    val rowLine = lines[i]
                    if (rowLine.isBlank() ||
                        !looksLikeTableRow(rowLine) ||
                        ATX_HEADING_REGEX.matches(rowLine) ||
                        FENCE_START_REGEX.matches(rowLine) ||
                        BLOCKQUOTE_REGEX.matches(rowLine) ||
                        HR_REGEX.matches(rowLine)
                    ) {
                        break
                    }
                    rows.add(normalizeRow(splitTableCells(rowLine), colCount))
                    i++
                }
                blocks.add(
                    MarkdownBlock.Table(
                        headers = normalizedHeaders,
                        alignments = normalizedAlign,
                        rows = rows
                    )
                )
                continue
            }
        }

        // 5. Blockquote (> ...)
        if (BLOCKQUOTE_REGEX.matches(line)) {
            val quoteLines = mutableListOf<String>()
            while (i < lines.size) {
                val qm = BLOCKQUOTE_REGEX.matchEntire(lines[i])
                if (qm != null) {
                    quoteLines.add(qm.groupValues[1])
                    i++
                } else if (lines[i].isNotBlank() && quoteLines.isNotEmpty() &&
                    !ATX_HEADING_REGEX.matches(lines[i]) &&
                    !FENCE_START_REGEX.matches(lines[i]) &&
                    !HR_REGEX.matches(lines[i]) &&
                    !BULLET_REGEX.matches(lines[i]) &&
                    !ORDERED_REGEX.matches(lines[i])
                ) {
                    // Lazy blockquote continuation line
                    quoteLines.add(lines[i].trimStart())
                    i++
                } else {
                    break
                }
            }
            val innerBlocks = parseMarkdownBlocks(quoteLines.joinToString("\n"))
            blocks.add(MarkdownBlock.Blockquote(innerBlocks))
            continue
        }

        // 6. Unordered / Task List
        if (BULLET_REGEX.matches(line)) {
            val items = mutableListOf<MarkdownListItem>()
            while (i < lines.size) {
                val bm = BULLET_REGEX.matchEntire(lines[i]) ?: break
                val indent = (bm.groupValues[1].replace("\t", "    ").length / 2).coerceIn(0, 4)
                var body = bm.groupValues[3].trim()
                val taskMatch = TASK_PREFIX_REGEX.matchEntire(body)
                val checked = if (taskMatch != null) {
                    body = taskMatch.groupValues[2].trim()
                    taskMatch.groupValues[1].equals("x", ignoreCase = true)
                } else {
                    null
                }
                val itemLines = mutableListOf(body)
                i++
                while (i < lines.size) {
                    val next = lines[i]
                    if (next.isBlank() ||
                        BULLET_REGEX.matches(next) ||
                        ORDERED_REGEX.matches(next) ||
                        ATX_HEADING_REGEX.matches(next) ||
                        FENCE_START_REGEX.matches(next) ||
                        BLOCKQUOTE_REGEX.matches(next) ||
                        HR_REGEX.matches(next)
                    ) {
                        break
                    }
                    if (next.startsWith("  ") || next.startsWith("\t")) {
                        itemLines.add(next.trim())
                        i++
                    } else {
                        break
                    }
                }
                items.add(
                    MarkdownListItem(
                        marker = "•",
                        indentLevel = indent,
                        text = itemLines.joinToString(" "),
                        checked = checked
                    )
                )
            }
            blocks.add(MarkdownBlock.BulletList(items))
            continue
        }

        // 7. Ordered List
        if (ORDERED_REGEX.matches(line)) {
            val items = mutableListOf<MarkdownListItem>()
            while (i < lines.size) {
                val om = ORDERED_REGEX.matchEntire(lines[i]) ?: break
                val indent = (om.groupValues[1].replace("\t", "    ").length / 2).coerceIn(0, 4)
                val num = om.groupValues[2]
                val itemLines = mutableListOf(om.groupValues[3].trim())
                i++
                while (i < lines.size) {
                    val next = lines[i]
                    if (next.isBlank() ||
                        ORDERED_REGEX.matches(next) ||
                        BULLET_REGEX.matches(next) ||
                        ATX_HEADING_REGEX.matches(next) ||
                        FENCE_START_REGEX.matches(next) ||
                        BLOCKQUOTE_REGEX.matches(next) ||
                        HR_REGEX.matches(next)
                    ) {
                        break
                    }
                    if (next.startsWith("  ") || next.startsWith("\t")) {
                        itemLines.add(next.trim())
                        i++
                    } else {
                        break
                    }
                }
                items.add(
                    MarkdownListItem(
                        marker = "$num.",
                        indentLevel = indent,
                        text = itemLines.joinToString(" "),
                        checked = null
                    )
                )
            }
            blocks.add(MarkdownBlock.OrderedList(items))
            continue
        }

        // 8. Setext Heading (single line followed by === or ---)
        if (i + 1 < lines.size) {
            val nextLine = lines[i + 1]
            if (SETEXT_H1_REGEX.matches(nextLine)) {
                blocks.add(MarkdownBlock.Heading(level = 1, text = trimmed))
                i += 2
                continue
            } else if (SETEXT_H2_REGEX.matches(nextLine) && !HR_REGEX.matches(nextLine)) {
                blocks.add(MarkdownBlock.Heading(level = 2, text = trimmed))
                i += 2
                continue
            } else if (SETEXT_H2_REGEX.matches(nextLine) && trimmed.isNotEmpty() && !trimmed.startsWith("-")) {
                blocks.add(MarkdownBlock.Heading(level = 2, text = trimmed))
                i += 2
                continue
            }
        }

        // 9. Paragraph (collect contiguous plain lines until next block boundary)
        val paraLines = mutableListOf<String>()
        while (i < lines.size) {
            val cur = lines[i]
            if (cur.isBlank()) break
            if (paraLines.isNotEmpty() && (
                    ATX_HEADING_REGEX.matches(cur) ||
                        FENCE_START_REGEX.matches(cur) ||
                        HR_REGEX.matches(cur) ||
                        BLOCKQUOTE_REGEX.matches(cur) ||
                        BULLET_REGEX.matches(cur) ||
                        ORDERED_REGEX.matches(cur) ||
                        (i + 1 < lines.size && looksLikeTableRow(cur) && parseTableDelimiterRow(lines[i + 1]) != null)
                    )
            ) {
                break
            }
            paraLines.add(cur)
            i++
        }
        val joinedPara = joinParagraphLines(paraLines)
        if (joinedPara.isNotBlank()) {
            blocks.add(MarkdownBlock.Paragraph(joinedPara))
        }
    }

    return blocks
}

private fun joinParagraphLines(lines: List<String>): String {
    if (lines.isEmpty()) return ""
    val sb = StringBuilder()
    lines.forEachIndexed { idx, raw ->
        val hardBreak = raw.endsWith("  ") || raw.endsWith("\\")
        val cleaned = if (raw.endsWith("\\")) raw.dropLast(1).trimEnd() else raw.trim()
        if (idx > 0) {
            val prevHard = lines[idx - 1].endsWith("  ") || lines[idx - 1].endsWith("\\")
            sb.append(if (prevHard) "\n" else " ")
        }
        sb.append(cleaned)
        if (hardBreak && idx == lines.lastIndex) {
            // Trailing line break ignored at end of paragraph
        }
    }
    return sb.toString()
}

private fun looksLikeTableRow(line: String): Boolean {
    val t = line.trim()
    return t.contains('|') && t.count { it == '|' } >= 1
}

private fun splitTableCells(line: String): List<String> {
    var s = line.trim()
    if (s.startsWith("|")) s = s.substring(1)
    if (s.endsWith("|") && !s.endsWith("\\|")) s = s.dropLast(1)

    val cells = mutableListOf<String>()
    val current = StringBuilder()
    var i = 0
    while (i < s.length) {
        val ch = s[i]
        if (ch == '\\' && i + 1 < s.length && s[i + 1] == '|') {
            current.append('|')
            i += 2
        } else if (ch == '|') {
            cells.add(current.toString().trim())
            current.setLength(0)
            i++
        } else {
            current.append(ch)
            i++
        }
    }
    cells.add(current.toString().trim())
    return cells
}

private fun parseTableDelimiterRow(line: String): List<TableCellAlign>? {
    if (!looksLikeTableRow(line)) return null
    val cells = splitTableCells(line)
    if (cells.isEmpty()) return null
    val alignments = mutableListOf<TableCellAlign>()
    for (cell in cells) {
        val c = cell.trim()
        if (!TABLE_DELIM_CELL_REGEX.matches(c)) return null
        val leftColon = c.startsWith(":")
        val rightColon = c.endsWith(":")
        alignments.add(
            when {
                leftColon && rightColon -> TableCellAlign.CENTER
                rightColon -> TableCellAlign.RIGHT
                else -> TableCellAlign.LEFT
            }
        )
    }
    return alignments
}

private fun normalizeRow(cells: List<String>, colCount: Int): List<String> {
    return if (cells.size >= colCount) {
        cells.take(colCount)
    } else {
        cells + List(colCount - cells.size) { "" }
    }
}

fun parseInlineMarkdown(
    rawText: String,
    codeBgColor: Color,
    codeTextColor: Color,
    linkColor: Color,
    boldColor: Color? = null,
    codeFontFamily: FontFamily = FontFamily.Monospace,
    codeFontSizeSp: Float = 11f
): AnnotatedString {
    val text = rawText
        .replace("<br/>", "\n", ignoreCase = true)
        .replace("<br />", "\n", ignoreCase = true)
        .replace("<br>", "\n", ignoreCase = true)

    return buildAnnotatedString {
        appendInlineSpan(
            text = text,
            start = 0,
            end = text.length,
            codeBgColor = codeBgColor,
            codeTextColor = codeTextColor,
            linkColor = linkColor,
            boldColor = boldColor,
            codeFontFamily = codeFontFamily,
            codeFontSizeSp = codeFontSizeSp
        )
    }
}

private fun AnnotatedString.Builder.appendInlineSpan(
    text: String,
    start: Int,
    end: Int,
    codeBgColor: Color,
    codeTextColor: Color,
    linkColor: Color,
    boldColor: Color?,
    codeFontFamily: FontFamily,
    codeFontSizeSp: Float
) {
    var i = start
    while (i < end) {
        val ch = text[i]

        // 1. Escaped character
        if (ch == '\\' && i + 1 < end && text[i + 1] in "\\`*_{}[]()#+-.!|~") {
            append(text[i + 1])
            i += 2
            continue
        }

        // 2. Inline code (`...` or ``...``)
        if (ch == '`') {
            var tickCount = 0
            while (i + tickCount < end && text[i + tickCount] == '`') tickCount++
            val marker = "`".repeat(tickCount)
            val closeIdx = text.indexOf(marker, startIndex = i + tickCount)
            if (closeIdx in (i + tickCount) until end) {
                val codeContent = text.substring(i + tickCount, closeIdx).trim()
                pushStyle(
                    SpanStyle(
                        fontFamily = codeFontFamily,
                        fontSize = codeFontSizeSp.sp,
                        color = codeTextColor,
                        background = codeBgColor
                    )
                )
                append(" $codeContent ")
                pop()
                i = closeIdx + tickCount
                continue
            }
        }

        // 3. Markdown Link [label](url)
        if (ch == '[') {
            val closeBracket = findMatchingBracket(text, i, end)
            if (closeBracket != -1 && closeBracket + 1 < end && text[closeBracket + 1] == '(') {
                val closeParen = text.indexOf(')', startIndex = closeBracket + 2)
                if (closeParen in (closeBracket + 2) until end) {
                    val urlRaw = text.substring(closeBracket + 2, closeParen).trim()
                    val safeUrl = urlRaw.substringBefore(' ').trim()
                    if (safeUrl.startsWith("http://", ignoreCase = true) ||
                        safeUrl.startsWith("https://", ignoreCase = true)
                    ) {
                        val linkAnnotation = LinkAnnotation.Url(
                            url = safeUrl,
                            styles = TextLinkStyles(
                                style = SpanStyle(
                                    color = linkColor,
                                    textDecoration = TextDecoration.Underline,
                                    fontWeight = FontWeight.Medium
                                )
                            )
                        )
                        pushLink(linkAnnotation)
                        appendInlineSpan(
                            text = text,
                            start = i + 1,
                            end = closeBracket,
                            codeBgColor = codeBgColor,
                            codeTextColor = codeTextColor,
                            linkColor = linkColor,
                            boldColor = boldColor,
                            codeFontFamily = codeFontFamily,
                            codeFontSizeSp = codeFontSizeSp
                        )
                        pop()
                        i = closeParen + 1
                        continue
                    }
                }
            }
        }

        // 4. Strikethrough (~~text~~)
        if (ch == '~' && i + 1 < end && text[i + 1] == '~') {
            val closeIdx = text.indexOf("~~", startIndex = i + 2)
            if (closeIdx in (i + 2) until end) {
                pushStyle(SpanStyle(textDecoration = TextDecoration.LineThrough))
                appendInlineSpan(
                    text = text,
                    start = i + 2,
                    end = closeIdx,
                    codeBgColor = codeBgColor,
                    codeTextColor = codeTextColor,
                    linkColor = linkColor,
                    boldColor = boldColor,
                    codeFontFamily = codeFontFamily,
                    codeFontSizeSp = codeFontSizeSp
                )
                pop()
                i = closeIdx + 2
                continue
            }
        }

        // 5. Bold + Italic (***text*** or ___text___)
        if ((ch == '*' || ch == '_') && i + 2 < end && text[i + 1] == ch && text[i + 2] == ch) {
            val delim = "$ch$ch$ch"
            val closeIdx = findClosingDelimiter(text, delim, i + 3, end, wordBoundaryCheck = ch == '_')
            if (closeIdx != -1) {
                pushStyle(
                    SpanStyle(
                        fontWeight = FontWeight.Bold,
                        fontStyle = FontStyle.Italic,
                        color = boldColor ?: Color.Unspecified
                    )
                )
                appendInlineSpan(
                    text = text,
                    start = i + 3,
                    end = closeIdx,
                    codeBgColor = codeBgColor,
                    codeTextColor = codeTextColor,
                    linkColor = linkColor,
                    boldColor = boldColor,
                    codeFontFamily = codeFontFamily,
                    codeFontSizeSp = codeFontSizeSp
                )
                pop()
                i = closeIdx + 3
                continue
            }
        }

        // 6. Bold (**text** or __text__)
        if ((ch == '*' || ch == '_') && i + 1 < end && text[i + 1] == ch) {
            val delim = "$ch$ch"
            val closeIdx = findClosingDelimiter(text, delim, i + 2, end, wordBoundaryCheck = ch == '_')
            if (closeIdx != -1) {
                pushStyle(
                    SpanStyle(
                        fontWeight = FontWeight.Bold,
                        color = boldColor ?: Color.Unspecified
                    )
                )
                appendInlineSpan(
                    text = text,
                    start = i + 2,
                    end = closeIdx,
                    codeBgColor = codeBgColor,
                    codeTextColor = codeTextColor,
                    linkColor = linkColor,
                    boldColor = boldColor,
                    codeFontFamily = codeFontFamily,
                    codeFontSizeSp = codeFontSizeSp
                )
                pop()
                i = closeIdx + 2
                continue
            }
        }

        // 7. Italic (*text* or _text_)
        if (ch == '*' || ch == '_') {
            val prevIsWord = i > start && text[i - 1].isLetterOrDigit()
            val nextIsSpace = i + 1 >= end || text[i + 1].isWhitespace()
            if (!(ch == '_' && prevIsWord) && !nextIsSpace) {
                val delim = ch.toString()
                val closeIdx = findClosingDelimiter(text, delim, i + 1, end, wordBoundaryCheck = ch == '_')
                if (closeIdx != -1 && closeIdx > i + 1) {
                    pushStyle(SpanStyle(fontStyle = FontStyle.Italic))
                    appendInlineSpan(
                        text = text,
                        start = i + 1,
                        end = closeIdx,
                        codeBgColor = codeBgColor,
                        codeTextColor = codeTextColor,
                        linkColor = linkColor,
                        boldColor = boldColor,
                        codeFontFamily = codeFontFamily,
                        codeFontSizeSp = codeFontSizeSp
                    )
                    pop()
                    i = closeIdx + 1
                    continue
                }
            }
        }

        append(ch)
        i++
    }
}

private fun findMatchingBracket(text: String, openIdx: Int, end: Int): Int {
    var depth = 0
    var i = openIdx
    while (i < end) {
        when (text[i]) {
            '\\' -> i += 2
            '[' -> {
                depth++
                i++
            }
            ']' -> {
                depth--
                if (depth == 0) return i
                i++
            }
            else -> i++
        }
    }
    return -1
}

private fun findClosingDelimiter(
    text: String,
    delim: String,
    searchStart: Int,
    end: Int,
    wordBoundaryCheck: Boolean
): Int {
    var idx = searchStart
    while (idx < end) {
        val found = text.indexOf(delim, startIndex = idx)
        if (found == -1 || found + delim.length > end) return -1
        if (found > searchStart && text[found - 1] == '\\') {
            idx = found + 1
            continue
        }
        val charBefore = text[found - 1]
        val afterIdx = found + delim.length
        val charAfterIsWord = afterIdx < end && text[afterIdx].isLetterOrDigit()
        if (charBefore.isWhitespace()) {
            idx = found + 1
            continue
        }
        if (wordBoundaryCheck && charAfterIsWord) {
            idx = found + 1
            continue
        }
        return found
    }
    return -1
}
