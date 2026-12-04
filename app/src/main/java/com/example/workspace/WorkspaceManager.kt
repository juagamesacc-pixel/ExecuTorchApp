package com.example.workspace

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.util.Log
import androidx.core.content.ContextCompat
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.OutputStream

enum class WorkspaceFolder(val dirName: String, val displayName: String, val defaultExt: String) {
    MODELS("models", "Models", ".pte"),
    DATASETS("datasets", "Datasets", ".csv"),
    CONFIGS("configs", "Configs", ".json"),
    CHECKPOINTS("checkpoints", "Checkpoints", ".pte"),
    SCRIPTS("scripts", "Scripts", ".py"),
    REPORTS("reports", "Reports", ".md")
}

data class WorkspaceProject(
    val name: String,
    val dir: File,
    val lastModified: Long
)

data class WorkspaceFile(
    val name: String,
    val projectName: String,
    val folder: WorkspaceFolder,
    val file: File,
    val sizeBytes: Long,
    val lastModified: Long
) {
    val isModelContainer: Boolean
        get() = name.endsWith(".pte", ignoreCase = true) ||
            name.endsWith(".bin", ignoreCase = true) ||
            name.endsWith(".pt", ignoreCase = true) ||
            name.endsWith(".pth", ignoreCase = true) ||
            name.endsWith(".onnx", ignoreCase = true) ||
            name.endsWith(".tflite", ignoreCase = true)

    val isBinary: Boolean
        get() {
            val lower = name.lowercase()
            if (isModelContainer ||
                lower.endsWith(".so") ||
                lower.endsWith(".o") ||
                lower.endsWith(".a") ||
                lower.endsWith(".zip") ||
                lower.endsWith(".tar") ||
                lower.endsWith(".gz") ||
                lower.endsWith(".png") ||
                lower.endsWith(".jpg") ||
                lower.endsWith(".jpeg") ||
                lower.endsWith(".webp") ||
                lower.endsWith(".bmp") ||
                lower.endsWith(".wav") ||
                lower.endsWith(".mp3") ||
                lower.endsWith(".m4a") ||
                lower.endsWith(".aac") ||
                lower.endsWith(".ogg") ||
                lower.endsWith(".flac") ||
                lower.endsWith(".3gp") ||
                lower.endsWith(".pdf")
            ) return true

            val textExts = listOf(".py", ".json", ".yaml", ".yml", ".csv", ".txt", ".md", ".log", ".ini", ".cfg", ".toml", ".sh")
            if (textExts.any { lower.endsWith(it) }) return false

            return try {
                if (!file.exists() || !file.isFile || file.length() == 0L) return false
                val buf = ByteArray(minOf(file.length(), 512L).toInt())
                file.inputStream().use { it.read(buf) }
                buf.any { it == 0.toByte() }
            } catch (_: Exception) {
                false
            }
        }
}

data class ResolvedExternalTarget(
    val project: WorkspaceProject,
    val folder: WorkspaceFolder,
    val file: WorkspaceFile
)

class WorkspaceManager(private val context: Context) {
    private val TAG = "WorkspaceManager"
    private val appFolderName = "ExecuLab"

    fun hasPublicStoragePermission(): Boolean {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                Environment.isExternalStorageManager()
            } else {
                ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.WRITE_EXTERNAL_STORAGE
                ) == PackageManager.PERMISSION_GRANTED
            }
        } catch (_: Throwable) {
            false
        }
    }

    fun getPublicRootDir(): File {
        return File(Environment.getExternalStorageDirectory(), appFolderName)
    }

    private fun getFallbackRootDir(): File {
        return context.getExternalFilesDir(appFolderName) ?: File(context.filesDir, appFolderName)
    }

    fun getWorkspaceRoot(): File {
        if (hasPublicStoragePermission()) {
            val publicRoot = getPublicRootDir()
            try {
                if (!publicRoot.exists()) publicRoot.mkdirs()
                if (publicRoot.exists() && publicRoot.canWrite()) {
                    return publicRoot
                }
            } catch (e: Exception) {
                Log.w(TAG, "Public root unavailable, falling back: ${e.message}")
            }
        }
        val fallback = getFallbackRootDir()
        if (!fallback.exists()) fallback.mkdirs()
        return fallback
    }

    fun migrateSandboxProjectsToPublicStorageIfReady(): Boolean {
        if (!hasPublicStoragePermission()) return false
        val publicRoot = getPublicRootDir()
        val sandboxRoot = getFallbackRootDir()
        return try {
            if (!publicRoot.exists()) publicRoot.mkdirs()
            if (!publicRoot.canWrite()) return false
            if (sandboxRoot.exists() && sandboxRoot.canonicalPath != publicRoot.canonicalPath) {
                val sandboxDirs = sandboxRoot.listFiles { f -> f.isDirectory && !f.name.startsWith(".") } ?: emptyArray()
                for (projDir in sandboxDirs) {
                    val destProj = File(publicRoot, projDir.name)
                    if (!destProj.exists()) {
                        copyDirectoryRecursively(projDir, destProj)
                        Log.i(TAG, "Migrated project '${projDir.name}' to ${destProj.absolutePath}")
                    }
                }
            }
            true
        } catch (e: Exception) {
            Log.e(TAG, "Project migration failed: ${e.message}", e)
            false
        }
    }

    private fun copyDirectoryRecursively(src: File, dst: File) {
        if (src.isDirectory) {
            if (!dst.exists()) dst.mkdirs()
            src.listFiles()?.forEach { child ->
                copyDirectoryRecursively(child, File(dst, child.name))
            }
        } else {
            if (!dst.exists()) {
                src.inputStream().use { input ->
                    dst.outputStream().use { output ->
                        input.copyTo(output)
                    }
                }
            }
        }
    }

    fun initializeWorkspace(): List<WorkspaceProject> {
        migrateSandboxProjectsToPublicStorageIfReady()
        val root = getWorkspaceRoot()
        if (!root.exists()) root.mkdirs()

        val existing = listProjects()
        if (existing.isEmpty()) {
            createProject("project1", seedStarterFiles = true)
        } else {
            val p1 = existing.find { it.name == "project1" }
            if (p1 != null) {
                upgradeLegacyIrisStarterIfPresent(p1.dir)
            }
        }
        return listProjects()
    }

    private fun upgradeLegacyIrisStarterIfPresent(projDir: File) {
        try {
            val legacyModel = File(projDir, "models/starter_classifier.pte")
            val legacyTrain = File(projDir, "datasets/iris_train.csv")
            val legacyVal = File(projDir, "datasets/iris_val.csv")
            val newModel = File(projDir, "models/charlm_generator.pte")
            val newTrain = File(projDir, "datasets/sentences_train.csv")

            if ((legacyModel.exists() || legacyTrain.exists()) && !newModel.exists() && !newTrain.exists()) {
                legacyModel.delete()
                legacyTrain.delete()
                legacyVal.delete()
                File(projDir, "datasets/iris_train_norm.csv").delete()
                File(projDir, "configs/pipeline_config.json").delete()
                File(projDir, "scripts/export_vulkan.py").delete()
                File(projDir, "scripts/preprocess_data.py").delete()
                File(projDir, "help.md").delete()

                ensureProjectSubfolders(projDir)
                seedAssetsIntoProject(projDir)
                Log.i(TAG, "Replaced built-in Iris starter in project1 with CharLM generative project")
            }
        } catch (e: Exception) {
            Log.w(TAG, "Legacy project1 upgrade warning: ${e.message}")
        }
    }

    fun listProjects(): List<WorkspaceProject> {
        val root = getWorkspaceRoot()
        val dirs = root.listFiles { f -> f.isDirectory && !f.name.startsWith(".") } ?: return emptyList()
        return dirs.map { dir ->
            WorkspaceProject(
                name = dir.name,
                dir = dir,
                lastModified = dir.lastModified()
            )
        }.sortedBy { it.name.lowercase() }
    }

    fun createProject(rawName: String, seedStarterFiles: Boolean = true): WorkspaceProject {
        val root = getWorkspaceRoot()
        val sanitized = rawName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val finalName = if (sanitized.isEmpty()) {
            val nextNum = (listProjects().size + 1)
            "project$nextNum"
        } else {
            sanitized
        }

        val projDir = File(root, finalName)
        if (!projDir.exists()) projDir.mkdirs()
        ensureProjectSubfolders(projDir)

        if (seedStarterFiles) {
            seedAssetsIntoProject(projDir)
        }

        return WorkspaceProject(
            name = projDir.name,
            dir = projDir,
            lastModified = projDir.lastModified()
        )
    }

    fun ensureProjectSubfolders(projDir: File) {
        WorkspaceFolder.values().forEach { folder ->
            val sub = File(projDir, folder.dirName)
            if (!sub.exists()) sub.mkdirs()
        }
        seedHelpGuideIfMissing(projDir)
    }

    private fun seedHelpGuideIfMissing(projDir: File) {
        try {
            val helpDest = File(projDir, "help.md")
            if (!helpDest.exists()) {
                context.assets.open("help.md").use { inStream ->
                    FileOutputStream(helpDest).use { outStream ->
                        inStream.copyTo(outStream)
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Unable to seed help.md into ${projDir.name}: ${e.message}")
        }
    }

    private fun seedAssetsIntoProject(projDir: File) {
        try {
            copyAssetFolderIfEmpty("models", File(projDir, WorkspaceFolder.MODELS.dirName))
            copyAssetFolderIfEmpty("datasets", File(projDir, WorkspaceFolder.DATASETS.dirName))
            copyAssetFolderIfEmpty("configs", File(projDir, WorkspaceFolder.CONFIGS.dirName))
            copyAssetFolderIfEmpty("scripts", File(projDir, WorkspaceFolder.SCRIPTS.dirName))
            seedHelpGuideIfMissing(projDir)
        } catch (e: Exception) {
            Log.e(TAG, "Error seeding assets into project ${projDir.name}: ${e.message}", e)
        }
    }

    private fun copyAssetFolderIfEmpty(assetDir: String, targetDir: File) {
        if (!targetDir.exists()) targetDir.mkdirs()
        val existing = targetDir.listFiles()
        if (existing == null || existing.isEmpty()) {
            val assetFiles = context.assets.list(assetDir) ?: return
            for (filename in assetFiles) {
                try {
                    context.assets.open("$assetDir/$filename").use { inStream ->
                        val destFile = File(targetDir, filename)
                        FileOutputStream(destFile).use { outStream ->
                            inStream.copyTo(outStream)
                        }
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to copy asset $filename: ${e.message}")
                }
            }
        }
    }

    fun renameProject(project: WorkspaceProject, newRawName: String): WorkspaceProject? {
        val sanitized = newRawName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_")
        if (sanitized.isEmpty()) return null
        val target = File(getWorkspaceRoot(), sanitized)
        if (target.exists() && target.absolutePath != project.dir.absolutePath) return null
        return if (project.dir.renameTo(target)) {
            WorkspaceProject(target.name, target, target.lastModified())
        } else {
            null
        }
    }

    fun deleteProject(project: WorkspaceProject): Boolean {
        return try {
            project.dir.deleteRecursively()
        } catch (e: Exception) {
            Log.e(TAG, "Error deleting project ${project.name}: ${e.message}", e)
            false
        }
    }

    fun getFolderDir(project: WorkspaceProject, folder: WorkspaceFolder): File {
        val dir = File(project.dir, folder.dirName)
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    private fun matchesRootFolderExtension(fileName: String, folder: WorkspaceFolder): Boolean {
        val lower = fileName.lowercase()
        return when (folder) {
            WorkspaceFolder.MODELS -> lower.endsWith(".pte") || lower.endsWith(".bin") ||
                lower.endsWith(".pt") || lower.endsWith(".pth") || lower.endsWith(".onnx") || lower.endsWith(".tflite")
            WorkspaceFolder.DATASETS -> lower.endsWith(".csv") ||
                com.example.engine.ModalityDatasetCodec.isImageFileName(fileName) ||
                com.example.engine.ModalityDatasetCodec.isAudioFileName(fileName)
            WorkspaceFolder.CONFIGS -> lower.endsWith(".json") || lower.endsWith(".yaml") || lower.endsWith(".yml") ||
                lower.endsWith(".ini") || lower.endsWith(".cfg") || lower.endsWith(".toml")
            WorkspaceFolder.SCRIPTS -> lower.endsWith(".py") || lower.endsWith(".txt") || lower.endsWith(".md") || lower.endsWith(".sh")
            WorkspaceFolder.CHECKPOINTS -> false
            WorkspaceFolder.REPORTS -> false
        }
    }

    fun inferFolderForFileName(fileName: String): WorkspaceFolder {
        val lower = fileName.lowercase()
        return when {
            lower.endsWith(".csv") ||
                com.example.engine.ModalityDatasetCodec.isImageFileName(fileName) ||
                com.example.engine.ModalityDatasetCodec.isAudioFileName(fileName) -> WorkspaceFolder.DATASETS
            lower.endsWith(".json") || lower.endsWith(".yaml") || lower.endsWith(".yml") ||
                lower.endsWith(".toml") || lower.endsWith(".ini") || lower.endsWith(".cfg") -> WorkspaceFolder.CONFIGS
            lower.contains("report") && lower.endsWith(".md") -> WorkspaceFolder.REPORTS
            lower.endsWith(".py") || lower.endsWith(".txt") || lower.endsWith(".md") -> WorkspaceFolder.SCRIPTS
            lower.endsWith(".pte") || lower.endsWith(".bin") ||
                lower.endsWith(".pt") || lower.endsWith(".pth") ||
                lower.endsWith(".onnx") || lower.endsWith(".tflite") -> WorkspaceFolder.MODELS
            else -> WorkspaceFolder.SCRIPTS
        }
    }

    fun listFiles(project: WorkspaceProject, folder: WorkspaceFolder): List<WorkspaceFile> {
        val dir = getFolderDir(project, folder)
        val folderEntries = (dir.listFiles() ?: emptyArray()).filter { it.isFile }
        val rootEntries = (project.dir.listFiles() ?: emptyArray())
            .filter { it.isFile && matchesRootFolderExtension(it.name, folder) }

        val seenPaths = HashSet<String>()
        val combined = mutableListOf<WorkspaceFile>()
        (folderEntries + rootEntries).forEach { f ->
            val key = f.canonicalPath
            if (seenPaths.add(key)) {
                combined.add(
                    WorkspaceFile(
                        name = f.name,
                        projectName = project.name,
                        folder = folder,
                        file = f,
                        sizeBytes = f.length(),
                        lastModified = f.lastModified()
                    )
                )
            }
        }
        return combined.sortedByDescending { it.lastModified }
    }

    fun listAllFilesInProject(project: WorkspaceProject): List<WorkspaceFile> {
        val all = mutableListOf<WorkspaceFile>()
        val seen = HashSet<String>()
        WorkspaceFolder.values().forEach { folder ->
            listFiles(project, folder).forEach { wf ->
                if (seen.add(wf.file.canonicalPath)) {
                    all.add(wf)
                }
            }
        }
        return all
    }

    fun readFile(file: WorkspaceFile): String {
        return try {
            if (file.isBinary) {
                "[Binary ExecuTorch Container / Checkpoint - ${file.sizeBytes} bytes]"
            } else {
                file.file.readText()
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error reading file ${file.name}: ${e.message}", e)
            "// Error reading file: ${e.message}"
        }
    }

    fun writeFile(file: WorkspaceFile, content: String): Boolean {
        if (file.isBinary) {
            Log.w(TAG, "Refusing to overwrite binary file ${file.name} with text content")
            return false
        }
        return try {
            file.file.writeText(content)
            true
        } catch (e: Exception) {
            Log.e(TAG, "Error writing file ${file.name}: ${e.message}", e)
            false
        }
    }

    fun defaultTemplateFor(folder: WorkspaceFolder, fileName: String): String {
        val lower = fileName.lowercase()
        return when {
            lower.endsWith(".py") -> """
import torch
import torch.nn as nn
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner

class ModularNet(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=32, output_dim=4):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))

if __name__ == "__main__":
    model = ModularNet().eval()
    exported = torch.export.export(model, (torch.randn(1, 16),))
    edge = to_edge_transform_and_lower(exported, partitioner=[VulkanPartitioner()])
    print("ModularNet lowered for Vulkan successfully")
""".trimIndent()

            lower.endsWith(".json") -> """
{
  "project_name": "custom_pipeline",
  "task": "tabular_classification",
  "model": {
    "architecture": "ModularNet",
    "input_dim": 4,
    "hidden_dim": 16,
    "output_dim": 3,
    "feature_min": 0.0,
    "feature_max": 1.0,
    "class_labels": ["Class A", "Class B", "Class C"],
    "target_backend": "vulkan"
  },
  "training": {
    "epochs": 25,
    "batch_size": 16,
    "learning_rate": 0.05
  },
  "validation": {
    "target_accuracy": 0.80,
    "max_eval_samples": 0
  },
  "inference": {
    "default_mode": "manual",
    "top_k": 5,
    "confidence_threshold": 0.50
  },
  "remote_export": {
    "host": "http://10.0.2.2:8000"
  }
}
""".trimIndent()

            lower.endsWith(".yaml") || lower.endsWith(".yml") -> """
project_name: custom_pipeline
task: tabular_classification
model:
  architecture: ModularNet
  input_dim: 4
  hidden_dim: 16
  output_dim: 3
  feature_min: 0.0
  feature_max: 1.0
  class_labels: [Class A, Class B, Class C]
  target_backend: vulkan
training:
  epochs: 25
  batch_size: 16
  learning_rate: 0.05
validation:
  target_accuracy: 0.80
  max_eval_samples: 0
inference:
  default_mode: manual
  top_k: 5
  confidence_threshold: 0.50
""".trimIndent()

            lower.endsWith(".csv") || folder == WorkspaceFolder.DATASETS ->
                "f0,f1,f2,f3,label\n0.10,0.25,0.80,0.15,0\n0.55,0.48,0.52,0.50,1\n0.88,0.91,0.12,0.85,2\n"

            folder == WorkspaceFolder.REPORTS || lower.endsWith(".md") ->
                "# Experiment Report\n\nSummary of model training, validation, and metrics.\n"

            else -> ""
        }
    }

    fun createFile(
        project: WorkspaceProject,
        folder: WorkspaceFolder,
        rawName: String,
        initialContent: String = ""
    ): WorkspaceFile {
        val trimmed = rawName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val baseName = if (trimmed.isEmpty()) "untitled" else trimmed
        val finalName = if (baseName.contains(".")) baseName else "$baseName${folder.defaultExt}"
        val destFile = File(getFolderDir(project, folder), finalName)
        val contentToWrite = initialContent.ifEmpty { defaultTemplateFor(folder, finalName) }
        if (!destFile.exists()) {
            destFile.writeText(contentToWrite)
        }
        return WorkspaceFile(
            name = destFile.name,
            projectName = project.name,
            folder = folder,
            file = destFile,
            sizeBytes = destFile.length(),
            lastModified = destFile.lastModified()
        )
    }

    fun renameFile(file: WorkspaceFile, newRawName: String): WorkspaceFile? {
        val sanitized = newRawName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_")
        if (sanitized.isEmpty()) return null
        val target = File(file.file.parentFile, sanitized)
        if (target.exists() && target.absolutePath != file.file.absolutePath) return null
        return if (file.file.renameTo(target)) {
            WorkspaceFile(
                name = target.name,
                projectName = file.projectName,
                folder = file.folder,
                file = target,
                sizeBytes = target.length(),
                lastModified = target.lastModified()
            )
        } else {
            null
        }
    }

    fun deleteFile(file: WorkspaceFile): Boolean {
        return try {
            file.file.delete()
        } catch (e: Exception) {
            Log.e(TAG, "Error deleting file ${file.name}: ${e.message}", e)
            false
        }
    }

    fun importFile(
        project: WorkspaceProject,
        folder: WorkspaceFolder,
        fileName: String,
        inputStream: InputStream
    ): WorkspaceFile? {
        return try {
            val sanitized = fileName.trim().replace(Regex("[^a-zA-Z0-9._-]"), "_").ifEmpty { "imported${folder.defaultExt}" }
            val destFile = File(getFolderDir(project, folder), sanitized)
            FileOutputStream(destFile).use { out ->
                inputStream.copyTo(out)
            }
            WorkspaceFile(
                name = destFile.name,
                projectName = project.name,
                folder = folder,
                file = destFile,
                sizeBytes = destFile.length(),
                lastModified = destFile.lastModified()
            )
        } catch (e: Exception) {
            Log.e(TAG, "Error importing file $fileName: ${e.message}", e)
            null
        }
    }

    fun exportFileToStream(file: WorkspaceFile, outputStream: OutputStream): Boolean {
        return try {
            FileInputStream(file.file).use { input ->
                input.copyTo(outputStream)
            }
            true
        } catch (e: Exception) {
            Log.e(TAG, "Error exporting file ${file.name}: ${e.message}", e)
            false
        }
    }

    fun queryDisplayName(uri: Uri): String {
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

    fun resolveExternalPath(uri: Uri): String? {
        if (uri.scheme.equals("file", ignoreCase = true)) {
            return uri.path
        }
        val authority = uri.authority ?: ""
        if (authority == "com.android.externalstorage.documents") {
            val segs = uri.pathSegments
            val docIdx = segs.indexOf("document")
            val rawDocId = if (docIdx >= 0 && docIdx + 1 < segs.size) segs[docIdx + 1] else uri.lastPathSegment
            if (rawDocId != null && rawDocId.startsWith("primary:", ignoreCase = true)) {
                val rel = rawDocId.substringAfter(":")
                return File(Environment.getExternalStorageDirectory(), rel).absolutePath
            }
        }
        try {
            @Suppress("DEPRECATION")
            val projection = arrayOf(MediaStore.MediaColumns.DATA)
            context.contentResolver.query(uri, projection, null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val idx = cursor.getColumnIndex(MediaStore.MediaColumns.DATA)
                    if (idx >= 0) {
                        val dataPath = cursor.getString(idx)
                        if (!dataPath.isNullOrBlank()) return dataPath
                    }
                }
            }
        } catch (_: Exception) {
        }
        return null
    }

    fun resolveExternalUriToProjectFile(uri: Uri): ResolvedExternalTarget? {
        val rawPath = resolveExternalPath(uri) ?: return null
        return resolveFilePathToProject(rawPath)
    }

    fun resolveFilePathToProject(rawPath: String): ResolvedExternalTarget? {
        val rootPath = getWorkspaceRoot().absolutePath.trimEnd('/')
        val publicPath = getPublicRootDir().absolutePath.trimEnd('/')

        val normalized = rawPath.replace('\\', '/')
        val relativeToAppRoot = when {
            normalized.startsWith("$rootPath/") -> normalized.removePrefix("$rootPath/")
            normalized.startsWith("$publicPath/") -> normalized.removePrefix("$publicPath/")
            normalized.contains("/$appFolderName/") -> normalized.substringAfter("/$appFolderName/")
            else -> return null
        }

        val parts = relativeToAppRoot.split("/").filter { it.isNotBlank() }
        if (parts.size < 2) return null

        val projectName = parts[0]
        val projDir = File(getWorkspaceRoot(), projectName)
        if (!projDir.exists()) {
            projDir.mkdirs()
        }
        ensureProjectSubfolders(projDir)

        val fileObj = File(rawPath).let { f ->
            if (f.exists()) f else File(projDir, parts.drop(1).joinToString("/"))
        }
        if (!fileObj.exists() || !fileObj.isFile) return null

        val folder = if (parts.size >= 3) {
            WorkspaceFolder.values().find { it.dirName.equals(parts[1], ignoreCase = true) }
                ?: inferFolderForFileName(fileObj.name)
        } else {
            inferFolderForFileName(fileObj.name)
        }

        val project = WorkspaceProject(projDir.name, projDir, projDir.lastModified())
        val wsFile = WorkspaceFile(
            name = fileObj.name,
            projectName = project.name,
            folder = folder,
            file = fileObj,
            sizeBytes = fileObj.length(),
            lastModified = fileObj.lastModified()
        )
        return ResolvedExternalTarget(project, folder, wsFile)
    }

    fun getExternalStorageRootPath(): String {
        return Environment.getExternalStorageDirectory().absolutePath.trimEnd('/')
    }

    fun resolveConstantPath(
        rawPath: String,
        activeProject: WorkspaceProject? = null,
        relativeBaseDir: File? = null
    ): String {
        val trimmed = rawPath.trim()
        if (trimmed.isEmpty()) return rawPath
        if (trimmed.startsWith("http://", ignoreCase = true) ||
            trimmed.startsWith("https://", ignoreCase = true) ||
            trimmed.startsWith("content://", ignoreCase = true)
        ) {
            return rawPath
        }

        val sdRoot = getExternalStorageRootPath()
        val exRoot = getWorkspaceRoot().absolutePath.trimEnd('/')
        val activeProjDir = activeProject?.dir?.absolutePath?.trimEnd('/')

        val knownProjects = listProjects().map { it.name }.toMutableSet()
        activeProject?.name?.let { knownProjects.add(it) }

        val systemTopDirs = setOf(
            "system", "vendor", "data", "dev", "proc", "sys", "etc",
            "mnt", "product", "apex", "bin", "sbin", "lib", "usr", "tmp", "storage"
        )
        val projectPattern = Regex("^project\\d+$")

        var expanded = when {
            trimmed == "/sdcard" -> sdRoot
            trimmed.startsWith("/sdcard/") -> sdRoot + trimmed.removePrefix("/sdcard")
            trimmed == "/ex" -> exRoot
            trimmed.startsWith("/ex/") -> exRoot + trimmed.removePrefix("/ex")
            activeProjDir != null && trimmed == "/proj" -> activeProjDir
            activeProjDir != null && trimmed.startsWith("/proj/") -> activeProjDir + trimmed.removePrefix("/proj")
            trimmed.startsWith("/") && !trimmed.startsWith("//") -> {
                val rest = trimmed.substring(1)
                val slashIdx = rest.indexOf('/')
                val head = if (slashIdx >= 0) rest.substring(0, slashIdx) else rest
                val tail = if (slashIdx >= 0) rest.substring(slashIdx) else ""
                if (head.isNotEmpty() &&
                    head !in systemTopDirs &&
                    (head in knownProjects || projectPattern.matches(head))
                ) {
                    "$exRoot/$head$tail"
                } else {
                    trimmed
                }
            }
            else -> trimmed
        }

        val hadTrailingSlash = expanded.endsWith("/") && expanded.length > 1
        if (relativeBaseDir != null && !expanded.startsWith("/")) {
            expanded = try {
                File(relativeBaseDir, expanded).canonicalPath + if (hadTrailingSlash) "/" else ""
            } catch (_: Exception) {
                expanded
            }
        } else if (expanded.startsWith("/") && expanded.contains("..")) {
            expanded = try {
                File(expanded).canonicalPath + if (hadTrailingSlash) "/" else ""
            } catch (_: Exception) {
                expanded
            }
        }
        return expanded
    }

    fun expandPathConstantsInText(text: String, activeProject: WorkspaceProject? = null): String {
        val sdRoot = getExternalStorageRootPath()
        val exRoot = getWorkspaceRoot().absolutePath.trimEnd('/')
        val activeProjDir = activeProject?.dir?.absolutePath?.trimEnd('/')

        val knownProjects = listProjects().map { it.name }.toMutableSet()
        activeProject?.name?.let { knownProjects.add(it) }

        val systemTopDirs = setOf(
            "system", "vendor", "data", "dev", "proc", "sys", "etc",
            "mnt", "product", "apex", "bin", "sbin", "lib", "usr", "tmp", "storage"
        )
        val projectPattern = Regex("^project\\d+$")

        // Matches quoted literals ("/ex/...", '/project1/...') or unquoted YAML path values (: /ex/...)
        val tokenRegex = Regex("""(["'])(/[a-zA-Z0-9._-]+(?:/[^\n"']*)?)\1|(?<=:\s)(/[a-zA-Z0-9._-]+(?:/[^\s#]*)?)""")
        return tokenRegex.replace(text) { match ->
            val quote = match.groupValues[1]
            val rawCandidate = if (quote.isNotEmpty()) match.groupValues[2] else match.groupValues[3]
            val rest = rawCandidate.removePrefix("/")
            val slashIdx = rest.indexOf('/')
            val head = if (slashIdx >= 0) rest.substring(0, slashIdx) else rest
            val tail = if (slashIdx >= 0) rest.substring(slashIdx) else ""

            val resolved = when {
                head == "sdcard" -> "$sdRoot$tail"
                head == "ex" -> "$exRoot$tail"
                head == "proj" && activeProjDir != null -> "$activeProjDir$tail"
                head.isNotEmpty() && head !in systemTopDirs && (head in knownProjects || projectPattern.matches(head)) ->
                    "$exRoot/$head$tail"
                else -> null
            }

            if (resolved != null) {
                if (quote.isNotEmpty()) "$quote$resolved$quote" else resolved
            } else {
                match.value
            }
        }
    }
}
