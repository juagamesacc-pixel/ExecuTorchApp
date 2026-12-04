package com.example.ai.db

import android.content.Context
import androidx.room.ColumnInfo
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.Transaction
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase
import com.example.workspace.WorkspaceProject
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

@Entity(tableName = "chat_sessions")
data class ChatSessionEntity(
    @PrimaryKey val id: String,
    val title: String,
    val createdAt: Long = System.currentTimeMillis(),
    val updatedAt: Long = System.currentTimeMillis(),
    val messageCount: Int = 0
)

@Entity(
    tableName = "chat_messages",
    foreignKeys = [
        ForeignKey(
            entity = ChatSessionEntity::class,
            parentColumns = ["id"],
            childColumns = ["sessionId"],
            onDelete = ForeignKey.CASCADE
        )
    ]
)
data class ChatMessageEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0L,
    @ColumnInfo(index = true) val sessionId: String,
    val role: String, // "user" | "assistant"
    val content: String,
    val referencedFilesCsv: String = "",
    val actionType: String? = null, // "WRITE_FILE" | "APPEND_FILE" | "CODE_SNIPPET" | "SAVE_REPORT" | null
    val targetPath: String? = null,
    val payloadContent: String? = null,
    val actionApplied: Boolean = false,
    val providerLabel: String = "",
    val createdAt: Long = System.currentTimeMillis()
)

/**
 * Persistent Todo list stored inside the project's chat_assistant.db.
 * New todo entries replace old entries, and once a todo point is fulfilled,
 * that point is physically erased from the table.
 */
@Entity(tableName = "agent_todos")
data class AgentTodoEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0L,
    val orderIndex: Int,
    val taskText: String,
    val createdAt: Long = System.currentTimeMillis()
)

/**
 * Persistent Experiment Ledger stored as a separate table inside chat_assistant.db.
 * Tracks every model/config/dataset training trial and validation outcome so the
 * autonomous agent never circles back to repeat identical already-tested configurations.
 */
@Entity(
    tableName = "experiment_ledger",
    indices = [Index(value = ["configSignature"])]
)
data class ExperimentLedgerEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0L,
    val sessionId: String,
    val configSignature: String,
    val configFilePath: String,
    val modelFilePath: String,
    val trainDatasetName: String,
    val valDatasetName: String,
    val taskType: String,
    val inputDim: Int,
    val hiddenDim: Int,
    val outputDim: Int,
    val epochs: Int,
    val learningRate: Float,
    val batchSize: Int,
    val finalTrainLoss: Float,
    val finalTrainAccuracy: Float,
    val valAccuracy: Float? = null,
    val valLoss: Float? = null,
    val avgLatencyMs: Float? = null,
    val status: String, // "BEST" | "SUCCEEDED" | "FAILED"
    val notes: String = "",
    val createdAt: Long = System.currentTimeMillis()
)

@Dao
interface ChatDao {
    @Query("SELECT * FROM chat_sessions ORDER BY updatedAt DESC")
    fun observeAllSessions(): Flow<List<ChatSessionEntity>>

    @Query("SELECT * FROM chat_sessions ORDER BY updatedAt DESC")
    suspend fun getAllSessionsOnce(): List<ChatSessionEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertSession(session: ChatSessionEntity)

    @Query("UPDATE chat_sessions SET title = :title, updatedAt = :updatedAt WHERE id = :sessionId")
    suspend fun renameSession(sessionId: String, title: String, updatedAt: Long)

    @Query("UPDATE chat_sessions SET updatedAt = :updatedAt, messageCount = messageCount + 1 WHERE id = :sessionId")
    suspend fun bumpSessionActivity(sessionId: String, updatedAt: Long)

    @Query("DELETE FROM chat_sessions WHERE id = :sessionId")
    suspend fun deleteSessionById(sessionId: String)

    @Query(
        """
        SELECT * FROM (
            SELECT * FROM chat_messages
            WHERE sessionId = :sessionId
            ORDER BY id DESC
            LIMIT :limit
        ) ORDER BY id ASC
        """
    )
    suspend fun getLatestMessagesPage(sessionId: String, limit: Int): List<ChatMessageEntity>

    @Query(
        """
        SELECT * FROM (
            SELECT * FROM chat_messages
            WHERE sessionId = :sessionId AND id < :beforeMessageId
            ORDER BY id DESC
            LIMIT :limit
        ) ORDER BY id ASC
        """
    )
    suspend fun getOlderMessagesPage(sessionId: String, beforeMessageId: Long, limit: Int): List<ChatMessageEntity>

    @Query("SELECT COUNT(*) FROM chat_messages WHERE sessionId = :sessionId AND id < :beforeMessageId")
    suspend fun countOlderMessages(sessionId: String, beforeMessageId: Long): Int

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertMessage(message: ChatMessageEntity): Long

    @Query("UPDATE chat_messages SET actionApplied = 1 WHERE id = :messageId")
    suspend fun markMessageActionApplied(messageId: Long)
}

@Dao
interface AgentTodoDao {
    @Query("SELECT * FROM agent_todos ORDER BY orderIndex ASC, id ASC")
    fun observeTodos(): Flow<List<AgentTodoEntity>>

    @Query("SELECT * FROM agent_todos ORDER BY orderIndex ASC, id ASC")
    suspend fun getAllTodosOnce(): List<AgentTodoEntity>

    @Query("DELETE FROM agent_todos")
    suspend fun deleteAllTodos()

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertTodos(items: List<AgentTodoEntity>)

    @Query("DELETE FROM agent_todos WHERE id = :todoId")
    suspend fun deleteTodoById(todoId: Long)

    @Query("DELETE FROM agent_todos WHERE id IN (:todoIds)")
    suspend fun deleteTodosByIds(todoIds: List<Long>)

    @Transaction
    suspend fun replaceAllTodos(tasks: List<String>) {
        deleteAllTodos()
        val now = System.currentTimeMillis()
        val cleaned = tasks.map { it.trim() }.filter { it.isNotEmpty() }
        if (cleaned.isNotEmpty()) {
            insertTodos(
                cleaned.mapIndexed { idx, text ->
                    AgentTodoEntity(
                        orderIndex = idx + 1,
                        taskText = text,
                        createdAt = now
                    )
                }
            )
        }
    }
}

@Dao
interface ExperimentLedgerDao {
    @Query("SELECT * FROM experiment_ledger ORDER BY id DESC")
    fun observeLedger(): Flow<List<ExperimentLedgerEntity>>

    @Query("SELECT * FROM experiment_ledger ORDER BY id DESC")
    suspend fun getAllLedgerOnce(): List<ExperimentLedgerEntity>

    @Query("SELECT * FROM experiment_ledger WHERE configSignature = :signature ORDER BY id DESC LIMIT 1")
    suspend fun findBySignature(signature: String): ExperimentLedgerEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertEntry(entry: ExperimentLedgerEntity): Long

    @Query("UPDATE experiment_ledger SET status = 'SUCCEEDED' WHERE status = 'BEST' AND id != :bestId")
    suspend fun demoteOtherBestEntries(bestId: Long)

    @Query("DELETE FROM experiment_ledger")
    suspend fun clearLedger()
}

val MIGRATION_1_2 = object : Migration(1, 2) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS `agent_todos` (
                `id` INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
                `orderIndex` INTEGER NOT NULL,
                `taskText` TEXT NOT NULL,
                `createdAt` INTEGER NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS `experiment_ledger` (
                `id` INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
                `sessionId` TEXT NOT NULL,
                `configSignature` TEXT NOT NULL,
                `configFilePath` TEXT NOT NULL,
                `modelFilePath` TEXT NOT NULL,
                `trainDatasetName` TEXT NOT NULL,
                `valDatasetName` TEXT NOT NULL,
                `taskType` TEXT NOT NULL,
                `inputDim` INTEGER NOT NULL,
                `hiddenDim` INTEGER NOT NULL,
                `outputDim` INTEGER NOT NULL,
                `epochs` INTEGER NOT NULL,
                `learningRate` REAL NOT NULL,
                `batchSize` INTEGER NOT NULL,
                `finalTrainLoss` REAL NOT NULL,
                `finalTrainAccuracy` REAL NOT NULL,
                `valAccuracy` REAL,
                `valLoss` REAL,
                `avgLatencyMs` REAL,
                `status` TEXT NOT NULL,
                `notes` TEXT NOT NULL,
                `createdAt` INTEGER NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL(
            "CREATE INDEX IF NOT EXISTS `index_experiment_ledger_configSignature` ON `experiment_ledger` (`configSignature`)"
        )
    }
}

@Database(
    entities = [
        ChatSessionEntity::class,
        ChatMessageEntity::class,
        AgentTodoEntity::class,
        ExperimentLedgerEntity::class
    ],
    version = 2,
    exportSchema = false
)
abstract class ProjectChatDatabase : RoomDatabase() {
    abstract fun chatDao(): ChatDao
    abstract fun todoDao(): AgentTodoDao
    abstract fun ledgerDao(): ExperimentLedgerDao
}

data class MessagePageResult(
    val messages: List<ChatMessageEntity>,
    val hasMoreOlder: Boolean
)

class ProjectChatRepository(private val appContext: Context) {
    private val dbMutex = Mutex()
    private var activeProjectDirPath: String? = null
    private var activeDatabase: ProjectChatDatabase? = null

    private val _todosFlow = MutableStateFlow<List<AgentTodoEntity>>(emptyList())
    val todosFlow: StateFlow<List<AgentTodoEntity>> = _todosFlow.asStateFlow()

    private val _ledgerFlow = MutableStateFlow<List<ExperimentLedgerEntity>>(emptyList())
    val ledgerFlow: StateFlow<List<ExperimentLedgerEntity>> = _ledgerFlow.asStateFlow()

    companion object {
        const val PAGE_SIZE = 25
    }

    suspend fun switchProjectDb(project: WorkspaceProject): List<ChatSessionEntity> = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val canonical = project.dir.canonicalPath
            if (activeProjectDirPath != canonical || activeDatabase == null) {
                try {
                    activeDatabase?.close()
                } catch (_: Exception) {
                }
                val dbFolder = File(project.dir, ".execulab")
                if (!dbFolder.exists()) dbFolder.mkdirs()
                val dbFile = File(dbFolder, "chat_assistant.db")

                val db = Room.databaseBuilder(
                    appContext.applicationContext,
                    ProjectChatDatabase::class.java,
                    dbFile.absolutePath
                )
                    .setJournalMode(RoomDatabase.JournalMode.TRUNCATE)
                    .addMigrations(MIGRATION_1_2)
                    .fallbackToDestructiveMigration(dropAllTables = true)
                    .build()

                activeDatabase = db
                activeProjectDirPath = canonical
            }

            val database = activeDatabase!!
            _todosFlow.value = database.todoDao().getAllTodosOnce()
            _ledgerFlow.value = database.ledgerDao().getAllLedgerOnce()

            val dao = database.chatDao()
            val existing = dao.getAllSessionsOnce()
            if (existing.isEmpty()) {
                val initial = ChatSessionEntity(
                    id = UUID.randomUUID().toString(),
                    title = "${project.name} Session 1",
                    createdAt = System.currentTimeMillis(),
                    updatedAt = System.currentTimeMillis(),
                    messageCount = 0
                )
                dao.upsertSession(initial)
                listOf(initial)
            } else {
                existing
            }
        }
    }

    fun observeSessions(): Flow<List<ChatSessionEntity>> {
        return activeDatabase?.chatDao()?.observeAllSessions() ?: emptyFlow()
    }

    suspend fun listSessions(): List<ChatSessionEntity> = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            activeDatabase?.chatDao()?.getAllSessionsOnce().orEmpty()
        }
    }

    suspend fun createSession(title: String): ChatSessionEntity = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val now = System.currentTimeMillis()
            val session = ChatSessionEntity(
                id = UUID.randomUUID().toString(),
                title = title.ifBlank { "New Session" },
                createdAt = now,
                updatedAt = now,
                messageCount = 0
            )
            activeDatabase?.chatDao()?.upsertSession(session)
            session
        }
    }

    suspend fun deleteSession(sessionId: String) = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            activeDatabase?.chatDao()?.deleteSessionById(sessionId)
        }
    }

    suspend fun loadLatestPage(sessionId: String, limit: Int = PAGE_SIZE): MessagePageResult = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val dao = activeDatabase?.chatDao() ?: return@withContext MessagePageResult(emptyList(), false)
            val msgs = dao.getLatestMessagesPage(sessionId, limit)
            val firstId = msgs.firstOrNull()?.id ?: return@withContext MessagePageResult(msgs, false)
            val olderCount = dao.countOlderMessages(sessionId, firstId)
            MessagePageResult(msgs, olderCount > 0)
        }
    }

    suspend fun loadOlderPage(
        sessionId: String,
        beforeMessageId: Long,
        limit: Int = PAGE_SIZE
    ): MessagePageResult = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val dao = activeDatabase?.chatDao() ?: return@withContext MessagePageResult(emptyList(), false)
            val older = dao.getOlderMessagesPage(sessionId, beforeMessageId, limit)
            val firstId = older.firstOrNull()?.id ?: return@withContext MessagePageResult(emptyList(), false)
            val remaining = dao.countOlderMessages(sessionId, firstId)
            MessagePageResult(older, remaining > 0)
        }
    }

    suspend fun appendMessage(
        sessionId: String,
        role: String,
        content: String,
        referencedFiles: List<String> = emptyList(),
        actionType: String? = null,
        targetPath: String? = null,
        payloadContent: String? = null,
        actionApplied: Boolean = false,
        providerLabel: String = "",
        autoTitleFromPrompt: String? = null
    ): ChatMessageEntity = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val dao = activeDatabase?.chatDao()
                ?: throw IllegalStateException("Project chat database not initialized")
            val now = System.currentTimeMillis()
            val entity = ChatMessageEntity(
                sessionId = sessionId,
                role = role,
                content = content,
                referencedFilesCsv = referencedFiles.joinToString(","),
                actionType = actionType,
                targetPath = targetPath,
                payloadContent = payloadContent,
                actionApplied = actionApplied,
                providerLabel = providerLabel,
                createdAt = now
            )
            val insertedId = dao.insertMessage(entity)
            dao.bumpSessionActivity(sessionId, now)
            if (!autoTitleFromPrompt.isNullOrBlank()) {
                val cleanTitle = autoTitleFromPrompt.trim().replace('\n', ' ').take(34)
                dao.renameSession(sessionId, cleanTitle, now)
            }
            entity.copy(id = insertedId)
        }
    }

    suspend fun markActionApplied(messageId: Long) = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            activeDatabase?.chatDao()?.markMessageActionApplied(messageId)
        }
    }

    // --- Persistent Todo Operations (replace-on-new-entry, erase-on-fulfill) ---

    suspend fun getTodos(): List<AgentTodoEntity> = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val list = activeDatabase?.todoDao()?.getAllTodosOnce().orEmpty()
            _todosFlow.value = list
            list
        }
    }

    suspend fun replaceTodos(tasks: List<String>): List<AgentTodoEntity> = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val dao = activeDatabase?.todoDao() ?: return@withContext emptyList()
            dao.replaceAllTodos(tasks)
            val updated = dao.getAllTodosOnce()
            _todosFlow.value = updated
            updated
        }
    }

    suspend fun fulfillTodos(todoIds: List<Long>): List<AgentTodoEntity> = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val dao = activeDatabase?.todoDao() ?: return@withContext emptyList()
            if (todoIds.isNotEmpty()) {
                dao.deleteTodosByIds(todoIds)
            }
            val updated = dao.getAllTodosOnce()
            _todosFlow.value = updated
            updated
        }
    }

    suspend fun clearTodos() = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            activeDatabase?.todoDao()?.deleteAllTodos()
            _todosFlow.value = emptyList()
        }
    }

    // --- Persistent Experiment Ledger Operations ---

    suspend fun getLedger(): List<ExperimentLedgerEntity> = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val list = activeDatabase?.ledgerDao()?.getAllLedgerOnce().orEmpty()
            _ledgerFlow.value = list
            list
        }
    }

    suspend fun findLedgerBySignature(signature: String): ExperimentLedgerEntity? = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            activeDatabase?.ledgerDao()?.findBySignature(signature)
        }
    }

    suspend fun recordLedgerEntry(entry: ExperimentLedgerEntity): ExperimentLedgerEntity = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            val dao = activeDatabase?.ledgerDao()
                ?: throw IllegalStateException("Project database not initialized")
            val newId = dao.insertEntry(entry)
            if (entry.status == "BEST") {
                dao.demoteOtherBestEntries(newId)
            }
            val updated = dao.getAllLedgerOnce()
            _ledgerFlow.value = updated
            entry.copy(id = newId)
        }
    }

    suspend fun clearLedger() = dbMutex.withLock {
        withContext(Dispatchers.IO) {
            activeDatabase?.ledgerDao()?.clearLedger()
            _ledgerFlow.value = emptyList()
        }
    }

    suspend fun closeCurrent() = dbMutex.withLock {
        try {
            activeDatabase?.close()
        } catch (_: Exception) {
        }
        activeDatabase = null
        activeProjectDirPath = null
        _todosFlow.value = emptyList()
        _ledgerFlow.value = emptyList()
    }
}
