package com.example.ai.db

import android.content.Context
import androidx.room.ColumnInfo
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import com.example.workspace.WorkspaceProject
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

@Entity(tableName = "chat_sessions")
data class ChatSessionEntity(
    @androidx.room.PrimaryKey val id: String,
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
    @androidx.room.PrimaryKey(autoGenerate = true) val id: Long = 0L,
    @ColumnInfo(index = true) val sessionId: String,
    val role: String, // "user" | "assistant"
    val content: String,
    val referencedFilesCsv: String = "",
    val actionType: String? = null, // "WRITE_FILE" | "APPEND_FILE" | "CODE_SNIPPET" | null
    val targetPath: String? = null,
    val payloadContent: String? = null,
    val actionApplied: Boolean = false,
    val providerLabel: String = "",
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

    // Keyset pagination: fetch latest page in O(limit) without loading entire history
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

    // Lazy-load older chunks smoothly as user scrolls up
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

@Database(
    entities = [ChatSessionEntity::class, ChatMessageEntity::class],
    version = 1,
    exportSchema = false
)
abstract class ProjectChatDatabase : RoomDatabase() {
    abstract fun chatDao(): ChatDao
}

data class MessagePageResult(
    val messages: List<ChatMessageEntity>,
    val hasMoreOlder: Boolean
)

class ProjectChatRepository(private val appContext: Context) {
    private val dbMutex = Mutex()
    private var activeProjectDirPath: String? = null
    private var activeDatabase: ProjectChatDatabase? = null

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
                    .fallbackToDestructiveMigration(dropAllTables = true)
                    .build()

                activeDatabase = db
                activeProjectDirPath = canonical
            }

            val dao = activeDatabase!!.chatDao()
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

    suspend fun closeCurrent() = dbMutex.withLock {
        try {
            activeDatabase?.close()
        } catch (_: Exception) {
        }
        activeDatabase = null
        activeProjectDirPath = null
    }
}
