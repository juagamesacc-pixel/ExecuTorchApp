package com.example.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import com.example.MainActivity
import com.example.R

class ExecuLabBackgroundService : Service() {

    companion object {
        const val CHANNEL_ID = "execulab_background_tasks"
        const val NOTIFICATION_ID = 4109

        const val ACTION_START_OR_UPDATE = "com.example.service.ACTION_START_OR_UPDATE"
        const val ACTION_STOP_TASKS = "com.example.service.ACTION_STOP_TASKS"
        const val ACTION_STOP_SELF = "com.example.service.ACTION_STOP_SELF"

        const val EXTRA_TITLE = "extra_title"
        const val EXTRA_DETAIL = "extra_detail"
        const val EXTRA_PROGRESS = "extra_progress"
        const val EXTRA_PROGRESS_MAX = "extra_progress_max"
        const val EXTRA_INDETERMINATE = "extra_indeterminate"

        @Volatile
        var onStopRequestedFromNotification: (() -> Unit)? = null

        fun startOrUpdate(
            context: Context,
            title: String,
            detail: String,
            progress: Int = 0,
            progressMax: Int = 0,
            indeterminate: Boolean = true
        ) {
            val intent = Intent(context, ExecuLabBackgroundService::class.java).apply {
                action = ACTION_START_OR_UPDATE
                putExtra(EXTRA_TITLE, title)
                putExtra(EXTRA_DETAIL, detail)
                putExtra(EXTRA_PROGRESS, progress)
                putExtra(EXTRA_PROGRESS_MAX, progressMax)
                putExtra(EXTRA_INDETERMINATE, indeterminate)
            }
            try {
                ContextCompat.startForegroundService(context.applicationContext, intent)
            } catch (_: Exception) {
                // Ignore if OS rejects background FGS start when app has no exemptions
            }
        }

        fun stopService(context: Context) {
            val intent = Intent(context, ExecuLabBackgroundService::class.java).apply {
                action = ACTION_STOP_SELF
            }
            try {
                context.applicationContext.startService(intent)
            } catch (_: Exception) {
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP_TASKS -> {
                onStopRequestedFromNotification?.invoke()
                stopForegroundCompat()
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_STOP_SELF -> {
                stopForegroundCompat()
                stopSelf()
                return START_NOT_STICKY
            }
            else -> {
                val title = intent?.getStringExtra(EXTRA_TITLE) ?: "ExecuLab Background Task"
                val detail = intent?.getStringExtra(EXTRA_DETAIL) ?: "Running ML task..."
                val progress = intent?.getIntExtra(EXTRA_PROGRESS, 0) ?: 0
                val progressMax = intent?.getIntExtra(EXTRA_PROGRESS_MAX, 0) ?: 0
                val indeterminate = intent?.getBooleanExtra(EXTRA_INDETERMINATE, true) ?: true

                val notification = buildNotification(
                    title = title,
                    detail = detail,
                    progress = progress,
                    progressMax = progressMax,
                    indeterminate = indeterminate
                )
                val fgsType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                } else {
                    0
                }
                ServiceCompat.startForeground(this, NOTIFICATION_ID, notification, fgsType)
                return START_STICKY
            }
        }
    }

    private fun stopForegroundCompat() {
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val manager = getSystemService(NotificationManager::class.java) ?: return
            if (manager.getNotificationChannel(CHANNEL_ID) == null) {
                val channel = NotificationChannel(
                    CHANNEL_ID,
                    "ExecuLab Training & AI Agent",
                    NotificationManager.IMPORTANCE_LOW
                ).apply {
                    description = "Keeps model training and autonomous AI agent loops active in the background."
                    setShowBadge(false)
                }
                manager.createNotificationChannel(channel)
            }
        }
    }

    private fun buildNotification(
        title: String,
        detail: String,
        progress: Int,
        progressMax: Int,
        indeterminate: Boolean
    ): Notification {
        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val openPendingIntent = PendingIntent.getActivity(
            this,
            100,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val stopIntent = Intent(this, ExecuLabBackgroundService::class.java).apply {
            action = ACTION_STOP_TASKS
        }
        val stopPendingIntent = PendingIntent.getService(
            this,
            101,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_foreground)
            .setContentTitle(title)
            .setContentText(detail)
            .setStyle(NotificationCompat.BigTextStyle().bigText(detail))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(NotificationCompat.CATEGORY_PROGRESS)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setContentIntent(openPendingIntent)
            .addAction(
                android.R.drawable.ic_media_pause,
                "Stop",
                stopPendingIntent
            )

        if (progressMax > 0) {
            builder.setProgress(progressMax, progress.coerceIn(0, progressMax), false)
        } else if (indeterminate) {
            builder.setProgress(0, 0, true)
        }

        return builder.build()
    }
}
