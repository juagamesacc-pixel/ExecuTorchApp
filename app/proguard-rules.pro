# Keep JNI native callbacks and entrypoints
-keep class com.example.engine.ExecuTorchNativeEngine {
    native <methods>;
    *;
}
-keep class com.example.engine.EpochProgressCallback { *; }
-keepclassmembers class * implements com.example.engine.EpochProgressCallback {
    public void onEpochProgress(int, float, float, float, java.lang.String);
}

# Chaquopy Python runtime
-keep class com.chaquo.python.** { *; }
-dontwarn com.chaquo.python.**

# Official ExecuTorch Android AAR & fbjni
-keep class org.pytorch.executorch.** { *; }
-keep class com.facebook.jni.** { *; }
-dontwarn org.pytorch.executorch.**
-dontwarn com.facebook.jni.**

# OkHttp / Okio / CameraX
-dontwarn okhttp3.**
-dontwarn okio.**
-dontwarn javax.annotation.**
-dontwarn org.conscrypt.**
-dontwarn org.bouncycastle.**
-dontwarn org.openjsse.**
-keepclassmembers class * extends androidx.camera.core.impl.Quirk { *; }

# Room database & AI assistant package
-keep class com.example.ai.db.** { *; }
-keep class * extends androidx.room.RoomDatabase
-keepclassmembers class * extends androidx.room.RoomDatabase { <init>(...); }
-dontwarn com.google.firebase.**
