package com.aidetector.lab;

import android.app.Application;

import java.io.File;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Sets up the JavaCPP native library cache before any tensor code runs, and owns the
 * process-wide serial background executor used for downloads, verification and inference.
 *
 * <p>JavaCPP would otherwise extract {@code libjnijavacpp.so}, {@code libopenblas.so} and
 * {@code libjniopenblas.so} into a non-writable location on Android, so the cache directory
 * is redirected into the app sandbox. The libraries are also packaged as regular jniLibs,
 * which lets the loader resolve them from the APK's native library directory directly.
 */
public class App extends Application {

    /** Serial executor: long tasks (download / verify / inference) never run in parallel. */
    private static final ExecutorService BACKGROUND = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "aidetector-background");
        t.setPriority(Thread.NORM_PRIORITY - 1);
        return t;
    });

    public static ExecutorService backgroundExecutor() {
        return BACKGROUND;
    }

    @Override
    public void onCreate() {
        super.onCreate();

        File cache = new File(getCacheDir(), "javacpp");
        if (!cache.exists()) {
            //noinspection ResultOfMethodCallIgnored
            cache.mkdirs();
        }
        System.setProperty("org.bytedeco.javacpp.cachedir", cache.getAbsolutePath());
        System.setProperty("org.bytedeco.javacpp.platform", "android-arm64");

        // Dependency order matters: libjniopenblas.so links against libopenblas.so.
        preload("jnijavacpp");
        preload("openblas");
        preload("jniopenblas");
    }

    private static void preload(String name) {
        try {
            System.loadLibrary(name);
        } catch (Throwable ignored) {
            // JavaCPP will fall back to extracting the same library from the jar.
        }
    }
}
