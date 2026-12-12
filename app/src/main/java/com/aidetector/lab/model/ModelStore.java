package com.aidetector.lab.model;

import android.content.Context;
import android.content.SharedPreferences;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.security.MessageDigest;

/** File layout, integrity verification and verification bookkeeping. */
public final class ModelStore {

    public interface Progress {
        /** @param done bytes hashed, @param total file length in bytes. */
        void onProgress(long done, long total);
    }

    private static final String PREFS = "model_verify";
    private static final int BUFFER = 1 << 20;

    private ModelStore() {
    }

    public static File dir(Context ctx) {
        File d = ctx.getExternalFilesDir("models");
        if (d == null) {
            d = new File(ctx.getFilesDir(), "models");
        }
        if (!d.exists()) {
            //noinspection ResultOfMethodCallIgnored
            d.mkdirs();
        }
        return d;
    }

    public static File file(Context ctx, ModelSpec spec) {
        return new File(dir(ctx), spec.fileName);
    }

    public static File partFile(Context ctx, ModelSpec spec) {
        return new File(dir(ctx), spec.fileName + ".part");
    }

    /** File exists and has exactly the expected byte length. */
    public static boolean isComplete(Context ctx, ModelSpec spec) {
        File f = file(ctx, spec);
        return f.isFile() && f.length() == spec.sizeBytes;
    }

    /** Complete and its SHA-256 was confirmed on this device. */
    public static boolean isVerified(Context ctx, ModelSpec spec) {
        return isComplete(ctx, spec) && verifiedFlag(ctx, spec);
    }

    /**
     * Only the persisted verification flag — no file I/O. Lets callers that already know
     * the file length skip a duplicated stat() call when refreshing UI state.
     */
    public static boolean verifiedFlag(Context ctx, ModelSpec spec) {
        return spec.sha256.equals(prefs(ctx).getString(spec.id, null));
    }

    public static void markVerified(Context ctx, ModelSpec spec) {
        prefs(ctx).edit().putString(spec.id, spec.sha256).apply();
    }

    public static void forget(Context ctx, ModelSpec spec) {
        prefs(ctx).edit().remove(spec.id).apply();
    }

    public static void delete(Context ctx, ModelSpec spec) {
        //noinspection ResultOfMethodCallIgnored
        file(ctx, spec).delete();
        //noinspection ResultOfMethodCallIgnored
        partFile(ctx, spec).delete();
        forget(ctx, spec);
    }

    /**
     * Streaming SHA-256. 1 MiB buffer keeps the Java heap untouched while hashing 3 GB.
     */
    public static String sha256(File file, Progress progress) throws IOException {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            long total = file.length();
            long done = 0;
            byte[] buf = new byte[BUFFER];
            try (InputStream in = new FileInputStream(file)) {
                int n;
                long lastTick = 0;
                while ((n = in.read(buf)) > 0) {
                    md.update(buf, 0, n);
                    done += n;
                    if (progress != null && done - lastTick > 32L * 1024 * 1024) {
                        lastTick = done;
                        progress.onProgress(done, total);
                    }
                }
            }
            if (progress != null) {
                progress.onProgress(total, total);
            }
            return hex(md.digest());
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IOException("SHA-256 unavailable", e);
        }
    }

    private static String hex(byte[] bytes) {
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16));
            sb.append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }

    private static SharedPreferences prefs(Context ctx) {
        return ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
    }
}
