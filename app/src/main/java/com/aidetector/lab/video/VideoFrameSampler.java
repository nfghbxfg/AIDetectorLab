package com.aidetector.lab.video;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;

import java.io.IOException;

/**
 * Decodes frames from a content-URI video with {@link MediaMetadataRetriever}.
 *
 * <p>Frames are capped at {@link #MAX_DIM} on the long side before preprocessing. A 4K
 * frame is ~33 MB as ARGB and would blow up the float planes in {@code ImageOps}; capping
 * at 1600 px keeps peak memory bounded while staying far above the 256 px model input, so
 * the double resample is numerically negligible.
 */
final class VideoFrameSampler implements AutoCloseable {

    static final int MAX_DIM = 1600;
    private static final long FRAME_TIMEOUT_US = 8_000_000L;

    private final MediaMetadataRetriever retriever = new MediaMetadataRetriever();
    private final long durationMs;
    private final int width;
    private final int height;

    VideoFrameSampler(Context ctx, Uri uri) throws IOException {
        try {
            retriever.setDataSource(ctx, uri);
            durationMs = parseLong(retriever.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_DURATION));
            width = (int) parseLong(retriever.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH));
            height = (int) parseLong(retriever.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT));
        } catch (RuntimeException e) {
            retriever.release();
            throw new IOException("无法解析视频：" + e.getMessage(), e);
        }
        if (durationMs <= 0) {
            retriever.release();
            throw new IOException("视频时长无效，无法抽帧");
        }
    }

    long durationMs() {
        return durationMs;
    }

    int width() {
        return width;
    }

    int height() {
        return height;
    }

    /** Frame at {@code timeMs}, long side capped at {@link #MAX_DIM}. */
    Bitmap frameAt(long timeMs) throws IOException {
        long clamped = Math.max(0, Math.min(timeMs, durationMs - 1));
        Bitmap bmp;
        try {
            bmp = retriever.getFrameAtTime(clamped * 1000L,
                    MediaMetadataRetriever.OPTION_CLOSEST);
        } catch (RuntimeException e) {
            throw new IOException("抽帧失败（" + clamped + " ms）：" + e.getMessage(), e);
        }
        if (bmp == null) {
            throw new IOException("无法解码 " + clamped + " ms 处的帧");
        }
        int longSide = Math.max(bmp.getWidth(), bmp.getHeight());
        if (longSide > MAX_DIM) {
            float scale = MAX_DIM / (float) longSide;
            Bitmap scaled = Bitmap.createScaledBitmap(bmp,
                    Math.max(1, Math.round(bmp.getWidth() * scale)),
                    Math.max(1, Math.round(bmp.getHeight() * scale)), true);
            if (scaled != bmp) {
                bmp.recycle();
                bmp = scaled;
            }
        }
        return bmp;
    }

    @Override
    public void close() {
        try {
            retriever.release();
        } catch (Throwable ignored) {
        }
    }

    private static long parseLong(String v) {
        if (v == null) return 0;
        try {
            return Long.parseLong(v.trim());
        } catch (NumberFormatException e) {
            return 0;
        }
    }
}
