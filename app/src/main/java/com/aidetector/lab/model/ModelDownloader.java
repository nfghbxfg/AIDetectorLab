package com.aidetector.lab.model;

import android.content.Context;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * Resumable HTTP downloader with bounded retries.
 *
 * <p>Downloads land in {@code <name>.part} next to the final file. A {@code Range} header
 * resumes an interrupted transfer, which matters a lot for a 3 GB checkpoint on mobile
 * networks. The final rename only happens after the byte length matches, so the inference
 * path can treat the presence of the file as "complete".
 */
public final class ModelDownloader {

    public interface Listener {
        void onProgress(long downloaded, long total, long bytesPerSecond);

        void onStage(String stage);

        void onComplete(File file);

        void onError(String message, Throwable cause);
    }

    private static final int CONNECT_TIMEOUT_MS = 30_000;
    private static final int READ_TIMEOUT_MS = 60_000;
    private static final int MAX_ATTEMPTS = 3;
    private static final int BUFFER = 256 * 1024;

    private volatile boolean cancelled;
    /** The live connection during a transfer, so cancel() can unblock a stalled read. */
    private volatile HttpURLConnection activeConn;

    public void cancel() {
        cancelled = true;
        HttpURLConnection c = activeConn;
        if (c != null) {
            c.disconnect();
        }
    }


    public void download(Context ctx, ModelSpec spec, Listener listener) {
        cancelled = false;
        File part = ModelStore.partFile(ctx, spec);
        File dest = ModelStore.file(ctx, spec);

        long existing = part.isFile() ? part.length() : 0;
        if (existing > spec.sizeBytes) {
            //noinspection ResultOfMethodCallIgnored
            part.delete();
            existing = 0;
        }

        long usable = part.getParentFile() == null ? 0 : part.getParentFile().getUsableSpace();
        long need = spec.sizeBytes - existing;
        if (usable > 0 && usable < need + (64L << 20)) {
            listener.onError(String.format(java.util.Locale.US,
                    "存储空间不足：还需要 %.2f GB，当前可用 %.2f GB。",
                    need / 1073741824.0, usable / 1073741824.0), null);
            return;
        }

        IOException last = null;
        for (int attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
            if (cancelled) {
                listener.onError("下载已暂停，已下载的部分会保留，可随时继续。", null);
                return;
            }
            if (attempt > 0) {
                listener.onStage("连接中断，正在重试（" + attempt + "/" + (MAX_ATTEMPTS - 1) + "）");
                try {
                    Thread.sleep(1200L * attempt);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    listener.onError("下载被中断。", ie);
                    return;
                }
            } else {
                listener.onStage(existing > 0 ? "继续下载…" : "连接模型仓库…");
            }
            try {
                transfer(spec, part, listener);
                if (part.length() != spec.sizeBytes) {
                    throw new IOException("文件长度不符：期望 " + spec.sizeBytes + "，实际 " + part.length());
                }
                //noinspection ResultOfMethodCallIgnored
                dest.delete();
                if (!part.renameTo(dest)) {
                    throw new IOException("无法重命名临时文件");
                }
                listener.onComplete(dest);
                return;
            } catch (CancelledException ce) {
                listener.onError("下载已暂停，已下载的部分会保留，可随时继续。", null);
                return;
            } catch (IOException e) {
                last = e;
                if (cancelled) {
                    listener.onError("下载已暂停，已下载的部分会保留，可随时继续。", null);
                    return;
                }
                if (isFatal(e)) {
                    break;
                }
            }
        }
        listener.onError("下载失败：" + (last == null ? "未知错误" : last.getMessage()), last);
    }

    private boolean isFatal(IOException e) {
        String m = e.getMessage() == null ? "" : e.getMessage();
        return m.startsWith("HTTP 40") || m.startsWith("文件长度不符") || m.startsWith("无法重命名");
    }

    /**
     * Hugging Face answers with a 302 to a CDN host. Automatic redirect handling may drop
     * the Range header on a cross-host hop, so redirects are resolved by hand and every hop
     * carries the same Range/User-Agent headers.
     */
    private HttpURLConnection openFollowingRedirects(String url, long offset) throws IOException {
        String current = url;
        for (int hop = 0; hop < 6; hop++) {
            HttpURLConnection conn = (HttpURLConnection) new URL(current).openConnection();
            conn.setConnectTimeout(CONNECT_TIMEOUT_MS);
            conn.setReadTimeout(READ_TIMEOUT_MS);
            conn.setInstanceFollowRedirects(false);
            conn.setRequestProperty("User-Agent", "AIDetectorLab/1.0 (Android)");
            conn.setRequestProperty("Accept-Encoding", "identity");
            if (offset > 0) {
                conn.setRequestProperty("Range", "bytes=" + offset + "-");
            }
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String location = conn.getHeaderField("Location");
                conn.disconnect();
                if (location == null) {
                    throw new IOException("HTTP " + code + " 缺少 Location");
                }
                current = new URL(new URL(current), location).toString();
                continue;
            }
            return conn;
        }
        throw new IOException("重定向次数过多");
    }

    private void transfer(ModelSpec spec, File part, Listener listener)
            throws IOException, CancelledException {
        long existing = part.isFile() ? part.length() : 0;
        HttpURLConnection conn = openFollowingRedirects(spec.downloadUrl, existing);
        activeConn = conn;

        int code;
        try {
            code = conn.getResponseCode();
        } catch (IOException e) {
            conn.disconnect();
            throw e;
        }

        if (code == 200) {
            existing = 0; // server ignored the range request, start over
        } else if (code == 206) {
            // resuming, keep offset
        } else if (code == 416) {
            conn.disconnect();
            //noinspection ResultOfMethodCallIgnored
            part.delete();
            throw new IOException("HTTP 416：续传位置无效，已重置");
        } else {
            conn.disconnect();
            throw new IOException("HTTP " + code);
        }

        long total = spec.sizeBytes;
        String contentLength = conn.getHeaderField("Content-Length");
        if (contentLength != null) {
            try {
                long cl = Long.parseLong(contentLength.trim());
                total = code == 206 ? existing + cl : cl;
            } catch (NumberFormatException ignored) {
                // keep the expected size from the catalogue
            }
        }
        if (total <= 0) {
            total = spec.sizeBytes;
        }

        listener.onStage(existing > 0
                ? String.format(java.util.Locale.US, "续传中，从 %.0f%% 开始", existing * 100.0 / total)
                : "开始下载");

        InputStream in = conn.getInputStream();
        RandomAccessFile raf = new RandomAccessFile(part, "rw");
        try {
            raf.seek(existing);
            if (existing == 0) {
                raf.setLength(0);
            }
            byte[] buf = new byte[BUFFER];
            long done = existing;
            long windowStart = System.currentTimeMillis();
            long windowBytes = 0;
            long speed = 0;
            int n;
            while ((n = in.read(buf)) > 0) {
                if (cancelled) {
                    throw new CancelledException();
                }
                raf.write(buf, 0, n);
                done += n;
                windowBytes += n;
                long now = System.currentTimeMillis();
                if (now - windowStart >= 400) {
                    speed = windowBytes * 1000 / Math.max(1, now - windowStart);
                    listener.onProgress(done, total, speed);
                    windowStart = now;
                    windowBytes = 0;
                }
            }
            listener.onProgress(total, total, speed);
            if (done != total) {
                throw new IOException("连接提前结束：已收到 " + done + " / " + total + " 字节");
            }
        } finally {
            activeConn = null;
            try {
                raf.close();
            } catch (IOException ignored) {
            }
            try {
                in.close();
            } catch (IOException ignored) {
            }
            conn.disconnect();
        }
    }

    private static final class CancelledException extends IOException {
    }
}
