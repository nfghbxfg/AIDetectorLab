package com.aidetector.lab;

import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.View;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.widget.NestedScrollView;

import com.aidetector.lab.ml.Detection;
import com.aidetector.lab.ml.Engine;
import com.aidetector.lab.ml.OmniAidModel;
import com.aidetector.lab.ml.VideoResult;
import com.aidetector.lab.video.VideoAnalyzer;
import com.aidetector.lab.model.ModelCatalog;
import com.aidetector.lab.model.ModelDownloader;
import com.aidetector.lab.model.ModelSpec;
import com.aidetector.lab.model.ModelStore;
import com.aidetector.lab.ui.ProbabilityBar;
import com.google.android.material.button.MaterialButton;
import com.google.android.material.card.MaterialCardView;
import com.google.android.material.dialog.MaterialAlertDialogBuilder;
import com.google.android.material.progressindicator.LinearProgressIndicator;

import java.io.File;
import java.util.Locale;
import java.util.concurrent.ExecutorService;

/**
 * One detector screen. The same code drives both models; only the checkpoint, the
 * preprocessing and the result extras differ.
 *
 * <p>Long tasks (download / verify / inference) run on the process-wide serial executor
 * owned by {@link App}, so finishing this activity never interrupts a running task. All
 * UI callbacks are dropped once the activity is finishing or destroyed, and dialogs are
 * only ever shown from a live activity.
 */
public class DetectorActivity extends AppCompatActivity {

    public static final String EXTRA_MODE = "mode";
    private static final String TAG = "AIDetectorLab";
    private static final int MAX_IMAGE_DIM = 1536;

    private final ExecutorService worker = App.backgroundExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private ModelSpec spec;
    private boolean omni;
    private Bitmap bitmap;
    private Uri imageUri;

    // Video input (VINA only): the clip itself plus the probe result for the preview.
    private Uri videoUri;
    private Bitmap videoCover;
    private long videoDurationMs;
    private int videoWidth;
    private int videoHeight;
    private boolean isVideo;

    private ModelDownloader downloader;
    private boolean downloading;
    private boolean verifying;
    private boolean running;
    private long runStart;

    private LinearProgressIndicator progressBar;
    private TextView txtModelName, txtModelStatus, txtModelMeta, txtProgress, txtStage;
    private TextView txtVerdict, txtConfidence, txtDetail, txtRouting, txtRealPct, txtFakePct;
    private MaterialButton btnDownload, btnVerify, btnDelete, btnPick, btnPickVideo, btnRun;
    private ImageView imgPreview;
    private TextView txtPickHint;
    private TextView txtFrames;
    private MaterialCardView cardResult;
    private ProbabilityBar probBar;
    private NestedScrollView scroll;

    private final Runnable ticker = new Runnable() {
        @Override
        public void run() {
            if (!running) {
                return;
            }
            long s = (System.currentTimeMillis() - runStart) / 1000;
            btnRun.setText("推理中… " + s + " s");
            ui.postDelayed(this, 500);
        }
    };

    private final ActivityResultLauncher<String> picker = registerForActivityResult(
            new ActivityResultContracts.GetContent(), uri -> {
                if (uri != null) {
                    loadImage(uri);
                }
            });

    private final ActivityResultLauncher<String> videoPicker = registerForActivityResult(
            new ActivityResultContracts.GetContent(), uri -> {
                if (uri != null) {
                    loadVideo(uri);
                }
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_detector);

        spec = ModelCatalog.byId(getIntent().getStringExtra(EXTRA_MODE));
        omni = ModelCatalog.ID_OMNIAID.equals(spec.id);

        bindViews();
        configureMode();

        if (savedInstanceState != null) {
            String savedVideo = savedInstanceState.getString("video_uri");
            String saved = savedInstanceState.getString("image_uri");
            if (savedVideo != null) {
                loadVideo(Uri.parse(savedVideo));
            } else if (saved != null) {
                loadImage(Uri.parse(saved));
            }
        }
        refreshModelState();
    }

    /** Posts to the UI thread unless this activity is already going away. */
    private void runOnUi(Runnable r) {
        if (isFinishing() || isDestroyed()) {
            return;
        }
        ui.post(r);
    }

    private void bindViews() {
        scroll = findViewById(R.id.scroll);
        progressBar = findViewById(R.id.progressBar);
        txtModelName = findViewById(R.id.txtModelName);
        txtModelStatus = findViewById(R.id.txtModelStatus);
        txtModelMeta = findViewById(R.id.txtModelMeta);
        txtProgress = findViewById(R.id.txtProgress);
        txtStage = findViewById(R.id.txtStage);
        txtVerdict = findViewById(R.id.txtVerdict);
        txtConfidence = findViewById(R.id.txtConfidence);
        txtDetail = findViewById(R.id.txtDetail);
        txtRouting = findViewById(R.id.txtRouting);
        txtRealPct = findViewById(R.id.txtRealPct);
        txtFakePct = findViewById(R.id.txtFakePct);
        btnDownload = findViewById(R.id.btnDownload);
        btnVerify = findViewById(R.id.btnVerify);
        btnDelete = findViewById(R.id.btnDelete);
        btnPick = findViewById(R.id.btnPick);
        btnPickVideo = findViewById(R.id.btnPickVideo);
        btnRun = findViewById(R.id.btnRun);
        imgPreview = findViewById(R.id.imgPreview);
        txtPickHint = findViewById(R.id.txtPickHint);
        txtFrames = findViewById(R.id.txtFrames);
        cardResult = findViewById(R.id.cardResult);
        probBar = findViewById(R.id.probBar);

        findViewById(R.id.btnBack).setOnClickListener(v -> finish());
        btnDownload.setOnClickListener(v -> {
            if (downloading) {
                if (downloader != null) {
                    downloader.cancel();
                }
            } else {
                startDownload();
            }
        });
        btnVerify.setOnClickListener(v -> verifyExisting());
        btnDelete.setOnClickListener(v -> confirmDelete());
        btnPick.setOnClickListener(v -> picker.launch("image/*"));
        btnPickVideo.setOnClickListener(v -> videoPicker.launch("video/*"));
        btnRun.setOnClickListener(v -> runInference());
    }

    private void configureMode() {
        ((TextView) findViewById(R.id.txtModeTitle)).setText(spec.title);
        ((TextView) findViewById(R.id.txtModeSub)).setText(spec.architecture + " · " + spec.runtime);
        ((TextView) findViewById(R.id.txtModeTag)).setText(omni ? "模式 A" : "模式 B");

        txtModelName.setText(spec.fileName);
        txtModelMeta.setText(String.format(Locale.US, "%s · %s%nSHA-256 %s…%n许可证：%s",
                spec.sizeLabel(), spec.hostLabel(), spec.sha256.substring(0, 16), spec.license));

        int accent = ContextCompat.getColor(this, omni ? R.color.accentOmni : R.color.accent);
        btnRun.setBackgroundTintList(ColorStateList.valueOf(accent));
        btnDownload.setBackgroundTintList(ColorStateList.valueOf(accent));
        progressBar.setIndicatorColor(accent);
        txtPickHint.setText("尚未选择图像");
        // VINA's official test path accepts video; OmniAID is an image-only checkpoint.
        btnPickVideo.setVisibility(omni ? View.GONE : View.VISIBLE);
    }

    // ------------------------------------------------------------------ model

    private void refreshModelState() {
        // Single stat + single prefs read: this runs on every state change.
        File file = ModelStore.file(this, spec);
        long fileLen = file.isFile() ? file.length() : 0;
        boolean complete = fileLen == spec.sizeBytes;
        boolean verified = complete && ModelStore.verifiedFlag(this, spec);
        long part = complete ? 0 : ModelStore.partFile(this, spec).length();

        if (verified) {
            txtModelStatus.setText("已就绪 · SHA-256 校验通过");
            txtModelStatus.setTextColor(ContextCompat.getColor(this, R.color.ok));
            btnDownload.setText("重新下载");
        } else if (complete) {
            txtModelStatus.setText("已下载 · 尚未校验，请先校验");
            txtModelStatus.setTextColor(ContextCompat.getColor(this, R.color.warn));
            btnDownload.setText("重新下载");
        } else if (part > 0) {
            txtModelStatus.setText("下载未完成 · 已保留 " + fmtBytes(part));
            txtModelStatus.setTextColor(ContextCompat.getColor(this, R.color.warn));
            btnDownload.setText("继续下载");
        } else {
            txtModelStatus.setText("模型未下载 · 需要 " + spec.sizeLabel() + " 存储空间");
            txtModelStatus.setTextColor(ContextCompat.getColor(this, R.color.warn));
            btnDownload.setText("下载模型");
        }

        btnDownload.setEnabled(!verifying && !running);
        btnVerify.setEnabled(complete && !verifying && !downloading && !running);
        btnDelete.setEnabled((complete || part > 0) && !verifying && !downloading && !running);
        updateRunState(verified);
    }

    private void updateRunState(boolean ready) {
        boolean idle = !running && !downloading && !verifying;
        boolean hasInput = isVideo || bitmap != null;
        btnRun.setEnabled(idle && ready && hasInput);
        if (!running) {
            if (!ready) {
                btnRun.setText("请先下载并校验模型");
            } else if (!hasInput) {
                btnRun.setText("请先选择图像或视频");
            } else if (isVideo) {
                btnRun.setText("开始视频逐帧检测");
            } else {
                btnRun.setText("开始本地推理");
            }
        }
    }

    private void startDownload() {
        downloading = true;
        txtProgress.setVisibility(View.VISIBLE);
        txtProgress.setTextColor(ContextCompat.getColor(this, R.color.textDim));
        txtProgress.setText("连接模型仓库…");
        progressBar.setVisibility(View.VISIBLE);
        progressBar.setIndeterminate(true);
        btnDownload.setText("暂停");
        btnDownload.setEnabled(true);
        btnVerify.setEnabled(false);
        btnDelete.setEnabled(false);
        btnPick.setEnabled(false);
        btnPickVideo.setEnabled(false);
        updateRunState(ModelStore.isVerified(this, spec));

        final ModelDownloader d = new ModelDownloader();
        downloader = d;
        // applicationContext: a 3 GB download must not pin this activity in memory.
        worker.execute(() -> d.download(getApplicationContext(), spec, new ModelDownloader.Listener() {
            @Override
            public void onProgress(long done, long total, long speed) {
                runOnUi(() -> {
                    if (!downloading) {
                        return;
                    }
                    int pct = total > 0 ? (int) (done * 100 / total) : 0;
                    progressBar.setIndeterminate(false);
                    progressBar.setProgressCompat(pct, true);
                    String eta = "";
                    if (speed > 0 && total > done) {
                        long s = (total - done) / speed;
                        eta = String.format(Locale.US, " · 剩余 %d:%02d", s / 60, s % 60);
                    }
                    txtProgress.setText(String.format(Locale.US, "%d%% · %s / %s · %s/s%s",
                            pct, fmtBytes(done), fmtBytes(total), fmtBytes(speed), eta));
                });
            }

            @Override
            public void onStage(String stage) {
                runOnUi(() -> {
                    if (downloading) {
                        txtProgress.setText(stage);
                    }
                });
            }

            @Override
            public void onComplete(File file) {
                runOnUi(() -> {
                    downloading = false;
                    // The checkpoint file was just replaced; drop any cached handle on it.
                    Engine.invalidate();
                    progressBar.setIndeterminate(false);
                    progressBar.setProgressCompat(100, false);
                    txtProgress.setText("下载完成 · " + fmtBytes(file.length()));
                    btnDownload.setText("重新下载");
                    btnPick.setEnabled(true);
                    btnPickVideo.setEnabled(true);
                    refreshModelState();
                    verifyExisting();
                });
            }

            @Override
            public void onError(String message, Throwable cause) {
                Log.e(TAG, "download failed: " + message, cause);
                runOnUi(() -> {
                    downloading = false;
                    progressBar.setVisibility(View.GONE);
                    txtProgress.setVisibility(View.VISIBLE);
                    txtProgress.setTextColor(ContextCompat.getColor(DetectorActivity.this, R.color.danger));
                    txtProgress.setText(message);
                    btnDownload.setText("重试下载");
                    btnPick.setEnabled(true);
                    btnPickVideo.setEnabled(true);
                    refreshModelState();
                });
            }
        }));
    }

    private void verifyExisting() {
        if (verifying) {
            return;
        }
        final File file = ModelStore.file(this, spec);
        if (!file.isFile()) {
            Toast.makeText(this, "模型文件不存在，请先下载。", Toast.LENGTH_SHORT).show();
            return;
        }
        verifying = true;
        txtProgress.setVisibility(View.VISIBLE);
        txtProgress.setTextColor(ContextCompat.getColor(this, R.color.textDim));
        txtProgress.setText("计算 SHA-256…");
        progressBar.setVisibility(View.VISIBLE);
        progressBar.setIndeterminate(false);
        progressBar.setProgressCompat(0, false);
        btnDownload.setEnabled(false);
        btnVerify.setEnabled(false);
        btnDelete.setEnabled(false);
        updateRunState(ModelStore.isVerified(this, spec));

        worker.execute(() -> {
            try {
                String sha = ModelStore.sha256(file, (done, total) -> {
                    int pct = total > 0 ? (int) (done * 100 / total) : 0;
                    runOnUi(() -> {
                        progressBar.setProgressCompat(pct, false);
                        txtProgress.setText("校验中 " + pct + "%");
                    });
                });
                final boolean ok = sha.equalsIgnoreCase(spec.sha256);
                if (ok) {
                    ModelStore.markVerified(getApplicationContext(), spec);
                }
                runOnUi(() -> {
                    verifying = false;
                    progressBar.setVisibility(View.GONE);
                    txtProgress.setVisibility(ok ? View.GONE : View.VISIBLE);
                    refreshModelState();
                    if (ok) {
                        txtModelStatus.setText("已就绪 · SHA-256 校验通过");
                        txtModelStatus.setTextColor(ContextCompat.getColor(this, R.color.ok));
                        Toast.makeText(this, "校验通过，可以在本地推理了。", Toast.LENGTH_SHORT).show();
                    } else {
                        txtModelStatus.setText("校验失败 · 文件与官方哈希不一致");
                        txtModelStatus.setTextColor(ContextCompat.getColor(this, R.color.danger));
                        txtProgress.setTextColor(ContextCompat.getColor(this, R.color.danger));
                        txtProgress.setText("SHA-256: " + sha);
                        new MaterialAlertDialogBuilder(this)
                                .setTitle("模型文件校验失败")
                                .setMessage("下载的文件与官方 SHA-256 不一致，可能是传输中断或文件被修改。\n\n"
                                        + "期望：" + spec.sha256 + "\n实际：" + sha
                                        + "\n\n请删除后重新下载。")
                                .setPositiveButton("知道了", null)
                                .setNeutralButton("删除文件", (d, w) -> {
                                    Engine.invalidate();
                                    ModelStore.delete(getApplicationContext(), spec);
                                    txtProgress.setVisibility(View.GONE);
                                    refreshModelState();
                                })
                                .show();
                    }
                });
            } catch (Throwable t) {
                Log.e(TAG, "verify failed", t);
                runOnUi(() -> {
                    verifying = false;
                    progressBar.setVisibility(View.GONE);
                    txtProgress.setText("校验失败：" + t.getMessage());
                    txtProgress.setTextColor(ContextCompat.getColor(this, R.color.danger));
                    refreshModelState();
                });
            }
        });
    }

    private void confirmDelete() {
        new MaterialAlertDialogBuilder(this)
                .setTitle("删除模型文件？")
                .setMessage("将删除 " + spec.fileName + "（" + spec.sizeLabel()
                        + "）。下次使用需要重新下载。")
                .setNegativeButton("取消", null)
                .setPositiveButton("删除", (d, w) -> {
                    Engine.invalidate();
                    ModelStore.delete(getApplicationContext(), spec);
                    txtProgress.setVisibility(View.GONE);
                    cardResult.setVisibility(View.GONE);
                    refreshModelState();
                })
                .show();
    }

    // ------------------------------------------------------------------ image

    private void loadImage(Uri uri) {
        imageUri = uri;
        txtPickHint.setVisibility(View.VISIBLE);
        txtPickHint.setText("解码中…");
        worker.execute(() -> {
            try {
                final Bitmap bmp = ImageLoader.load(getApplicationContext(), uri, MAX_IMAGE_DIM);
                runOnUi(() -> {
                    if (bitmap != null && bitmap != bmp) {
                        bitmap.recycle();
                    }
                    bitmap = bmp;
                    clearVideoState();
                    imgPreview.setImageBitmap(bmp);
                    imgPreview.setVisibility(View.VISIBLE);
                    txtPickHint.setVisibility(View.GONE);
                    btnPick.setText(String.format(Locale.US, "重新选择 · %d × %d",
                            bmp.getWidth(), bmp.getHeight()));
                    refreshModelState();
                });
            } catch (Throwable t) {
                Log.e(TAG, "image decode failed", t);
                runOnUi(() -> {
                    txtPickHint.setText("无法读取该图像");
                    Toast.makeText(this, "读取失败：" + t.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    /** Video path (VINA only): probe metadata + cover on the worker thread. */
    private void loadVideo(Uri uri) {
        videoUri = uri;
        txtPickHint.setVisibility(View.VISIBLE);
        txtPickHint.setText("读取视频信息…");
        worker.execute(() -> {
            try {
                final VideoAnalyzer.VideoInfo info = VideoAnalyzer.probe(getApplicationContext(), uri);
                runOnUi(() -> {
                    if (videoCover != null && videoCover != info.cover) {
                        videoCover.recycle();
                    }
                    videoCover = info.cover;
                    videoDurationMs = info.durationMs;
                    videoWidth = info.width;
                    videoHeight = info.height;
                    isVideo = true;
                    if (bitmap != null) {
                        bitmap.recycle();
                        bitmap = null;
                    }
                    imageUri = null;
                    if (info.cover != null) {
                        imgPreview.setImageBitmap(info.cover);
                        imgPreview.setVisibility(View.VISIBLE);
                        txtPickHint.setVisibility(View.GONE);
                    } else {
                        imgPreview.setVisibility(View.GONE);
                        txtPickHint.setVisibility(View.VISIBLE);
                        txtPickHint.setText("视频已选择（无法生成封面）");
                    }
                    btnPickVideo.setText(String.format(Locale.US, "重新选择视频 · %.1f s · %d×%d",
                            info.durationMs / 1000.0, info.width, info.height));
                    btnPick.setText("从相册选择图片");
                    refreshModelState();
                });
            } catch (Throwable t) {
                Log.e(TAG, "video probe failed", t);
                runOnUi(() -> {
                    txtPickHint.setText("无法读取该视频");
                    Toast.makeText(this, "读取失败：" + t.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    /** Drops the video selection and its cover bitmap (image selection took over). */
    private void clearVideoState() {
        isVideo = false;
        videoUri = null;
        videoDurationMs = 0;
        videoWidth = 0;
        videoHeight = 0;
        if (videoCover != null) {
            videoCover.recycle();
            videoCover = null;
        }
        btnPickVideo.setText("从相册选择视频（逐帧检测）");
    }

    // --------------------------------------------------------------- inference

    private void runInference() {
        if (running || (!isVideo && bitmap == null)) {
            return;
        }
        if (!ModelStore.isVerified(this, spec)) {
            Toast.makeText(this, "请先下载并通过校验。", Toast.LENGTH_SHORT).show();
            return;
        }

        running = true;
        runStart = System.currentTimeMillis();
        cardResult.setVisibility(View.GONE);
        txtStage.setVisibility(View.VISIBLE);
        txtStage.setTextColor(ContextCompat.getColor(this, R.color.textFaint));
        txtStage.setText("准备图像…");
        btnRun.setEnabled(false);
        btnPick.setEnabled(false);
        btnPickVideo.setEnabled(false);
        btnDownload.setEnabled(false);
        btnRun.setText("推理中… 0 s");
        ui.post(ticker);

        final Bitmap bmp = bitmap;
        final File checkpoint = ModelStore.file(this, spec);

        if (isVideo) {
            final Uri uri = videoUri;
            worker.execute(() -> {
                try {
                    VideoResult r = VideoAnalyzer.analyze(getApplicationContext(), uri, checkpoint,
                            stage -> runOnUi(() -> {
                                if (running) {
                                    long s = (System.currentTimeMillis() - runStart) / 1000;
                                    txtStage.setText(stage + " · " + s + " s");
                                }
                            }));
                    runOnUi(() -> showVideoResult(r));
                } catch (Throwable t) {
                    Log.e(TAG, "video inference failed", t);
                    runOnUi(() -> failInference(t));
                }
            });
            return;
        }

        worker.execute(() -> {
            try {
                // bitmap decoded by BitmapFactory is immutable; reading pixels off the
                // UI thread keeps the main thread free during the copy.
                final int w = bmp.getWidth();
                final int h = bmp.getHeight();
                final int[] argb = new int[w * h];
                bmp.getPixels(argb, 0, w, 0, 0, w, h);
                Detection d = Engine.run(omni, checkpoint, argb, w, h, stage -> runOnUi(() -> {
                    if (running) {
                        long s = (System.currentTimeMillis() - runStart) / 1000;
                        txtStage.setText(stage + " · " + s + " s");
                    }
                }));
                runOnUi(() -> showResult(d));
            } catch (Throwable t) {
                Log.e(TAG, "inference failed", t);
                runOnUi(() -> failInference(t));
            }
        });
    }

    private void showResult(Detection d) {
        running = false;
        ui.removeCallbacks(ticker);
        txtStage.setVisibility(View.GONE);
        btnPick.setEnabled(true);
        btnPickVideo.setEnabled(true);
        btnDownload.setEnabled(true);
        btnRun.setEnabled(true);

        boolean fake = d.probFake >= 0.5f;
        txtVerdict.setText(fake ? "AI 生成" : "真实图像");
        txtVerdict.setTextColor(ContextCompat.getColor(this, fake ? R.color.danger : R.color.ok));
        txtConfidence.setText(String.format(Locale.US,
                "P(AI) = %.2f%% · %s · 判定阈值 50%%", d.probFake * 100, d.confidenceLabel()));
        probBar.setProbability(d.probFake);
        txtRealPct.setText(String.format(Locale.US, "真实 %.2f%%", (1 - d.probFake) * 100));
        txtFakePct.setText(String.format(Locale.US, "AI 生成 %.2f%%", d.probFake * 100));

        StringBuilder sb = new StringBuilder();
        sb.append("模型  ").append(d.modelName).append('\n');
        sb.append("输入  ").append(d.sourceWidth).append('×').append(d.sourceHeight)
                .append(" → ").append(omni ? "336×336" : "256×256").append('\n');
        sb.append("耗时  预处理 ").append(d.preprocessMillis).append(" ms · 前向 ")
                .append(d.inferenceMillis / 1000.0 > 0.1
                        ? String.format(Locale.US, "%.2f s", d.inferenceMillis / 1000.0)
                        : d.inferenceMillis + " ms").append('\n');
        sb.append("后端  ").append(d.backend);
        if (d.hasRouting) {
            sb.append('\n').append("logit  ").append(String.format(Locale.US,
                    "real %.4f · fake %.4f", d.logitReal, d.logitFake));
        } else {
            sb.append('\n').append("logit  ").append(String.format(Locale.US, "%.4f", d.logitFake));
        }
        txtDetail.setText(sb.toString());

        txtFrames.setVisibility(View.GONE);
        if (d.hasRouting && d.experts != null) {
            StringBuilder r = new StringBuilder("路由专家\n");
            for (int i = 0; i < d.experts.length; i++) {
                int idx = d.experts[i];
                r.append("· ").append(OmniAidModel.expertLabel(idx))
                        .append(String.format(Locale.US, " · 权重 %.2f", d.gates[i]))
                        .append(" — ").append(OmniAidModel.expertRole(idx));
                if (i < d.experts.length - 1) {
                    r.append('\n');
                }
            }
            r.append("\n门控 logits  ");
            for (int i = 0; i < d.gateLogits.length; i++) {
                r.append(i > 0 ? ", " : "").append(String.format(Locale.US, "%.3f", d.gateLogits[i]));
            }
            txtRouting.setText(r);
            txtRouting.setVisibility(View.VISIBLE);
        } else {
            txtRouting.setVisibility(View.GONE);
        }

        cardResult.setVisibility(View.VISIBLE);
        refreshModelState();
        scroll.post(() -> scroll.smoothScrollTo(0, cardResult.getTop()));
    }

    /** Video verdict: official mean-logit fusion across all sampled frames. */
    private void showVideoResult(VideoResult r) {
        running = false;
        ui.removeCallbacks(ticker);
        txtStage.setVisibility(View.GONE);
        btnPick.setEnabled(true);
        btnPickVideo.setEnabled(true);
        btnDownload.setEnabled(true);
        btnRun.setEnabled(true);

        boolean fake = r.probFake >= 0.5f;
        txtVerdict.setText(fake ? "AI 生成" : "真实视频");
        txtVerdict.setTextColor(ContextCompat.getColor(this, fake ? R.color.danger : R.color.ok));
        String confidence = r.probFake >= 0.95f || r.probFake <= 0.05f ? "高置信"
                : (r.probFake >= 0.75f || r.probFake <= 0.25f) ? "较可信" : "临界样本";
        txtConfidence.setText(String.format(Locale.US,
                "P(AI) = %.2f%% · %s · 采样 %d 帧", r.probFake * 100, confidence, r.frameCount()));
        probBar.setProbability(r.probFake);
        txtRealPct.setText(String.format(Locale.US, "真实 %.2f%%", (1 - r.probFake) * 100));
        txtFakePct.setText(String.format(Locale.US, "AI 生成 %.2f%%", r.probFake * 100));

        StringBuilder sb = new StringBuilder();
        sb.append("模型  VINA（逐帧 + 时间维 logit 均值融合，与官方 test.py 一致）").append('\n');
        sb.append("视频  ").append(r.width).append('×').append(r.height)
                .append(" · ").append(String.format(Locale.US, "%.1f s", r.durationMs / 1000.0)).append('\n');
        sb.append("采样  ").append(r.refined
                        ? "首轮均匀 4 帧 + 边界复核 4 帧"
                        : "均匀 " + r.frameCount() + " 帧（结论明确，未触发复核）")
                .append('\n');
        sb.append("融合  mean logit ").append(String.format(Locale.US, "%.4f", r.meanLogit))
                .append(" → sigmoid = ").append(String.format(Locale.US, "%.4f", r.probFake)).append('\n');
        sb.append("耗时  ").append(r.millis / 1000.0 > 0.1
                        ? String.format(Locale.US, "%.2f s", r.millis / 1000.0)
                        : r.millis + " ms")
                .append(" · 后端 ").append(r.backend);
        txtDetail.setText(sb.toString());

        StringBuilder fb = new StringBuilder("逐帧结果（时间 · P(AI) · logit）\n");
        for (int i = 0; i < r.frameCount(); i++) {
            fb.append(String.format(Locale.US, "· %5.1f s   %6.2f%%   %+.3f",
                    r.frameTimes[i], r.frameProbs[i] * 100, r.frameLogits[i]));
            if (i < r.frameCount() - 1) fb.append('\n');
        }
        txtFrames.setText(fb);
        txtFrames.setVisibility(View.VISIBLE);
        txtRouting.setVisibility(View.GONE);

        cardResult.setVisibility(View.VISIBLE);
        refreshModelState();
        scroll.post(() -> scroll.smoothScrollTo(0, cardResult.getTop()));
    }

    private void failInference(Throwable t) {
        running = false;
        ui.removeCallbacks(ticker);
        txtStage.setVisibility(View.GONE);
        btnPick.setEnabled(true);
        btnPickVideo.setEnabled(true);
        btnDownload.setEnabled(true);
        refreshModelState();

        String msg = t.getMessage() == null ? t.toString() : t.getMessage();
        new MaterialAlertDialogBuilder(this)
                .setTitle("推理失败")
                .setMessage(msg + "\n\n若提示权重结构错误，说明本地文件与模式不匹配，"
                        + "请删除后重新下载；若提示内存不足，请关闭其他应用后重试。")
                .setPositiveButton("知道了", null)
                .show();
    }

    // ------------------------------------------------------------------ misc

    @Override
    protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        if (imageUri != null) {
            outState.putString("image_uri", imageUri.toString());
        }
        if (videoUri != null) {
            outState.putString("video_uri", videoUri.toString());
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        ui.removeCallbacks(ticker);
        // Leaving the screen stops an active download (the .part file survives); a running
        // inference continues to completion on the process-wide executor, its result is
        // simply dropped because runOnUi() no-ops on a destroyed activity.
        if (downloader != null) {
            downloader.cancel();
        }
    }

    private static String fmtBytes(long b) {
        if (b >= 1L << 30) {
            return String.format(Locale.US, "%.2f GB", b / 1073741824.0);
        }
        if (b >= 1L << 20) {
            return String.format(Locale.US, "%.1f MB", b / 1048576.0);
        }
        if (b >= 1L << 10) {
            return String.format(Locale.US, "%.0f KB", b / 1024.0);
        }
        return b + " B";
    }
}
