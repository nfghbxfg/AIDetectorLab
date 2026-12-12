package com.aidetector.lab;

import android.content.Intent;
import android.graphics.Color;
import android.os.Bundle;
import android.widget.TextView;

import androidx.appcompat.app.AppCompatActivity;

import com.aidetector.lab.ml.Nn;
import com.aidetector.lab.model.ModelCatalog;
import com.aidetector.lab.model.ModelSpec;
import com.aidetector.lab.model.ModelStore;

/** Mode picker. Each card opens a self-contained detector screen. */
public class MainActivity extends AppCompatActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        findViewById(R.id.btnOmni).setOnClickListener(
                v -> open(ModelCatalog.ID_OMNIAID));
        findViewById(R.id.btnVina).setOnClickListener(
                v -> open(ModelCatalog.ID_VINA));

        ((TextView) findViewById(R.id.txtStorage)).setText(
                "模型目录：" + ModelStore.dir(this).getAbsolutePath());

        // Probe the native backend off the main thread: the first OpenBLAS call loads .so files.
        new Thread(() -> {
            String probe;
            try {
                probe = Nn.backendReport();
            } catch (Throwable t) {
                probe = "不可用：" + t;
            }
            final String report = probe;
            runOnUiThread(() -> ((TextView) findViewById(R.id.txtBackend)).setText(report));
        }, "backend-probe").start();
    }

    @Override
    protected void onResume() {
        super.onResume();
        bindStatus(R.id.txtOmniStatus, ModelCatalog.OMNIAID);
        bindStatus(R.id.txtVinaStatus, ModelCatalog.VINA);
    }

    private void open(String id) {
        Intent intent = new Intent(this, DetectorActivity.class);
        intent.putExtra(DetectorActivity.EXTRA_MODE, id);
        startActivity(intent);
    }

    private void bindStatus(int viewId, ModelSpec spec) {
        TextView tv = findViewById(viewId);
        if (ModelStore.isVerified(this, spec)) {
            tv.setText("已就绪 · SHA-256 校验通过");
            tv.setTextColor(0xFF2ED3A3);
        } else if (ModelStore.isComplete(this, spec)) {
            tv.setText("已下载 · 待校验");
            tv.setTextColor(0xFFF5B942);
        } else {
            tv.setText("模型未下载 · " + spec.sizeLabel());
            tv.setTextColor(0xFF5E6B7E);
        }
    }
}
