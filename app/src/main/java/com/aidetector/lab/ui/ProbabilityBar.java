package com.aidetector.lab.ui;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import androidx.annotation.Nullable;
import androidx.core.content.ContextCompat;

import com.aidetector.lab.R;

/** Two-tone probability bar: green for "real", red for "AI generated". */
public class ProbabilityBar extends View {

    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF rect = new RectF();
    private final int colorOk;
    private final int colorDanger;
    private float probFake = 0f;

    public ProbabilityBar(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        paint.setStyle(Paint.Style.FILL);
        // Resolved once: onDraw runs per frame and resource lookups belong in setup.
        colorOk = ContextCompat.getColor(context, R.color.ok);
        colorDanger = ContextCompat.getColor(context, R.color.danger);
    }

    public void setProbability(float p) {
        this.probFake = Math.max(0f, Math.min(1f, p));
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float w = getWidth();
        float h = getHeight();
        if (w <= 0 || h <= 0) {
            return;
        }
        float r = h / 2f;

        rect.set(0, 0, w, h);
        paint.setColor(colorOk);
        canvas.drawRoundRect(rect, r, r, paint);

        float fakeWidth = w * probFake;
        if (fakeWidth > 0.5f) {
            rect.set(0, 0, Math.max(fakeWidth, r * 2f), h);
            paint.setColor(colorDanger);
            canvas.drawRoundRect(rect, r, r, paint);
        }

        // Mark the exact split point so a 0.7% result is still visible.
        float x = fakeWidth;
        if (x > 1f && x < w - 1f) {
            paint.setColor(0xCC0B0F16);
            canvas.drawRect(x - dp(1.5f), 0, x + dp(1.5f), h, paint);
        }
    }

    private float dp(float v) {
        return v * getResources().getDisplayMetrics().density;
    }
}
