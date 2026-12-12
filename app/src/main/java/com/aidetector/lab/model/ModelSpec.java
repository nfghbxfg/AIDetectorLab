package com.aidetector.lab.model;

/**
 * Static description of one downloadable checkpoint.
 *
 * <p>Everything the UI needs to describe and fetch a model lives here, so links can be
 * updated in one place without touching activities or the download code.
 */
public final class ModelSpec {

    public final String id;
    public final String title;
    public final String tagline;
    public final String fileName;

    /** Direct download URL. Hugging Face models use the hf-mirror.com mirror. */
    public final String downloadUrl;
    /** Upstream project page. GitHub resources deliberately use github.com, not a mirror. */
    public final String projectUrl;
    /** Paper / model card, for the "来源" row in the UI. */
    public final String referenceUrl;

    public final long sizeBytes;
    public final String sha256;

    public final String architecture;
    public final String runtime;
    public final String license;

    public ModelSpec(String id, String title, String tagline, String fileName,
                     String downloadUrl, String projectUrl, String referenceUrl,
                     long sizeBytes, String sha256,
                     String architecture, String runtime, String license) {
        this.id = id;
        this.title = title;
        this.tagline = tagline;
        this.fileName = fileName;
        this.downloadUrl = downloadUrl;
        this.projectUrl = projectUrl;
        this.referenceUrl = referenceUrl;
        this.sizeBytes = sizeBytes;
        this.sha256 = sha256;
        this.architecture = architecture;
        this.runtime = runtime;
        this.license = license;
    }

    public String sizeLabel() {
        double gb = sizeBytes / 1024.0 / 1024.0 / 1024.0;
        return String.format(java.util.Locale.US, "%.2f GB", gb);
    }

    public String hostLabel() {
        try {
            return new java.net.URL(downloadUrl).getHost();
        } catch (Exception e) {
            return downloadUrl;
        }
    }
}
