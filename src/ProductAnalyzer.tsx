import React, { useState } from "react";
import { analyzeProductImage } from "./api";
import type { AnalysisResult } from "./types";
import "./ProductAnalyzer.scss";

const ProductAnalyzer: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setResult(null);
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;

    setLoading(true);
    setError(null);

    try {
      const data = await analyzeProductImage(file);
      console.log("data: ", data);
      setResult(data);
    } catch (err) {
      console.error(err);
      setError("Failed to analyze image");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="pa-container">
      <h2>🛍️ AI Visual Attention–Based Product Highlight Analyzer</h2>

      {/* Upload */}
      <input
        className="pa-file-input"
        type="file"
        accept="image/*"
        onChange={handleFileChange}
      />

      {/* Button */}
      <button
        className="pa-btn"
        onClick={handleAnalyze}
        disabled={!file || loading}
      >
        {loading ? "Analyzing..." : "Analyze Image"}
      </button>

      {/* Loader */}
      {loading && <div className="pa-loader"></div>}

      {/* Error */}
      {error && <p className="pa-error">{error}</p>}

      {/* Result */}
      {result && (
        <div className="pa-result">
          {/* Scores */}
          <h3>📊 Attention Scores</h3>
          <p>
            <strong>Product Attention:</strong>{" "}
            {result.product_attention_score}%
          </p>
          <p>
            <strong>Background Distraction:</strong>{" "}
            {result.background_distraction_score}%
          </p>
          <p>
            <strong>Processing Time:</strong>{" "}
            {result.processing_time_seconds}s
          </p>

          {/* Colors */}
          <h3>🎨 Dominant Colors</h3>
          <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
            {result?.foreground_colors?.map((color, idx) => (
              <div
                key={idx}
                className="pa-color-card"
                style={{ background: color.hex }}
              >
                <div>{color.hex}</div>
                <div>{color.percentage}%</div>
              </div>
            ))}
          </div>

          {/* Visual Maps */}
          <h3>🧠 Visual Explanations</h3>

          <div className="pa-grid">
            <ImageCard title="Original Image" data={result.original_image} />
            <ImageCard title="Depth Map" data={result.depth_map} />
            <ImageCard title="Saliency Map" data={result.saliency_map} />
            <ImageCard title="Attention Heatmap" data={result.attention_map} />
            <ImageCard
              title="Attention Overlay"
              data={result.attention_overlay}
            />
          </div>
        </div>
      )}
    </div>
  );
};

const ImageCard: React.FC<{ title: string; data: string }> = ({
  title,
  data,
}) => (
  <div className="pa-image-card">
    <p style={{ textAlign: "center", fontWeight: "bold" }}>{title}</p>
    <img
      src={`data:image/png;base64,${data}`}
      alt={title}
    />
  </div>
);

export default ProductAnalyzer;
