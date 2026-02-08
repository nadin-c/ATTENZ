import type { AnalysisResult } from "./types";

export async function analyzeProductImage(
  file: File
): Promise<AnalysisResult> {
  const formData = new FormData();
  formData.append("image", file);

  const response = await fetch("http://localhost:8000/analyze-product", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error("Analysis failed");
  }

  return response.json();
}
