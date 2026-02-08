export interface DominantColor {
  rgb: number[];
  hex: string;
  percentage: number;
}

export interface AnalysisResult {
  product_attention_score: number;
  background_distraction_score: number;
  mask_visualization: string;

  foreground_colors: DominantColor[];

  depth_map: string;
  saliency_map: string;
  attention_map: string;
  attention_overlay: string;
  original_image: string;


  processing_time_seconds: number;
}
  