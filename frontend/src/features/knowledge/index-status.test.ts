import { describe, expect, it } from "vitest";
import { indexStatusLabel } from "@/features/knowledge/index-status";
import type { VectorIndexStatus } from "@/types/api";

const available: VectorIndexStatus = {
  available: true, compatible: true, vector_count: 2, embedding_dimensions: 384,
  generation_id: "generation", generation_timestamp: null, embedding_model_identifier: null,
  distance_metric: "inner_product_cosine", error_message: null,
};

describe("index status labels", () => {
  it("distinguishes a missing manifest from other unavailable states", () => {
    expect(indexStatusLabel({ ...available, available: false, compatible: false, error_message: "FAISS index manifest is missing." })).toBe("No index manifest");
    expect(indexStatusLabel({ ...available, available: false, compatible: false, error_message: "Index dimension is incompatible." })).toBe("Index unavailable");
  });

  it("uses only returned availability, compatibility, and vector count", () => {
    expect(indexStatusLabel(available)).toBe("Available and compatible");
    expect(indexStatusLabel({ ...available, vector_count: 0 })).toBe("Compatible, empty");
    expect(indexStatusLabel({ ...available, compatible: false })).toBe("Incompatible");
  });
});