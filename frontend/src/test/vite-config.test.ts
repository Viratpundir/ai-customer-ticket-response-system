// @vitest-environment node

import { mkdtempSync, rmdirSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import viteConfig from "../../vite.config";

let directory: string;

beforeEach(() => {
  directory = mkdtempSync(join(tmpdir(), "ntt-vite-proxy-"));
  writeFileSync(join(directory, ".env"), "");
  vi.stubEnv("DEV_API_PROXY_TARGET", undefined);
  vi.spyOn(process, "cwd").mockReturnValue(directory);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  unlinkSync(join(directory, ".env"));
  rmdirSync(directory);
});

async function configuration() {
  return typeof viteConfig === "function"
    ? await viteConfig({ command: "serve", mode: "development" })
    : viteConfig;
}

describe("development API proxy configuration", () => {
  it("uses the copied frontend environment file without a shell override", async () => {
    writeFileSync(join(directory, ".env"), "DEV_API_PROXY_TARGET=http://127.0.0.1:8123\n");
    const config = await configuration();
    expect(config.server?.proxy?.["/api"]).toEqual({
      target: "http://127.0.0.1:8123",
      changeOrigin: true,
    });
  });

  it("preserves an explicit process-environment override", async () => {
    writeFileSync(join(directory, ".env"), "DEV_API_PROXY_TARGET=http://127.0.0.1:8123\n");
    vi.stubEnv("DEV_API_PROXY_TARGET", "http://127.0.0.1:8124");
    const config = await configuration();
    expect(config.server?.proxy?.["/api"]).toEqual({
      target: "http://127.0.0.1:8124",
      changeOrigin: true,
    });
  });

  it("does not enable the proxy when no target is configured", async () => {
    expect((await configuration()).server?.proxy).toBeUndefined();
  });
});
