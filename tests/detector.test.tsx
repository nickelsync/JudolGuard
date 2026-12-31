// @vitest-environment jsdom
/**
 * Detector component behavior (CF-01/CF-02): both verdict states, the
 * short-text warning, input guards, and zero network requests during
 * prediction (fetch is spied on after the artifact has loaded).
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearArtifactCache } from "../src/lib/artifacts/loader";
import { Detect } from "../src/routes/Detect";
import { EXAMPLES } from "../src/components/detector/shared";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

function artifactResponse(url: string): Response {
  const name = url.split("/").pop() ?? "";
  const body = readFileSync(join(ROOT, "public/artifacts", name), "utf-8");
  return new Response(body, {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

let fetchSpy: ReturnType<typeof vi.fn>;

beforeEach(() => {
  clearArtifactCache();
  fetchSpy = vi.fn(async (url: string) => artifactResponse(url));
  vi.stubGlobal("fetch", fetchSpy);
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function renderDetector() {
  render(
    <MemoryRouter initialEntries={["/detect"]}>
      <Detect />
    </MemoryRouter>,
  );
  const textarea = await screen.findByLabelText(/Indonesian text to analyze/);
  // Wait for the metrics artifact too, so the fetch spy in the network
  // assertion only covers the prediction itself (QA-07 flake fix).
  await screen.findByText(/test macro-F1/);
  return textarea as HTMLTextAreaElement;
}

describe("Detector (CF-01/CF-02)", () => {
  it("promotion verdict: chip, score, highlights, no network on predict", async () => {
    const textarea = await renderDetector();
    fetchSpy.mockClear();
    fireEvent.change(textarea, { target: { value: EXAMPLES[0].text } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze/ }));
    expect(await screen.findByText("Promotion detected")).toBeTruthy();
    expect(screen.getByText(/resembles online gambling promotion/)).toBeTruthy();
    expect(screen.getAllByText(/Model score/)[0]).toBeTruthy();
    expect(screen.getByText(/Probabilitas promosi \(terkalibrasi\)/)).toBeTruthy();
    expect(screen.getByText(/not accuracy/)).toBeTruthy();
    expect(screen.getByText(/not legal evidence/)).toBeTruthy();
    expect(screen.getByText("Top contributing n-grams")).toBeTruthy();
    // Prediction path made zero network requests.
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("non-promotion verdict renders the green state", async () => {
    const textarea = await renderDetector();
    fireEvent.change(textarea, { target: { value: EXAMPLES[2].text } });
    fireEvent.keyDown(textarea, { key: "Enter", ctrlKey: true });
    expect(await screen.findByText("Non-promotion")).toBeTruthy();
    expect(
      screen.getByText(/does not resemble gambling promotion/),
    ).toBeTruthy();
  });

  it.each([
    ["GACOR", "Non-promotion"],
    ["SHOLAT PASTI GACOR", "Non-promotion"],
    ["AYO MAKAN BIAR GACOR", "Non-promotion"],
    ["Yuk daftar slot gacor", "Promotion detected"],
    ["𝐬𝐥𝐨𝐭 🎰 m4xw1n", "Promotion detected"],
    ["Jadwal ujian https://sekolah.example/jadwal", "Non-promotion"],
  ])("renders the verdict for %s", async (text, verdict) => {
    const textarea = await renderDetector();
    fireEvent.change(textarea, { target: { value: text } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze/ }));
    expect(await screen.findByText(verdict)).toBeTruthy();
  });

  it("guards: empty disables Analyze, short text warns", async () => {
    const textarea = await renderDetector();
    const analyze = screen.getByRole("button", {
      name: /Analyze/,
    }) as HTMLButtonElement;
    expect(analyze.disabled).toBe(true);
    fireEvent.change(textarea, { target: { value: "halo" } });
    expect(
      screen.getByText(/Very short text, the result may be unreliable/),
    ).toBeTruthy();
    fireEvent.click(analyze);
    await waitFor(() =>
      expect(
        screen.getAllByText(/Very short text, the result may be unreliable/)
          .length,
      ).toBeGreaterThan(0),
    );
  });

  it("missing model artifact disables prediction with explicit error", async () => {
    fetchSpy.mockImplementation(async () => new Response("nope", { status: 404 }));
    render(
      <MemoryRouter initialEntries={["/detect"]}>
        <Detect />
      </MemoryRouter>,
    );
    expect(
      await screen.findByText(/Model failed to load\. Predictions are disabled\./),
    ).toBeTruthy();
    expect(screen.queryByLabelText(/Indonesian text to analyze/)).toBeNull();
  });
});
