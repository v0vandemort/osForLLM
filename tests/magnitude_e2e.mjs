// End-to-end through the Magnitude web app (acceptance D2):
// open http://127.0.0.1:10100, Chat, pick the "asm OS" model, ask, expect the answer in the chat.
// usage: node magnitude_e2e.mjs <expected-substring> [screenshot.png]
import { chromium } from "playwright";

const expected = process.argv[2] || "Paris";
const shot = process.argv[3] || "magnitude-e2e.png";
const QUESTION = "What is the capital of France? Answer in one word.";

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
const step = (m) => console.log(`[e2e] ${m}`);
try {
  step("open Magnitude");
  await page.goto("http://127.0.0.1:10100", { waitUntil: "domcontentloaded", timeout: 120_000 });

  step("go to Chat");
  const chatTab = page.getByRole("button", { name: /^Chat$/ }).or(page.getByRole("link", { name: /^Chat$/ }));
  await chatTab.first().click({ timeout: 120_000 });

  step("pick the asm OS model");
  const picker = page.getByRole("button", { name: /^Model and thinking:/ });
  await picker.waitFor({ timeout: 120_000 });
  const current = (await picker.getAttribute("aria-label")) || "";
  step(`picker: ${current}`);
  if (!/asm OS/.test(current)) {
    await picker.click();
    const option = page.getByRole("listbox", { name: "Model" }).getByRole("option", { name: /asm OS/ });
    const names = await page.getByRole("listbox", { name: "Model" }).getByRole("option").allInnerTexts();
    step(`models offered: ${JSON.stringify(names)}`);
    await option.first().click({ timeout: 30_000 });
  }

  step("ask");
  const box = page.getByRole("textbox", { name: "Message" });
  await box.fill(QUESTION);
  await page.getByRole("button", { name: "Send message" }).click();

  step(`wait for "${expected}"`);
  const chat = page.getByRole("region", { name: "Chat" });
  await chat.getByText(new RegExp(expected, "i")).last().waitFor({ timeout: 900_000 });
  const text = (await chat.innerText()).replace(/\s+/g, " ").slice(-400);
  step(`chat tail: ${text}`);
  console.log(`::notice title=Magnitude chat answer::${text.replace(/%/g, "%25")}`);
  await page.screenshot({ path: shot, fullPage: true });
  step("PASS");
} catch (e) {
  await page.screenshot({ path: shot, fullPage: true }).catch(() => {});
  const body = (await page.locator("body").innerText().catch(() => "")).replace(/\s+/g, " ").slice(0, 1500);
  console.log(`::error title=Magnitude e2e failed::${String(e).split("\n")[0].replace(/%/g, "%25")} | page: ${body.replace(/%/g, "%25")}`);
  process.exitCode = 1;
} finally {
  await browser.close();
}
