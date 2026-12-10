// Build docs/report/Technical-Report.docx from docs/technical-report.md.
//
//   cd tools/report && npm install && npm run build
//
// * The Markdown file is the source of truth; this script only converts it.
// * Mermaid diagrams are rendered to PNG with a local Chrome / Edge (puppeteer-core, no
//   browser download) and cached in docs/report/figures/<hash>.png, so unchanged diagrams
//   are not re-rendered and the build works offline once the figures exist.
// * Unfilled `[[FILL …]]` markers are highlighted yellow so they are easy to find in Word.
// * Supported Markdown: headings, paragraphs, bold/italic/code/links, bullet and numbered
//   lists (2 levels), tables, block quotes, code blocks, Mermaid blocks.
//
// Environment: CHROME_PATH to override the browser path.

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import { marked } from "marked";
import {
  AlignmentType, BorderStyle, Document, ExternalHyperlink, Footer, Header, HeadingLevel, ImageRun,
  LevelFormat, Packer, PageBreak, PageNumber, Paragraph, ShadingType, Table, TableCell, TableOfContents, TableRow,
  TextRun, WidthType,
} from "docx";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..", "..");
// SUBMIT=1 builds the submission version (see make_submission.py) instead of the working copy.
const SUBMIT = process.env.SUBMIT === "1";
const SRC = path.join(ROOT, "docs", SUBMIT ? "technical-report-submission.md" : "technical-report.md");
const OUT_DIR = path.join(ROOT, "docs", "report");
const FIG_DIR = path.join(OUT_DIR, "figures");
const OUT = path.join(OUT_DIR, SUBMIT ? "Technical-Report-Submission.docx" : "Technical-Report.docx");
const MERMAID_VERSION = "12.4.1";
const MERMAID_URL = `https://cdn.jsdelivr.net/npm/mermaid@${MERMAID_VERSION}/dist/mermaid.min.js`;
const MERMAID_CACHE = path.join(HERE, ".cache", `mermaid-${MERMAID_VERSION}.min.js`);

// A4, 1-inch margins → text width in DXA (1440 per inch) and in pixels at 96 dpi.
const PAGE = { width: 11906, height: 16838, margin: 1440 };
const TEXT_DXA = PAGE.width - 2 * PAGE.margin;
const TEXT_PX = Math.floor((TEXT_DXA / 1440) * 96);
const MAX_IMG_PX_H = 820;
const FONT = "Calibri";
const MONO = "Consolas";

const FILL_RE = /\[\[FILL[^\]]*\]\]/g;

// ---------------------------------------------------------------- Mermaid rendering
function findBrowser() {
  const candidates = [
    process.env.CHROME_PATH,
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/microsoft-edge",
  ].filter(Boolean);
  return candidates.find((p) => fs.existsSync(p));
}

async function ensureMermaid() {
  if (fs.existsSync(MERMAID_CACHE)) return MERMAID_CACHE;
  fs.mkdirSync(path.dirname(MERMAID_CACHE), { recursive: true });
  console.log(`downloading ${MERMAID_URL}`);
  const res = await fetch(MERMAID_URL);
  if (!res.ok) throw new Error(`mermaid download failed: HTTP ${res.status}`);
  fs.writeFileSync(MERMAID_CACHE, Buffer.from(await res.arrayBuffer()));
  return MERMAID_CACHE;
}

let browserPromise = null;
async function getPage() {
  if (!browserPromise) {
    const executablePath = findBrowser();
    if (!executablePath) throw new Error("No Chrome/Edge found: set CHROME_PATH (needed only to render new diagrams)");
    const { default: puppeteer } = await import("puppeteer-core");
    browserPromise = puppeteer.launch({ executablePath, headless: true, args: ["--no-sandbox"] });
  }
  const browser = await browserPromise;
  const page = await browser.newPage();
  await page.setViewport({ width: 1400, height: 1000, deviceScaleFactor: 2 });
  await page.setContent('<!DOCTYPE html><html><body style="margin:0;padding:8px;background:#fff"><div id="c"></div></body></html>');
  await page.addScriptTag({ path: await ensureMermaid() });
  return page;
}

async function renderMermaid(code) {
  const hash = crypto.createHash("sha256").update(MERMAID_VERSION + "\n" + code).digest("hex").slice(0, 16);
  const file = path.join(FIG_DIR, `${hash}.png`);
  if (!fs.existsSync(file)) {
    console.log(`rendering diagram ${hash}`);
    const page = await getPage();
    const size = await page.evaluate(async (src) => {
      // global `mermaid` comes from the injected UMD bundle
      mermaid.initialize({ startOnLoad: false, theme: "neutral", securityLevel: "strict",
        fontFamily: "Calibri, Arial, sans-serif" });
      const { svg } = await mermaid.render("fig" + Math.random().toString(36).slice(2), src);
      document.getElementById("c").innerHTML = svg;
      const r = document.querySelector("#c svg").getBoundingClientRect();
      return { w: Math.ceil(r.width), h: Math.ceil(r.height) };
    }, code);
    await page.setViewport({ width: Math.max(400, size.w + 16), height: Math.max(300, size.h + 16), deviceScaleFactor: 2 });
    const el = await page.$("#c svg");
    fs.mkdirSync(FIG_DIR, { recursive: true });
    fs.writeFileSync(file, await el.screenshot({ type: "png" }));
    await page.close();
  }
  return file;
}

function pngSize(buf) {
  // PNG IHDR: width and height are big-endian uint32 at bytes 16 and 20
  return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
}

// ---------------------------------------------------------------- inline rendering
const decode = (s) => s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"')
  .replace(/&#39;/g, "'").replace(/&amp;/g, "&");

// Inline tokens → flat segments {text, bold, italics, code, link}
function segments(tokens, style = {}) {
  const out = [];
  for (const t of tokens || []) {
    switch (t.type) {
      case "strong": out.push(...segments(t.tokens, { ...style, bold: true })); break;
      case "em": out.push(...segments(t.tokens, { ...style, italics: true })); break;
      case "del": out.push(...segments(t.tokens, { ...style, strike: true })); break;
      case "codespan": out.push({ ...style, code: true, text: decode(t.text).replace(/\n/g, " ") }); break;
      case "link": out.push(...segments(t.tokens, { ...style, link: t.href })); break;
      case "br": out.push({ ...style, text: "\n" }); break;
      case "image": out.push({ ...style, italics: true, text: `[image: ${t.text}]` }); break;
      case "html": break;
      case "text":
      case "escape":
        if (t.tokens && t.tokens.length) out.push(...segments(t.tokens, style));
        else out.push({ ...style, text: decode(t.text).replace(/\n/g, " ") }); // soft line break = space
        break;
      default:
        if (t.tokens) out.push(...segments(t.tokens, style));
        else if (t.text) out.push({ ...style, text: decode(t.text) });
    }
  }
  return out;
}

// Mark the parts of segments that fall inside [[FILL …]] (markers may span segments).
function markFill(segs) {
  const full = segs.map((s) => s.text).join("");
  const ranges = [...full.matchAll(FILL_RE)].map((m) => [m.index, m.index + m[0].length]);
  if (!ranges.length) return segs;
  const out = [];
  let pos = 0;
  for (const s of segs) {
    const start = pos, end = pos + s.text.length;
    const cuts = new Set([start, end]);
    for (const [a, b] of ranges) { if (a > start && a < end) cuts.add(a); if (b > start && b < end) cuts.add(b); }
    const pts = [...cuts].sort((x, y) => x - y);
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1];
      const inFill = ranges.some(([ra, rb]) => a >= ra && b <= rb);
      out.push({ ...s, text: s.text.slice(a - start, b - start), fill: inFill });
    }
    pos = end;
  }
  return out;
}

function runs(segs, base = {}) {
  const children = [];
  for (const s of markFill(segs)) {
    if (!s.text) continue;
    const parts = s.text.split("\n");
    parts.forEach((part, i) => {
      const run = new TextRun({
        text: part, break: i > 0 ? 1 : undefined,
        bold: s.bold || base.bold, italics: s.italics || base.italics, strike: s.strike,
        font: s.code ? MONO : FONT, size: s.code ? (base.size || 22) - 2 : base.size,
        color: s.link && /^https?:/.test(s.link) ? "1F4E9E" : base.color,
        underline: s.link && /^https?:/.test(s.link) ? {} : undefined,
        highlight: s.fill ? "yellow" : undefined,
      });
      children.push(s.link && /^https?:/.test(s.link) ? new ExternalHyperlink({ link: s.link, children: [run] }) : run);
    });
  }
  return children;
}

// ---------------------------------------------------------------- block rendering
const cellText = (cell) => segments(cell.tokens).map((s) => s.text).join("");

function table(tok) {
  const ncol = tok.header.length;
  const lens = tok.header.map((h, i) => {
    const all = [cellText(h), ...tok.rows.map((r) => cellText(r[i] || { tokens: [] }))];
    return Math.min(60, Math.max(6, ...all.map((s) => s.length)));
  });
  const total = lens.reduce((a, b) => a + b, 0);
  let widths = lens.map((l) => Math.max(Math.round(TEXT_DXA * 0.07), Math.round((TEXT_DXA * l) / total)));
  const scale = TEXT_DXA / widths.reduce((a, b) => a + b, 0);
  widths = widths.map((w) => Math.floor(w * scale));
  widths[ncol - 1] += TEXT_DXA - widths.reduce((a, b) => a + b, 0);

  const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const mkCell = (cell, i, header) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    borders,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    shading: header ? { fill: "DCE6F1", type: ShadingType.CLEAR, color: "auto" } : undefined,
    children: [new Paragraph({
      spacing: { before: 0, after: 0 },
      alignment: tok.align?.[i] === "right" ? AlignmentType.RIGHT : tok.align?.[i] === "center" ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: runs(segments(cell.tokens), { size: 18, bold: header }),
    })],
  });
  return new Table({
    width: { size: TEXT_DXA, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: tok.header.map((h, i) => mkCell(h, i, true)) }),
      ...tok.rows.map((r) => new TableRow({ children: r.map((c, i) => mkCell(c, i, false)) })),
    ],
  });
}

let listInstance = 0;
function list(tok, level, out) {
  const instance = ++listInstance;
  for (const item of tok.items) {
    let first = true;
    for (const child of item.tokens) {
      if (child.type === "list") { list(child, Math.min(level + 1, 1), out); continue; }
      if (child.type === "table") { out.push(table(child)); continue; }
      if (child.type === "code") { code(child, out); continue; }
      const segs = segments(child.tokens || [{ type: "text", text: child.text || "" }]);
      out.push(new Paragraph({
        numbering: first ? { reference: tok.ordered ? "numbers" : "bullets", level, instance } : undefined,
        indent: first ? undefined : { left: 720 * (level + 1) },
        spacing: { after: 60 },
        children: runs(segs),
      }));
      first = false;
    }
  }
}

function code(tok, out) {
  for (const line of tok.text.split("\n")) {
    out.push(new Paragraph({
      spacing: { before: 0, after: 0 },
      shading: { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" },
      children: [new TextRun({ text: line || " ", font: MONO, size: 17 })],
    }));
  }
  out.push(new Paragraph({ spacing: { after: 80 }, children: [] }));
}

async function figure(tok, caption, out) {
  const file = await renderMermaid(tok.text);
  const data = fs.readFileSync(file);
  const { w, h } = pngSize(data);            // device pixels (2× CSS)
  let width = w / 2, height = h / 2;
  const k = Math.min(1, TEXT_PX / width, MAX_IMG_PX_H / height);
  width = Math.round(width * k); height = Math.round(height * k);
  out.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: "png", data, transformation: { width, height } })] }));
  if (caption) {
    out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: runs(caption, { italics: true, size: 20, color: "404040" }) }));
  }
}

const isFigureCaption = (tok) => tok?.type === "paragraph" && tok.tokens?.length === 1 &&
  tok.tokens[0].type === "em" && /^Figure \d+/.test(cellText(tok.tokens[0]));

let firstHeadingAt = -1; // index in the body of the first section heading (TOC goes before it)

async function blocks(tokens) {
  const out = [];
  let titleDone = false;
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    switch (tok.type) {
      case "heading": {
        if (tok.depth === 1 && !titleDone) {
          out.push(new Paragraph({ heading: HeadingLevel.TITLE, children: runs(segments(tok.tokens)) }));
          titleDone = true;
          break;
        }
        const level = [null, HeadingLevel.HEADING_1, HeadingLevel.HEADING_1, HeadingLevel.HEADING_2,
          HeadingLevel.HEADING_3, HeadingLevel.HEADING_3, HeadingLevel.HEADING_3][tok.depth];
        if (firstHeadingAt < 0) firstHeadingAt = out.length;
        out.push(new Paragraph({ heading: level, children: runs(segments(tok.tokens)) }));
        break;
      }
      case "paragraph":
        if (isFigureCaption(tok) && tokens[i + 2]?.type === "code" && tokens[i + 2].lang === "mermaid") break;
        if (isFigureCaption(tok) && tokens[i + 1]?.type === "code" && tokens[i + 1].lang === "mermaid") break;
        out.push(new Paragraph({ spacing: { after: 120 }, children: runs(segments(tok.tokens)) }));
        break;
      case "list": list(tok, 0, out); break;
      case "table":
        out.push(table(tok));
        out.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
        break;
      case "code":
        if (tok.lang === "mermaid") {
          const prev = [tokens[i - 1], tokens[i - 2]].find(isFigureCaption);
          await figure(tok, prev ? segments(prev.tokens) : null, out);
        } else code(tok, out);
        break;
      case "blockquote":
        for (const child of tok.tokens) {
          if (child.type !== "paragraph") continue;
          out.push(new Paragraph({
            spacing: { before: 60, after: 120 }, indent: { left: 240 },
            border: { left: { style: BorderStyle.SINGLE, size: 18, color: "8EA9DB", space: 8 } },
            shading: { fill: "F3F6FB", type: ShadingType.CLEAR, color: "auto" },
            children: runs(segments(child.tokens), { size: 20 }),
          }));
        }
        break;
      case "hr": case "space": case "html": break;
      default:
        if (tok.text) out.push(new Paragraph({ children: [new TextRun(tok.text)] }));
    }
  }
  return out;
}

// ---------------------------------------------------------------- document
async function main() {
  const md = fs.readFileSync(SRC, "utf8");
  const tokens = marked.lexer(md, { gfm: true });
  const body = await blocks(tokens);

  const fills = (md.match(FILL_RE) || []).length;
  const doc = new Document({
    creator: "RAGOps report builder",
    title: "Technical Report — Scalable RAG System with RAGOps",
    features: { updateFields: true },
    styles: {
      default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { after: 100, line: 276 } } } },
      paragraphStyles: [
        { id: "Title", name: "Title", basedOn: "Normal", next: "Normal",
          run: { font: FONT, size: 40, bold: true, color: "1F3864" },
          paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 32, bold: true, color: "1F3864" },
          paragraph: { spacing: { before: 360, after: 120 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 26, bold: true, color: "2F5496" },
          paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
        { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 23, bold: true, color: "2F5496" },
          paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
      ],
    },
    numbering: {
      config: [
        { reference: "bullets", levels: [
          { level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
          { level: 1, format: LevelFormat.BULLET, text: "\u2013", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 1440, hanging: 360 } } } },
        ] },
        { reference: "numbers", levels: [
          { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
          { level: 1, format: LevelFormat.LOWER_LETTER, text: "%2)", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 1440, hanging: 360 } } } },
        ] },
      ],
    },
    sections: [{
      properties: { page: { size: { width: PAGE.width, height: PAGE.height },
        margin: { top: PAGE.margin, bottom: PAGE.margin, left: PAGE.margin, right: PAGE.margin } } },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
        children: [new TextRun({ text: "Scalable RAG System with RAGOps — Technical Report", size: 16, color: "808080" })] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], size: 16, color: "808080" })] })] }) },
      children: withToc(body),
    }],
  });

  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.writeFileSync(OUT, await Packer.toBuffer(doc));
  if (browserPromise) await (await browserPromise).close();
  console.log(`wrote ${path.relative(ROOT, OUT)} — ${fills} [[FILL]] marker(s) still open`);
}

// Table of contents right before the first Heading 1 (after the title block).
function withToc(body) {
  const idx = firstHeadingAt;
  const toc = [
    new Paragraph({ spacing: { before: 240, after: 120 }, children: [new TextRun({ text: "Contents", bold: true, size: 32, color: "1F3864" })] }),
    new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
    new Paragraph({ children: [new TextRun({ text: "(If the contents list is empty, right-click it in Word and choose Update Field.)",
      italics: true, size: 18, color: "808080" })] }),
    new Paragraph({ children: [new PageBreak()] }),
  ];
  if (idx < 0) return [...toc, ...body];
  return [...body.slice(0, idx), ...toc, ...body.slice(idx)];
}

main().catch((err) => { console.error(err); process.exit(1); });
