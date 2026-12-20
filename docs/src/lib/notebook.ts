import type { MarkdownHeading } from "astro";
import { read } from "./files.ts";
import { enhanceFigures, extractHeadings, highlight, markup } from "./markup.ts";
import { renderMath } from "./math.ts";

type Multiline = string | string[];

type RawOutput = {
  output_type: string;
  name?: "stdout" | "stderr";
  text?: Multiline;
  data?: Record<string, Multiline>;
  execution_count?: number | null;
  ename?: string;
  evalue?: string;
  traceback?: string[];
};

type RawCell = {
  cell_type: "markdown" | "code" | "raw";
  source: Multiline;
  execution_count?: number | null;
  outputs?: RawOutput[];
};

type RawNotebook = {
  cells: RawCell[];
  metadata?: {
    kernelspec?: { language?: string };
    language_info?: { name?: string };
  };
};

export type NotebookOutput =
  | { kind: "stream"; name: "stdout" | "stderr"; text: string }
  | {
      kind: "image";
      mime: "image/png" | "image/jpeg" | "image/svg+xml";
      data: string;
      alt: string;
      executionCount?: number | null;
    }
  | { kind: "html"; html: string; executionCount?: number | null }
  | { kind: "text"; text: string; executionCount?: number | null }
  | { kind: "error"; text: string };

export type NotebookCell =
  | { kind: "markdown"; html: string }
  | { kind: "code"; executionCount: number | null; codeHtml: string; outputs: NotebookOutput[] }
  | { kind: "raw"; text: string };

const join = (value?: Multiline) => (Array.isArray(value) ? value.join("") : (value ?? ""));
const stripAnsi = (text: string) => text.replace(/\x1b\[[0-9;]*[a-zA-Z]/g, "");

function renderOutputs(
  rawOutputs: RawOutput[] | undefined,
  cellCount: number | null | undefined,
  src: string,
  section: string,
): NotebookOutput[] {
  const outputs: NotebookOutput[] = [];
  for (const out of rawOutputs ?? []) {
    if (out.output_type === "stream") {
      const name = out.name === "stderr" ? "stderr" : "stdout";
      const text = stripAnsi(join(out.text));
      const prev = outputs.at(-1);
      if (prev?.kind === "stream" && prev.name === name) {
        prev.text += text;
      } else if (text) {
        outputs.push({ kind: "stream", name, text });
      }
      continue;
    }

    if (out.output_type === "error") {
      const text = out.traceback?.length
        ? stripAnsi(out.traceback.join("\n"))
        : [out.ename, out.evalue].filter(Boolean).join(": ");
      if (text) outputs.push({ kind: "error", text });
      continue;
    }

    if (out.output_type !== "display_data" && out.output_type !== "execute_result") continue;
    const data = out.data ?? {};
    const executionCount =
      out.output_type === "execute_result" ? (out.execution_count ?? cellCount ?? null) : undefined;

    if (data["image/svg+xml"]) {
      outputs.push({
        kind: "image",
        mime: "image/svg+xml",
        data: join(data["image/svg+xml"]).trim(),
        alt: section,
        executionCount,
      });
    } else if (data["image/png"]) {
      outputs.push({
        kind: "image",
        mime: "image/png",
        data: join(data["image/png"]).trim(),
        alt: section,
        executionCount,
      });
    } else if (data["image/jpeg"]) {
      outputs.push({
        kind: "image",
        mime: "image/jpeg",
        data: join(data["image/jpeg"]).trim(),
        alt: section,
        executionCount,
      });
    } else if (data["text/html"]) {
      outputs.push({ kind: "html", html: join(data["text/html"]), executionCount });
    } else if (data["text/latex"]) {
      outputs.push({
        kind: "html",
        html: renderMath(
          join(data["text/latex"])
            .replace(/^\$\$|\$\$$/g, "")
            .trim(),
          true,
        ),
        executionCount,
      });
    } else if (data["text/markdown"]) {
      outputs.push({
        kind: "html",
        html: markup(join(data["text/markdown"]), src),
        executionCount,
      });
    } else if (data["text/plain"]) {
      outputs.push({ kind: "text", text: stripAnsi(join(data["text/plain"])), executionCount });
    }
  }
  return outputs;
}

export function loadNotebook(file: string, src: string) {
  const nb: RawNotebook = JSON.parse(read(file));
  const lang = nb.metadata?.language_info?.name ?? nb.metadata?.kernelspec?.language ?? "python";
  let title = "";
  let section = file;
  const headings: MarkdownHeading[] = [];
  const cells: NotebookCell[] = [];

  for (const raw of nb.cells) {
    const source = join(raw.source);
    if (raw.cell_type === "markdown") {
      let body = source;
      if (!title) {
        const match = body.match(/^# (.+?)\s*$/m);
        if (match) {
          title = match[1].replaceAll("`", "");
          section = title;
          body = body.replace(/^# .+\n?/m, "");
        }
      }
      const html = enhanceFigures(markup(body, src));
      const found = extractHeadings(html);
      if (found.length) {
        headings.push(...found);
        section = found.at(-1)!.text;
      }
      if (html.trim()) cells.push({ kind: "markdown", html });
      continue;
    }

    if (raw.cell_type === "code") {
      const outputs = renderOutputs(raw.outputs, raw.execution_count, src, section);
      if (!source.trim() && !outputs.length) continue;
      cells.push({
        kind: "code",
        executionCount: raw.execution_count ?? null,
        codeHtml: highlight(source, lang),
        outputs,
      });
      continue;
    }

    if (source.trim()) cells.push({ kind: "raw", text: source });
  }

  return { title, headings, cells };
}
