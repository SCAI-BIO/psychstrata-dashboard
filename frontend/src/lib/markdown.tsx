import { Fragment, type ReactNode } from "react";

const PMID_NUMBERS = String.raw`\d{4,9}(?:\s*(?:,|;|and|&)\s*(?:PMIDs?\s*:?\s*)?\d{4,9})*`;
const PMID_CITATION = String.raw`PMIDs?\s*:?\s*${PMID_NUMBERS}`;
const INLINE_PATTERN = new RegExp(
  [
    String.raw`(?<bold>\*\*[^*]+\*\*)`,
    String.raw`(?<italic>\*[^*\n]+\*)`,
    String.raw`(?<paren>\(\s*(?:${PMID_CITATION}|${PMID_NUMBERS})\s*\))`,
    String.raw`(?<bare>\b${PMID_CITATION})`,
  ].join("|"),
  "i"
);
const PMID_NUMBER_PATTERN = /\d{4,9}/g;

/** Sequential reference numbers assigned to PMIDs in order of appearance. */
type PmidRegistry = Map<string, number>;

function pmidHref(pmid: string): string {
  return `https://pubmed.ncbi.nlm.nih.gov/${pmid}/`;
}

function referenceNumber(pmid: string, pmids: PmidRegistry): number {
  let reference = pmids.get(pmid);
  if (reference === undefined) {
    reference = pmids.size + 1;
    pmids.set(pmid, reference);
  }
  return reference;
}

/**
 * Renders **bold** spans, *italic* spans and PMID citations inside a single line
 * of text. PMIDs become numbered `[n]` links to PubMed, numbered by order of
 * appearance.
 */
export function renderInlineMarkdown(text: string, registry?: PmidRegistry): ReactNode {
  const pmids = registry ?? new Map<string, number>();
  const nodes: ReactNode[] = [];
  const pattern = new RegExp(INLINE_PATTERN.source, "gi");
  let lastIndex = 0;
  let key = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(<Fragment key={`text-${key++}`}>{text.slice(lastIndex, match.index)}</Fragment>);
    }

    const groups = match.groups ?? {};

    if (groups.bold) {
      nodes.push(<strong key={`strong-${key++}`}>{groups.bold.slice(2, -2)}</strong>);
      lastIndex = pattern.lastIndex;
      continue;
    }

    if (groups.italic) {
      nodes.push(<em key={`em-${key++}`}>{groups.italic.slice(1, -1)}</em>);
      lastIndex = pattern.lastIndex;
      continue;
    }

    const citation = groups.paren ?? groups.bare ?? "";
    const pmidsInCitation = citation.match(PMID_NUMBER_PATTERN) ?? [];

    nodes.push(
      <Fragment key={`pmids-${key++}`}>
        {pmidsInCitation.map((pmid, position) => (
          <Fragment key={`pmid-${key++}`}>
            {position > 0 ? ", " : ""}
            <a
              href={pmidHref(pmid)}
              target="_blank"
              rel="noreferrer"
              title={`View PMID ${pmid} on PubMed`}
              className="font-medium text-blue-700 dark:text-blue-300 hover:underline"
            >
              [{referenceNumber(pmid, pmids)}]
            </a>
          </Fragment>
        ))}
      </Fragment>
    );

    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(<Fragment key={`text-${key++}`}>{text.slice(lastIndex)}</Fragment>);
  }

  return nodes;
}

type MarkdownBlock =
  | { kind: "heading"; text: string }
  | { kind: "paragraph"; text: string }
  | { kind: "list"; items: string[] };

const BULLET_PATTERN = /^[-*+]\s+/;
const ATX_HEADING_PATTERN = /^#{1,6}\s+(.*)$/;
const BOLD_HEADING_PATTERN = /^\*\*(.+?)\*\*:?\s*$/;

function headingText(line: string): string | null {
  const atxMatch = line.match(ATX_HEADING_PATTERN);
  if (atxMatch) {
    return atxMatch[1].replace(/\*\*/g, "").trim();
  }
  const boldMatch = line.match(BOLD_HEADING_PATTERN);
  return boldMatch ? boldMatch[1].trim() : null;
}

/**
 * Splits the explanation into blocks. Models sometimes hard-wrap their output,
 * so lines that do not start a new block continue the current paragraph or
 * bullet instead of becoming separate paragraphs.
 */
function parseBlocks(summary: string): MarkdownBlock[] {
  const blocks: MarkdownBlock[] = [];
  let paragraph: string[] = [];
  let list: string[] = [];
  let item: string[] = [];

  const flushParagraph = () => {
    if (paragraph.length > 0) {
      blocks.push({ kind: "paragraph", text: paragraph.join(" ") });
      paragraph = [];
    }
  };
  const flushItem = () => {
    if (item.length > 0) {
      list.push(item.join(" "));
      item = [];
    }
  };
  const flushList = () => {
    flushItem();
    if (list.length > 0) {
      blocks.push({ kind: "list", items: list });
      list = [];
    }
  };

  for (const rawLine of summary.split("\n")) {
    const line = rawLine.trim();
    if (!line) {
      flushParagraph();
      flushList();
      continue;
    }

    if (BULLET_PATTERN.test(line)) {
      flushParagraph();
      flushItem();
      item.push(line.replace(BULLET_PATTERN, "").trim());
      continue;
    }

    const heading = headingText(line);
    if (heading) {
      flushParagraph();
      flushList();
      blocks.push({ kind: "heading", text: heading });
      continue;
    }

    if (item.length > 0) {
      item.push(line);
      continue;
    }

    paragraph.push(line);
  }

  flushParagraph();
  flushList();
  return blocks;
}

/**
 * Minimal block-level markdown renderer for the LLM explanation:
 * supports `#`/`**heading**` headings, `- bullet` lists, and paragraphs.
 * PMID citations are rendered as numbered links to PubMed.
 */
export function renderSummaryMarkdown(summary: string): ReactNode {
  const pmids: PmidRegistry = new Map();
  const blocks = parseBlocks(summary).map((block, index) => {
    if (block.kind === "heading") {
      return (
        <h4 key={`heading-${index}`} className="text-sm font-semibold text-slate-900 dark:text-slate-400 mt-4 mb-1 first:mt-0">
          {block.text}
        </h4>
      );
    }

    if (block.kind === "list") {
      return (
        <ul key={`list-${index}`} className="space-y-1.5 list-disc pl-5 marker:text-slate-400 dark:marker:text-slate-500">
          {block.items.map((item, itemIndex) => (
            <li key={`item-${itemIndex}`} className="pl-0.5">
              {renderInlineMarkdown(item, pmids)}
            </li>
          ))}
        </ul>
      );
    }

    return (
      <p key={`paragraph-${index}`} className="leading-relaxed">
        {renderInlineMarkdown(block.text, pmids)}
      </p>
    );
  });

  return <div className="text-sm text-slate-700 dark:text-slate-400 leading-relaxed space-y-2">{blocks}</div>;
}
