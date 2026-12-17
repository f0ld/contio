// Renders a CHANGELOG.md section (### headings, "- " lists with indented
// continuation lines, **bold**, `code`, [text](url)) as HTML. Everything is
// escaped first, so the text can't inject markup; links become plain text.

const escape = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const inline = (s: string) =>
  escape(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");

export function renderChangelog(md: string): string {
  const out: string[] = [];
  let item: string | null = null;
  let inList = false;
  const flush = () => {
    if (item !== null) out.push(`<li>${inline(item)}</li>`);
    item = null;
  };
  const closeList = () => {
    flush();
    if (inList) out.push("</ul>");
    inList = false;
  };
  for (const raw of md.split("\n")) {
    const line = raw.trimEnd();
    if (line.startsWith("- ")) {
      flush();
      if (!inList) out.push("<ul>");
      inList = true;
      item = line.slice(2);
    } else if (item !== null && /^\s+\S/.test(line)) {
      item += " " + line.trim();
    } else if (line.startsWith("#")) {
      closeList();
      out.push(`<h4>${inline(line.replace(/^#+\s*/, ""))}</h4>`);
    } else if (line.trim() === "") {
      flush();
    } else {
      closeList();
      out.push(`<p>${inline(line)}</p>`);
    }
  }
  closeList();
  return out.join("");
}
