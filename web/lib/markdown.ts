import { Marked, Tokens } from "marked";

const escapeHtml = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

function safeUrl(href: string, base: string): string | null {
  const h = href.trim();
  if (/^(https?:|mailto:|#)/i.test(h)) return h;
  if (/^[a-z][a-z0-9+.-]*:/i.test(h)) return null; // javascript:, data:, vbscript:, ...
  if (h.startsWith("/")) return h;
  return `${base}/${h.replace(/^\.\//, "")}`; // relative paths (e.g. clips/x.mp4) resolve against the report dir
}

/**
 * Render untrusted markdown to HTML that cannot execute script: raw HTML blocks/inline HTML are shown as text
 * and link/image URLs are restricted to http(s)/mailto/relative.
 */
export function renderMarkdown(md: string, base: string): string {
  const m = new Marked({ gfm: true, breaks: false });
  m.use({
    renderer: {
      html(token: Tokens.HTML | Tokens.Tag) {
        return escapeHtml(token.text);
      },
      link(token: Tokens.Link) {
        const text = this.parser.parseInline(token.tokens);
        // GFM autolinks things like "map@0.5" as e-mail addresses; only keep explicit mailto: links
        if (/^mailto:/i.test(token.href) && !/mailto:/i.test(token.raw)) return text;
        const url = safeUrl(token.href, base);
        if (!url) return text;
        const title = token.title ? ` title="${escapeHtml(token.title)}"` : "";
        return `<a href="${escapeHtml(url)}"${title} target="_blank" rel="noopener noreferrer">${text}</a>`;
      },
      image(token: Tokens.Image) {
        const url = safeUrl(token.href, base);
        if (!url) return escapeHtml(token.text);
        if (/\.(mp4|webm|mov)$/i.test(url)) return `<video controls src="${escapeHtml(url)}"></video>`;
        return `<img src="${escapeHtml(url)}" alt="${escapeHtml(token.text)}">`;
      },
    },
  });
  return m.parse(md, { async: false }) as string;
}
