// The Notes box on a project's guide pages: `<workspace>/<project>/notes.md`,
// read when the page opens and written as plain text. It saves when the box
// loses focus, a moment after typing stops (so quitting the app loses little),
// and when the page closes. A save that fails keeps the text in the box, says
// why beside it, and keeps the text for the next time the page opens.

import { rpc } from "../app.ts";
import { el } from "../dom.ts";

/**
 * Each project's newest text that is not known to be on disk yet: a save on
 * its way (error null) or one that failed. A page opened meanwhile shows it,
 * not the file: its read can answer before the closing page's write lands.
 */
const unsaved = new Map<string, { text: string; error: string | null }>();

/** Every save, one after another, so an older text never lands after a newer one. */
let chain = Promise.resolve();

/** How long typing must stop before the box saves by itself. */
export const IDLE_MS = 2000;

export function notesBox(project: string): { section: HTMLElement; dispose: () => void } {
  const box = el("textarea", {
    id: "notes",
    className: "notes-box",
    rows: 6,
    disabled: true,
    placeholder:
      "Why this data, what changed between runs, what a checkpoint was like to chat with.",
  });
  const error = el("p", { className: "field-error", role: "alert" });
  /** The file's text as this box last read or wrote it; null until the read answers. */
  let saved: string | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const save = () => {
    clearTimeout(timer);
    const text = box.value;
    // Never read: nothing in the box is the file's, so nothing is written over it. A text
    // equal to the file's still saves while another is unsaved, so the box's text wins.
    if (saved === null || (text === saved && !unsaved.has(project))) return chain;
    unsaved.set(project, { text, error: unsaved.get(project)?.error ?? null });
    chain = chain.then(async () => {
      try {
        await rpc.request.writeNotes({ project, text });
        saved = text;
        if (unsaved.get(project)?.text === text) unsaved.delete(project);
        error.textContent = "";
      } catch (e) {
        const message = (e as Error).message;
        if (unsaved.get(project)?.text === text) unsaved.set(project, { text, error: message });
        error.textContent = `Not saved: ${message}`;
      }
    });
    return chain;
  };

  box.onblur = () => void save();
  box.oninput = () => {
    clearTimeout(timer);
    timer = setTimeout(() => void save(), IDLE_MS);
  };

  void rpc.request.readNotes({ project }).then(
    ({ text }) => {
      // As the box holds it: a textarea turns CRLF into LF, and an unedited file stays as it is.
      box.value = text;
      saved = box.value;
      const kept = unsaved.get(project);
      if (kept) box.value = kept.text;
      if (kept?.error) error.textContent = `Not saved: ${kept.error}`;
      box.disabled = false;
    },
    // The box stays off: a file that could not be read is never written over.
    (e) => (error.textContent = `notes.md cannot be read: ${(e as Error).message}`),
  );

  const section = el(
    "section",
    { className: "section notes" },
    el("h2", {}, el("label", { htmlFor: "notes", textContent: "Notes" })),
    el("p", {
      className: "note",
      textContent: `Kept in ${project}/notes.md, as plain markdown, beside the project's files.`,
    }),
    box,
    error,
  );
  return { section, dispose: () => void save() };
}
