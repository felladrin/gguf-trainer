// A project's notes (app/src/bun/notes.ts, app/src/mainview/views/notes.ts): the path
// stays under the workspace folder, whatever the name or a symlink says; the file is
// written as given; and the Notes box saves on blur, after typing stops and when the page
// closes, and keeps the text when a save fails.
//
// The box runs with a small fake DOM and mocked RPC, as in tests/app-battery.ts.
//
// Run:  bun --no-install tests/app-notes.ts
import { mock } from "bun:test";
import {
  linkSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { notesPath, readNotes, writeNotes } from "../app/src/bun/notes.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const refused = (f: () => unknown): string | null => {
  try {
    f();
    return null;
  } catch (e) {
    return (e as Error).message;
  }
};

const tmp = mkdtempSync(path.join(tmpdir(), "gguf-notes-"));
const ws = path.join(tmp, "workspace");
const outside = path.join(tmp, "outside");
mkdirSync(ws);
mkdirSync(outside);
writeFileSync(path.join(outside, "notes.md"), "not the project's");

console.log("=== the path stays under the workspace folder ===");
for (
  const name of ["..", "../outside", "/etc", path.join(outside), "a/b", "a\\b", "", ".", ".hidden"]
) {
  const why = refused(() => notesPath(ws, name));
  check(`"${name}" is refused`, why !== null, why ?? "accepted");
}
check(
  "a name a guide gives is accepted",
  notesPath(ws, "my-model.v2_1") === path.join(ws, "my-model.v2_1", "notes.md"),
);
symlinkSync(outside, path.join(ws, "escape"));
let why = refused(() => writeNotes(ws, "escape", "x"));
check(
  "a project folder that links out of the workspace is refused, and nothing is written there",
  why !== null && readFileSync(path.join(outside, "notes.md"), "utf8") === "not the project's",
  why ?? "accepted",
);
check("reading through it is refused too", refused(() => readNotes(ws, "escape")) !== null);
mkdirSync(path.join(ws, "linked"));
symlinkSync(path.join(outside, "notes.md"), path.join(ws, "linked", "notes.md"));
why = refused(() => writeNotes(ws, "linked", "x"));
check(
  "a notes.md that links out of the workspace is refused, and its target stays",
  why !== null && readFileSync(path.join(outside, "notes.md"), "utf8") === "not the project's",
  why ?? "accepted",
);
mkdirSync(path.join(ws, "dangling"));
symlinkSync(path.join(outside, "gone.md"), path.join(ws, "dangling", "notes.md"));
why = refused(() => writeNotes(ws, "dangling", "x"));
check(
  "a notes.md that links to nothing is refused, so no file appears outside",
  why !== null && refused(() => lstatSync(path.join(outside, "gone.md"))) !== null,
  why ?? "accepted",
);
// A write follows a link it opens, so a leftover temp file that links out must be replaced,
// never written through: a symlink, or a hard link to a file outside.
mkdirSync(path.join(ws, "tmplink"));
symlinkSync(path.join(outside, "tmp-target"), path.join(ws, "tmplink", "notes.md.tmp"));
why = refused(() => writeNotes(ws, "tmplink", "x"));
check(
  "a notes.md.tmp left as a symlink is replaced, and nothing appears where it led",
  why === null && refused(() => lstatSync(path.join(outside, "tmp-target"))) !== null &&
    readFileSync(path.join(ws, "tmplink", "notes.md"), "utf8") === "x",
  why ?? "",
);
writeFileSync(path.join(outside, "secret.txt"), "outside");
mkdirSync(path.join(ws, "hardlink"));
linkSync(path.join(outside, "secret.txt"), path.join(ws, "hardlink", "notes.md.tmp"));
why = refused(() => writeNotes(ws, "hardlink", "x"));
check(
  "a notes.md.tmp left as a hard link to a file outside is replaced, and that file is unchanged",
  why === null && readFileSync(path.join(outside, "secret.txt"), "utf8") === "outside" &&
    readFileSync(path.join(ws, "hardlink", "notes.md"), "utf8") === "x",
  why ?? "",
);
// A folder beside the workspace whose name starts with the workspace's: outside all the same.
const sibling = `${ws}2`;
mkdirSync(sibling);
writeFileSync(path.join(sibling, "keep.md"), "the sibling's");
mkdirSync(path.join(ws, "next-door"));
symlinkSync(path.join(sibling, "keep.md"), path.join(ws, "next-door", "notes.md"));
why = refused(() => writeNotes(ws, "next-door", "x"));
check(
  "a notes.md that links into a sibling folder named like the workspace is refused",
  why !== null && readFileSync(path.join(sibling, "keep.md"), "utf8") === "the sibling's",
  why ?? "accepted",
);
symlinkSync(tmp, path.join(ws, "up"));
why = refused(() => writeNotes(ws, "up", "x"));
check(
  "a project folder that links to the workspace's own parent is refused",
  why !== null && refused(() => lstatSync(path.join(tmp, "notes.md"))) !== null,
  why ?? "accepted",
);
// A workspace at a filesystem root (a drive such as D:\ on Windows): its real path already ends
// in the separator. The project here is the first folder under the temp folder's root.
const fsRoot = path.parse(tmp).root;
const firstFolder = tmp.slice(fsRoot.length).split(path.sep)[0];
why = refused(() => notesPath(fsRoot, firstFolder));
check(
  `a workspace at a filesystem root (${fsRoot}) accepts a project that exists (${firstFolder})`,
  why === null,
  why ?? "",
);

console.log("=== read and write ===");
check("a project with no notes.md reads as empty", readNotes(ws, "fresh") === "");
const text = "# Notes\r\n\r\nRun 2 used *the cleaned corpus*.";
writeNotes(ws, "fresh", text);
check(
  "a write creates the project folder and writes the text exactly, with no newline added",
  readFileSync(path.join(ws, "fresh", "notes.md"), "utf8") === text,
);
writeFileSync(path.join(ws, "fresh", "notes.md"), "edited in another editor\n");
check(
  "a file edited outside the app reads with its new content",
  readNotes(ws, "fresh") === "edited in another editor\n",
);
mkdirSync(path.join(ws, "real"));
writeFileSync(path.join(ws, "real", "shared.md"), "old");
mkdirSync(path.join(ws, "alias"));
symlinkSync(path.join(ws, "real", "shared.md"), path.join(ws, "alias", "notes.md"));
writeNotes(ws, "alias", "new");
check(
  "a notes.md that links inside the workspace is written through, and stays a link",
  readFileSync(path.join(ws, "real", "shared.md"), "utf8") === "new" &&
    lstatSync(path.join(ws, "alias", "notes.md")).isSymbolicLink(),
);
symlinkSync(ws, path.join(tmp, "ws-link"));
writeNotes(path.join(tmp, "ws-link"), "via-link", "ok");
check(
  "a workspace that is itself a link works",
  readFileSync(path.join(realpathSync(ws), "via-link", "notes.md"), "utf8") === "ok",
);

console.log("=== the Notes box ===");
class FakeElement {
  readonly children: (FakeElement | string)[] = [];
  id = "";
  className = "";
  textContent = "";
  value = "";
  disabled = false;
  placeholder = "";
  rows = 0;
  onblur: (() => void) | null = null;
  oninput: (() => void) | null = null;
  constructor(readonly tag: string) {}
  append(...nodes: (FakeElement | string | null | undefined | false)[]) {
    for (const n of nodes) if (n !== null && n !== undefined && n !== false) this.children.push(n);
  }
}
function el(tag: string, props: Record<string, unknown> = {}, ...kids: unknown[]) {
  const n = new FakeElement(tag);
  Object.assign(n, props);
  n.append(...(kids as FakeElement[]));
  return n;
}
const all = (n: FakeElement): FakeElement[] => [
  n,
  ...n.children.flatMap((c) => (typeof c === "string" ? [] : all(c))),
];

/** notes.md per project, as the mocked RPC sees it. */
const files = new Map<string, string>();
const writes: string[] = [];
let failWrite: string | null = null;
let failRead: string | null = null;
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mock.module(path.join(root, "app/src/mainview/app.ts"), () => ({
  rpc: {
    request: {
      readNotes: ({ project }: { project: string }) =>
        failRead ? Promise.reject(new Error(failRead)) : Promise.resolve({
          text: files.get(project) ?? "",
        }),
      writeNotes: ({ project, text }: { project: string; text: string }) => {
        writes.push(`${project}=${text}`);
        if (failWrite) return Promise.reject(new Error(failWrite));
        files.set(project, text);
        return Promise.resolve({ ok: true });
      },
    },
  },
}));
mock.module(path.join(root, "app/src/mainview/dom.ts"), () => ({ el }));
const { notesBox, IDLE_MS } = await import(
  path.join(root, "app/src/mainview/views/notes.ts")
) as {
  notesBox: (project: string) => { section: unknown; dispose: () => void };
  IDLE_MS: number;
};
const settle = () => new Promise((r) => setTimeout(r, 10));
const open = async (project: string) => {
  const box = notesBox(project);
  const nodes = all(box.section as unknown as FakeElement);
  const area = nodes.find((n) => n.tag === "textarea")!;
  const error = nodes.find((n) => n.className === "field-error")!;
  const offBefore = area.disabled;
  await settle();
  return { ...box, area, error, offBefore };
};

files.set("p", "# Old notes");
let page = await open("p");
check(
  "the box is off until the file is read, then holds its content",
  page.offBefore && !page.area.disabled && page.area.value === "# Old notes",
);
page.area.onblur!();
await settle();
check("leaving the box unchanged writes nothing", writes.length === 0, writes.join(" | "));
page.area.value = "# Old notes\n\nA new line.";
page.area.onblur!();
await settle();
check(
  "leaving the box saves its text, exactly",
  files.get("p") === "# Old notes\n\nA new line." && writes.length === 1,
  writes.join(" | "),
);
page.area.value = "closed with this";
page.dispose();
await settle();
check("closing the page saves the text", files.get("p") === "closed with this");
check("a project with no notes.md opens an empty box", (await open("new")).area.value === "");

files.set("p", "changed outside the app");
page = await open("p");
check(
  "a file edited outside the app shows its new content",
  page.area.value === "changed outside the app",
);

page.area.value = "typed, then a pause";
page.area.oninput!();
await settle();
const before = files.get("p");
await new Promise((r) => setTimeout(r, IDLE_MS + 100));
check(
  "typing saves by itself once it stops",
  before === "changed outside the app" && files.get("p") === "typed, then a pause",
);

failWrite = "EACCES: permission denied, open 'notes.md.tmp'";
page.area.value = "will not save";
page.area.onblur!();
await settle();
check(
  "a failed save shows its error beside the box, and the text stays in the box",
  page.error.textContent.includes("EACCES") && page.area.value === "will not save" &&
    files.get("p") === "typed, then a pause",
  page.error.textContent,
);
page.dispose();
await settle();
page = await open("p");
check(
  "a page opened after a failed save shows the unsaved text and the error again",
  page.area.value === "will not save" && page.error.textContent.includes("EACCES"),
  `${page.area.value} / ${page.error.textContent}`,
);
failWrite = null;
page.area.onblur!();
await settle();
check(
  "the next save writes it, and the error goes",
  files.get("p") === "will not save" && page.error.textContent === "",
);

failRead = "EISDIR: illegal operation on a directory, read";
writes.length = 0;
page = await open("p");
page.area.value = "typed into a box that never read";
page.area.onblur!();
page.dispose();
await settle();
check(
  "a file that cannot be read keeps the box off, says why, and is never written over",
  page.area.disabled && page.error.textContent.includes("EISDIR") && writes.length === 0,
  `${page.error.textContent} / ${writes.join(" | ")}`,
);
failRead = null;

rmSync(tmp, { recursive: true, force: true });
if (failures) {
  console.log(`app-notes: ${failures} check(s) failed`);
  process.exit(1);
}
console.log("app-notes: all checks passed");
