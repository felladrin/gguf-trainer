// A project's notes: `<workspace>/<project>/notes.md`, plain markdown that the
// guide pages show and edit. The window names the project; this turns the name
// into a path and refuses one that would leave the workspace folder, whether by
// its name or through a symlink.

import {
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { dirname, isAbsolute, join, relative, sep } from "node:path";

/** The names the guides give project folders (projectName in views/recipe.ts): one plain segment. */
const PROJECT = /^\w[\w.-]*$/;

const lstatOrNull = (p: string) => {
  try {
    return lstatSync(p);
  } catch {
    return null;
  }
};

/**
 * Where a project's notes live. A name with a separator, a leading dot or any
 * other character a guide never gives is refused, so `..` and absolute paths
 * are; and the project folder and notes.md, when they exist, must resolve
 * inside the workspace, so a symlink out of it is refused too.
 */
export function notesPath(workspace: string, project: string): string {
  if (!PROJECT.test(project)) throw new Error(`"${project}" is not a project folder name`);
  const path = join(workspace, project, "notes.md");
  if (!existsSync(workspace)) return path;
  const base = realpathSync(workspace);
  for (const p of [join(workspace, project), path]) {
    if (!lstatOrNull(p)) continue;
    let real: string;
    try {
      real = realpathSync(p);
    } catch {
      throw new Error(`${p} is a link to something that does not exist`);
    }
    // relative, not a prefix: a sibling "workspace2" shares the prefix, and a root
    // workspace ("/", "D:\\") already ends in the separator.
    const rel = relative(base, real);
    if (rel === ".." || rel.startsWith(`..${sep}`) || isAbsolute(rel)) {
      throw new Error(`${p} leads outside the workspace folder, to ${real}`);
    }
  }
  return path;
}

/** The notes as written, or "" when the project has none yet. */
export function readNotes(workspace: string, project: string): string {
  const path = notesPath(workspace, project);
  return lstatOrNull(path) ? readFileSync(path, "utf8") : "";
}

/**
 * Write the notes exactly as given: no format, no added newline. Through a
 * temp file and a rename, so a failed write leaves the old notes whole; to the
 * link's target when notes.md is a link inside the workspace, so the link stays.
 */
export function writeNotes(workspace: string, project: string, text: string) {
  const path = notesPath(workspace, project);
  mkdirSync(dirname(path), { recursive: true });
  const target = existsSync(path) ? realpathSync(path) : path;
  const tmp = `${target}.tmp`;
  // A write opens what is there and follows it, so a leftover notes.md.tmp that is a
  // symlink or a hard link would carry the text out of the workspace. Remove it (that
  // removes a link, never its target), then create the file anew or fail.
  rmSync(tmp, { force: true });
  writeFileSync(tmp, text, { flag: "wx" });
  renameSync(tmp, target);
}
