// The environment jobs run in. Free of Electrobun imports, so a test can run it.

import { userInfo } from "node:os";

/**
 * The PATH the user's own terminal has. An app started from the Finder or a
 * desktop launcher gets a minimal PATH, and a command like `style-restyle`
 * needs the `pi` CLI from the user's shell setup. The markers keep whatever
 * the shell's startup files print out of the value.
 *
 * The app awaits this before it runs any job, so it must return on time: a
 * slow or hanging rc file falls back to the app's own PATH after `timeoutMs`.
 */
export async function loginShellPath(
  timeoutMs = 5000,
  shell = process.env.SHELL || userInfo().shell || "/bin/sh",
): Promise<{ path: string; source: string }> {
  const inherited = process.env.PATH ?? "";
  if (process.platform === "win32") return { path: inherited, source: "inherited" };
  const mark = "__GGUF_TRAINER_PATH__";
  try {
    const proc = Bun.spawn([shell, "-lic", `printf '${mark}%s${mark}' "$PATH"`], {
      stdin: "ignore",
      stdout: "pipe",
      stderr: "ignore",
    });
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timedOut = new Promise<null>((resolve) => {
      timer = setTimeout(() => resolve(null), timeoutMs);
    });
    // Raced, not awaited alone: the read only ends when the shell closes its
    // stdout, which a hanging rc file never does.
    const out = await Promise.race([new Response(proc.stdout).text(), timedOut]);
    clearTimeout(timer);
    if (out === null) {
      // SIGKILL: an interactive shell ignores SIGTERM.
      proc.kill("SIGKILL");
      console.warn(
        `PATH: ${shell} -lic gave no PATH within ${timeoutMs} ms; children use the app's own PATH`,
      );
      return { path: inherited, source: "inherited" };
    }
    const found = out.match(new RegExp(`${mark}(.*)${mark}`, "s"))?.[1];
    if (found) return { path: found, source: `login shell (${shell})` };
    console.warn(`PATH: ${shell} -lic printed no PATH; children use the app's own PATH`);
  } catch (e) {
    console.warn(
      `PATH: ${shell} -lic failed (${(e as Error).message}); children use the app's own PATH`,
    );
  }
  return { path: inherited, source: "inherited" };
}
