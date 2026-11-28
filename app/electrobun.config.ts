import type { ElectrobunConfig } from "electrobun";

export default {
  app: {
    name: "GGUF Trainer",
    identifier: "dev.felladrin.gguf-trainer",
    version: "0.1.0",
  },
  build: {
    mainProcess: "bun",
    bun: {
      entrypoint: "src/bun/index.ts",
    },
    views: {
      mainview: {
        entrypoint: "src/mainview/index.ts",
      },
    },
    // `.engine` is the trainer, staged by the preBuild hook: build.copy only
    // takes paths inside the app folder, and the engine lives one level up.
    copy: {
      "src/mainview/index.html": "views/mainview/index.html",
      "src/mainview/index.css": "views/mainview/index.css",
      ".engine": "engine",
    },
    // The engine stages on every build, so watching its copy would rebuild forever.
    watchIgnore: [".engine/**"],
    mac: {
      bundleCEF: false,
    },
    linux: {
      bundleCEF: false,
    },
    win: {
      bundleCEF: false,
    },
  },
  scripts: {
    preBuild: "./scripts/stage-engine.ts",
  },
} satisfies ElectrobunConfig;
