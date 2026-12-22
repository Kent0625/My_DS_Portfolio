import { spawnSync } from "node:child_process";
import { cp, rm } from "node:fs/promises";
import { finalizeMetadata } from "./metadata";

const env = { ...process.env, BASE_URL: process.env.BASE_URL ?? "/My_DS_Portfolio" };
await rm("_build/html", { recursive: true, force: true });
for (const args of [
  ["run", "generate"],
  ["run", "myst", "build", "--html", "--strict"],
]) {
  const result = spawnSync(process.execPath, args, { env, stdio: "inherit" });
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status ?? 1);
}
await cp("interactive", "_build/html/interactive", { recursive: true });
await finalizeMetadata(env.BASE_URL);
const result = spawnSync(process.execPath, ["run", "check:output"], { env, stdio: "inherit" });
if (result.error) throw result.error;
process.exit(result.status ?? 1);
