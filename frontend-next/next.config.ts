import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Emits .next/standalone with a self-contained server and only the modules
  // the build traced, which is what docker/frontend.Dockerfile copies. Without
  // this the runtime stage would need the whole node_modules tree.
  output: "standalone",

  // The repository root is the Docker build context, so Next has to be told
  // which directory the app actually lives in.
  outputFileTracingRoot: process.cwd(),
};

export default nextConfig;
