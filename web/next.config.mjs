const API = process.env.API_URL || "http://localhost:8000";
const STATIC = process.env.STATIC_EXPORT === "1";   // GitHub Pages build: scripts/deploy_pages.sh
const BASE = process.env.NEXT_PUBLIC_BASE_PATH || "";

/** @type {import('next').NextConfig} */
export default STATIC
  ? { output: "export", basePath: BASE, trailingSlash: true, images: { unoptimized: true } }
  : {
      output: "standalone",
      async rewrites() {
        return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
      },
    };
