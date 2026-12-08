const API = process.env.API_URL || "http://localhost:8000";
/** @type {import('next').NextConfig} */
export default {
  output: "standalone",
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};
