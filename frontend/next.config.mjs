/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    const internalApi = process.env.INTERNAL_API_BASE_URL || "http://localhost:8000";
    return [
      {
        source: "/api/v1/:path*",
        destination: `${internalApi}/api/v1/:path*`,
      },
      {
        source: "/health/:path*",
        destination: `${internalApi}/health/:path*`,
      },
    ];
  },
};

export default nextConfig;
