# ManoDhvani dashboard (Next.js 15).
#
# Built in standalone mode, so the runtime stage carries only the traced
# dependencies rather than the whole node_modules tree.
#
# NEXT_PUBLIC_API_URL is a BUILD argument, not a runtime one: Next.js inlines
# NEXT_PUBLIC_* into the client bundle at build time. Pointing an already-built
# image at a different API means rebuilding it.

FROM node:22-alpine AS deps

WORKDIR /app
COPY frontend-next/package.json frontend-next/package-lock.json ./
RUN npm ci

# ---------------------------------------------------------------------------
FROM node:22-alpine AS builder

WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY frontend-next/ ./

ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL \
    NEXT_TELEMETRY_DISABLED=1

RUN npm run build

# ---------------------------------------------------------------------------
FROM node:22-alpine AS runtime

WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

RUN addgroup --system --gid 1001 nodejs \
    && adduser --system --uid 1001 nextjs

COPY --from=builder /app/public ./public
# `standalone` contains the server and only the modules the build traced.
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static

USER nextjs
EXPOSE 3000

# 127.0.0.1, not localhost: the standalone server binds IPv4 only, and
# localhost resolves to ::1 first inside the container, so a localhost probe
# is refused even though the port mapping works from outside.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD wget --quiet --spider http://127.0.0.1:3000/ || exit 1

CMD ["node", "server.js"]
