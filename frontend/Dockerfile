# ==============================================================================
# AI Student Tutor Frontend — Multi-Stage Production SPA Image
# ==============================================================================
# Uses Node 24 (matching verified host v24.18.0) with locked package-lock.json
# via `npm ci` inside the container build context only.

# ------------------------------------------------------------------------------
# Stage 1: Deterministic Vite / TypeScript Asset Builder
# ------------------------------------------------------------------------------
FROM node:24-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY index.html tsconfig.json tsconfig.node.json vite.config.ts vite.sidepanel.config.ts ./
COPY src ./src

RUN npm run build

# ------------------------------------------------------------------------------
# Stage 2: Minimal Static SPA Web Server
# ------------------------------------------------------------------------------
FROM nginx:alpine AS runtime

RUN rm -f /etc/nginx/conf.d/default.conf
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["wget", "-q", "--spider", "http://127.0.0.1:80/index.html"]
