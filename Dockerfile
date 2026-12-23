
# Build React frontend
FROM node:20-alpine AS frontend-build

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
ARG VITE_API_URL=/api/v1
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

# Python backend and Nginx
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /tmp/backend-requirements.txt
RUN pip install --no-cache-dir -r /tmp/backend-requirements.txt

COPY . /app
COPY --from=frontend-build /frontend/dist /usr/share/nginx/html
COPY render-nginx.conf /etc/nginx/conf.d/default.conf

RUN sed -i 's/\r$//' /app/render-entrypoint.sh \
    && chmod +x /app/render-entrypoint.sh

ENV FLASK_ENV=production
ENV PYTHONUNBUFFERED=1

EXPOSE 10000

CMD ["/app/render-entrypoint.sh"]
