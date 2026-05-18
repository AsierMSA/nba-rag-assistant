FROM nginx:1.27-alpine

COPY web/index.html /usr/share/nginx/html/index.html
COPY web/static /usr/share/nginx/html/static
COPY web/nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80
