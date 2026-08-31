# Static web server for the Yeast Lifespan Machine frontend pages.
#
# Serves the plain HTML/JS in frontend/ with Python's built-in http.server.
# The pages detect they are on localhost and call the APIs directly on their
# published ports (:8006 main, :8008 processor, :8011 survival).
FROM python:3.11-slim

WORKDIR /srv

# Copy the static pages into the image. (Mounting the host directory instead is
# also fine for development — see docker-compose.publication.yml.)
COPY frontend /srv/frontend

EXPOSE 8010

CMD ["python", "-m", "http.server", "8010", "--directory", "/srv/frontend"]
