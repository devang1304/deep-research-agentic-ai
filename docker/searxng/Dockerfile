# Custom SearXNG image with the deep-research agent's settings baked in.
#
# Bind-mounting settings.yml directly is unreliable under colima's sshfs
# mount on macOS, so we bake the config into the image instead.
FROM searxng/searxng:latest

COPY settings.yml /etc/searxng/settings.yml
