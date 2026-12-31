.PHONY: check bootstrap replays image compose

check:
	uv lock --check
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked pytest -q

bootstrap:
	uv run --locked bikeshare fetch
	uv run --locked bikeshare train --activate

replays:
	uv run --locked python scripts/verify_replays.py

image:
	set --; if [ -n "$$BIKESHARE_BUILD_CA" ]; then set -- --secret "id=ca_bundle,src=$$BIKESHARE_BUILD_CA"; fi; \
	  docker build "$$@" --build-context model=var/registry \
	    --build-arg CODE_REVISION="$$(git rev-parse HEAD)" -t bikeshare-ml:local .

compose:
	docker compose up -d --no-build
