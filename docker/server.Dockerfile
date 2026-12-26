# rli-server for x86-64 Linux, built on Debian trixie (its glibc) with Google sign-in and the
# Postgres chat store. The image holds only the binary and the entrypoint, for other images to copy
# from by digest (minigpt-serve does), so they don't compile rli themselves. Built and pushed for
# every commit on main by .github/workflows/server-image.yml.

ARG RUST_VERSION=1.99.1

FROM rust:${RUST_VERSION}-slim-trixie AS build
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p rli-server --no-default-features --features google-auth,history,search \
 && cp target/release/rli-server /rli-server

FROM scratch
COPY --from=build /rli-server /rli-server
COPY docker/entrypoint.sh /entrypoint.sh
