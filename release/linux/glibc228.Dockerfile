# Link environment for Linux release binaries: glibc 2.28 (AlmaLinux 8, the
# manylinux_2_28 baseline, supported until 2029). It supplies only the C library
# and the linker; scripts/build/build_release_linux.sh mounts the repository's pinned
# Rust toolchain from the host read-only, so the compiler is the same one every
# other build uses. The base is pinned by digest so a rebuild links against the
# same C library.
FROM almalinux:8@sha256:8b469a3a78515e8a18ea8fc727e6a3679e1d0c5ba6f58d5b30be3d0d9b86cffe
RUN dnf install -y --setopt=install_weak_deps=False gcc glibc-devel binutils \
 && dnf clean all
