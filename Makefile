# Offline native build for OpenBench and other make-based clients.
# EVALFILE records a default path for the UCI process. EMBED_NNUE instead
# builds a standalone engine containing a SMALLNNUE network.
#
#   make                       release build copied to ./janus (./janus.exe on Windows)
#   make TIER=avx2 EXE=/tmp/j  tiered build, verified to report that backend
#   make test | bench | install
#
# TIER is one of scalar, avx2, avx512-novnni, avx512 or auto (this host's best);
# scripts/backend_tier.sh owns the flags and the expected backend names. A
# tiered binary only runs on CPUs with that tier's instructions.
.DEFAULT_GOAL := build

CARGO ?= cargo
RUSTC ?= rustc
CARGO_TARGET_DIR ?= target
EXE ?= janus
EVALFILE ?=
EMBED_NNUE ?=
# Prevent Make from separately expanding the original command-line value.
unexport EVALFILE EMBED_NNUE
TARGET ?= $(CARGO_BUILD_TARGET)
TIER ?=
PREFIX ?= /usr/local

# The file the build writes: $(EXE), with .exe appended for a Windows build
# (a TARGET naming windows, or no TARGET where OS is Windows_NT) unless EXE
# already ends in it, as Windows itself and the GUIs on it expect. OpenBench's
# client passes EXE without an extension and looks for <EXE>.exe first.
WINDOWS := $(if $(TARGET),$(findstring windows,$(TARGET)),$(filter Windows_NT,$(OS)))
OUTPUT := $(if $(and $(WINDOWS),$(filter-out %.exe %.EXE,$(EXE))),$(EXE).exe,$(EXE))

.PHONY: build test bench install

# Optional tier: TIER replaces any RUSTFLAGS in the environment (the tier's
# flags are complete, including +popcnt) and needs an x86-64 target. The
# built binary must report the tier's backend before it is copied, so a build
# that silently fell back to a narrower backend never reaches $(OUTPUT). The
# check runs only when the binary is native and the host can execute the tier.
# Pass the path as literal build metadata without interpolating it into a shell.
build: private override export JANUS_DEFAULT_EVAL_FILE := $(value EVALFILE)
build: private override export JANUS_EMBED_NNUE := $(value EMBED_NNUE)
build:
	@target="$(TARGET)"; \
	if [ -n "$$JANUS_EMBED_NNUE" ] && [ -n "$$JANUS_DEFAULT_EVAL_FILE" ]; then \
	  echo "Choose either EVALFILE or EMBED_NNUE" >&2; exit 1; \
	fi; \
	version=$$($(RUSTC) -vV) || exit 1; \
	host=$$(printf '%s\n' "$$version" | sed -n 's/^host: //p'); \
	[ -n "$$target" ] || target="$$host"; \
	[ -n "$$target" ] || { echo 'Cannot determine Rust host target' >&2; exit 1; }; \
	tier="$(TIER)"; \
	if [ -n "$$tier" ]; then \
	  case "$$target" in \
	    x86_64-*) ;; \
	    *) echo "TIER=$$tier needs an x86_64 target, not $$target" >&2; exit 1 ;; \
	  esac; \
	  if [ "$$tier" = auto ]; then \
	    tier=$$(bash -c '. scripts/backend_tier.sh; janus_detect_backend_tier') || exit 1; \
	  fi; \
	  RUSTFLAGS=$$(bash -c '. scripts/backend_tier.sh; janus_tier_rustflags "$$1"' _ "$$tier") || exit 1; \
	  export RUSTFLAGS; \
	fi; \
	$(CARGO) build --release --locked --offline -p janus-uci --bin janus \
	  --target-dir "$(CARGO_TARGET_DIR)" --target "$$target" || exit 1; \
	binary="$(CARGO_TARGET_DIR)/$$target/release/janus"; \
	case "$$target" in \
	  *windows*) binary="$$binary.exe" ;; \
	esac; \
	can_run=no; \
	if [ "$$target" = "$$host" ]; then can_run=yes; fi; \
	if [ -n "$$tier" ] && [ "$$can_run" = yes ]; then \
	  if bash -c '. scripts/backend_tier.sh; janus_host_runs_tier "$$1"' _ "$$tier"; then \
	    bash -c '. scripts/backend_tier.sh; janus_assert_tier_backend "$$1" "$$2"' _ "$$binary" "$$tier" || exit 1; \
	  else \
	    can_run=no; \
	    echo "note: this host cannot run tier $$tier; backend not verified" >&2; \
	  fi; \
	fi; \
	if [ -n "$$JANUS_EMBED_NNUE" ] && [ "$$can_run" = yes ]; then \
	  check=$$(printf 'isready\neval\nquit\n' | "$$binary") || exit 1; \
	  printf '%s\n' "$$check" | grep -q '^info string eval .* evaluator SMALLNNUE' || { \
	    echo "Embedded network failed validation" >&2; printf '%s\n' "$$check" >&2; exit 1; }; \
	fi; \
	mkdir -p "$$(dirname -- "$(OUTPUT)")" && cp "$$binary" "$(OUTPUT)"

# Runs the whole workspace suite offline with the pinned toolchain.
test:
	$(CARGO) test --workspace --locked --offline

# Builds, then prints the benchmark signature and node total of the built binary.
bench: build
	@exe="$(OUTPUT)"; \
	case "$$exe" in */*) ;; *) exe="./$$exe" ;; esac; \
	"$$exe" bench

# Installs the built binary as $(DESTDIR)$(PREFIX)/bin/janus.
install: build
	mkdir -p "$(DESTDIR)$(PREFIX)/bin"
	cp "$(OUTPUT)" "$(DESTDIR)$(PREFIX)/bin/janus"
	chmod 755 "$(DESTDIR)$(PREFIX)/bin/janus"
