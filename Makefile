SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# If bootstrapping a local compiler archive under .toolchain/v, verify its
# SHA-256 before extraction and remove .toolchain/v/AGENTS.md after unzipping.
V ?= $(or $(wildcard .toolchain/v/v),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
MODULE_DIRS := cpu bits bytes arith random units decimal numeric stats edit
FMT_TARGETS := kernels.v $(wildcard *_test.v) $(MODULE_DIRS) examples
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(shell dirname '$(CURDIR)'):$(HOME)/.vmodules

COVERAGE_FILES := arith/arith.v bits/bits.v bytes/bytes.v bytes/sha256.v bytes/two_way.v \
	cpu/cpu.v decimal/decimal.v edit/blocks.v edit/distance.v edit/myers.v \
	edit/myers_simd.v edit/small.v edit/trace.v edit/wavefront.v kernels.v \
	numeric/numeric.v random/random.v stats/ddsketch.v stats/stats.v units/units.v

.PHONY: vmod-shim test test-gcc coverage fmt vet lsan tsan lint check-imports check-docs ext-probe ext-probe-gcc bench drift-check drift-gate drift-gate-gcc bridge-provenance check package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/kernels'

test: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py

test-gcc: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' VFLAGS="-cc gcc -cflags '-O2 -ffp-contract=off'" python3 tools/test.py

# Use the existing GCC configuration so the SIMD tests exercise the native lanes.
coverage: vmod-shim
	rm -rf -- .build/cover
	mkdir -p .build/cover
	V_C_ERROR_BUG_REPORT_DISABLED=1 VMODULES='$(VMODULES_PATH)' '$(V)' -cc gcc -cflags '-O2 -ffp-contract=off' -coverage .build/cover test $(wildcard *_test.v) $(MODULE_DIRS)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@expected=(); for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file"); expected+=(--expect "$$path"); \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 70 "$${expected[@]}"

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py --vet

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim
	@mkdir -p .build/lsan
	@mapfile -t test_files < <(find . -maxdepth 2 \( -name '*_test.v' \) ! -path './tools/*' ! -path './.build/*' ! -path './.vendor/*' | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done
	@shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done

# Concurrent CPU probing and split-stream PRNG worker suites under ThreadSanitizer.
# Disable ASLR for GCC TSan's shadow memory.
TSAN_TESTS := cpu/cpu_test.v random/random_test.v

tsan: vmod-shim
	@mkdir -p .build/tsan
	@for f in $(TSAN_TESTS); do \
		slug="$${f%.v}"; \
		out=".build/tsan/$${slug//\//_}"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=thread' -o "$$out" "$$f"; \
		TSAN_OPTIONS=halt_on_error=1 setarch "$$(uname -m)" -R "$$out"; \
	done

# Verify external VMODULES consumer can import, link (cpu_probe.h), and execute kernels + all 10 submodules
# alongside vlib math and vlib bytes without name shadowing under both GC default and -gc none.
ext-probe: vmod-shim
	@tmp="$(CURDIR)/.build/ext-probe.$$$$"; \
	mkdir -m 700 "$$tmp"; \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf "Module { name: 'ext_probe' }\n" > "$$tmp/v.mod"; \
	printf 'module main\nimport math\nimport bytes as vbytes\nimport base.errors\nimport memory\nimport kernels\nimport kernels.cpu\nimport kernels.bits\nimport kernels.bytes as kbytes\nimport kernels.edit\nimport kernels.arith\nimport kernels.random\nimport kernels.units\nimport kernels.decimal\nimport kernels.numeric\nimport kernels.stats\nfn probe() ! {\n\tassert math.is_finite(1.0)\n\tassert vbytes.index([u8(1), 2], [u8(2)]) == 1\n\t_ = memory.version\n\tassert kernels.version == \x27$(VERSION)\x27\n\tf := cpu.features()\n\tt := cpu.topology()\n\t_ = cpu.cache_info()\n\tassert f.pointer_bits() == 32 || f.pointer_bits() == 64\n\tassert t.logical_cores >= 1\n\t_ = kernels.active_backend(f)\n\tassert bits.crc32c([u8(`1`), `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`]) == u32(0xe3069283)\n\tmut bit_dst := []int{len: 4}\n\tdefer { unsafe { bit_dst.free() } }\n\tassert bits.decode_set_bits_into(mut bit_dst, [u64(0b101)], 3)! == 2\n\tassert kbytes.is_ascii([u8(`a`)])\n\tassert kbytes.sha256([]u8{})[0] == u8(0xe3)\n\tassert kbytes.find_subslice([u8(`a`), `b`, `c`], [u8(`b`), `c`]) == ?int(1)\n\tmut edit_scratch := []int{len: 16}\n\tmut bm_scratch := []u64{len: edit.block_myers_scratch_len(4, 4)!}\n\tmut h_ops := []edit.EditOp{len: edit.hirschberg_output_len(3, 3)!}\n\tmut b_out := []int{len: 4}\n\tdefer { unsafe { edit_scratch.free(); bm_scratch.free(); h_ops.free(); b_out.free() } }\n\tassert edit.distance_u8_into(mut edit_scratch, [u8(`a`), `b`, `a`], [u8(`a`)])! == 2\n\tassert edit.wfa_distance_u8_into(mut edit_scratch, [u8(`a`), `b`, `c`], [u8(`a`), `x`, `c`])! == 1\n\tassert edit.block_myers_distance_u8_into(mut bm_scratch, [u8(`a`), `b`, `c`], [u8(`a`), `x`, `c`])! == 1\n\th_res := edit.hirschberg_script_u8_into(mut h_ops, mut edit_scratch, [u8(`a`), `b`, `c`], [u8(`a`), `x`, `c`])!\n\tassert h_res.distance == 1\n\tpat := edit.compile_myers_u8([u8(`a`), `b`, `c`])!\n\tassert pat.distance([u8(`a`), `x`, `c`])! == 1\n\tpat.distance_batch_into(mut b_out, [[u8(`a`), `b`, `c`], [u8(`a`), `x`, `c`], [u8(`x`), `y`, `z`], [u8(`a`)]])!\n\tassert b_out[0] == 0 && b_out[1] == 1 && b_out[2] == 3 && b_out[3] == 2\n\td := arith.new_fast_divider_u64(7)!\n\tassert d.divide(49)! == 7\n\tmut rng := random.seeded(random.Seed{ lo: 42, hi: 1 }, .xoshiro256ss_v1)!\n\t_ = rng.next_u64()!\n\tsz := units.mib(4)!\n\tassert sz.count() == 4 * 1024 * 1024\n\tdec := decimal.parse(\x2712.50\x27)!\n\tassert dec.mantissa() == 1250 && dec.scale() == 2\n\tassert numeric.sum_compensated([1e16, 1.0, -1e16], .reject)! == 1.0\n\tmut m := stats.new_moments(.reject)!\n\tm.add(3.0)!\n\tassert m.mean()! == 3.0\n\tmut dd := stats.new_ddsketch(stats.DDSketchConfig{ alpha: 0.01, gamma_zero: 1e-9, max_bins: 64, collapse_policy: .collapse_lowest, non_finite_policy: .reject })!\n\tdefer { dd.destroy() }\n\tdd.add(10.0)!\n\tassert dd.count() == 1\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\teprintln(\x27ext-probe failed\x27)\n\t\texit(1)\n\t}\n}\n' > "$$tmp/ext_probe.v"; \
	(cd "$$tmp" && VMODULES='$(VMODULES_PATH)' '$(V)' -W run ext_probe.v && VMODULES='$(VMODULES_PATH)' '$(V)' -W -gc none run ext_probe.v)

ext-probe-gcc: vmod-shim
	@tmp="$(CURDIR)/.build/ext-probe-gcc.$$$$"; \
	mkdir -m 700 "$$tmp"; \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf "Module { name: 'ext_probe' }\n" > "$$tmp/v.mod"; \
	printf 'module main\nimport math\nimport bytes as vbytes\nimport base.errors\nimport memory\nimport kernels\nimport kernels.cpu\nimport kernels.bits\nimport kernels.bytes as kbytes\nimport kernels.edit\nimport kernels.arith\nimport kernels.random\nimport kernels.units\nimport kernels.decimal\nimport kernels.numeric\nimport kernels.stats\nfn probe() ! {\n\tassert math.is_finite(1.0)\n\tassert vbytes.index([u8(1), 2], [u8(2)]) == 1\n\t_ = memory.version\n\tassert kernels.version == \x27$(VERSION)\x27\n\tf := cpu.features()\n\tt := cpu.topology()\n\t_ = cpu.cache_info()\n\tassert f.pointer_bits() == 32 || f.pointer_bits() == 64\n\tassert t.logical_cores >= 1\n\tif f.arch() == .amd64 {\n\t\tassert kernels.simd_compiled()\n\t\tassert kernels.active_backend(f) != .scalar\n\t}\n\tassert kernels.sum_f64([1.0, 2.0], .approx, .reject)! == 3.0\n\tassert bits.crc32c([u8(`1`), `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`]) == u32(0xe3069283)\n\tmut bit_dst := []int{len: 4}\n\tdefer { unsafe { bit_dst.free() } }\n\tassert bits.decode_set_bits_into(mut bit_dst, [u64(0b101)], 3)! == 2\n\tassert kbytes.is_ascii([u8(`a`)])\n\tassert kbytes.sha256([]u8{})[0] == u8(0xe3)\n\tassert kbytes.find_subslice([u8(`a`), `b`, `c`], [u8(`b`), `c`]) == ?int(1)\n\tmut edit_scratch := []int{len: 16}\n\tmut bm_scratch := []u64{len: edit.block_myers_scratch_len(4, 4)!}\n\tmut h_ops := []edit.EditOp{len: edit.hirschberg_output_len(3, 3)!}\n\tmut b_out := []int{len: 4}\n\tdefer { unsafe { edit_scratch.free(); bm_scratch.free(); h_ops.free(); b_out.free() } }\n\tassert edit.distance_u8_into(mut edit_scratch, [u8(`a`), `b`, `a`], [u8(`a`)])! == 2\n\tassert edit.wfa_distance_u8_into(mut edit_scratch, [u8(`a`), `b`, `c`], [u8(`a`), `x`, `c`])! == 1\n\tassert edit.block_myers_distance_u8_into(mut bm_scratch, [u8(`a`), `b`, `c`], [u8(`a`), `x`, `c`])! == 1\n\th_res := edit.hirschberg_script_u8_into(mut h_ops, mut edit_scratch, [u8(`a`), `b`, `c`], [u8(`a`), `x`, `c`])!\n\tassert h_res.distance == 1\n\tpat := edit.compile_myers_u8([u8(`a`), `b`, `c`])!\n\tassert pat.distance([u8(`a`), `x`, `c`])! == 1\n\tpat.distance_batch_into(mut b_out, [[u8(`a`), `b`, `c`], [u8(`a`), `x`, `c`], [u8(`x`), `y`, `z`], [u8(`a`)]])!\n\tassert b_out[0] == 0 && b_out[1] == 1 && b_out[2] == 3 && b_out[3] == 2\n\td := arith.new_fast_divider_u64(7)!\n\tassert d.divide(49)! == 7\n\tmut rng := random.seeded(random.Seed{ lo: 42, hi: 1 }, .xoshiro256ss_v1)!\n\t_ = rng.next_u64()!\n\tsz := units.mib(4)!\n\tassert sz.count() == 4 * 1024 * 1024\n\tdec := decimal.parse(\x2712.50\x27)!\n\tassert dec.mantissa() == 1250 && dec.scale() == 2\n\tassert numeric.sum_compensated([1e16, 1.0, -1e16], .reject)! == 1.0\n\tmut m := stats.new_moments(.reject)!\n\tm.add(3.0)!\n\tassert m.mean()! == 3.0\n\tmut dd := stats.new_ddsketch(stats.DDSketchConfig{ alpha: 0.01, gamma_zero: 1e-9, max_bins: 64, collapse_policy: .collapse_lowest, non_finite_policy: .reject })!\n\tdefer { dd.destroy() }\n\tdd.add(10.0)!\n\tassert dd.count() == 1\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\teprintln(\x27ext-probe-gcc failed\x27)\n\t\texit(1)\n\t}\n}\n' > "$$tmp/ext_probe.v"; \
	(cd "$$tmp" && VMODULES='$(VMODULES_PATH)' '$(V)' -W -cc gcc -cflags '-O2 -ffp-contract=off' run ext_probe.v && VMODULES='$(VMODULES_PATH)' '$(V)' -W -gc none -cc gcc -cflags '-O2 -ffp-contract=off' run ext_probe.v)

bench: vmod-shim
	@mkdir -p .build
	VMODULES='$(VMODULES_PATH)' '$(V)' -prod -cc gcc -cflags '-ffp-contract=off -fno-lto' -o .build/simd_bench tools/bench/simd_bench.v
	.build/simd_bench

lint:
	@test -n '$(VLINT)' || { echo 'vlint not found in PATH' >&2; exit 2; }
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml --fail-on-warn --check-suppressions .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: vmod-shim
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

drift-gate-gcc: vmod-shim
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none -cc gcc -cflags '-O2 -ffp-contract=off' test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

check: check-imports check-docs ext-probe fmt vet test lsan tsan lint drift-check drift-gate bridge-provenance

package:
	tools/package.sh kernels '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist
