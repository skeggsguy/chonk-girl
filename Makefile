# chonky-girl build harness — Chunk 1 (C11 core) + Chunk 2 (Metal 4 runtime).

BUILD ?= build

CC ?= cc

BREW_PREFIX  := $(shell brew --prefix 2>/dev/null || echo /opt/homebrew)
PCRE2_PREFIX ?= $(BREW_PREFIX)/opt/pcre2
JSONC_PREFIX ?= $(BREW_PREFIX)/opt/json-c

SAN_FLAGS ?=
CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -Isrc -I$(PCRE2_PREFIX)/include -I$(JSONC_PREFIX)/include $(SAN_FLAGS)
OBJCFLAGS = -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc $(SAN_FLAGS)
PCRE2_LDFLAGS := -L$(PCRE2_PREFIX)/lib -Wl,-rpath,$(PCRE2_PREFIX)/lib -lpcre2-8
JSONC_LDFLAGS := -L$(JSONC_PREFIX)/lib -Wl,-rpath,$(JSONC_PREFIX)/lib -ljson-c

LIB_SRC  := src/chonk_gguf.c
LIB_OBJ  := $(BUILD)/obj/chonk_gguf.o

TEST_SRC := tests/test_gguf.c
TEST_OBJ := $(BUILD)/obj/test_gguf.o
TEST_BIN := $(BUILD)/bin/test_gguf

HEADERS  := src/chonk_types.h src/chonk_gguf.h

# --- Chunk 2: Metal 4 runtime bridge + GPU smoke test ---

METAL_SRC := src/chonk_metal.m
METAL_OBJ := $(BUILD)/obj/chonk_metal.o

TEST_METAL_SRC := tests/test_metal_smoke.c
TEST_METAL_OBJ := $(BUILD)/obj/test_metal_smoke.o
TEST_METAL_BIN := $(BUILD)/bin/test_metal_smoke

METAL_HEADERS := src/chonk_metal.h src/chonk_types.h shaders/chonk_smoke.metal
METAL_FRAMEWORKS := -framework Metal -framework Foundation
VISION_FRAMEWORKS := -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics

# --- Chunk 3: hardware microbenchmark tool + gate unit test ---

HW_BENCH_SRC := tools/hw_bench.c
HW_BENCH_OBJ := $(BUILD)/obj/hw_bench.o
HW_BENCH_BIN := $(BUILD)/bin/hw-bench
HW_BENCH_HEADERS := src/chonk_metal.h shaders/chonk_bench.metal

# --- Core C11 subsystem Tier 1 unit tests (shelf, sampler, desk, kv_pool) ---

SHELF_BIN   := $(BUILD)/bin/test_shelf
SAMPLER_BIN := $(BUILD)/bin/test_sampler
DESK_BIN    := $(BUILD)/bin/test_desk
KV_BIN      := $(BUILD)/bin/test_kv_pool
TOK_BIN     := $(BUILD)/bin/test_tokenizer
OPS_OBJ     := $(BUILD)/obj/chonk_ops.o
OPS_BIN     := $(BUILD)/bin/test_ops
MODEL_OBJ   := $(BUILD)/obj/chonk_model.o
DESK_OBJ    := $(BUILD)/obj/chonk_desk.o
KV_OBJ      := $(BUILD)/obj/chonk_kv_pool.o
TOK_OBJ     := $(BUILD)/obj/chonk_tokenizer.o
SAMPLER_OBJ := $(BUILD)/obj/chonk_sampler.o
SHELF_OBJ   := $(BUILD)/obj/chonk_shelf.o
SCHED_OBJ   := $(BUILD)/obj/chonk_scheduler.o
SCHED_BIN   := $(BUILD)/bin/test_scheduler
CONTRACT_OBJ := $(BUILD)/obj/chonk_contract.o
CONTRACT_BIN := $(BUILD)/bin/test_contract
CHAT_OBJ    := $(BUILD)/obj/chonk_chat.o
CHAT_BIN    := $(BUILD)/bin/test_chat
GRAM_OBJ    := $(BUILD)/obj/chonk_grammar.o
GRAM_BIN    := $(BUILD)/bin/test_grammar
VISION_OBJ  := $(BUILD)/obj/chonk_vision.o
VISION_BIN  := $(BUILD)/bin/test_vision
MODEL_TEST_BIN := $(BUILD)/bin/test_model
CLI_BIN     := $(BUILD)/bin/chonky-cli
SRV_BIN     := $(BUILD)/bin/chonky-server

.PHONY: all test test-asan test-tsan coverage clean

all: $(LIB_OBJ) $(CLI_BIN) $(SRV_BIN)

clean:
	rm -rf $(BUILD) build-asan build-tsan build-cov build-grammar

# Tier 1 tests: build then run (must stay < 256 MiB RAM and exit 0).
# hw-bench and chonky-cli are BUILT here; only Tier 1 tests run here.
test: $(TEST_BIN) $(TEST_METAL_BIN) $(HW_BENCH_BIN) $(SHELF_BIN) $(SAMPLER_BIN) $(DESK_BIN) $(KV_BIN) $(TOK_BIN) $(OPS_BIN) $(SCHED_BIN) $(CONTRACT_BIN) $(CHAT_BIN) $(GRAM_BIN) $(VISION_BIN) $(MODEL_TEST_BIN) $(CLI_BIN) $(SRV_BIN)
	./$(TEST_BIN)
	./$(TEST_METAL_BIN)
	./$(SHELF_BIN)
	./$(SAMPLER_BIN)
	./$(DESK_BIN)
	./$(KV_BIN)
	./$(TOK_BIN)
	./$(OPS_BIN)
	./$(SCHED_BIN)
	./$(CONTRACT_BIN)
	./$(CHAT_BIN)
	./$(GRAM_BIN)
	./$(VISION_BIN)
	./$(MODEL_TEST_BIN)
	python3 tests/test_server.py
	bash tests/test_gate.sh

ASAN_FLAGS := -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer
TSAN_FLAGS := -g -O1 -fsanitize=thread -fno-omit-frame-pointer
COV_FLAGS  := -O1 -g -fprofile-instr-generate -fcoverage-mapping

test-asan:
	$(MAKE) BUILD=build-asan SAN_FLAGS="$(ASAN_FLAGS)" \
		build-asan/bin/test_gguf build-asan/bin/test_shelf build-asan/bin/test_sampler \
		build-asan/bin/test_desk build-asan/bin/test_kv_pool build-asan/bin/test_tokenizer \
		build-asan/bin/test_scheduler build-asan/bin/test_contract build-asan/bin/test_chat \
		build-asan/bin/test_grammar build-asan/bin/chonky-server
	./build-asan/bin/test_gguf
	./build-asan/bin/test_shelf
	./build-asan/bin/test_sampler
	./build-asan/bin/test_desk
	./build-asan/bin/test_kv_pool
	./build-asan/bin/test_tokenizer
	./build-asan/bin/test_scheduler
	./build-asan/bin/test_contract
	./build-asan/bin/test_chat
	./build-asan/bin/test_grammar
	CHONK_SERVER_BIN=./build-asan/bin/chonky-server python3 tests/test_server.py

test-tsan:
	$(MAKE) BUILD=build-tsan SAN_FLAGS="$(TSAN_FLAGS)" \
		build-tsan/bin/test_shelf build-tsan/bin/test_desk \
		build-tsan/bin/test_tokenizer build-tsan/bin/test_scheduler \
		build-tsan/bin/test_contract build-tsan/bin/chonky-server
	./build-tsan/bin/test_shelf
	./build-tsan/bin/test_desk
	./build-tsan/bin/test_tokenizer
	./build-tsan/bin/test_scheduler
	./build-tsan/bin/test_contract
	CHONK_SERVER_BIN=./build-tsan/bin/chonky-server python3 tests/test_server.py

coverage:
	rm -rf build-cov/prof && mkdir -p build-cov/prof
	$(MAKE) BUILD=build-cov SAN_FLAGS="$(COV_FLAGS)" \
		build-cov/bin/test_gguf build-cov/bin/test_metal_smoke build-cov/bin/test_shelf \
		build-cov/bin/test_sampler build-cov/bin/test_desk build-cov/bin/test_kv_pool \
		build-cov/bin/test_tokenizer build-cov/bin/test_ops build-cov/bin/test_scheduler \
		build-cov/bin/test_contract build-cov/bin/test_chat build-cov/bin/test_grammar \
		build-cov/bin/test_vision build-cov/bin/test_model build-cov/bin/chonky-server
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_gguf
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_metal_smoke
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_shelf
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_sampler
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_desk
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_kv_pool
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_tokenizer
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_ops
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_scheduler
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_contract
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_chat
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_grammar
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_vision
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" ./build-cov/bin/test_model
	LLVM_PROFILE_FILE="build-cov/prof/%p-%m.profraw" CHONK_SERVER_BIN=./build-cov/bin/chonky-server python3 tests/test_server.py
	xcrun llvm-profdata merge -sparse build-cov/prof/*.profraw -o build-cov/all.profdata
	xcrun llvm-cov report ./build-cov/bin/chonky-server \
		-object ./build-cov/bin/test_gguf -object ./build-cov/bin/test_metal_smoke \
		-object ./build-cov/bin/test_shelf -object ./build-cov/bin/test_sampler \
		-object ./build-cov/bin/test_desk -object ./build-cov/bin/test_kv_pool \
		-object ./build-cov/bin/test_tokenizer -object ./build-cov/bin/test_ops \
		-object ./build-cov/bin/test_scheduler -object ./build-cov/bin/test_contract \
		-object ./build-cov/bin/test_chat -object ./build-cov/bin/test_grammar \
		-object ./build-cov/bin/test_vision -object ./build-cov/bin/test_model \
		-instr-profile=build-cov/all.profdata --ignore-filename-regex='tests/|/opt/homebrew'

$(LIB_OBJ): $(LIB_SRC) $(HEADERS) | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(TEST_OBJ): $(TEST_SRC) $(HEADERS) | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(TEST_BIN): $(LIB_OBJ) $(TEST_OBJ) | $(BUILD)/bin
	$(CC) $(CFLAGS) $^ -o $@

# Runtime-compiled Metal 4 shader sources are a dependency of the bridge:
# editing shaders/chonk_smoke.metal must not leave a stale .o behind.
$(METAL_OBJ): $(METAL_SRC) $(METAL_HEADERS) | $(BUILD)/obj
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(TEST_METAL_OBJ): $(TEST_METAL_SRC) $(METAL_HEADERS) | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(TEST_METAL_BIN): $(METAL_OBJ) $(TEST_METAL_OBJ) | $(BUILD)/bin
	$(CC) $(CFLAGS) $(METAL_OBJ) $(TEST_METAL_OBJ) -o $@ $(METAL_FRAMEWORKS)

$(HW_BENCH_OBJ): $(HW_BENCH_SRC) $(HW_BENCH_HEADERS) | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(HW_BENCH_BIN): $(HW_BENCH_OBJ) $(METAL_OBJ) | $(BUILD)/bin
	$(CC) $(CFLAGS) $(HW_BENCH_OBJ) $(METAL_OBJ) -o $@ $(METAL_FRAMEWORKS)

$(SHELF_BIN): src/chonk_shelf.c tests/test_shelf.c src/chonk_shelf.h | $(BUILD)/bin
	$(CC) $(CFLAGS) src/chonk_shelf.c tests/test_shelf.c -lpthread -o $@

$(SAMPLER_BIN): src/chonk_sampler.c tests/test_sampler.c src/chonk_sampler.h | $(BUILD)/bin
	$(CC) $(CFLAGS) src/chonk_sampler.c tests/test_sampler.c -lm -o $@

$(DESK_BIN): src/chonk_desk.c tests/test_desk.c src/chonk_desk.h | $(BUILD)/bin
	$(CC) $(CFLAGS) src/chonk_desk.c tests/test_desk.c -lpthread -o $@

$(KV_BIN): src/chonk_kv_pool.c tests/test_kv_pool.c src/chonk_kv_pool.h | $(BUILD)/bin
	$(CC) $(CFLAGS) src/chonk_kv_pool.c tests/test_kv_pool.c -o $@

$(TOK_BIN): src/chonk_tokenizer.c tests/test_tokenizer.c src/chonk_tokenizer.h | $(BUILD)/bin
	$(CC) $(CFLAGS) src/chonk_tokenizer.c tests/test_tokenizer.c $(PCRE2_LDFLAGS) -lpthread -o $@

$(OPS_OBJ): src/chonk_ops.c src/chonk_ops.h src/chonk_metal.h shaders/chonk_ops.metal | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(OPS_BIN): $(OPS_OBJ) $(METAL_OBJ) tests/test_ops.c src/chonk_ops.h src/chonk_types.h | $(BUILD)/bin
	$(CC) $(CFLAGS) $(OPS_OBJ) $(METAL_OBJ) tests/test_ops.c -lm -o $@ $(METAL_FRAMEWORKS)

$(DESK_OBJ): src/chonk_desk.c src/chonk_desk.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(KV_OBJ): src/chonk_kv_pool.c src/chonk_kv_pool.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(TOK_OBJ): src/chonk_tokenizer.c src/chonk_tokenizer.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(SAMPLER_OBJ): src/chonk_sampler.c src/chonk_sampler.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(SHELF_OBJ): src/chonk_shelf.c src/chonk_shelf.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(SCHED_OBJ): src/chonk_scheduler.c src/chonk_scheduler.h src/chonk_contract.h src/chonk_model.h src/chonk_kv_pool.h src/chonk_shelf.h src/chonk_sampler.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(CONTRACT_OBJ): src/chonk_contract.c src/chonk_contract.h src/chonk_scheduler.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(CONTRACT_BIN): $(CONTRACT_OBJ) tests/test_contract.c src/chonk_json.h | $(BUILD)/bin
	$(CC) $(CFLAGS) $(CONTRACT_OBJ) tests/test_contract.c $(JSONC_LDFLAGS) -o $@

$(SCHED_BIN): $(SCHED_OBJ) $(MODEL_OBJ) $(OPS_OBJ) $(METAL_OBJ) $(LIB_OBJ) $(DESK_OBJ) $(KV_OBJ) $(SAMPLER_OBJ) $(SHELF_OBJ) tests/test_scheduler.c | $(BUILD)/bin
	$(CC) $(CFLAGS) $(SCHED_OBJ) $(MODEL_OBJ) $(OPS_OBJ) $(METAL_OBJ) $(LIB_OBJ) $(DESK_OBJ) $(KV_OBJ) $(SAMPLER_OBJ) $(SHELF_OBJ) tests/test_scheduler.c -lpthread -lm -o $@ $(METAL_FRAMEWORKS)

$(CHAT_OBJ): src/chonk_chat.c src/chonk_chat.h src/chonk_chat_tokens.h src/chonk_json.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(CHAT_BIN): $(CHAT_OBJ) tests/test_chat.c src/chonk_json.h | $(BUILD)/bin
	$(CC) $(CFLAGS) $(CHAT_OBJ) tests/test_chat.c $(JSONC_LDFLAGS) -o $@

$(GRAM_OBJ): src/chonk_grammar.c src/chonk_grammar.h src/chonk_json.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(GRAM_BIN): $(GRAM_OBJ) tests/test_grammar.c src/chonk_json.h | $(BUILD)/bin
	$(CC) $(CFLAGS) $(GRAM_OBJ) tests/test_grammar.c $(JSONC_LDFLAGS) -o $@

$(VISION_OBJ): src/chonk_vision.m src/chonk_vision.h src/chonk_gguf.h src/chonk_types.h shaders/chonk_vision.metal | $(BUILD)/obj
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(VISION_BIN): $(VISION_OBJ) $(LIB_OBJ) tests/test_vision.c | $(BUILD)/bin
	$(CC) $(CFLAGS) $(VISION_OBJ) $(LIB_OBJ) tests/test_vision.c -lm -o $@ $(VISION_FRAMEWORKS)

$(MODEL_OBJ): src/chonk_model.c src/chonk_model.h src/chonk_ops.h src/chonk_metal.h src/chonk_desk.h src/chonk_gguf.h src/chonk_kv_pool.h src/chonk_sampler.h | $(BUILD)/obj
	$(CC) $(CFLAGS) -c $< -o $@

$(MODEL_TEST_BIN): $(MODEL_OBJ) $(SCHED_OBJ) $(OPS_OBJ) $(METAL_OBJ) $(LIB_OBJ) $(DESK_OBJ) $(KV_OBJ) $(SAMPLER_OBJ) $(SHELF_OBJ) tests/test_model.c | $(BUILD)/bin
	$(CC) $(CFLAGS) $^ -lpthread -lm -o $@ $(METAL_FRAMEWORKS)

$(CLI_BIN): tools/chonky_cli.c src/chonk_json.h $(MODEL_OBJ) $(OPS_OBJ) $(METAL_OBJ) $(LIB_OBJ) $(DESK_OBJ) $(KV_OBJ) $(TOK_OBJ) $(SAMPLER_OBJ) | $(BUILD)/bin
	$(CC) $(CFLAGS) tools/chonky_cli.c $(MODEL_OBJ) $(OPS_OBJ) $(METAL_OBJ) $(LIB_OBJ) $(DESK_OBJ) $(KV_OBJ) $(TOK_OBJ) $(SAMPLER_OBJ) $(PCRE2_LDFLAGS) $(JSONC_LDFLAGS) -lpthread -lm -o $@ $(METAL_FRAMEWORKS)

$(SRV_BIN): tools/chonky_server.c src/chonk_json.h $(SCHED_OBJ) $(CONTRACT_OBJ) $(MODEL_OBJ) $(OPS_OBJ) $(METAL_OBJ) $(LIB_OBJ) $(DESK_OBJ) $(KV_OBJ) $(TOK_OBJ) $(SAMPLER_OBJ) $(SHELF_OBJ) $(CHAT_OBJ) $(GRAM_OBJ) $(VISION_OBJ) | $(BUILD)/bin
	$(CC) $(CFLAGS) tools/chonky_server.c $(SCHED_OBJ) $(CONTRACT_OBJ) $(MODEL_OBJ) $(OPS_OBJ) $(METAL_OBJ) $(LIB_OBJ) $(DESK_OBJ) $(KV_OBJ) $(TOK_OBJ) $(SAMPLER_OBJ) $(SHELF_OBJ) $(CHAT_OBJ) $(GRAM_OBJ) $(VISION_OBJ) $(PCRE2_LDFLAGS) $(JSONC_LDFLAGS) -lpthread -lm -o $@ $(VISION_FRAMEWORKS)

$(BUILD)/obj:
	mkdir -p $@

$(BUILD)/bin:
	mkdir -p $@