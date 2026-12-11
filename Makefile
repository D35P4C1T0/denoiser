BUILD_DIR ?= build
BUILD_TYPE ?= Release
CMAKE_GENERATOR ?= $(shell command -v ninja >/dev/null 2>&1 && echo Ninja || echo "Unix Makefiles")

.PHONY: all configure build test zip models install clean

all: build

configure:
	cmake -B $(BUILD_DIR) -G "$(CMAKE_GENERATOR)" -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)

build: configure
	cmake --build $(BUILD_DIR) --config $(BUILD_TYPE) --parallel

test: build
	ctest --test-dir $(BUILD_DIR) -C $(BUILD_TYPE) --output-on-failure

zip: configure
	cmake --build $(BUILD_DIR) --config $(BUILD_TYPE) --target zip --parallel

models:
	python3 scripts/fetch_and_export_models.py --output-dir ./models --models baseline dpdfnet2_48khz_hr --chunk-frames 4

install: build
	mkdir -p "$(HOME)/.vst3"
	rm -rf "$(HOME)/.vst3/FastDPDFNet.vst3"
	cp -r "$(BUILD_DIR)/VST3/$(BUILD_TYPE)/FastDPDFNet.vst3" "$(HOME)/.vst3/"

clean:
	rm -rf $(BUILD_DIR) dist
