SOURCE = source
BUILD  = build

.PHONY: html strict live clean

html:    ## Build the site into build/html
	uv run sphinx-build -b html $(SOURCE) $(BUILD)/html

strict:  ## Build and fail on any warning (run before pushing)
	uv run sphinx-build -b html -W --keep-going $(SOURCE) $(BUILD)/html

live:    ## Serve with auto-reload at http://127.0.0.1:8000
	uv run sphinx-autobuild $(SOURCE) $(BUILD)/html

clean:
	rm -rf $(BUILD)
