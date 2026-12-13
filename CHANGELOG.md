# Changelog

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows
[SemVer](https://semver.org/).

## [0.1.0] - 2026-12-13

### Added
- `check()`: truncation test that reports which output rows change when later
  input rows are removed, per column, with the proven look-ahead distance.
- `assert_no_lookahead()` for use in pytest.
- Support for pandas DataFrames and Series, NumPy arrays, mappings and lists,
  with no runtime dependencies.
- `lookahead-check` CLI with `FILE.py:FUNC` and `MODULE:FUNC` targets, text and
  JSON output, and exit codes for CI.
- Example features and price data in `examples/`.
