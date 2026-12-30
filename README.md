# Slipstream

An LLM inference engine and server written in Go: a from-scratch transformer
forward pass, continuous batching, a paged KV cache and prefix caching,
measured against a naive one-request-at-a-time baseline.

**Status:** under construction. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
for the design.

```sh
sh scripts/fetch_model.sh 15M          # Windows: scripts\fetch_model.ps1 15M
go run ./cmd/slipstream serve
curl http://127.0.0.1:8080/v1/completions \
  -d '{"prompt": "Once upon a time", "max_tokens": 40, "temperature": 0}'
```

This is a CPU-only, pure-Go engine for small models. It is built to be read and
measured, and is far slower than optimized engines such as llama.cpp.

## License

[MIT](LICENSE)
