#!/usr/bin/env python3
"""Range-limited GGUF header probe (HTTP Range or local file).

Parses magic/version/counts, the KV section (width-tolerant integer
getters, string/array/bool arms per the container notes) and the tensor
directory. Never reads length-driven payloads beyond the fetched window.

Usage:
  gguf_range_probe.py <url-or-path> [--bytes N] [--json out.json]

Fetches at most --bytes (default 96 MiB) via HTTP Range (resolve/main
URLs, redirects followed, UA sent) or reads a local file window.
"""
import argparse
import json
import struct
import sys
import urllib.request

# GGUF KV value types
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL = 0, 1, 2, 3, 4, 5, 6, 7
T_STR, T_ARR, T_U64, T_I64, T_F64 = 8, 9, 10, 11, 12

# ggml type ids (gufo fork enum, src/formats/gguf/cpp/gguf_reader.hpp)
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    26: "I32", 29: "IQ1_M", 30: "BF16",
}


class Truncated(Exception):
    pass


class Reader:
    def __init__(self, buf):
        self.b = buf
        self.p = 0

    def need(self, n):
        if self.p + n > len(self.b):
            raise Truncated()

    def u(self, fmt, n):
        self.need(n)
        v = struct.unpack_from(fmt, self.b, self.p)[0]
        self.p += n
        return v

    def u8(self): return self.u("<B", 1)
    def i8(self): return self.u("<b", 1)
    def u16(self): return self.u("<H", 2)
    def i16(self): return self.u("<h", 2)
    def u32(self): return self.u("<I", 4)
    def i32(self): return self.u("<i", 4)
    def u64(self): return self.u("<Q", 8)
    def i64(self): return self.u("<q", 8)
    def f32(self): return self.u("<f", 4)
    def f64(self): return self.u("<d", 8)

    def string(self):
        n = self.u64()
        self.need(n)
        s = self.b[self.p:self.p + n].decode("utf-8", "replace")
        self.p += n
        return s

    def value(self, vt, depth=0):
        if depth > 8:
            raise Truncated()
        if vt == T_ARR:
            et = self.u32()
            n = self.u64()
            if n > 50_000_000:
                raise Truncated()
            return [self.value(et, depth + 1) for _ in range(n)]
        return {
            T_U8: self.u8, T_I8: self.i8, T_U16: self.u16, T_I16: self.i16,
            T_U32: self.u32, T_I32: self.i32, T_F32: self.f32,
            T_BOOL: lambda: bool(self.u8()), T_STR: self.string,
            T_U64: self.u64, T_I64: self.i64, T_F64: self.f64,
        }[vt]()


def probe(buf):
    r = Reader(buf)
    if r.b[:4] != b"GGUF":
        raise ValueError("not GGUF")
    r.p = 4  # skip magic; version u32 follows at offset 4
    out = {"version": r.u32(), "n_tensors": r.u64(), "n_kv": r.u64()}
    kv = {}
    for _ in range(out["n_kv"]):
        k = r.string()
        vt = r.u32()
        v = r.value(vt)
        if isinstance(v, list) and len(v) > 64:
            v = f"<array[{len(v)}]>"
        elif isinstance(v, str) and len(v) > 200:
            v = v[:200] + "..."
        kv[k] = v
    out["kv"] = kv
    tensors = []
    for _ in range(out["n_tensors"]):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        off = r.u64()
        tensors.append({
            "name": name, "dims": dims,
            "type": tt, "type_name": GGML_TYPES.get(tt, f"?{tt}"),
            "offset": off,
        })
    out["tensors"] = tensors
    out["header_bytes"] = r.p
    return out


def fetch_window(url, nbytes):
    req = urllib.request.Request(url, headers={"User-Agent": "gufo-probe/1.0",
                                               "Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        final = resp.geturl()
        # Hard guard: a server ignoring Range answers 200 with the whole
        # (multi-GB) body — refuse instead of streaming it into memory.
        if resp.status != 206:
            cr = resp.headers.get("Content-Range")
            raise ValueError(f"Range not honored (status {resp.status}, "
                             f"Content-Range {cr}, length "
                             f"{resp.headers.get('Content-Length')})")
        chunks = []
        total = 0
        while total < nbytes:
            chunk = resp.read(min(1 << 20, nbytes - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        return b"".join(chunks), final, resp.status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--bytes", type=int, default=96 * 1024 * 1024)
    ap.add_argument("--json", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    if a.source.startswith(("http://", "https://")):
        buf, final, status = fetch_window(a.source, a.bytes)
    else:
        with open(a.source, "rb") as f:
            buf = f.read(a.bytes)
        final, status = a.source, 200

    try:
        out = probe(buf)
    except (Truncated, ValueError) as e:
        out = {"error": str(e), "fetched": len(buf), "url": final}

    out["url"] = final
    out["fetched_bytes"] = len(buf)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    if not a.quiet:
        if "error" in out:
            print(f"ERROR {out['error']} fetched={out['fetched_bytes']}")
            sys.exit(1)
        kv = out["kv"]
        interesting = {k: v for k, v in kv.items()
                       if not k.startswith("tokenizer.ggml.tokens")
                       and k not in ("tokenizer.ggml.merges",
                                     "chat_template", "tokenizer.ggml.added_tokens")
                       and not (isinstance(v, list) and len(v) > 8)}
        print(json.dumps({"version": out["version"],
                          "n_tensors": out["n_tensors"],
                          "n_kv": out["n_kv"],
                          "header_bytes": out["header_bytes"],
                          "meta": interesting}, indent=1, default=str))
        print(f"tensors: {len(out['tensors'])}")
    if a.json:
        print(f"json -> {a.json}")


if __name__ == "__main__":
    main()
