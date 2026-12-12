#!/usr/bin/env python3
"""Pack a trusted NMR-READ Trunk build for direct use via file://, without a server."""

import argparse
import base64
import hashlib
import re
from pathlib import Path


# Keep Trunk's page, including the status indicator that WebRunner removes
# on startup. Give wasm-bindgen bytes directly, bypassing URL resolution/fetch.
POLICY = """<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval';
 style-src 'unsafe-inline'; img-src data: blob:; connect-src 'none'; base-uri 'none'">"""

START = """
try {
    const payload = document.getElementById('nmr-wasm');
    let bytes;
    if (Uint8Array.fromBase64) {
        bytes = Uint8Array.fromBase64(payload.textContent);
    } else {
        const raw = atob(payload.textContent);
        bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    }
    payload.remove();
    const instance = await __wbg_init({ module_or_path: bytes });
    window.wasmBindings = { initSync, default: __wbg_init };
    dispatchEvent(new CustomEvent("TrunkApplicationStarted", {detail: {wasm: instance}}));
} catch (error) {
    const status = document.getElementById('loading');
    if (status) {
        status.setAttribute('role', 'alert');
        status.textContent = 'NMR-READ could not start: ' + String(error);
    }
    console.error(error);
}
"""


def one(pattern, text, label):
    matches = re.findall(pattern, text, re.DOTALL)
    if len(matches) != 1:
        raise ValueError(f"Expected one {label} in the Trunk build, found {len(matches)}")
    return matches[0]


def read_asset(dist, url, suffix, links):
    # Public URLs may be relative or use a Pages prefix. Only open the named
    # local artifact and verify Trunk's digest to catch stale or mixed builds.
    if not re.fullmatch(r"(?:[\w.-]*/)*nmr-read-gui(?:-[\da-f]+)?" + suffix, url):
        raise ValueError(f"Unexpected NMR-READ asset URL: {url!r}")
    name = url.rsplit("/", 1)[-1]
    data = (dist / name).read_bytes()
    link = next((tag for tag in links if f'href="{url}"' in tag), None)
    if not link:
        raise ValueError(f"Missing Trunk preload for {name}")
    digest = one(r'integrity="sha384-([^"]+)"', link, f"SHA-384 digest for {name}")
    if base64.b64encode(hashlib.sha384(data).digest()).decode() != digest:
        raise ValueError(f"Integrity check failed for {name}. Rebuild with Trunk.")
    return data


def pack(dist, output):
    index = dist / "index.html"
    if output.suffix.lower() != ".html" or output.resolve() == index.resolve():
        raise ValueError("Choose a separate .html output file")
    html = index.read_text(encoding="utf-8")
    for required in ('id="loading"', 'id="nmr_read_canvas"', "<head>", "</body>"):
        if html.count(required) != 1:
            raise ValueError(f"Expected NMR-READ index.html containing {required}")
    module = one(r'<script type="module">.*?</script>', html, "Trunk module")
    js_url = one(r"""import\s+init,\s*\*\s+as\s+bindings\s+from\s+['"]([^'"]+)['"]""", module, "loader")
    wasm_url = one(r"""module_or_path\s*:\s*['"]([^'"]+)['"]""", module, "Wasm path")
    links = re.findall(r'<link\b[^>]*>', html)
    loader = read_asset(dist, js_url, r"\.js", links).decode("utf-8")
    wasm = read_asset(dist, wasm_url, r"_bg\.wasm", links)
    if not wasm.startswith(b"\0asm\x01\0\0\0"):
        raise ValueError("Missing WebAssembly v1 header")
    if (not re.search(r"export\s*\{\s*initSync,\s*__wbg_init as default\s*\}", loader)
            or "async function __wbg_init(module_or_path)" not in loader
            or re.search(r"</script|\bimport\s*[^.\w]", loader, re.IGNORECASE)):
        raise ValueError("Expected a standalone wasm-bindgen loader with __wbg_init")

    html = html.replace(module, "")
    for link in links:
        if not re.search(r'rel="(?:modulepreload|preload)"', link):
            raise ValueError(f"Unexpected external resource: {link}")
        html = html.replace(link, "")
    if re.search(r"<script\b|\s(?:src|href)\s*=|@import\b|url\(", html, re.IGNORECASE):
        raise ValueError("Unexpected resource outside the Trunk application")
    encoded = base64.b64encode(wasm).decode("ascii")
    scripts = (
        f'<script id="nmr-wasm" type="application/octet-stream">{encoded}</script>\n'
        f'<script type="module">\n{loader}\n{START}</script>\n'
    )
    html = html.replace("<head>", "<head>\n" + POLICY).replace("</body>", scripts + "</body>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="Trunk output directory containing index.html")
    parser.add_argument("output", type=Path, help="Destination .html file")
    args = parser.parse_args()
    try:
        pack(args.dist, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes)")
