#!/usr/bin/env python3
"""Generate a compatibility shim: musolverSgetrf -> musolverDnSgetrf etc.
Reads /usr/local/musa/include/musolverDn.h, emits C wrappers for the 20
legacy symbol names that torch_musa 2.5.0 (built for SDK 4.2) links against.
"""
import re

HDR = "/usr/local/musa/include/musolverDn.h"
src = open(HDR).read()
# strip comments
src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
src = re.sub(r"//[^\n]*", "", src)

names = ["getrf", "getrf_bufferSize", "getrs", "potrfBatched", "potrs"]
types = ["S", "D", "C", "Z"]

out = ['#include <musolverDn.h>', '#include <stdio.h>', '', 'extern "C" {', '']
count = 0
for t in types:
    for n in names:
        dn = f"musolver{t}{n}"
        new = f"musolverDn{t}{n}"
        # find prototype "musolverStatus_t MUSOLVERAPI musolverDnX(...);"
        m = re.search(r"musolverStatus_t\s+MUSOLVERAPI\s+" + re.escape(new) + r"\s*\((.*?)\)\s*;",
                      src, flags=re.S)
        if not m:
            print(f"// MISSING prototype for {new}")
            continue
        params = m.group(1)
        # split params on commas at depth 0
        args, depth, cur = [], 0, ""
        for ch in params:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            if ch == "," and depth == 0:
                args.append(cur.strip()); cur = ""
            else:
                cur += ch
        if cur.strip():
            args.append(cur.strip())
        # build parameter declarations and call-arg names
        decls, calls = [], []
        for i, a in enumerate(args):
            a = " ".join(a.split())
            # handle "T* const A[]" pointer-array params
            arr = ""
            if a.endswith("[]"):
                a = a[:-2].rstrip()
                arr = "[]"
            mm = re.match(r"^(.*?)([A-Za-z_][A-Za-z0-9_]*)\s*$", a)
            if not mm:
                print(f"// unparsed param in {new}: {a}")
                decls.append(a + arr); calls.append(f"arg{i}"); continue
            ptype, pname = mm.group(1).strip(), mm.group(2)
            if pname in ("const", "int", "float", "double"):
                ptype, pname = a, f"arg{i}"
            decls.append((f"{ptype} {pname}".strip() if ptype else a) + arr)
            calls.append(pname)
        body = (f"musolverStatus_t MUSOLVERAPI {dn}(" + ", ".join(f"{d}" for d in decls) + ")\n"
                f"{{\n    return {new}(" + ", ".join(calls) + ");\n}\n")
        out.append(body)
        count += 1

open("/home/ubuntu/musa_test/musolver_shim.c", "w").write("\n".join(out) + "\n}\n")
print(f"generated {count} wrappers -> /home/ubuntu/musa_test/musolver_shim.c")